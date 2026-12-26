//! Accelerator which runs operators on the Apple Neural Engine (ANE).
//!
//! The ANE runs programs which are compiled from a list of operations, and compiling a
//! program takes much longer than running it. Running operators individually would also
//! be slow, because of the overhead for each program. Therefore operators are recorded
//! when the graph is run. When the CPU needs one of the results, the operators recorded so
//! far are compiled into a program, which is run and kept in case the same operators are
//! recorded again.
//!
//! The shapes of values are fixed when a program is compiled, so changing the size of a
//! model's inputs requires compiling new programs.
//!
//! macOS caches compiled programs, using the path and content of their files as the key.
//! To make use of this, the files are kept in a directory whose path is the same each time a
//! model is loaded. See [`cache_dir`].

use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use rten_ane::{Program, Sha256, Var, f16_to_f32};
use rten_tensor::Tensor;
use rten_tensor::prelude::*;
use rustc_hash::FxHashMap;

use super::support::{OpSupport, promote_light_ops};
use super::{Accelerator, AcceleratorError, AcceleratorRun, HostValues, IsLastUse, RunOpError};
use crate::buffer_pool::BufferPool;
use crate::env::env_flag;
use crate::graph::{Graph, NodeId, OperatorNode};
use crate::timing::Instant;
use crate::value::{DataType, Value};

mod operators;
use operators::{Recording, WeightOffsets, Weights, check_op};

/// Maximum number of compiled programs to keep for each graph.
///
/// This must be at least the number of programs used by each run of the graph, otherwise
/// every run has to compile them all again. For example CLIP ViT-B/32 uses 28, because of
/// operators which are not supported yet. The total for a process is limited by the system
/// to about 128.
const MAX_PROGRAMS: usize = 64;

const WEIGHTS_FILE: &str = "weights.bin";

/// Name of the directory which contains details of a compiled program.
///
/// The compiled code is in a cache which is managed by the system.
const BUNDLE_DIR: &str = "bundle";

impl From<rten_ane::Error> for AcceleratorError {
    fn from(err: rten_ane::Error) -> Self {
        AcceleratorError(format!("ANE error: {err}"))
    }
}

fn file_error(err: io::Error) -> AcceleratorError {
    AcceleratorError(format!("unable to write files for ANE: {err}"))
}

/// Return true if debug info should be printed.
fn debug_enabled() -> bool {
    env_flag("RTEN_ACCEL_DEBUG", false)
}

/// Return the directory which contains the files that programs are compiled from.
///
/// This contains a directory for each set of weights, which contains the weights file and
/// a directory for each program. See [`weights_key`] for the names of the former. The
/// latter are named using a hash of the program's text.
fn cache_dir() -> Result<PathBuf, AcceleratorError> {
    let home = std::env::home_dir()
        .ok_or_else(|| AcceleratorError("unable to find home directory".to_string()))?;
    Ok(home.join("Library/Caches/rten/ane"))
}

/// Return the name of the directory for a set of weights.
///
/// `model_files` contains the files that the model was loaded from. If the weights come from
/// files, these are identified by their paths, sizes and modification times, as this is much
/// faster than reading all of the weights. Otherwise the name is a hash of the weights.
fn weights_key(weights: &Weights, model_files: &[PathBuf]) -> io::Result<String> {
    if !model_files.is_empty()
        && let Ok(key) = model_files_key(weights, model_files)
    {
        return Ok(key);
    }
    let mut hash = Sha256::new();
    weights.write(&mut hash)?;
    Ok(hash.finish())
}

fn model_files_key(weights: &Weights, model_files: &[PathBuf]) -> io::Result<String> {
    let mut hash = Sha256::new();

    // The weights also depend on how the model was optimized, which can vary between
    // versions of this crate.
    writeln!(hash, "{}", env!("CARGO_PKG_VERSION"))?;
    weights.write_description(&mut hash)?;

    for path in model_files {
        let path = path.canonicalize()?;
        let metadata = path.metadata()?;
        let modified = metadata
            .modified()?
            .duration_since(SystemTime::UNIX_EPOCH)
            .map_err(io::Error::other)?;
        writeln!(hash, "{path:?} {} {}", metadata.len(), modified.as_nanos())?;
    }
    Ok(hash.finish())
}

/// Create a file if it doesn't exist.
///
/// The file only appears at `path` when it is complete, as other threads and processes may
/// try to use it.
fn create_file<R>(path: &Path, write: impl FnOnce(&File) -> io::Result<R>) -> io::Result<()> {
    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    if path.exists() {
        return Ok(());
    }
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let temp_path = path.with_extension(format!("{}-{id}.tmp", std::process::id()));
    let result = File::create(&temp_path).and_then(|file| {
        write(&file)?;
        // Make sure that the content is saved before the file is renamed.
        file.sync_all()?;
        fs::rename(&temp_path, path)
    });
    if result.is_err() {
        let _ = fs::remove_file(&temp_path);
    }
    result
}

/// A program and the text that it was compiled from.
struct CompiledProgram {
    /// Text of the program. This includes everything which affects the results, other than
    /// the values of its inputs and the content of the weights file.
    text: String,
    program: Program,
}

/// Runs operators in a graph on the ANE.
struct AneExecutor {
    /// Operators which can run on the ANE.
    ops: FxHashMap<NodeId, OpSupport>,

    weights: WeightOffsets,

    /// Contains the weights file, and a directory for each program.
    dir: PathBuf,

    /// Programs which are not in use, with the most recently used last.
    programs: Mutex<Vec<CompiledProgram>>,

    /// Run operators on the ANE even if this is not worthwhile.
    always_use_ane: bool,
}

impl std::fmt::Debug for AneExecutor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AneExecutor")
            .field("n_ops", &self.ops.len())
            .finish_non_exhaustive()
    }
}

/// Return the operators in a graph which can run on the ANE.
fn supported_ops(graph: &Graph) -> FxHashMap<NodeId, OpSupport> {
    let mut ops = FxHashMap::default();
    for (op_id, node) in graph.iter() {
        let Some(op_node) = node.as_operator() else {
            continue;
        };
        match check_op(graph, op_node) {
            Ok(support) => {
                ops.insert(op_id, support);
            }
            Err(err) if debug_enabled() => {
                eprintln!("ANE: {} unsupported: {err}", op_node.operator().name());
            }
            Err(_) => {}
        }
    }
    promote_light_ops(graph, &mut ops, |support| support);
    ops
}

/// Return true if any operators are worth running on the ANE.
fn is_worthwhile(ops: &FxHashMap<NodeId, OpSupport>) -> bool {
    ops.values().any(|op| *op == OpSupport::Heavy)
}

impl AneExecutor {
    /// Create an executor which runs `ops` from a graph.
    ///
    /// The graph's nodes must not change afterwards. `model_files` contains the files that
    /// the graph was loaded from, if any. Files are stored in `cache_dir`, which is created
    /// if necessary. Fails if the weights can't be written to a file.
    fn new(
        graph: &Graph,
        ops: FxHashMap<NodeId, OpSupport>,
        model_files: &[PathBuf],
        cache_dir: &Path,
    ) -> Result<AneExecutor, AcceleratorError> {
        let op_nodes = ops
            .keys()
            .filter_map(|id| graph.get_node(*id)?.as_operator());
        let weights = Weights::new(graph, op_nodes);
        let dir = cache_dir.join(weights_key(&weights, model_files).map_err(file_error)?);
        fs::create_dir_all(&dir).map_err(file_error)?;
        create_file(&dir.join(WEIGHTS_FILE), |file| weights.write(file)).map_err(file_error)?;

        Ok(AneExecutor {
            ops,
            weights: weights.offsets(),
            dir,
            programs: Mutex::new(Vec::new()),
            always_use_ane: false,
        })
    }

    /// Get a compiled program, compiling it if there isn't one available.
    fn take_program(
        &self,
        text: String,
        inputs: &[Var],
        outputs: &[Var],
    ) -> Result<CompiledProgram, AcceleratorError> {
        {
            let mut programs = self.programs.lock().unwrap();
            if let Some(index) = programs.iter().position(|program| program.text == text) {
                return Ok(programs.remove(index));
            }
        }

        let start = Instant::now();
        let mut hash = Sha256::new();
        hash.write_all(text.as_bytes()).map_err(file_error)?;
        let dir = self.dir.join(hash.finish());
        fs::create_dir_all(&dir).map_err(file_error)?;
        let path = dir.join("model.mil");
        create_file(&path, |mut file| file.write_all(text.as_bytes())).map_err(file_error)?;

        // Programs can only refer to weights in the same directory.
        match fs::hard_link(self.dir.join(WEIGHTS_FILE), dir.join(WEIGHTS_FILE)) {
            Err(err) if err.kind() != io::ErrorKind::AlreadyExists => return Err(file_error(err)),
            _ => {}
        }

        // Prevent other threads and processes from compiling the program at the same time,
        // as they would use the same files. The lock is released when the file is closed.
        let lock = File::create(dir.join("lock")).map_err(file_error)?;
        lock.lock().map_err(file_error)?;

        let bundle_dir = dir.join(BUNDLE_DIR);
        let is_cached = bundle_dir.exists();
        let compile = || Program::compile(&path, &bundle_dir, inputs, outputs);
        let program = match compile() {
            // The cached files are not usable if the system has deleted its part of the
            // compiled program, so compile it again.
            Err(_) if is_cached => {
                fs::remove_dir_all(&bundle_dir).map_err(file_error)?;
                compile()?
            }
            result => result?,
        };
        drop(lock);
        if debug_enabled() {
            eprintln!(
                "ANE: compiled or loaded program in {:.1?}",
                Instant::now() - start
            );
        }
        Ok(CompiledProgram { text, program })
    }

    /// Make a program available to use again.
    fn return_program(&self, program: CompiledProgram) {
        let mut programs = self.programs.lock().unwrap();
        programs.push(program);
        let removed = (programs.len() > MAX_PROGRAMS).then(|| programs.remove(0));
        // Release the lock before unloading the program.
        drop(programs);
        drop(removed);
    }
}

impl Accelerator for AneExecutor {
    fn start_run(&self, _profile: bool) -> Result<Box<dyn AcceleratorRun + '_>, AcceleratorError> {
        Ok(Box::new(AneRun {
            executor: self,
            recording: Recording::default(),
            results: FxHashMap::default(),
            debug: debug_enabled(),
        }))
    }
}

struct AneRun<'a> {
    executor: &'a AneExecutor,

    /// Operators which have not been run yet.
    recording: Recording,

    /// Results of programs, which are in the CPU's memory but haven't been read.
    results: FxHashMap<NodeId, Tensor<f32>>,

    debug: bool,
}

impl AneRun<'_> {
    /// Run the operators which have been recorded.
    fn flush(&mut self, pool: &BufferPool) -> Result<(), AcceleratorError> {
        let recording = std::mem::take(&mut self.recording);
        let n_ops = recording.n_ops();

        // Values which are no longer needed have been removed from the recording.
        let recorded = recording.outputs();
        if recorded.is_empty() {
            return Ok(());
        }
        let outputs: Vec<Var> = recorded
            .iter()
            .map(|(_, output)| output.var.clone())
            .collect();
        let text = recording.text(&outputs);
        let (inputs, input_data): (Vec<Var>, Vec<Vec<u16>>) =
            recording.into_inputs().into_iter().unzip();

        let mut compiled = self.executor.take_program(text, &inputs, &outputs)?;
        let start = Instant::now();
        for (index, data) in input_data.iter().enumerate() {
            compiled.program.input_mut(index).copy_from_slice(data);
        }
        compiled.program.run()?;
        let elapsed = Instant::now() - start;

        for (index, (id, output)) in recorded.into_iter().enumerate() {
            let mut data = pool.alloc(output.var.len());
            data.resize(output.var.len(), 0.);
            f16_to_f32(compiled.program.output(index), &mut data);
            self.results
                .insert(id, Tensor::from_data(&output.shape, data));
        }
        self.executor.return_program(compiled);

        if self.debug {
            eprintln!(
                "ANE: ran {n_ops} operators in {elapsed:.1?}, with {} inputs and {} outputs",
                inputs.len(),
                outputs.len()
            );
        }
        Ok(())
    }
}

impl AcceleratorRun for AneRun<'_> {
    fn run_op(
        &mut self,
        op_id: NodeId,
        op_node: &OperatorNode,
        host_values: &HostValues,
        _is_last_use: &IsLastUse,
        _pool: &BufferPool,
    ) -> Result<(), RunOpError> {
        let Some(support) = self.executor.ops.get(&op_id) else {
            return Err(RunOpError::unsupported("operator not supported"));
        };

        // Don't start a new program for a small amount of work.
        let worthwhile = *support == OpSupport::Heavy
            || self.executor.always_use_ane
            || op_node
                .input_ids()
                .iter()
                .flatten()
                .any(|id| self.recording.output(*id).is_some());
        if !worthwhile {
            return Err(RunOpError::NotWorthwhile);
        }

        let results = &self.results;
        let host_values = |id: NodeId| {
            let result = results.get(&id).map(|value| value.view().into());
            result.or_else(|| host_values(id))
        };
        self.recording
            .record(op_node, &self.executor.weights, &host_values)
    }

    fn dtype_and_shape(&self, id: NodeId) -> Option<(DataType, &[usize])> {
        let shape = match self.recording.output(id) {
            Some(output) => output.shape.as_slice(),
            None => self.results.get(&id)?.shape(),
        };
        Some((DataType::Float, shape))
    }

    fn read(
        &mut self,
        ids: &[NodeId],
        pool: &BufferPool,
    ) -> Result<Vec<(NodeId, Value)>, AcceleratorError> {
        if ids.iter().any(|id| self.recording.output(*id).is_some()) {
            self.flush(pool)?;
        }
        Ok(ids
            .iter()
            .filter_map(|id| Some((*id, self.results.remove(id)?.into())))
            .collect())
    }

    /// Return no timings, as only the total time for each program is known.
    fn take_timings(&mut self) -> Result<Vec<(NodeId, Duration)>, AcceleratorError> {
        Ok(Vec::new())
    }

    fn remove(&mut self, id: NodeId) {
        self.recording.remove_output(id);
        self.results.remove(&id);
    }
}

/// Run operators in `graph` on the ANE where possible.
///
/// `model_files` contains the files that the graph was loaded from, if any. This has no
/// effect if the ANE is not available.
pub fn accelerate_graph(
    graph: &mut Graph,
    model_files: &[PathBuf],
) -> Result<(), AcceleratorError> {
    if !rten_ane::is_available() {
        if debug_enabled() {
            eprintln!("ANE: not available");
        }
        return Ok(());
    }
    let ops = supported_ops(graph);
    if is_worthwhile(&ops) {
        let executor = AneExecutor::new(graph, ops, model_files, &cache_dir()?)?;
        graph.set_accelerator(Some(Arc::new(executor)));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
