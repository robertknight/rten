use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::HashMap;
use std::fmt;
use std::ops::Sub;
use std::time::Duration;

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use std::time;

use crate::NodeId;
use crate::value::ValueMeta;

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
type Seconds = f64;

/// A wrapper around [`std::time::Instant`] that provides a fallback on
/// platforms (WebAssembly) where `Instant::now` is unsupported.
#[derive(Copy, Clone, PartialEq)]
pub struct Instant {
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    inner: time::Instant,
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    inner: Seconds,
}

impl Instant {
    pub fn now() -> Self {
        Instant {
            #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
            inner: time::Instant::now(),

            // This could use `performance.now()` when available.
            #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
            inner: 0.0,
        }
    }
}

impl Sub<Instant> for Instant {
    type Output = Duration;

    fn sub(self, rhs: Instant) -> Duration {
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        {
            self.inner - rhs.inner
        }

        #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
        {
            Duration::from_secs_f64(self.inner - rhs.inner)
        }
    }
}

/// Trait for text data table sources.
///
/// Tables can be formatted using [`Table::display`] to get a wrapper that
/// implements [`Display`].
trait Table {
    /// Return the number of rows in this table.
    fn rows(&self) -> usize;

    /// Return the column headings for this table. This also determines the
    /// number of columns.
    fn headings(&self) -> &[&str];

    /// Return the text for a given table cell.
    fn cell(&self, row: usize, col: usize) -> String;

    /// Return the maximum number of characters used by any entry in column
    /// `col`.
    fn max_width(&self, col: usize) -> usize {
        (0..self.rows())
            .map(|row| self.cell(row, col).len())
            .max()
            .unwrap_or(0)
    }

    /// Return a wrapper around this table which implements [`Display`].
    fn display(&self, indent: usize) -> DisplayTable<'_, Self>
    where
        Self: Sized,
    {
        DisplayTable {
            table: self,
            indent,
        }
    }
}

struct DisplayTable<'a, T: Table> {
    table: &'a T,
    indent: usize,
}

impl<T: Table> fmt::Display for DisplayTable<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> std::fmt::Result {
        let col_widths: Vec<_> = self
            .table
            .headings()
            .iter()
            .enumerate()
            .map(|(col, heading)| heading.len().max(self.table.max_width(col)))
            .collect();
        let col_padding = 2;

        let write_indent =
            |f: &mut fmt::Formatter<'_>| write!(f, "{:<indent$}", "", indent = self.indent);

        // Write table head
        write_indent(f)?;
        for (col_heading, width) in self.table.headings().iter().zip(col_widths.iter()) {
            write!(f, "{:<width$}", col_heading, width = width + col_padding)?;
        }
        writeln!(f)?;
        write_indent(f)?;
        for width in &col_widths {
            write!(
                f,
                "{:-<width$}{:<padding$}",
                "",
                "",
                width = width,
                padding = col_padding
            )?;
        }
        writeln!(f)?;

        // Write table body
        for row in 0..self.table.rows() {
            write_indent(f)?;
            for (col, width) in col_widths.iter().enumerate() {
                write!(
                    f,
                    "{:<width$}",
                    self.table.cell(row, col),
                    width = width + col_padding
                )?;
            }
            writeln!(f)?;
        }

        Ok(())
    }
}

/// Timing statistics gathered from a graph run.
pub struct RunTiming<'a> {
    /// Records of graph step execution times
    pub records: &'a [TimingRecord<'a>],

    /// Total time for the graph run
    pub total_time: Duration,

    /// Names of operators that ran on the GPU, or `None` if it was not used.
    pub gpu_ops: Option<&'a [&'a str]>,
}

impl RunTiming<'_> {
    /// Return a struct that formats output with the given options.
    pub fn display(&self, sort: TimingSort, include_shapes: bool) -> impl fmt::Display + '_ {
        FormattedRunTiming {
            timing: self,
            sort,
            include_shapes,
        }
    }
}

impl fmt::Display for RunTiming<'_> {
    /// Format timings with the default sort order (see [`TimingSort`]).
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> std::fmt::Result {
        self.display(TimingSort::ByTime, false /* include_shapes */)
            .fmt(f)
    }
}

/// Record of execution time for a single (operator, input_shape) combination.
struct TimingByShapeRecord {
    /// Formatted representation of input shapes
    shape: String,

    /// Total elapsed time for this operator
    total_duration: Duration,

    /// Number of times the operator was run with this shape
    count: usize,

    /// Total number of elements in all inputs, or the sum of the product
    /// of each input's shape.
    ///
    /// Note that some operator inputs are parameters rather than data
    /// (eg. permutation for a transpose operator), which can distort figures.
    /// It would be better if operators could provide a metric for the amount
    /// of work required for a given set of inputs.
    ///
    /// This count is for each run of the operator.
    input_elements: usize,

    /// Name of an example operator node in the graph that contributed to this
    /// record.
    node_name: String,
}

/// [`Display`]-able table containing a breakdown of operator execution time
/// by input shape.
struct TimingByShapeTable {
    rows: Vec<TimingByShapeRecord>,
}

impl Table for TimingByShapeTable {
    fn rows(&self) -> usize {
        self.rows.len()
    }

    fn headings(&self) -> &[&str] {
        &[
            "Shape",
            "Count",
            "Mean (ms)",
            "Total (ms)",
            "ns/input elem",
            "Example node",
        ]
    }

    fn cell(&self, row: usize, col: usize) -> String {
        let row = self.rows.get(row).expect("invalid row");
        let total_ms = row.total_duration.as_secs_f64() * 1000.0;
        let total_ns = total_ms * 1_000_000.0;
        match col {
            0 => row.shape.clone(),
            1 => row.count.to_string(),
            2 => format!("{:.3}", total_ms / row.count as f64),
            3 => format!("{:.3}", total_ms),
            4 => format!("{:.3}", total_ns / (row.input_elements * row.count) as f64),
            5 => row.node_name.clone(),
            _ => panic!("invalid column"),
        }
    }
}

/// Format a tensor shape as a "[dim_0, dim_1, ...]" string.
fn shape_to_string(shape: &[usize]) -> String {
    let mut shape_str = String::new();
    shape_str.push('[');
    for (i, size) in shape.iter().enumerate() {
        if i > 0 {
            shape_str.push_str(", ");
        }
        shape_str.push_str(&format!("{}", size));
    }
    shape_str.push(']');
    shape_str
}

/// Format a list of operator input shapes as a string.
fn shapes_to_string(meta: &[(Option<NodeId>, Option<ValueMeta>)]) -> String {
    let formatted_shapes: Vec<_> = meta
        .iter()
        .map(|meta| {
            meta.1
                .as_ref()
                .map(|m| shape_to_string(&m.shape))
                .unwrap_or("_".to_string())
        })
        .collect();
    formatted_shapes.join(", ")
}

/// Wrapper around a `RunTiming` that includes formatting configuration for the
/// `Display` implementation.
struct FormattedRunTiming<'a> {
    timing: &'a RunTiming<'a>,
    sort: TimingSort,
    include_shapes: bool,
}

impl FormattedRunTiming<'_> {
    /// Return a description of the devices that ran operators with a given name.
    fn devices(&self, op_name: &str, gpu_ops: &[&str]) -> &'static str {
        let on_gpu = gpu_ops.contains(&op_name);
        let on_cpu = self
            .timing
            .records
            .iter()
            .any(|record| record.name == op_name && record.device == Some(Device::Cpu));
        match (on_gpu, on_cpu) {
            (true, true) => "GPU, CPU",
            (true, false) => "GPU",
            (false, true) => "CPU",
            (false, false) => "",
        }
    }

    /// Create a table that breaks down execution times for all runs of `op_name`
    /// by input shape.
    fn timing_by_shape_table(&self, op_name: &str) -> impl Table {
        let mut time_by_shape_rows: Vec<TimingByShapeRecord> = self
            .timing
            .records
            .iter()
            .filter(|record| record.name == op_name)
            .fold(HashMap::new(), |mut timings, record| {
                let formatted_shapes = shapes_to_string(&record.input_meta);
                let input_elements = record
                    .input_meta
                    .iter()
                    .map(|meta| {
                        meta.1
                            .as_ref()
                            .map(|meta| meta.shape.iter().product::<usize>())
                            .unwrap_or(0)
                    })
                    .sum::<usize>();
                let (cum_time, count, _, _) = timings.entry(formatted_shapes).or_insert((
                    Duration::ZERO,
                    0,
                    input_elements,
                    record.node_name,
                ));
                *cum_time += record.elapsed;
                *count += 1;
                timings
            })
            .into_iter()
            .map(
                |(shape, (total, count, input_elements, node_name))| TimingByShapeRecord {
                    shape,
                    total_duration: total,
                    count,
                    input_elements,
                    node_name: node_name.to_string(),
                },
            )
            .collect();

        time_by_shape_rows.sort_by(|a, b| a.total_duration.cmp(&b.total_duration).reverse());

        TimingByShapeTable {
            rows: time_by_shape_rows,
        }
    }
}

impl fmt::Display for FormattedRunTiming<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> std::fmt::Result {
        let mut op_timings: Vec<_> = self
            .timing
            .records
            .iter()
            .fold(HashMap::new(), |mut timings, record| {
                let total_op_time = timings.entry(record.name).or_insert(Duration::ZERO);
                *total_op_time += record.elapsed;
                timings
            })
            .into_iter()
            .collect();

        op_timings.sort_by(|(a_name, a_time), (b_name, b_time)| match self.sort {
            TimingSort::ByName => a_name.cmp(b_name),
            TimingSort::ByTime => a_time.cmp(b_time).reverse(),
        });

        let rows: Vec<_> = op_timings
            .into_iter()
            .map(|(op_name, op_total_time)| {
                let op_total_time_ms = op_total_time.as_secs_f64() * 1000.0;
                let total_time_ms = self.timing.total_time.as_secs_f64() * 1000.0;
                let run_percent = (op_total_time_ms / total_time_ms) * 100.;
                let mut row = vec![
                    op_name.to_string(),
                    format!("{:.2}ms", op_total_time_ms),
                    format!("({:.2}%)", run_percent),
                ];
                if let Some(gpu_ops) = self.timing.gpu_ops {
                    row.push(self.devices(op_name, gpu_ops).to_string());
                }
                row
            })
            .collect();
        let n_cols = rows.first().map_or(0, |row| row.len());
        let col_widths: Vec<usize> = (0..n_cols)
            .map(|col| rows.iter().fold(0, |width, row| row[col].len().max(width)))
            .collect();

        for row in rows {
            let cells: Vec<_> = row
                .iter()
                .zip(&col_widths)
                .map(|(cell, width)| format!("{cell:width$}"))
                .collect();
            writeln!(f, "{}", cells.join(" "))?;

            let op_name = &row[0];
            if self.include_shapes && !op_name.starts_with('[') {
                writeln!(f)?;
                self.timing_by_shape_table(op_name)
                    .display(4 /* indent */)
                    .fmt(f)?;
                write!(f, "\n\n")?;
            }
        }

        Ok(())
    }
}

/// Device that ran an operator.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Device {
    Cpu,
    Gpu,
}

/// Timing record for a single graph computation step.
#[derive(Clone)]
pub struct TimingRecord<'a> {
    /// Operator name (eg. `MatMul`)
    pub name: &'a str,

    /// Name of the graph node
    pub node_name: &'a str,

    /// IDs and shapes of the operator's inputs
    pub input_meta: Vec<(Option<NodeId>, Option<ValueMeta>)>,

    /// Execution time of this step
    pub elapsed: Duration,

    /// Device that ran the operator, or `None` if this is the overhead of using
    /// the GPU rather than an operator.
    pub device: Option<Device>,
}

/// Specifies sort order for graph run timings.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum TimingSort {
    /// Sort timings by operator name
    ByName,

    /// Sort timings by time, descending
    #[default]
    ByTime,
}

/// Filter which records (ie. which operator nodes) are included in run timings.
#[derive(Clone, Debug, PartialEq)]
pub enum TimingFilter {
    /// Include only certain operators (eg. MatMul, Add).
    Operator(String),
}

impl TimingFilter {
    fn matches(&self, op_name: &str) -> bool {
        match self {
            Self::Operator(op) => op_name == op,
        }
    }
}

/// Formatting options for use with [`Profiler::print`].
pub struct ProfileFormat {
    pub sort: TimingSort,

    pub filter: Vec<TimingFilter>,

    /// Whether to break down operator timings by the shape of inputs.
    pub timing_by_shape: bool,
}

/// Describes how a GPU was used during a graph run.
#[derive(Debug, Default)]
pub struct GpuUsage<'a> {
    /// Name of each operator that ran on the GPU.
    ///
    /// This includes operators which don't have a [`TimingRecord`], because they
    /// were combined with another one or didn't need any work.
    pub ops: Vec<&'a str>,

    /// The reason for each time that the CPU waited for results from the GPU.
    ///
    /// This is the name of the operator that needed the results, or a description
    /// of the outputs.
    pub waits: Vec<&'a str>,
}

/// Profiler that collects operator timing and memory allocation metrics
/// during a graph run.
pub struct Profiler<'a> {
    records: Vec<TimingRecord<'a>>,

    /// Total number of memory allocations from a shared pool.
    pool_allocs: usize,

    /// Number of allocations from the shared pool that were fulfilled from
    /// the pool rather than the OS.
    pool_hits: usize,

    /// Maximum combined size of temporary values stored during the run.
    max_value_bytes: usize,

    /// Combined size of temporary values held by the graphs enclosing the
    /// subgraph currently being run.
    outer_value_bytes: usize,

    /// How the GPU was used, if it was.
    gpu_usage: Option<GpuUsage<'a>>,

    /// Why the GPU was not used, if one was requested.
    gpu_unused_reason: Option<&'a str>,
}

impl<'a> Profiler<'a> {
    /// Create a profiler with initial capacity for `num_records` records for
    /// individual operator timings.
    pub fn with_capacity(num_records: usize) -> Self {
        Profiler {
            records: Vec::with_capacity(num_records),
            pool_allocs: 0,
            pool_hits: 0,
            max_value_bytes: 0,
            outer_value_bytes: 0,
            gpu_usage: None,
            gpu_unused_reason: None,
        }
    }

    /// Add a timing record for a single operator execution.
    pub fn add_record(&mut self, record: TimingRecord<'a>) {
        self.records.push(record);
    }

    /// Return the records which have been added.
    #[cfg(test)]
    pub fn records(&self) -> &[TimingRecord<'a>] {
        &self.records
    }

    /// Record how the GPU was used by a graph or subgraph run.
    pub fn add_gpu_usage(&mut self, usage: GpuUsage<'a>) {
        let total = self.gpu_usage.get_or_insert_default();
        total.ops.extend(usage.ops);
        total.waits.extend(usage.waits);
    }

    /// Return how the GPU was used.
    #[cfg(test)]
    pub fn gpu_usage(&self) -> Option<&GpuUsage<'a>> {
        self.gpu_usage.as_ref()
    }

    /// Record why a GPU was not used, although one was requested.
    pub fn set_gpu_unused_reason(&mut self, reason: &'a str) {
        self.gpu_unused_reason = Some(reason);
    }

    /// Update memory allocation metrics.
    pub fn add_pool_metrics(&mut self, allocs: usize, hits: usize) {
        self.pool_allocs += allocs;
        self.pool_hits += hits;
    }

    /// Record the peak memory usage of temporary values (operator outputs)
    /// during a graph or subgraph run.
    ///
    /// `bytes` is the peak for the graph being run, excluding values held by
    /// enclosing graphs.
    pub fn add_max_value_bytes(&mut self, bytes: usize) {
        self.max_value_bytes = self.max_value_bytes.max(self.outer_value_bytes + bytes);
    }

    /// Record that a graph holding `bytes` of temporary values is about to
    /// run a subgraph.
    ///
    /// Must be paired with a call to [`exit_subgraph`](Self::exit_subgraph).
    pub fn enter_subgraph(&mut self, bytes: usize) {
        self.outer_value_bytes += bytes;
    }

    /// Record that a subgraph run started with
    /// [`enter_subgraph`](Self::enter_subgraph) has finished.
    pub fn exit_subgraph(&mut self, bytes: usize) {
        self.outer_value_bytes -= bytes;
    }

    /// Print a summary of the profile to stdout.
    pub fn print(&self, opts: ProfileFormat) {
        print!("{}", self.summary(&opts));
    }

    /// Return a summary of the profile.
    fn summary(&self, opts: &ProfileFormat) -> String {
        // Apply filters to operators.
        let is_included =
            |name: &str| opts.filter.is_empty() || opts.filter.iter().any(|f| f.matches(name));
        let mut records = Cow::Borrowed(&self.records);
        if !opts.filter.is_empty() {
            records.to_mut().retain(|entry| is_included(entry.name));
        }
        let gpu_ops: Option<Vec<&str>> = self.gpu_usage.as_ref().map(|usage| {
            let ops = usage.ops.iter().copied();
            ops.filter(|name| is_included(name)).collect()
        });

        let duration_ms = |device: Option<Device>| {
            let duration: Duration = records
                .iter()
                .filter(|record| device.is_none() || record.device == device)
                .map(|record| record.elapsed)
                .sum();
            duration.as_secs_f64() * 1000.0
        };
        let n_cpu_ops = records
            .iter()
            .filter(|record| record.device == Some(Device::Cpu))
            .count();
        let n_gpu_ops = gpu_ops.as_ref().map_or(0, |ops| ops.len());

        // Add overall stats for all operators.
        let mut lines = vec![format!(
            "{} ops evaluated in {:.3}ms",
            n_cpu_ops + n_gpu_ops,
            duration_ms(None),
        )];

        // Add GPU-related stats.
        if let Some(usage) = &self.gpu_usage {
            let devices = [
                ("GPU", n_gpu_ops, duration_ms(Some(Device::Gpu))),
                ("CPU", n_cpu_ops, duration_ms(Some(Device::Cpu))),
            ]
            .map(|(name, n_ops, time)| (name, n_ops.to_string(), format!("{time:.2}")));
            let ops_width = devices.iter().map(|(_, ops, _)| ops.len()).max();
            let time_width = devices.iter().map(|(_, _, time)| time.len()).max();
            for (name, n_ops, time) in &devices {
                lines.push(format!(
                    "  {name}  {n_ops:>0$} ops  {time:>1$}ms",
                    ops_width.unwrap_or(0),
                    time_width.unwrap_or(0)
                ));
            }
            lines.push(format!("GPU waits: {}", format_waits(&usage.waits)));
        } else if let Some(reason) = self.gpu_unused_reason {
            lines.push(format!("GPU: not used ({reason})"));
        }

        // Add memory-related stats.
        lines.push(format!(
            "Pool allocs {} hits {}",
            self.pool_allocs, self.pool_hits
        ));
        lines.push(format!(
            "Max activation bytes {}",
            Bytes(self.max_value_bytes)
        ));

        // Add detailed breakdown by operator.
        let timing = RunTiming {
            records: &records,
            total_time: records.iter().map(|record| record.elapsed).sum(),
            gpu_ops: gpu_ops.as_deref(),
        };
        format!(
            "{}\n\n{}",
            lines.join("\n"),
            timing.display(opts.sort.clone(), opts.timing_by_shape)
        )
    }
}

/// Format the number of times that the CPU waited for the GPU, and the reasons.
fn format_waits(waits: &[&str]) -> String {
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for reason in waits {
        *counts.entry(reason).or_default() += 1;
    }
    let mut counts: Vec<_> = counts.into_iter().collect();
    counts.sort_by_key(|(reason, count)| (Reverse(*count), *reason));

    let total = waits.len();
    match counts.as_slice() {
        [] => total.to_string(),
        [(reason, _)] => format!("{total} ({reason})"),
        counts => {
            let reasons: Vec<_> = counts
                .iter()
                .map(|(reason, count)| format!("{reason} {count}"))
                .collect();
            format!("{total} ({})", reasons.join(", "))
        }
    }
}

struct Bytes(usize);

impl fmt::Display for Bytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            bytes if bytes < 1024 => write!(f, "{} B", bytes),
            bytes if bytes < (1024 * 1024) => write!(f, "{} KB", bytes / 1024),
            bytes => write!(f, "{} MB", bytes / (1024 * 1024)),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::{
        Device, GpuUsage, ProfileFormat, Profiler, TimingFilter, TimingRecord, TimingSort,
        format_waits,
    };

    fn record(name: &'static str, ms: u64, device: Option<Device>) -> TimingRecord<'static> {
        TimingRecord {
            name,
            node_name: "",
            input_meta: Vec::new(),
            elapsed: Duration::from_millis(ms),
            device,
        }
    }

    fn summary(profiler: &Profiler, filter: Vec<TimingFilter>) -> String {
        profiler.summary(&ProfileFormat {
            sort: TimingSort::ByTime,
            filter,
            timing_by_shape: false,
        })
    }

    #[test]
    fn test_format_waits() {
        assert_eq!(format_waits(&[]), "0");
        assert_eq!(format_waits(&["NonZero", "NonZero"]), "2 (NonZero)");
        assert_eq!(
            format_waits(&["Add", "NonZero", "NonZero"]),
            "3 (NonZero 2, Add 1)"
        );
    }

    #[test]
    fn test_summary_without_gpu() {
        let mut profiler = Profiler::with_capacity(0);
        profiler.add_record(record("MatMul", 15, Some(Device::Cpu)));
        profiler.add_record(record("Add", 5, Some(Device::Cpu)));
        let expected = "\
2 ops evaluated in 20.000ms
Pool allocs 0 hits 0
Max activation bytes 0 B

MatMul 15.00ms (75.00%)
Add    5.00ms  (25.00%)
";
        assert_eq!(summary(&profiler, Vec::new()), expected);

        profiler.set_gpu_unused_reason("no GPU available");
        let expected = expected.replace("Pool", "GPU: not used (no GPU available)\nPool");
        assert_eq!(summary(&profiler, Vec::new()), expected);
    }

    #[test]
    fn test_summary_with_gpu() {
        let mut profiler = Profiler::with_capacity(0);
        profiler.add_record(record("MatMul", 15, Some(Device::Gpu)));
        profiler.add_record(record("Reshape", 2, Some(Device::Cpu)));
        profiler.add_record(record("NonZero", 1, Some(Device::Cpu)));
        profiler.add_record(record("Overhead", 2, None));
        profiler.add_gpu_usage(GpuUsage {
            // There are no records for some operators.
            ops: vec!["MatMul", "Reshape", "Gelu"],
            waits: vec!["NonZero", "model outputs", "NonZero"],
        });
        let expected = "\
5 ops evaluated in 20.000ms
  GPU  3 ops  15.00ms
  CPU  2 ops   3.00ms
GPU waits: 3 (NonZero 2, model outputs 1)
Pool allocs 0 hits 0
Max activation bytes 0 B

MatMul   15.00ms (75.00%) GPU     
";
        let output = summary(&profiler, Vec::new());
        assert!(output.starts_with(expected), "{output}");
        assert!(output.contains("\nReshape  2.00ms  (10.00%) GPU, CPU\n"));
        assert!(output.contains("\nNonZero  1.00ms  (5.00%)  CPU     \n"));
        assert!(output.contains("\nOverhead 2.00ms  (10.00%)         \n"));

        let filter = vec![TimingFilter::Operator("Reshape".to_string())];
        let output = summary(&profiler, filter);
        let expected = "2 ops evaluated in 2.000ms\n  GPU  1 ops  0.00ms\n  CPU  1 ops  2.00ms\n";
        assert!(output.starts_with(expected), "{output}");
    }

    #[test]
    fn test_profiler_max_value_bytes() {
        let mut profiler = Profiler::with_capacity(0);

        // Subgraph run while the parent graph holds 100 bytes.
        profiler.enter_subgraph(100);
        profiler.add_max_value_bytes(50);
        profiler.exit_subgraph(100);
        assert_eq!(profiler.max_value_bytes, 150);

        // A later, smaller subgraph run doesn't reduce the peak.
        profiler.enter_subgraph(10);
        profiler.add_max_value_bytes(20);
        profiler.exit_subgraph(10);
        assert_eq!(profiler.max_value_bytes, 150);

        // Parent graph's own peak, which excludes values held by subgraphs.
        profiler.add_max_value_bytes(120);
        assert_eq!(profiler.max_value_bytes, 150);
        profiler.add_max_value_bytes(200);
        assert_eq!(profiler.max_value_bytes, 200);
    }
}
