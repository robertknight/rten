//! Runs kernels on the CPU, for testing.

use crate::ir::{
    BinaryOp, Input, Kernel, Literal, LoopBody, MAX_LANES, Op, Param, ReduceOp, UnaryOp, ValueId,
};

/// Values of a kernel's parameters.
pub struct Params {
    values: Vec<(&'static str, Vec<u32>)>,
}

impl Params {
    pub fn new<'a>(values: impl IntoIterator<Item = (&'static str, &'a [u32])>) -> Params {
        let values = values.into_iter();
        Params {
            values: values.map(|(name, value)| (name, value.to_vec())).collect(),
        }
    }

    fn get(&self, param: Param) -> Result<u32, String> {
        self.values
            .iter()
            .find(|(name, _)| *name == param.name)
            .and_then(|(_, values)| values.get(param.index.unwrap_or(0)))
            .copied()
            .ok_or_else(|| format!("missing parameter {param:?}"))
    }
}

/// Inputs and outputs of a kernel.
pub struct Buffers<'a> {
    inputs: Vec<(&'a str, &'a [f32])>,
    output: (&'a str, &'a mut [f32]),
}

impl<'a> Buffers<'a> {
    pub fn new(
        inputs: impl IntoIterator<Item = (&'a str, &'a [f32])>,
        output: (&'a str, &'a mut [f32]),
    ) -> Buffers<'a> {
        Buffers {
            inputs: inputs.into_iter().collect(),
            output,
        }
    }

    fn input(&self, name: &str) -> Result<&'a [f32], String> {
        self.inputs
            .iter()
            .find(|(input_name, _)| *input_name == name)
            .map(|(_, data)| *data)
            .ok_or_else(|| format!("missing input {name}"))
    }

    /// Return the number of elements in a buffer.
    fn len(&self, name: &str) -> Result<usize, String> {
        if name == self.output.0 {
            Ok(self.output.1.len())
        } else {
            self.input(name).map(|data| data.len())
        }
    }
}

/// Values of a kernel for one row. Entries are `None` if they have not been computed.
type Values = Vec<Option<Literal>>;

impl Kernel {
    /// Check that accesses to buffers are in bounds if the kernel is launched with these
    /// arguments.
    ///
    /// `buffer_len` returns the number of elements in the buffer with a given name.
    pub fn check_launch(
        &self,
        params: &Params,
        buffer_len: impl Fn(&str) -> Result<usize, String>,
        n_rows: usize,
    ) -> Result<(), String> {
        u32::try_from(n_rows).map_err(|_| "too many rows")?;
        let check = |name: &str, len: Option<u64>| {
            // Indices are computed using `u32`.
            let available = (buffer_len(name)? as u64).min(u64::from(u32::MAX));
            if len.is_none_or(|len| len > available) {
                return Err(format!("buffer {name} is too small"));
            }
            Ok(())
        };
        for info in &self.loops {
            // Adding the number of lanes to an index must not overflow.
            if params
                .get(info.row_len)?
                .checked_add(MAX_LANES as u32)
                .is_none()
            {
                return Err("rows are too long".to_string());
            }
        }

        let contiguous_len =
            |row_len| Ok::<_, String>(u64::from(params.get(row_len)?).checked_mul(n_rows as u64));
        check(self.output.name, contiguous_len(self.output.row_len)?)?;
        for input in &self.inputs {
            if !self.is_loaded(input) {
                continue;
            }
            let len = match &input.strides {
                None => contiguous_len(input.row_len)?,
                Some(_) if n_rows == 0 || params.get(input.row_len)? == 0 => Some(0),
                Some(strides) => {
                    let mut last = Some(0u64);
                    let row = [input.row_len, strides.stride];
                    for [size, stride] in strides.outer.iter().copied().chain([row]) {
                        let max_index = params
                            .get(size)?
                            .checked_sub(1)
                            .ok_or_else(|| format!("input {} has a size of zero", input.name))?;
                        let offset = u64::from(max_index) * u64::from(params.get(stride)?);
                        last = last.and_then(|last| last.checked_add(offset));
                    }
                    last.and_then(|last| last.checked_add(1))
                }
            };
            check(input.name, len)?;
        }
        Ok(())
    }

    /// Return true if the kernel uses the content of an input.
    pub(crate) fn is_loaded(&self, input: &Input) -> bool {
        self.values.iter().any(|value| match value.op {
            Op::Load(index) => self.inputs[index].name == input.name,
            _ => false,
        })
    }

    /// Run the kernel on the CPU, using tiles with a given number of lanes.
    pub fn run(
        &self,
        params: &Params,
        buffers: &mut Buffers,
        n_rows: usize,
        lanes: usize,
    ) -> Result<(), String> {
        assert!((1..=MAX_LANES).contains(&lanes));
        self.check_launch(params, |name| buffers.len(name), n_rows)?;
        for row in 0..n_rows {
            self.run_row(params, buffers, row as u32, lanes)?;
        }
        Ok(())
    }

    fn run_row(
        &self,
        params: &Params,
        buffers: &mut Buffers,
        row: u32,
        lanes: usize,
    ) -> Result<(), String> {
        let mut values: Values = vec![None; self.values.len()];
        for (id, value) in self.values.iter().enumerate() {
            if value.parent.is_some() {
                continue;
            }
            values[id] = Some(match value.op {
                Op::Row => Literal::U32(row),
                Op::Reduce(index) => self.run_loop(index, params, buffers, &values, lanes)?,
                _ => self.eval(id, params, buffers, &values, 0)?,
            });
        }
        // Reductions were computed above, so only loops which store tiles remain.
        for (index, info) in self.loops.iter().enumerate() {
            if let LoopBody::Store(_) = info.body {
                self.run_loop(index, params, buffers, &values, lanes)?;
            }
        }
        Ok(())
    }

    /// Run a loop and return its result, which is not meaningful if it doesn't have one.
    fn run_loop(
        &self,
        index: usize,
        params: &Params,
        buffers: &mut Buffers,
        outer_values: &Values,
        lanes: usize,
    ) -> Result<Literal, String> {
        let info = &self.loops[index];
        let row_len = params.get(info.row_len)?;
        let start = f32::MIN;
        let mut results = vec![
            match info.body {
                LoopBody::Reduce(ReduceOp::Max, _) => start,
                _ => 0.,
            };
            lanes
        ];
        for i in 0..row_len {
            let mut values = outer_values.clone();
            for (id, value) in self.values.iter().enumerate() {
                if value.parent == Some(index) {
                    values[id] = Some(self.eval(id, params, buffers, &values, i)?);
                }
            }
            let result = &mut results[i as usize % lanes];
            match info.body {
                LoopBody::Reduce(ReduceOp::Sum, id) => *result += f32_value(&values, id),
                LoopBody::Reduce(ReduceOp::Max, id) => *result = result.max(f32_value(&values, id)),
                LoopBody::Store(id) => {
                    let start = u32_value(&values, self.output.start);
                    buffers.output.1[(start + i) as usize] = f32_value(&values, id);
                }
            }
        }
        Ok(Literal::F32(match info.body {
            LoopBody::Reduce(ReduceOp::Max, _) => results.into_iter().fold(start, f32::max),
            _ => results.into_iter().sum(),
        }))
    }

    /// Compute a value for one element of a row.
    fn eval(
        &self,
        id: ValueId,
        params: &Params,
        buffers: &Buffers,
        values: &Values,
        element: u32,
    ) -> Result<Literal, String> {
        Ok(match self.values[id].op {
            Op::Literal(literal) => literal,
            Op::Param(param) => Literal::U32(params.get(param)?),
            Op::Row => values[id].unwrap(),
            Op::Reduce(_) => unreachable!("reductions are not used inside loops"),
            Op::Unary(op, x) => {
                let x = f32_value(values, x);
                Literal::F32(match op {
                    UnaryOp::Neg => -x,
                    UnaryOp::Exp => x.exp(),
                    UnaryOp::Log => x.ln(),
                    UnaryOp::Sqrt => x.sqrt(),
                })
            }
            Op::Binary(op, x, y) => match (values[x].unwrap(), values[y].unwrap()) {
                (Literal::F32(x), Literal::F32(y)) => match op {
                    BinaryOp::Add => Literal::F32(x + y),
                    BinaryOp::Sub => Literal::F32(x - y),
                    BinaryOp::Mul => Literal::F32(x * y),
                    BinaryOp::Div => Literal::F32(x / y),
                    BinaryOp::Rem => Literal::F32(x % y),
                    BinaryOp::Greater => Literal::Bool(x > y),
                },
                (Literal::U32(x), Literal::U32(y)) => match op {
                    BinaryOp::Add => Literal::U32(x.wrapping_add(y)),
                    BinaryOp::Sub => Literal::U32(x.wrapping_sub(y)),
                    BinaryOp::Mul => Literal::U32(x.wrapping_mul(y)),
                    BinaryOp::Div => Literal::U32(x / y),
                    BinaryOp::Rem => Literal::U32(x % y),
                    BinaryOp::Greater => Literal::Bool(x > y),
                },
                operands => unreachable!("invalid operands {operands:?}"),
            },
            Op::Select {
                condition,
                if_true,
                if_false,
            } => match values[condition].unwrap() {
                Literal::Bool(true) => values[if_true].unwrap(),
                _ => values[if_false].unwrap(),
            },
            Op::Load(index) => {
                let input = &self.inputs[index];
                let stride = match &input.strides {
                    Some(strides) => params.get(strides.stride)?,
                    None => 1,
                };
                let position = u32_value(values, input.start) + element * stride;
                Literal::F32(buffers.input(input.name)?[position as usize])
            }
        })
    }
}

fn f32_value(values: &Values, id: ValueId) -> f32 {
    match values[id] {
        Some(Literal::F32(value)) => value,
        value => unreachable!("expected a float, got {value:?}"),
    }
}

fn u32_value(values: &Values, id: ValueId) -> u32 {
    match values[id] {
        Some(Literal::U32(value)) => value,
        value => unreachable!("expected an integer, got {value:?}"),
    }
}
