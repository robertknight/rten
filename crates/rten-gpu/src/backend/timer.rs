use crate::GpuError;

/// Measures the time spent on commands with each label.
///
/// `E` identifies an event which records the time when the GPU reaches it.
pub struct Timer<E> {
    /// Label for the next command.
    label: Option<u32>,

    /// Event recorded before the first command with the current label.
    start: Option<E>,

    /// Events recorded before and after commands with the same label.
    sections: Vec<(E, E, Option<u32>)>,

    /// Labels and times in seconds of completed commands.
    timings: Vec<(u32, f64)>,
}

impl<E> Default for Timer<E> {
    fn default() -> Self {
        Timer {
            label: None,
            start: None,
            sections: Vec::new(),
            timings: Vec::new(),
        }
    }
}

impl<E> Timer<E> {
    /// Prepare to record a command, using `record` to record an event if needed.
    pub fn begin_command(
        &mut self,
        record: impl FnOnce() -> Result<E, GpuError>,
    ) -> Result<(), GpuError> {
        if self.start.is_none() {
            self.start = Some(record()?);
        }
        Ok(())
    }

    /// End the current section, if there are any commands in it.
    pub fn end_section(
        &mut self,
        record: impl FnOnce() -> Result<E, GpuError>,
    ) -> Result<(), GpuError> {
        if let Some(start) = self.start.take() {
            self.sections.push((start, record()?, self.label));
        }
        Ok(())
    }

    /// Return true if there are commands since the last call to
    /// [`end_section`](Self::end_section).
    pub fn in_section(&self) -> bool {
        self.start.is_some()
    }

    /// Return the label for the next command.
    pub fn label(&self) -> Option<u32> {
        self.label
    }

    /// Set the label for the next command. The caller must end the current section
    /// first.
    pub fn set_label(&mut self, label: Option<u32>) {
        debug_assert!(self.start.is_none());
        self.label = label;
    }

    /// Update the timings. The caller must end the current section and wait for all
    /// commands to complete first.
    ///
    /// `elapsed` returns the time in seconds between two events, which are not
    /// used again. This returns the total time.
    pub fn complete(
        &mut self,
        mut elapsed: impl FnMut(E, E) -> Result<f64, GpuError>,
    ) -> Result<f64, GpuError> {
        let mut total = Ok(0.);
        for (start, end, label) in self.sections.drain(..) {
            let seconds = elapsed(start, end);
            if let (Ok(seconds), Some(label)) = (&seconds, label) {
                self.timings.push((label, *seconds));
            }
            total = total.and_then(|total| Ok(total + seconds?));
        }
        total
    }

    /// Return the timings since the last call.
    pub fn take_timings(&mut self) -> Vec<(u32, f64)> {
        std::mem::take(&mut self.timings)
    }
}
