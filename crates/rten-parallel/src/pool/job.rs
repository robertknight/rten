//! Type-erased references to jobs queued for execution.
//!
//! This module contains the pool's unsafe code. Jobs typically borrow from
//! the stack of the thread that created them, so their lifetime is erased
//! when they are queued. The creator of a [`JobRef`] must keep the job alive
//! until the reference has been executed or dropped.

use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::Thread;

use super::Registry;

/// Work which can be executed by a pool thread.
pub(super) trait Job: Sync {
    /// Run the job and store its result.
    fn run(&self);
}

/// Thread to wake after a job has been executed.
pub(super) enum Waiter {
    /// A worker in the pool which executes the job, identified by its index.
    Worker(usize),

    /// A worker in a different pool than the one which executes the job.
    OtherPoolWorker(Arc<Registry>, usize),

    /// A thread outside any pool, which parks while it waits.
    Thread(Thread),
}

/// Reference to a queued job.
pub(super) struct JobRef {
    job: NonNull<dyn Job>,

    /// Flag which is set after the job has run.
    done: NonNull<AtomicBool>,
    waiter: Waiter,
}

// Safety: `Job` requires `Sync` and `AtomicBool` is `Sync`, so references to
// a job and its flag can be sent to another thread.
unsafe impl Send for JobRef {}

impl JobRef {
    /// Create a reference to `job` which can be queued for execution.
    ///
    /// [`execute`](Self::execute) sets `done` after running the job, and
    /// returns `waiter` to tell the executing thread who to wake.
    ///
    /// # Safety
    ///
    /// `job` and `done` must stay alive until either `done` has been set or
    /// the returned reference has been dropped.
    pub(super) unsafe fn new<'a>(
        job: &'a (dyn Job + 'a),
        done: &'a AtomicBool,
        waiter: Waiter,
    ) -> Self {
        let job: NonNull<dyn Job + 'a> = NonNull::from(job);

        // Safety: The caller guarantees that `job` is alive for as long as
        // this reference can be executed.
        let job: NonNull<dyn Job + 'static> = unsafe { std::mem::transmute(job) };

        JobRef {
            job,
            done: NonNull::from(done),
            waiter,
        }
    }

    /// Return true if this is a reference to `job`.
    pub(super) fn is(&self, job: &dyn Job) -> bool {
        std::ptr::addr_eq(self.job.as_ptr(), job)
    }

    /// Run the job, mark it as done and return the thread to wake.
    pub(super) fn execute(self) -> Waiter {
        // Safety: `JobRef::new`'s caller guarantees that the job is alive
        // until `done` is set.
        unsafe { self.job.as_ref() }.run();

        // The waiting thread may free the job as soon as it sees this flag,
        // so the reference to the job must not be used after this.
        //
        // Safety: `JobRef::new`'s caller guarantees that the flag is alive
        // until it is set.
        unsafe { self.done.as_ref() }.store(true, Ordering::SeqCst);

        self.waiter
    }
}
