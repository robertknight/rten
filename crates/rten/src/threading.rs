/// A thread pool used to run models.
#[derive(Debug)]
pub struct ThreadPool {
    /// The wrapped thread pool, or `None` to use the global pool.
    pool: Option<rten_parallel::ThreadPool>,
}

impl ThreadPool {
    /// Run a function in the thread pool.
    ///
    /// This corresponds to [`rten_parallel::ThreadPool::install`]. On
    /// platforms where threading is not supported (eg. WebAssembly), it runs
    /// `op` directly.
    pub fn run<R: Send, Op: FnOnce() -> R + Send>(&self, op: Op) -> R {
        self.pool
            .as_ref()
            .unwrap_or_else(|| rten_parallel::ThreadPool::global())
            .install(op)
    }

    /// Create a thread pool with a given number of threads.
    ///
    /// If the threads cannot be created, the returned pool runs functions in
    /// the pool returned by [`thread_pool`].
    pub fn with_num_threads(num_threads: usize) -> ThreadPool {
        let pool = rten_parallel::ThreadPool::new(num_threads, |index| format!("rten-{}", index));
        ThreadPool { pool: pool.ok() }
    }
}

/// Return the thread pool which is used to execute RTen models.
///
/// This is [`rten_parallel::ThreadPool::global`], which is also used by
/// parallel operations that are started outside of any thread pool. It is
/// tuned for CPU rather than IO-bound work by choosing a thread count based
/// on the number of physical rather than logical cores.
///
/// The thread count can be overridden at the process level by setting the
/// `RTEN_NUM_THREADS` environment variable, whose value must be a number
/// between 1 and the logical core count.
///
/// The thread count can be overridden for each model run by configuring a
/// custom thread pool in [`RunOptions`](crate::RunOptions).
///
/// To run your own tasks in this thread pool, you can use
/// [`ThreadPool::run`].
pub fn thread_pool() -> &'static ThreadPool {
    static THREAD_POOL: ThreadPool = ThreadPool { pool: None };
    &THREAD_POOL
}
