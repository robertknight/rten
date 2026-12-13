//! Work-stealing thread pool.
//!
//! The pool provides [`join_context`], which runs two closures potentially in
//! parallel, and [`ThreadPool::install`], which runs a closure inside a pool.
//! Parallel iterators in [`crate::iter`] are built on top of these.
//!
//! The design follows Rayon's: each worker has a deque of jobs. `join` pushes
//! its second closure onto the current worker's deque, runs the first closure
//! and then either takes the second closure back and runs it, or, if another
//! worker stole it, executes other jobs until the stolen job completes.
//! Threads outside the pool submit work via a shared injector queue.

use std::cell::{Cell, OnceCell};
use std::collections::VecDeque;
use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread;

mod job;
mod num_threads;

use job::{Job, JobRef, Waiter};
use num_threads::default_num_threads;

/// Number of rounds an idle worker searches for work, with a spin-loop hint
/// after each round, before it starts yielding.
const BUSY_SPIN_ROUNDS: u32 = 1024;

/// Number of rounds an idle worker searches for work, yielding the thread
/// after each round, before it goes to sleep.
const YIELD_ROUNDS: u32 = 32;

/// Job whose closure and result are stored on the stack of the thread that
/// waits for it.
struct StackJob<F, R> {
    func: Mutex<Option<F>>,
    result: Mutex<Option<thread::Result<R>>>,
    done: AtomicBool,
}

impl<F: FnOnce(bool) -> R + Send, R: Send> StackJob<F, R> {
    fn new(func: F) -> Self {
        StackJob {
            func: Mutex::new(Some(func)),
            result: Mutex::new(None),
            done: AtomicBool::new(false),
        }
    }

    /// Run the job on the thread that created it, for when it was not stolen.
    fn run_inline(self) -> R {
        let func = self.func.into_inner().unwrap().unwrap();
        func(false)
    }

    /// Return the job's result, resuming the panic if it panicked.
    fn into_result(self) -> R {
        match self.result.into_inner().unwrap() {
            Some(Ok(result)) => result,
            Some(Err(payload)) => resume_unwind(payload),
            None => unreachable!("job was not executed"),
        }
    }
}

impl<F: FnOnce(bool) -> R + Send, R: Send> Job for StackJob<F, R> {
    fn run(&self) {
        let func = self
            .func
            .lock()
            .unwrap()
            .take()
            .expect("job should only be executed once");

        // Jobs executed via a `JobRef` have been queued, so the `migrated`
        // flag passed to the closure is true.
        let result = catch_unwind(AssertUnwindSafe(|| func(true)));
        *self.result.lock().unwrap() = Some(result);
    }
}

/// Guard for a job pushed onto a queue.
///
/// The guard ensures that the job outlives its [`JobRef`]. When dropped, it
/// removes the job from the queue or, if another thread has already taken
/// it, waits for the job to complete.
struct QueuedJob<'a, F: FnOnce(bool) -> R + Send, R: Send> {
    queue: &'a JobQueue,
    job: &'a StackJob<F, R>,

    /// The current thread's worker state, or `None` if the current thread is
    /// not a pool worker. A worker runs other jobs from its own pool while
    /// waiting for the queued job to complete.
    worker: Option<&'a WorkerThread>,

    /// True once the job has been removed from the queue or completed.
    settled: bool,
}

impl<'a, F: FnOnce(bool) -> R + Send, R: Send> QueuedJob<'a, F, R> {
    /// Push `job` onto `queue` and return a guard for it.
    ///
    /// `waiter` identifies the current thread, for the thread which executes
    /// the job to wake. `worker` is the current thread's worker state, or
    /// `None` if the current thread is not a pool worker.
    fn push(
        queue: &'a JobQueue,
        job: &'a StackJob<F, R>,
        waiter: Waiter,
        worker: Option<&'a WorkerThread>,
    ) -> Self {
        // Safety: The returned guard borrows `job` and does not finish
        // dropping until the reference has been removed from the queue or
        // `job.done` has been set. The guard is never leaked.
        queue.push_back(unsafe { JobRef::new(job, &job.done, waiter) });

        QueuedJob {
            queue,
            job,
            worker,
            settled: false,
        }
    }

    /// Remove the job from the queue if no other thread has taken it, or
    /// otherwise wait for it to complete.
    ///
    /// Returns true if the job was removed from the queue without being
    /// executed.
    fn reclaim_or_wait(mut self) -> bool {
        let reclaimed = self.reclaim_or_wait_inner();
        self.settled = true;
        reclaimed
    }

    /// Wait for the job to complete.
    fn wait(mut self) {
        self.wait_inner();
        self.settled = true;
    }

    fn reclaim_or_wait_inner(&self) -> bool {
        if self.queue.remove(self.job) {
            return true;
        }
        self.wait_inner();
        false
    }

    fn wait_inner(&self) {
        let done = &self.job.done;
        match self.worker {
            // Execute other jobs while waiting.
            Some(worker) => worker.wait_until(done),
            None => {
                while !done.load(Ordering::Acquire) {
                    thread::park();
                }
            }
        }
    }
}

impl<F: FnOnce(bool) -> R + Send, R: Send> Drop for QueuedJob<'_, F, R> {
    fn drop(&mut self) {
        if !self.settled {
            self.reclaim_or_wait_inner();
        }
    }
}

/// Mutex-protected job queue.
///
/// The length is mirrored in an atomic so that idle workers can check for
/// work without taking the lock.
struct JobQueue {
    jobs: Mutex<VecDeque<JobRef>>,
    len: AtomicUsize,
}

impl JobQueue {
    fn new() -> Self {
        JobQueue {
            jobs: Mutex::new(VecDeque::new()),
            len: AtomicUsize::new(0),
        }
    }

    fn push_back(&self, job: JobRef) {
        let mut jobs = self.jobs.lock().unwrap();
        jobs.push_back(job);

        // This store pairs with the load of `num_sleeping` in
        // `Registry::notify_new_job` to avoid lost wakeups. Stores which
        // shrink the length can be relaxed, as a stale non-zero length only
        // causes a wasted check for work.
        self.len.store(jobs.len(), Ordering::SeqCst);
    }

    fn pop_back(&self) -> Option<JobRef> {
        self.pop(VecDeque::pop_back)
    }

    fn pop_front(&self) -> Option<JobRef> {
        self.pop(VecDeque::pop_front)
    }

    /// Steal a job from the front of the queue.
    ///
    /// Returns `None` without waiting if the queue is locked by another
    /// thread, so that thieves don't contend with each other or the owner.
    fn steal(&self) -> Option<JobRef> {
        if self.is_empty() {
            return None;
        }
        let mut jobs = self.jobs.try_lock().ok()?;
        let job = jobs.pop_front();
        self.len.store(jobs.len(), Ordering::Relaxed);
        job
    }

    fn pop(&self, pop: fn(&mut VecDeque<JobRef>) -> Option<JobRef>) -> Option<JobRef> {
        if self.is_empty() {
            return None;
        }
        let mut jobs = self.jobs.lock().unwrap();
        let job = pop(&mut jobs);
        self.len.store(jobs.len(), Ordering::Relaxed);
        job
    }

    /// Remove `job` from the queue. Returns false if it was not found.
    fn remove(&self, job: &dyn Job) -> bool {
        let mut jobs = self.jobs.lock().unwrap();
        let Some(index) = jobs.iter().rposition(|queued| queued.is(job)) else {
            return false;
        };
        jobs.remove(index);
        self.len.store(jobs.len(), Ordering::Relaxed);
        true
    }

    fn is_empty(&self) -> bool {
        self.len.load(Ordering::SeqCst) == 0
    }
}

/// State shared between a worker thread and the rest of the pool.
struct WorkerInfo {
    deque: JobQueue,

    /// True if the worker is asleep and waiting to be woken.
    ///
    /// This is only modified while holding `sleep_lock`, but can be read
    /// without it.
    asleep: AtomicBool,
    sleep_lock: Mutex<()>,
    wake: Condvar,
}

/// State shared by all threads in a pool.
struct Registry {
    workers: Box<[WorkerInfo]>,

    /// Queue for jobs submitted from outside the pool.
    injector: JobQueue,

    num_sleeping: AtomicUsize,
    terminate: AtomicBool,
}

impl Registry {
    fn new(num_threads: usize) -> Self {
        let workers = (0..num_threads)
            .map(|_| WorkerInfo {
                deque: JobQueue::new(),
                asleep: AtomicBool::new(false),
                sleep_lock: Mutex::new(()),
                wake: Condvar::new(),
            })
            .collect();
        Registry {
            workers,
            injector: JobQueue::new(),
            num_sleeping: AtomicUsize::new(0),
            terminate: AtomicBool::new(false),
        }
    }

    /// Create a registry and spawn its worker threads.
    fn spawn(num_threads: usize, thread_name: &dyn Fn(usize) -> String) -> io::Result<Arc<Self>> {
        let registry = Arc::new(Registry::new(num_threads));
        for index in 0..num_threads {
            let worker_registry = registry.clone();
            let spawned = thread::Builder::new()
                .name(thread_name(index))
                .spawn(move || worker_main(worker_registry, index));
            if let Err(err) = spawned {
                registry.terminate();
                return Err(err);
            }
        }
        Ok(registry)
    }

    fn num_threads(&self) -> usize {
        self.workers.len()
    }

    fn has_work(&self) -> bool {
        !self.injector.is_empty() || self.workers.iter().any(|w| !w.deque.is_empty())
    }

    /// Wake a sleeping worker, if any, after new work becomes available.
    fn notify_new_job(&self) {
        if self.num_sleeping.load(Ordering::SeqCst) == 0 {
            return;
        }
        for index in 0..self.workers.len() {
            if self.wake_worker(index) {
                return;
            }
        }
    }

    /// Wake worker `index` if it is asleep. Returns true if it was asleep.
    fn wake_worker(&self, index: usize) -> bool {
        let worker = &self.workers[index];
        if !worker.asleep.load(Ordering::SeqCst) {
            return false;
        }
        let guard = worker.sleep_lock.lock().unwrap();
        if !worker.asleep.load(Ordering::SeqCst) {
            return false;
        }
        self.clear_asleep(worker);
        drop(guard);

        // Notify after releasing the lock, so the woken thread doesn't
        // immediately block on it.
        worker.wake.notify_one();
        true
    }

    /// Mark `worker` as awake. Must be called while holding its sleep lock.
    fn clear_asleep(&self, worker: &WorkerInfo) {
        worker.asleep.store(false, Ordering::SeqCst);
        self.num_sleeping.fetch_sub(1, Ordering::SeqCst);
    }

    fn terminate(&self) {
        self.terminate.store(true, Ordering::SeqCst);
        for index in 0..self.workers.len() {
            self.wake_worker(index);
        }
    }

    /// Run `op` on a worker in this pool and block until it completes.
    ///
    /// `current` is the worker state of the current thread, which must not be
    /// a worker in this pool. If the current thread is a worker in another
    /// pool, it runs jobs from that pool while waiting.
    fn run_cold<R: Send, F: FnOnce(&WorkerThread) -> R + Send>(
        &self,
        current: Option<&WorkerThread>,
        op: F,
    ) -> R {
        let job = StackJob::new(|_migrated| {
            with_current_worker(|worker| op(worker.expect("job should run on a worker")))
        });
        let waiter = match current {
            Some(worker) => Waiter::OtherPoolWorker(worker.registry.clone(), worker.index),
            None => Waiter::Thread(thread::current()),
        };
        let queued = QueuedJob::push(&self.injector, &job, waiter, current);
        self.notify_new_job();
        queued.wait();
        job.into_result()
    }

    /// Wake the thread waiting for a job which has just been executed.
    fn wake(&self, waiter: Waiter) {
        match waiter {
            Waiter::Worker(index) => {
                self.wake_worker(index);
            }
            Waiter::OtherPoolWorker(registry, index) => {
                registry.wake_worker(index);
            }
            Waiter::Thread(thread) => thread.unpark(),
        }
    }
}

/// State owned by a worker thread.
struct WorkerThread {
    registry: Arc<Registry>,
    index: usize,

    /// State for the pseudo-random choice of which worker to steal from.
    rng: Cell<u32>,
}

thread_local! {
    static CURRENT_WORKER: OnceCell<WorkerThread> = const { OnceCell::new() };
}

/// Call `f` with the worker state for the current thread, or `None` if the
/// current thread is not a pool worker.
fn with_current_worker<R>(f: impl FnOnce(Option<&WorkerThread>) -> R) -> R {
    CURRENT_WORKER.with(|worker| f(worker.get()))
}

fn worker_main(registry: Arc<Registry>, index: usize) {
    CURRENT_WORKER.with(|worker| {
        let worker = worker.get_or_init(|| WorkerThread {
            registry,
            index,
            rng: Cell::new((index as u32).wrapping_mul(0x9E37_79B9) | 1),
        });
        worker.wait_until(&worker.registry.terminate);
    });
}

impl WorkerThread {
    fn info(&self) -> &WorkerInfo {
        &self.registry.workers[self.index]
    }

    /// Execute a job and wake the thread waiting for it.
    fn execute(&self, job: JobRef) {
        let waiter = job.execute();
        self.registry.wake(waiter);
    }

    fn pop_local(&self) -> Option<JobRef> {
        self.info().deque.pop_back()
    }

    fn next_random(&self) -> u32 {
        // xorshift32
        let mut x = self.rng.get();
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng.set(x);
        x
    }

    /// Find a job from the local deque, the injector or another worker.
    fn find_work(&self) -> Option<JobRef> {
        if let Some(job) = self.pop_local() {
            return Some(job);
        }
        if let Some(job) = self.registry.injector.pop_front() {
            return Some(job);
        }
        let n = self.registry.num_threads();
        if n <= 1 {
            return None;
        }
        let start = self.next_random() as usize % n;
        (0..n)
            .map(|i| (start + i) % n)
            .filter(|&victim| victim != self.index)
            .find_map(|victim| self.registry.workers[victim].deque.steal())
    }

    /// Execute jobs until `done` is set, sleeping when there is no work.
    fn wait_until(&self, done: &AtomicBool) {
        let mut idle_rounds = 0;
        while !done.load(Ordering::Acquire) {
            if let Some(job) = self.find_work() {
                self.execute(job);
                idle_rounds = 0;
            } else if idle_rounds < BUSY_SPIN_ROUNDS + YIELD_ROUNDS {
                if idle_rounds < BUSY_SPIN_ROUNDS {
                    std::hint::spin_loop();
                } else {
                    thread::yield_now();
                }
                idle_rounds += 1;
            } else {
                self.sleep(done);
                idle_rounds = 0;
            }
        }
    }

    /// Sleep until woken by new work or by `done` being set.
    fn sleep(&self, done: &AtomicBool) {
        let info = self.info();
        let registry = &self.registry;

        let mut guard = info.sleep_lock.lock().unwrap();
        info.asleep.store(true, Ordering::SeqCst);
        registry.num_sleeping.fetch_add(1, Ordering::SeqCst);

        // Re-check for work after announcing that we are asleep. A thread
        // which pushes work or sets `done` after this check will see that we
        // are asleep and wake us.
        if done.load(Ordering::SeqCst) || registry.has_work() {
            registry.clear_asleep(info);
            return;
        }

        while info.asleep.load(Ordering::SeqCst) {
            guard = info.wake.wait(guard).unwrap();
        }
    }
}

/// Context passed to closures run by [`join_context`].
#[derive(Clone, Copy, Debug)]
pub struct FnContext {
    migrated: bool,
}

impl FnContext {
    /// Return true if the closure was run on a different thread than the one
    /// that called [`join_context`].
    pub fn migrated(&self) -> bool {
        self.migrated
    }
}

/// Run `a` and `b`, potentially in parallel, and return both results.
///
/// When called from outside a pool, this runs in the global pool. If `a`
/// panics, `b` may not be run. The panic is propagated after `b` has either
/// completed or been discarded.
pub fn join_context<A, B, RA, RB>(a: A, b: B) -> (RA, RB)
where
    A: FnOnce(FnContext) -> RA + Send,
    B: FnOnce(FnContext) -> RB + Send,
    RA: Send,
    RB: Send,
{
    with_current_worker(|worker| {
        if let Some(worker) = worker {
            return join_on_worker(worker, a, b, false);
        }

        let registry = &ThreadPool::global().registry;
        if registry.num_threads() == 0 {
            let ctx = FnContext { migrated: false };
            return (a(ctx), b(ctx));
        }
        registry.run_cold(None, |worker| join_on_worker(worker, a, b, true))
    })
}

/// Run `a` and `b`, potentially in parallel, and return both results.
///
/// See [`join_context`].
pub fn join<A, B, RA, RB>(a: A, b: B) -> (RA, RB)
where
    A: FnOnce() -> RA + Send,
    B: FnOnce() -> RB + Send,
    RA: Send,
    RB: Send,
{
    join_context(|_| a(), |_| b())
}

fn join_on_worker<A, B, RA, RB>(worker: &WorkerThread, a: A, b: B, injected: bool) -> (RA, RB)
where
    A: FnOnce(FnContext) -> RA + Send,
    B: FnOnce(FnContext) -> RB + Send,
    RA: Send,
    RB: Send,
{
    let job_b = StackJob::new(|migrated| b(FnContext { migrated }));
    let queued_b = QueuedJob::push(
        &worker.info().deque,
        &job_b,
        Waiter::Worker(worker.index),
        Some(worker),
    );
    worker.registry.notify_new_job();

    // If `a` panics, dropping `queued_b` removes `job_b` from the deque or
    // waits for the thread that took it.
    let result_a = a(FnContext { migrated: injected });

    // While waiting for a stolen `job_b`, `wait_until` runs other jobs from
    // the local deque or steals them.
    let result_b = if queued_b.reclaim_or_wait() {
        job_b.run_inline()
    } else {
        job_b.into_result()
    };

    (result_a, result_b)
}

/// Error returned when a thread pool could not be created.
#[derive(Debug)]
pub struct ThreadPoolBuildError(io::Error);

impl std::fmt::Display for ThreadPoolBuildError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "failed to spawn pool thread: {}", self.0)
    }
}

impl std::error::Error for ThreadPoolBuildError {}

/// Pool of worker threads which run parallel tasks.
pub struct ThreadPool {
    registry: Arc<Registry>,
}

impl ThreadPool {
    /// Create a pool with `num_threads` worker threads, named using
    /// `thread_name(index)`.
    pub fn new(
        num_threads: usize,
        thread_name: impl Fn(usize) -> String,
    ) -> Result<Self, ThreadPoolBuildError> {
        let registry =
            Registry::spawn(num_threads.max(1), &thread_name).map_err(ThreadPoolBuildError)?;
        Ok(ThreadPool { registry })
    }

    /// Return the global pool, creating it on first use.
    ///
    /// This pool is used by parallel operations which are started outside of
    /// any pool.
    ///
    /// The number of threads is chosen for CPU-bound work. It defaults to the
    /// number of physical cores, or the number of performance cores on
    /// systems which have a mix of performance and efficiency cores. This can
    /// be overridden by setting the `RTEN_NUM_THREADS` environment variable
    /// to a number between 1 and the logical core count.
    ///
    /// If threads cannot be spawned (eg. on WebAssembly) the global pool has
    /// no threads and operations run on the calling thread.
    pub fn global() -> &'static ThreadPool {
        static GLOBAL: OnceLock<ThreadPool> = OnceLock::new();
        GLOBAL.get_or_init(|| {
            let registry =
                Registry::spawn(default_num_threads(), &|index| format!("rten-{}", index))
                    .unwrap_or_else(|_| Arc::new(Registry::new(0)));
            ThreadPool { registry }
        })
    }

    /// Run `op` in this pool.
    ///
    /// Parallel operations started by `op` will use this pool's threads.
    pub fn install<R: Send, F: FnOnce() -> R + Send>(&self, op: F) -> R {
        if self.registry.num_threads() == 0 {
            return op();
        }
        with_current_worker(|worker| match worker {
            Some(worker) if Arc::ptr_eq(&worker.registry, &self.registry) => op(),
            worker => self.registry.run_cold(worker, |_| op()),
        })
    }

    /// Return the number of threads in the pool.
    pub fn current_num_threads(&self) -> usize {
        self.registry.num_threads()
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.registry.terminate();
    }
}

impl std::fmt::Debug for ThreadPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ThreadPool")
            .field("num_threads", &self.current_num_threads())
            .finish()
    }
}

/// Return the number of threads in the current pool.
///
/// This is the pool which the current thread belongs to, or the global pool
/// if the current thread is not a pool worker.
pub fn current_num_threads() -> usize {
    let n = with_current_worker(|worker| match worker {
        Some(worker) => worker.registry.num_threads(),
        None => ThreadPool::global().registry.num_threads(),
    });
    n.max(1)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use std::sync::Arc;

    use super::{Registry, ThreadPool, current_num_threads, join, join_context};

    fn fib(n: u32) -> u64 {
        if n < 2 {
            return n as u64;
        }
        let (a, b) = join(|| fib(n - 1), || fib(n - 2));
        a + b
    }

    #[test]
    fn test_join_nested() {
        assert_eq!(fib(20), 6765);
    }

    #[test]
    fn test_join_from_many_threads() {
        let handles: Vec<_> = (0..8).map(|_| std::thread::spawn(|| fib(15))).collect();
        for handle in handles {
            assert_eq!(handle.join().unwrap(), 610);
        }
    }

    #[test]
    fn test_install() {
        let pool = ThreadPool::new(3, |i| format!("test-{}", i)).unwrap();
        let (n_threads, name) = pool.install(|| {
            (
                current_num_threads(),
                std::thread::current().name().map(|n| n.to_string()),
            )
        });
        assert_eq!(n_threads, 3);
        assert!(name.unwrap().starts_with("test-"));

        assert_eq!(pool.install(|| fib(18)), 2584);

        // Nested install into the same pool runs directly.
        assert_eq!(pool.install(|| pool.install(|| 42)), 42);
    }

    #[test]
    fn test_install_single_thread() {
        let pool = ThreadPool::new(1, |i| format!("test-{}", i)).unwrap();
        assert_eq!(pool.install(|| fib(15)), 610);
    }

    #[test]
    fn test_migrated() {
        let pool = ThreadPool::new(2, |i| format!("test-{}", i)).unwrap();
        let migrated = AtomicUsize::new(0);
        pool.install(|| {
            for _ in 0..100 {
                join_context(
                    |_| std::thread::sleep(std::time::Duration::from_micros(100)),
                    |ctx| {
                        if ctx.migrated() {
                            migrated.fetch_add(1, Ordering::Relaxed);
                        }
                    },
                );
            }
        });
        // With a second idle worker, `b` should usually be stolen while `a`
        // sleeps.
        assert!(migrated.load(Ordering::Relaxed) > 0);
    }

    #[test]
    fn test_panic_in_a() {
        // With one thread `b` is never stolen, so it is discarded when `a`
        // panics. With two threads `b` is usually stolen while `a` sleeps, so
        // `join` must wait for `b` to finish before propagating the panic.
        for (n_threads, a_delay_ms) in [(1, 0), (2, 0), (2, 5)] {
            let pool = ThreadPool::new(n_threads, |i| format!("test-{}", i)).unwrap();
            let b_started = AtomicUsize::new(0);
            let b_finished = AtomicUsize::new(0);
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                pool.install(|| {
                    join(
                        || {
                            std::thread::sleep(std::time::Duration::from_millis(a_delay_ms));
                            panic!("a panicked")
                        },
                        || {
                            b_started.fetch_add(1, Ordering::SeqCst);
                            std::thread::sleep(std::time::Duration::from_millis(1));
                            b_finished.fetch_add(1, Ordering::SeqCst);
                        },
                    )
                })
            }));
            assert!(result.is_err());

            let b_started = b_started.load(Ordering::SeqCst);
            assert!(b_started <= 1);
            assert_eq!(b_finished.load(Ordering::SeqCst), b_started);
            if n_threads == 1 {
                assert_eq!(b_started, 0);
            }

            // Pool remains usable after a panic.
            assert_eq!(pool.install(|| fib(10)), 55);
        }
    }

    #[test]
    fn test_panic_in_b() {
        let pool = ThreadPool::new(2, |i| format!("test-{}", i)).unwrap();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.install(|| join(|| 1, || -> i32 { panic!("b panicked") }))
        }));
        assert!(result.is_err());
        assert_eq!(pool.install(|| fib(10)), 55);
    }

    #[test]
    fn test_install_from_other_pool() {
        let pool_a = ThreadPool::new(2, |i| format!("a-{}", i)).unwrap();
        let pool_b = ThreadPool::new(3, |i| format!("b-{}", i)).unwrap();
        let n = pool_a.install(|| pool_b.install(current_num_threads));
        assert_eq!(n, 3);
    }

    #[test]
    fn test_install_cross_pool_reentrant() {
        // Pool A's only worker waits for a job in pool B, which needs pool A.
        // This deadlocks unless the waiting worker keeps running jobs from
        // its own pool. Run on a separate thread so a deadlock fails the test
        // instead of hanging it.
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let pool_a = ThreadPool::new(1, |i| format!("a-{}", i)).unwrap();
            let pool_b = ThreadPool::new(1, |i| format!("b-{}", i)).unwrap();
            let result = pool_a.install(|| pool_b.install(|| pool_a.install(|| fib(10))));
            tx.send(result).unwrap();
        });
        let result = rx.recv_timeout(std::time::Duration::from_secs(10));
        assert_eq!(result, Ok(55));
    }

    #[test]
    fn test_global() {
        let pool = ThreadPool::global();
        assert_eq!(current_num_threads(), pool.current_num_threads());
        assert_eq!(
            pool.install(current_num_threads),
            pool.current_num_threads()
        );
        assert_eq!(pool.install(|| fib(10)), 55);
    }

    #[test]
    fn test_install_no_threads() {
        let pool = ThreadPool {
            registry: Arc::new(Registry::new(0)),
        };
        let thread_id = std::thread::current().id();
        let (install_thread_id, result) = pool.install(|| (std::thread::current().id(), fib(10)));
        assert_eq!(install_thread_id, thread_id);
        assert_eq!(result, 55);
    }

    #[test]
    fn test_drop_pool() {
        for _ in 0..20 {
            let pool = ThreadPool::new(4, |i| format!("test-{}", i)).unwrap();
            assert_eq!(pool.install(|| fib(12)), 144);
        }
    }
}
