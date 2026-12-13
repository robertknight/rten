//! Work-stealing thread pool.
//!
//! The pool provides [`join_context`], which runs two closures potentially in
//! parallel, and [`ThreadPool::install`], which runs a closure inside a pool.
//! Parallel iterators in [`crate::iter`] are built on top of these.
//!
//! The design follows Rayon's: each worker has a deque of jobs. `join` pushes
//! its second closure onto the current worker's deque, runs the first closure
//! and then either pops the second closure back and runs it, or, if another
//! worker stole it, executes other jobs until the stolen job completes.
//! Threads outside the pool submit work via a shared injector queue.

use std::any::Any;
use std::cell::{Cell, UnsafeCell};
use std::collections::VecDeque;
use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread;

/// Number of rounds an idle worker searches for work before going to sleep.
const SPIN_ROUNDS: u32 = 64;

/// Number of initial idle rounds which use a spin-loop hint rather than
/// yielding the thread.
const BUSY_SPIN_ROUNDS: u32 = 16;

/// Type-erased reference to a job.
struct JobRef {
    data: *const (),
    execute_fn: unsafe fn(*const ()),
}

// Safety: Jobs are only created from `Send` closures.
unsafe impl Send for JobRef {}

impl JobRef {
    /// Run the job.
    ///
    /// # Safety
    ///
    /// The job's data must still be alive, and the job must be executed at
    /// most once.
    unsafe fn execute(self) {
        unsafe { (self.execute_fn)(self.data) }
    }

    fn id(&self) -> *const () {
        self.data
    }
}

/// Signal used to notify a waiting thread that a job has completed.
trait Latch {
    /// Set the latch.
    ///
    /// # Safety
    ///
    /// `this` may be invalidated as soon as the waiting thread observes that
    /// the latch is set, so implementations must not access `this` after the
    /// point where that happens.
    unsafe fn set(this: *const Self);
}

/// Latch used by a worker thread waiting for a job it pushed onto its deque.
///
/// The waiting worker keeps executing other jobs while waiting, and may go to
/// sleep if there are none, in which case setting the latch wakes it.
struct SpinLatch<'r> {
    done: AtomicBool,
    registry: &'r Registry,
    owner: usize,
}

impl<'r> SpinLatch<'r> {
    fn new(worker: &'r WorkerThread) -> Self {
        SpinLatch {
            done: AtomicBool::new(false),
            registry: &worker.registry,
            owner: worker.index,
        }
    }

    fn probe(&self) -> bool {
        self.done.load(Ordering::Acquire)
    }
}

impl Latch for SpinLatch<'_> {
    unsafe fn set(this: *const Self) {
        // Copy fields out before setting the flag, as the latch may be freed
        // immediately after. The registry outlives the latch because the
        // owning worker, which holds a reference to it, is waiting.
        let (registry, owner) = unsafe { ((*this).registry as *const Registry, (*this).owner) };
        unsafe { (*this).done.store(true, Ordering::SeqCst) };
        unsafe { (*registry).wake_worker(owner) };
    }
}

/// Latch used by a thread outside the pool to block until a job completes.
struct LockLatch {
    done: Mutex<bool>,
    cond: Condvar,
}

impl LockLatch {
    const fn new() -> Self {
        LockLatch {
            done: Mutex::new(false),
            cond: Condvar::new(),
        }
    }

    /// Block until the latch is set, then reset it.
    fn wait_and_reset(&self) {
        let mut done = self.done.lock().unwrap();
        while !*done {
            done = self.cond.wait(done).unwrap();
        }
        *done = false;
    }
}

impl Latch for &LockLatch {
    unsafe fn set(this: *const Self) {
        // The `LockLatch` is thread-local storage of the waiting thread, so it
        // outlives this call.
        let latch: &LockLatch = unsafe { *this };
        let mut done = latch.done.lock().unwrap();
        *done = true;
        latch.cond.notify_all();
    }
}

enum JobResult<R> {
    Pending,
    Ok(R),
    Panic(Box<dyn Any + Send>),
}

/// Job whose closure and result are stored on the stack of the thread that
/// waits for it.
struct StackJob<L, F, R> {
    latch: L,
    func: UnsafeCell<Option<F>>,
    result: UnsafeCell<JobResult<R>>,
}

impl<L: Latch, F: FnOnce(bool) -> R + Send, R: Send> StackJob<L, F, R> {
    fn new(func: F, latch: L) -> Self {
        StackJob {
            latch,
            func: UnsafeCell::new(Some(func)),
            result: UnsafeCell::new(JobResult::Pending),
        }
    }

    /// Return a reference to this job which can be queued for execution.
    ///
    /// # Safety
    ///
    /// The job must stay alive until it has been executed, or until the
    /// reference has been removed from the queue it was pushed onto.
    unsafe fn as_job_ref(&self) -> JobRef {
        JobRef {
            data: self as *const Self as *const (),
            execute_fn: Self::execute,
        }
    }

    unsafe fn execute(this: *const ()) {
        let this = this as *const Self;
        let func = unsafe { (*(*this).func.get()).take().unwrap() };

        // Jobs executed via a `JobRef` have been queued, so the `migrated`
        // flag passed to the closure is true.
        let result = match catch_unwind(AssertUnwindSafe(|| func(true))) {
            Ok(r) => JobResult::Ok(r),
            Err(payload) => JobResult::Panic(payload),
        };
        unsafe { *(*this).result.get() = result };
        unsafe { Latch::set(&(*this).latch) };
    }

    /// Run the job on the current thread, for when it was not stolen.
    fn run_inline(self, migrated: bool) -> R {
        let func = self.func.into_inner().unwrap();
        func(migrated)
    }

    /// Return the job's result, resuming the panic if it panicked.
    fn into_result(self) -> R {
        match self.result.into_inner() {
            JobResult::Ok(r) => r,
            JobResult::Panic(payload) => resume_unwind(payload),
            JobResult::Pending => unreachable!("job was not executed"),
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
        self.len.store(jobs.len(), Ordering::SeqCst);
        job
    }

    fn pop(&self, pop: fn(&mut VecDeque<JobRef>) -> Option<JobRef>) -> Option<JobRef> {
        if self.is_empty() {
            return None;
        }
        let mut jobs = self.jobs.lock().unwrap();
        let job = pop(&mut jobs);
        self.len.store(jobs.len(), Ordering::SeqCst);
        job
    }

    fn is_empty(&self) -> bool {
        self.len.load(Ordering::SeqCst) == 0
    }
}

/// State shared between a worker thread and the rest of the pool.
struct WorkerInfo {
    deque: JobQueue,

    /// True if the worker is asleep and waiting to be woken.
    asleep: Mutex<bool>,
    wake: Condvar,

    /// Copy of `asleep` which can be checked without taking the lock.
    maybe_asleep: AtomicBool,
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
                asleep: Mutex::new(false),
                wake: Condvar::new(),
                maybe_asleep: AtomicBool::new(false),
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
        if !worker.maybe_asleep.load(Ordering::SeqCst) {
            return false;
        }
        let mut asleep = worker.asleep.lock().unwrap();
        if !*asleep {
            return false;
        }
        *asleep = false;
        worker.maybe_asleep.store(false, Ordering::SeqCst);
        self.num_sleeping.fetch_sub(1, Ordering::SeqCst);
        worker.wake.notify_one();
        true
    }

    fn terminate(&self) {
        self.terminate.store(true, Ordering::SeqCst);
        for index in 0..self.workers.len() {
            self.wake_worker(index);
        }
    }

    /// Run `op` on a worker in this pool and block until it completes.
    ///
    /// The current thread must not be a worker in this pool.
    fn run_cold<R: Send, F: FnOnce(&WorkerThread) -> R + Send>(&self, op: F) -> R {
        thread_local! {
            static LATCH: LockLatch = const { LockLatch::new() };
        }

        LATCH.with(|latch| {
            let job = StackJob::new(
                |_migrated| {
                    let worker = WorkerThread::current().expect("job should run on a worker");
                    op(worker)
                },
                latch,
            );

            // Safety: We wait below for the job to complete before it is
            // dropped.
            self.injector.push_back(unsafe { job.as_job_ref() });
            self.notify_new_job();
            latch.wait_and_reset();
            job.into_result()
        })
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
    static CURRENT_WORKER: Cell<*const WorkerThread> = const { Cell::new(std::ptr::null()) };
}

fn worker_main(registry: Arc<Registry>, index: usize) {
    let worker = WorkerThread {
        registry,
        index,
        rng: Cell::new((index as u32).wrapping_mul(0x9E37_79B9) | 1),
    };
    CURRENT_WORKER.with(|current| current.set(&worker));
    worker.wait_until(&worker.registry.terminate);
    CURRENT_WORKER.with(|current| current.set(std::ptr::null()));
}

impl WorkerThread {
    /// Return the worker state for the current thread, if it is a pool worker.
    fn current() -> Option<&'static WorkerThread> {
        let ptr = CURRENT_WORKER.with(|current| current.get());

        // Safety: The pointer is set by `worker_main` for the lifetime of the
        // worker loop, which encloses all code that runs on the worker.
        unsafe { ptr.as_ref() }
    }

    fn info(&self) -> &WorkerInfo {
        &self.registry.workers[self.index]
    }

    fn push(&self, job: JobRef) {
        self.info().deque.push_back(job);
        self.registry.notify_new_job();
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
                // Safety: Jobs in queues are alive until executed.
                unsafe { job.execute() };
                idle_rounds = 0;
            } else if idle_rounds < SPIN_ROUNDS {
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

        let mut asleep = info.asleep.lock().unwrap();
        *asleep = true;
        info.maybe_asleep.store(true, Ordering::SeqCst);
        registry.num_sleeping.fetch_add(1, Ordering::SeqCst);

        // Re-check for work after announcing that we are asleep. A thread
        // which pushes work or sets `done` after this check will see that we
        // are asleep and wake us.
        if done.load(Ordering::SeqCst) || registry.has_work() {
            *asleep = false;
            info.maybe_asleep.store(false, Ordering::SeqCst);
            registry.num_sleeping.fetch_sub(1, Ordering::SeqCst);
            return;
        }

        while *asleep {
            asleep = info.wake.wait(asleep).unwrap();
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
/// When called from outside a pool, this runs in the global pool.
pub fn join_context<A, B, RA, RB>(a: A, b: B) -> (RA, RB)
where
    A: FnOnce(FnContext) -> RA + Send,
    B: FnOnce(FnContext) -> RB + Send,
    RA: Send,
    RB: Send,
{
    if let Some(worker) = WorkerThread::current() {
        return join_on_worker(worker, a, b, false);
    }

    let registry = global_registry();
    if registry.num_threads() == 0 {
        let ctx = FnContext { migrated: false };
        return (a(ctx), b(ctx));
    }
    registry.run_cold(|worker| join_on_worker(worker, a, b, true))
}

/// Run `a` and `b`, potentially in parallel, and return both results.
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
    let job_b = StackJob::new(|migrated| b(FnContext { migrated }), SpinLatch::new(worker));

    // Safety: We don't return until `job_b` has either been executed or
    // popped from the deque.
    let job_b_ref = unsafe { job_b.as_job_ref() };
    let job_b_id = job_b_ref.id();
    worker.push(job_b_ref);

    let result_a = match catch_unwind(AssertUnwindSafe(|| a(FnContext { migrated: injected }))) {
        Ok(result) => result,
        Err(payload) => {
            // `job_b` references this stack frame, so wait for it to finish
            // before unwinding. If it was not stolen, the worker will find it
            // on its local deque and execute it.
            worker.wait_until(&job_b.latch.done);
            resume_unwind(payload);
        }
    };

    // Try to pop `job_b` back. Jobs above it on the deque were pushed by `a`
    // and have already completed, so the first job popped is either `job_b`,
    // or, if `job_b` was stolen, an older job which we can run while waiting.
    while !job_b.latch.probe() {
        let Some(job) = worker.pop_local() else {
            worker.wait_until(&job_b.latch.done);
            break;
        };
        if job.id() == job_b_id {
            let result_b = job_b.run_inline(false);
            return (result_a, result_b);
        }
        // Safety: Jobs in queues are alive until executed.
        unsafe { job.execute() };
    }

    (result_a, job_b.into_result())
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

    /// Run `op` in this pool.
    ///
    /// Parallel operations started by `op` will use this pool's threads.
    pub fn install<R: Send, F: FnOnce() -> R + Send>(&self, op: F) -> R {
        if let Some(worker) = WorkerThread::current()
            && Arc::ptr_eq(&worker.registry, &self.registry)
        {
            return op();
        }
        self.registry.run_cold(|_| op())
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

/// Return the registry for the global pool, creating it on first use.
///
/// If threads cannot be spawned (eg. on WebAssembly) the global registry has
/// no workers and parallel operations run on the calling thread.
fn global_registry() -> &'static Arc<Registry> {
    static GLOBAL: OnceLock<Arc<Registry>> = OnceLock::new();
    GLOBAL.get_or_init(|| {
        let num_threads = thread::available_parallelism().map_or(1, |n| n.get());
        Registry::spawn(num_threads, &|index| format!("rten-global-{}", index))
            .unwrap_or_else(|_| Arc::new(Registry::new(0)))
    })
}

/// Return the number of threads in the current pool.
///
/// This is the pool which the current thread belongs to, or the global pool
/// if the current thread is not a pool worker.
pub fn current_num_threads() -> usize {
    let n = match WorkerThread::current() {
        Some(worker) => worker.registry.num_threads(),
        None => global_registry().num_threads(),
    };
    n.max(1)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::{ThreadPool, current_num_threads, join, join_context};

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
        let pool = ThreadPool::new(2, |i| format!("test-{}", i)).unwrap();
        let b_ran = AtomicUsize::new(0);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.install(|| {
                join(
                    || panic!("a panicked"),
                    || {
                        b_ran.fetch_add(1, Ordering::SeqCst);
                    },
                )
            })
        }));
        assert!(result.is_err());
        assert_eq!(b_ran.load(Ordering::SeqCst), 1);

        // Pool remains usable after a panic.
        assert_eq!(pool.install(|| fib(10)), 55);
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
    fn test_drop_pool() {
        for _ in 0..20 {
            let pool = ThreadPool::new(4, |i| format!("test-{}", i)).unwrap();
            assert_eq!(pool.install(|| fib(12)), 144);
        }
    }
}
