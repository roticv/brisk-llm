//! A fixed set of worker threads that split numbered tasks between them. The
//! calling thread works too, so a pool of size 1 runs everything inline.
//! Tasks are handed out one at a time, so faster cores take more of them,
//! which is what lets a mix of performance and efficiency cores all help, and
//! a run ends when its tasks are done, not when every worker has reported in.
//!
//! Generation runs many small dispatches per token (a few per layer, each
//! about a millisecond apart at most), so the wake-up latency is the cost
//! that matters: workers spin on the generation counter before they sleep,
//! and the caller spins on the completion count. A general-purpose pool
//! (rayon) parks sooner and measured slower here.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

/// Asks the scheduler to treat the calling thread as latency-sensitive. On
/// Apple silicon this keeps compute threads on the performance cores when
/// those are free and off the efficiency cores' lowest frequencies.
fn raise_thread_priority() {
    #[cfg(target_vendor = "apple")]
    // SAFETY: sets a scheduling attribute of the calling thread; no memory is touched.
    unsafe {
        libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE, 0);
    }
}

/// Workers spin this many times looking for new work before sleeping on the
/// condition variable. Generation steps come about a millisecond apart, so
/// spinning keeps the wake-up latency out of the per-token time.
const SPIN_ITERATIONS: usize = 100_000;

const INDEX_BITS: u32 = 20;
const TASK_BITS: u32 = 20;
const INDEX_MASK: u64 = (1 << INDEX_BITS) - 1;
const TASK_MASK: u64 = (1 << TASK_BITS) - 1;
/// Claims may run a little past the count.
const MAX_TASKS: usize = TASK_MASK as usize - 1024;

fn claim_generation(claim: u64) -> u64 {
    claim >> (INDEX_BITS + TASK_BITS)
}

fn claim_tasks(claim: u64) -> usize {
    ((claim >> INDEX_BITS) & TASK_MASK) as usize
}

fn claim_index(claim: u64) -> usize {
    (claim & INDEX_MASK) as usize
}

/// A task function as the workers see it: borrowed for one run only.
type TaskFn = *const (dyn Fn(usize) + Sync);

struct Shared {
    mutex: Mutex<()>,
    wake: Condvar,
    /// Bumped once per run.
    generation: AtomicU64,
    stop: AtomicBool,
    /// The current run's function. Written by the caller before it publishes
    /// the run's claims (a release store), and read only under a valid claim,
    /// i.e. while that run is in progress and this is its function.
    func: UnsafeCell<Option<TaskFn>>,
    /// Packs the run's generation (24 bits), its task count (20) and the next
    /// unclaimed index (20), so one atomic increment yields a claim that is
    /// valid for exactly one run.
    claims: AtomicU64,
    completed: AtomicUsize,
}

// SAFETY: `func` is the only non-atomic state; the run protocol above orders
// every access to it (written with no valid claim outstanding, read only
// under one), and the function it points to is Sync.
unsafe impl Sync for Shared {}
// SAFETY: as above; the pointer is only dereferenced under a valid claim.
unsafe impl Send for Shared {}

pub struct ThreadPool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

impl ThreadPool {
    /// `threads` in total, the caller included.
    pub fn new(threads: usize) -> ThreadPool {
        raise_thread_priority(); // the caller works too
        let shared = Arc::new(Shared {
            mutex: Mutex::new(()),
            wake: Condvar::new(),
            generation: AtomicU64::new(0),
            stop: AtomicBool::new(false),
            func: UnsafeCell::new(None),
            claims: AtomicU64::new(0),
            completed: AtomicUsize::new(0),
        });
        let workers = (1..threads)
            .map(|_| {
                let shared = Arc::clone(&shared);
                std::thread::spawn(move || worker_loop(&shared))
            })
            .collect();
        ThreadPool { shared, workers }
    }

    pub fn size(&self) -> usize {
        self.workers.len() + 1
    }

    /// Calls f(i) for each i in [0, tasks) across all threads and returns when
    /// every call has finished. Not reentrant.
    pub fn run(&self, tasks: usize, f: &(dyn Fn(usize) + Sync)) {
        if tasks == 0 {
            return;
        }
        if self.workers.is_empty() || tasks == 1 || tasks > MAX_TASKS {
            for i in 0..tasks {
                f(i);
            }
            return;
        }
        let s = &*self.shared;
        // Publish this run, then bump the generation. Task claims carry the
        // generation and task count, so a worker that is late to notice a new
        // run can never pair a task index with the wrong function.
        // SAFETY: the lifetime is erased for the run only: `func` is read
        // under a valid claim of this run, and this function returns only once
        // every task has completed, after which it is cleared.
        let erased: TaskFn = unsafe { std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), TaskFn>(f) };
        // SAFETY: no claim of an earlier run is valid any more (all its tasks
        // completed before it returned), so no worker reads `func` now.
        unsafe { *s.func.get() = Some(erased) };
        s.completed.store(0, Ordering::Relaxed);
        let generation = (s.generation.load(Ordering::Relaxed) + 1) & 0xFF_FFFF;
        s.claims.store(
            (generation << (INDEX_BITS + TASK_BITS)) | ((tasks as u64) << INDEX_BITS),
            Ordering::Release, // publishes `func` to late claimers
        );
        {
            let _lock = s.mutex.lock().unwrap_or_else(|e| e.into_inner());
            s.generation.store(generation, Ordering::Release);
        }
        s.wake.notify_all();

        work(s, generation);
        // Wait for the tasks, not for every worker: a slow core that never got
        // a task does not hold up the run. A plain spin, as the C++ pool's: a
        // spin hint (`isb` on AArch64) would lengthen each check.
        #[allow(clippy::missing_spin_loop)]
        while s.completed.load(Ordering::Acquire) < tasks {}
        // SAFETY: every task has completed; no claim of this run is valid.
        unsafe { *s.func.get() = None };
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        {
            let _lock = self.shared.mutex.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.stop.store(true, Ordering::SeqCst);
            self.shared.generation.fetch_add(1, Ordering::Release);
        }
        self.shared.wake.notify_all();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

/// Each claim takes one task index with a single atomic increment and carries
/// its run's generation and task count. A claim with an index below its count
/// belongs to a run that is still in progress, so `func` is that run's
/// function. A claim for a newer generation than expected means a new run
/// started since this thread looked; it is executed for that run.
fn work(s: &Shared, mut generation: u64) {
    let mut done = 0;
    loop {
        let claim = s.claims.fetch_add(1, Ordering::AcqRel);
        let claimed_generation = claim_generation(claim);
        if claimed_generation != generation {
            if done > 0 {
                s.completed.fetch_add(done, Ordering::Release);
            }
            done = 0;
            generation = claimed_generation;
        }
        if claim_index(claim) >= claim_tasks(claim) {
            break;
        }
        // SAFETY: a valid claim: its run is in progress and `func` (published
        // by the release store this acquire increment read) is its function.
        unsafe {
            let f = (*s.func.get()).unwrap_unchecked();
            (*f)(claim_index(claim));
        }
        done += 1;
    }
    if done > 0 {
        s.completed.fetch_add(done, Ordering::Release);
    }
}

fn worker_loop(s: &Shared) {
    raise_thread_priority();
    let mut seen = 0;
    loop {
        // Wait for the next generation: spin first, then sleep.
        let mut generation = seen;
        let mut i = 0;
        while i < SPIN_ITERATIONS && generation == seen {
            generation = s.generation.load(Ordering::Acquire);
            i += 1;
        }
        if generation == seen {
            let lock = s.mutex.lock().unwrap_or_else(|e| e.into_inner());
            let _lock = s
                .wake
                .wait_while(lock, |_| s.generation.load(Ordering::Acquire) == seen)
                .unwrap_or_else(|e| e.into_inner());
            generation = s.generation.load(Ordering::Acquire);
        }
        seen = generation;
        if s.stop.load(Ordering::SeqCst) {
            return;
        }
        work(s, generation);
    }
}

#[cfg(test)]
mod tests {
    // Ported from tests/thread_pool_test.cpp.
    use super::*;
    use std::sync::atomic::{AtomicI32, AtomicI64};

    const THREADS: [usize; 4] = [1, 2, 4, 10];

    /// Every task of every run must execute exactly once, for all task counts
    /// around the thread count and for many consecutive runs.
    #[test]
    fn each_task_runs_once() {
        for threads in THREADS {
            let pool = ThreadPool::new(threads);
            assert_eq!(pool.size(), threads);
            for tasks in [1, 2, threads, threads + 1, 37, 1000] {
                let hits: Vec<AtomicI32> = (0..tasks).map(|_| AtomicI32::new(0)).collect();
                for _ in 0..200 {
                    pool.run(tasks, &|i| {
                        hits[i].fetch_add(1, Ordering::Relaxed);
                    });
                }
                assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 200));
            }
        }
    }

    /// Back-to-back runs with different task counts and functions, so a
    /// worker that notices a run late sees the next one already in place.
    /// This is the shape of the race that once let a worker pair a stale
    /// function with a new task count.
    #[test]
    fn rapid_runs_keep_functions_and_counts_together() {
        for threads in THREADS {
            let pool = ThreadPool::new(threads);
            let sum = AtomicI64::new(0);
            let mut expected = 0i64;
            for round in 0..3000i64 {
                let tasks = (1 + (round * 7) % 23) as usize;
                let weight = round + 1;
                pool.run(tasks, &|i| {
                    sum.fetch_add(weight * (i as i64 + 1), Ordering::Relaxed);
                });
                expected += weight * (tasks * (tasks + 1) / 2) as i64;
            }
            assert_eq!(sum.load(Ordering::Relaxed), expected);
        }
    }

    /// run() must not return before every task has finished its work.
    #[test]
    fn run_waits_for_completion() {
        for threads in THREADS {
            let pool = ThreadPool::new(threads);
            for _ in 0..50 {
                let finished = AtomicI32::new(0);
                pool.run(16, &|_| {
                    std::thread::sleep(std::time::Duration::from_micros(200));
                    finished.fetch_add(1, Ordering::SeqCst);
                });
                assert_eq!(finished.load(Ordering::SeqCst), 16);
            }
        }
    }
}
