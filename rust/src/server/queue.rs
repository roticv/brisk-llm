//! A first-come, first-served queue for the one session: a request takes a
//! ticket on arrival (or is refused when `limit` are already waiting), waits
//! for its number, and releases the session when its generation is done.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::Duration;

#[derive(Default)]
struct Tickets {
    next: u64,
    serving: u64,
}

pub struct Queue {
    limit: usize,
    tickets: Mutex<Tickets>,
    turn: Condvar,
}

impl Queue {
    pub fn new(limit: usize) -> Queue {
        Queue {
            limit,
            tickets: Mutex::new(Tickets::default()),
            turn: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Tickets> {
        self.tickets.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A ticket, or None when the queue is full (one running plus `limit` waiting).
    pub fn enter(&self) -> Option<u64> {
        let mut t = self.lock();
        if t.next - t.serving > self.limit as u64 {
            return None;
        }
        t.next += 1;
        Some(t.next - 1)
    }

    /// Waits for the ticket's turn; false when the server is stopping first.
    fn wait(&self, ticket: u64, stopping: &AtomicBool) -> bool {
        let mut t = self.lock();
        while t.serving != ticket {
            if stopping.load(Ordering::SeqCst) {
                return false;
            }
            t = self
                .turn
                .wait_timeout(t, Duration::from_millis(200))
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        true
    }

    fn leave(&self) {
        self.lock().serving += 1;
        self.turn.notify_all();
    }

    /// Requests holding a ticket: the running one and the waiting ones.
    pub fn held(&self) -> usize {
        let t = self.lock();
        (t.next - t.serving) as usize
    }
}

/// A ticket's turn, held for a scope: waits for it on creation (`ok` false
/// when the server stopped first) and leaves the queue on drop either way.
pub struct Turn<'a> {
    queue: &'a Queue,
    pub ok: bool,
}

impl<'a> Turn<'a> {
    pub fn new(queue: &'a Queue, ticket: u64, stopping: &AtomicBool) -> Turn<'a> {
        let ok = queue.wait(ticket, stopping);
        Turn { queue, ok }
    }
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        self.queue.leave();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tickets_are_served_in_order_and_the_queue_has_a_limit() {
        let q = Queue::new(1);
        let stopping = AtomicBool::new(false);
        let a = q.enter().unwrap();
        let b = q.enter().unwrap();
        assert_eq!(q.enter(), None); // one running, one waiting
        assert_eq!(q.held(), 2);
        {
            let turn = Turn::new(&q, a, &stopping);
            assert!(turn.ok);
        }
        assert_eq!(q.held(), 1);
        let c = q.enter().unwrap();
        let turn = Turn::new(&q, b, &stopping);
        assert!(turn.ok);
        stopping.store(true, Ordering::SeqCst);
        assert!(!Turn::new(&q, c, &stopping).ok); // b has not left: c gives up
        drop(turn);
        assert_eq!(q.held(), 0);
    }
}
