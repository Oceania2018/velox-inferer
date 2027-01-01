//! Which models this process has loaded, where each one's weights are now and when that changed
//! (`GET /v1/models/status`).
//!
//! The code that loads, parks and runs a model reports here. Reading it takes no model's lock, so
//! a status request neither waits for a running model nor holds one up. Each change keeps the
//! memory in use around it, of the whole card and the whole machine. While serving, those figures
//! come from a sampling thread ([`sampled`]): asking the driver can take seconds under WSL. The
//! threads that run models only ever write a few words here; readers copy the state and format it
//! after letting go of the lock. Changes are kept for a day, in memory only. Reports name a model by
//! id; those about an unknown one (a model outside `serve`) are ignored.

use std::collections::VecDeque;
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

/// How long a change is kept.
const KEPT: Duration = Duration::from_secs(24 * 3600);

/// Changes kept per model at most, whatever their age (a model unused for 15 minutes moves, so a
/// day has fewer than 200 by default).
const MOST: usize = 1000;

/// Memory in use, by every process: device memory and system RAM, where they can be told.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Memory {
    pub device: Option<u64>,
    pub host: Option<u64>,
}

impl Memory {
    /// With device memory as measured by the caller, and system RAM as it is now.
    pub fn now(device: Option<usize>) -> Self {
        Memory { device: device.map(|n| n as u64), host: host_in_use() }
    }

    fn json(self) -> Value {
        json!({"device_bytes": self.device, "host_bytes": self.host})
    }
}

/// System RAM in use: all of it less what the kernel could hand out.
fn host_in_use() -> Option<u64> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kib = |key: &str| -> Option<u64> {
        info.lines().find_map(|l| l.strip_prefix(key))?.trim().strip_suffix("kB")?.trim().parse().ok()
    };
    Some(kib("MemTotal:")?.saturating_sub(kib("MemAvailable:")?) * 1024)
}

/// A load, unload or reload under way.
pub struct Change {
    since: Instant,
    before: Memory,
}

#[derive(Clone, Copy)]
struct Event {
    at: Instant,
    at_ms: u64,
    /// `loaded` (from disk), `unloaded` (to system RAM) or `reloaded` (back from it).
    kind: &'static str,
    bytes: u64,
    took_ms: u64,
    before: Memory,
    /// `None` until the next sample.
    after: Option<Memory>,
}

#[derive(Clone)]
struct Entry {
    id: String,
    role: &'static str,
    /// Weights in device memory when resident, and those always in system RAM.
    device: u64,
    host: u64,
    /// Of `device`, what is in system RAM now.
    moved: u64,
    parked: bool,
    running: u64,
    runs: u64,
    last_used_ms: Option<u64>,
    loaded_ms: u64,
    /// When the weights came to where they are.
    since_ms: u64,
    events: VecDeque<Event>,
}

impl Entry {
    fn record(&mut self, kind: &'static str, bytes: u64, change: Change, after: Option<Memory>) {
        let (at, at_ms) = (Instant::now(), now_ms());
        self.since_ms = at_ms;
        self.forget(at);
        if self.events.len() == MOST {
            self.events.pop_front();
        }
        self.events.push_back(Event {
            at,
            at_ms,
            kind,
            bytes,
            took_ms: change.since.elapsed().as_millis() as u64,
            before: change.before,
            after,
        });
    }

    /// Drops the changes that are too old at `now`.
    fn forget(&mut self, now: Instant) {
        while self.events.front().is_some_and(|e| now.saturating_duration_since(e.at) >= KEPT) {
            self.events.pop_front();
        }
    }

    fn json(&self) -> Value {
        let events: Vec<Value> = self
            .events
            .iter()
            .map(|e| {
                json!({
                    "at_ms": e.at_ms,
                    "event": e.kind,
                    "bytes": e.bytes,
                    "took_ms": e.took_ms,
                    "before": e.before.json(),
                    "after": e.after.map(Memory::json),
                })
            })
            .collect();
        json!({
            "id": self.id,
            "role": self.role,
            "state": if self.parked { "system_ram" } else { "device" },
            "device_bytes": self.device.saturating_sub(self.moved),
            "host_bytes": self.host + self.moved,
            "running": self.running,
            "runs": self.runs,
            "last_used_ms": self.last_used_ms,
            "loaded_ms": self.loaded_ms,
            "since_ms": self.since_ms,
            "events": events,
        })
    }
}

#[derive(Default)]
struct State {
    models: Vec<Entry>,
    latest: Memory,
}

/// The models of one process.
struct Registry(Mutex<State>);

static MODELS: Registry = Registry::new();

impl Registry {
    const fn new() -> Self {
        Registry(Mutex::new(State { models: Vec::new(), latest: Memory { device: None, host: None } }))
    }

    fn state(&self) -> MutexGuard<'_, State> {
        // Each report leaves the entries consistent, whatever a panicking holder was doing.
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn with(&self, id: &str, f: impl FnOnce(&mut Entry)) {
        if let Some(e) = self.state().models.iter_mut().find(|e| e.id == id) {
            f(e);
        }
    }

    fn change(&self) -> Change {
        Change { since: Instant::now(), before: self.state().latest }
    }

    /// Whether a change waits for its "after" figures.
    fn awaits_sample(&self) -> bool {
        self.state().models.iter().flat_map(|e| &e.events).any(|e| e.after.is_none())
    }

    fn sampled(&self, began: Instant, memory: Memory) {
        let mut state = self.state();
        state.latest = memory;
        let events = state.models.iter_mut().flat_map(|e| &mut e.events);
        for e in events.filter(|e| e.after.is_none() && e.at <= began) {
            e.after = Some(memory);
        }
    }

    fn loaded(&self, id: &str, role: &'static str, device: u64, host: u64, change: Change, after: Memory) {
        let mut entry = Entry {
            id: id.into(),
            role,
            device,
            host,
            moved: 0,
            parked: false,
            running: 0,
            runs: 0,
            last_used_ms: None,
            loaded_ms: now_ms(),
            since_ms: 0,
            events: VecDeque::new(),
        };
        entry.record("loaded", device, change, Some(after));
        let mut state = self.state();
        state.latest = after;
        state.models.retain(|e| e.id != id);
        state.models.push(entry);
    }

    fn unloaded(&self, id: &str, bytes: u64, change: Change) {
        self.with(id, |e| {
            e.moved = (e.moved + bytes).min(e.device);
            e.parked = true;
            e.record("unloaded", bytes, change, None);
        });
    }

    fn reloaded(&self, id: &str, bytes: u64, change: Change) {
        self.with(id, |e| {
            e.moved = e.moved.saturating_sub(bytes);
            e.parked = false;
            e.record("reloaded", bytes, change, None);
        });
    }

    fn start(&self, id: &str) {
        self.with(id, |e| {
            e.running += 1;
            e.runs += 1;
            e.last_used_ms = Some(now_ms());
        });
    }

    fn end(&self, id: &str) {
        self.with(id, |e| {
            e.running = e.running.saturating_sub(1);
            e.last_used_ms = Some(now_ms());
        });
    }

    fn json(&self) -> Vec<Value> {
        let models = {
            let mut state = self.state();
            let now = Instant::now();
            state.models.iter_mut().for_each(|e| e.forget(now));
            state.models.clone()
        };
        models.iter().map(Entry::json).collect()
    }
}

fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

/// Before a model loads, at startup: memory is measured on the spot.
pub fn load(device_in_use: Option<usize>) -> Change {
    Change { since: Instant::now(), before: Memory::now(device_in_use) }
}

/// Before a model's weights move, while serving: memory as last sampled.
pub fn change() -> Change {
    MODELS.change()
}

/// Whether a change waits for the next sample: take one soon.
pub fn awaits_sample() -> bool {
    MODELS.awaits_sample()
}

/// A measurement that began at `began`.
pub fn sampled(began: Instant, memory: Memory) {
    MODELS.sampled(began, memory);
}

/// A model finished loading: `device` bytes of weights in device memory and
/// `host` in system RAM. `role` says what it is for.
pub fn loaded(id: &str, role: &'static str, device: u64, host: u64, change: Change, device_in_use: Option<usize>) {
    MODELS.loaded(id, role, device, host, change, Memory::now(device_in_use));
}

/// A model's weights, `bytes` of them, went from device memory to system RAM.
pub fn unloaded(id: &str, bytes: u64, change: Change) {
    MODELS.unloaded(id, bytes, change);
}

/// They came back to device memory.
pub fn reloaded(id: &str, bytes: u64, change: Change) {
    MODELS.reloaded(id, bytes, change);
}

/// A model at work, until it is dropped.
pub struct Running(String);

pub fn running(id: &str) -> Running {
    MODELS.start(id);
    Running(id.into())
}

impl Drop for Running {
    fn drop(&mut self) {
        MODELS.end(&self.0);
    }
}

pub(crate) fn json() -> Value {
    json!({"now_ms": now_ms(), "history_s": KEPT.as_secs(), "models": MODELS.json()})
}

#[cfg(test)]
mod tests {
    use super::*;

    fn memory(device: u64) -> Memory {
        Memory { device: Some(device), host: Some(9000) }
    }

    fn load(r: &Registry, id: &str, device: u64, host: u64) {
        let change = Change { since: Instant::now(), before: memory(100) };
        r.loaded(id, "embedding", device, host, change, memory(100 + device));
    }

    #[test]
    fn a_model_goes_to_system_ram_and_comes_back() {
        let r = Registry::new();
        load(&r, "a", 600, 50);
        r.unloaded("a", 580, r.change());
        let v = &r.json()[0];
        assert_eq!(v["state"], "system_ram");
        assert_eq!((v["device_bytes"].as_u64(), v["host_bytes"].as_u64()), (Some(20), Some(630)));

        r.reloaded("a", 580, r.change());
        let v = &r.json()[0];
        assert_eq!(v["state"], "device");
        assert_eq!((v["device_bytes"].as_u64(), v["host_bytes"].as_u64()), (Some(600), Some(50)));
        let kinds: Vec<&str> = v["events"].as_array().unwrap().iter().map(|e| e["event"].as_str().unwrap()).collect();
        assert_eq!(kinds, ["loaded", "unloaded", "reloaded"]);
        assert!(v["events"][1]["at_ms"].as_u64().unwrap() > 0);
    }

    #[test]
    fn a_change_keeps_the_memory_before_and_after_it() {
        let r = Registry::new();
        load(&r, "a", 600, 0);
        let loaded = &r.json()[0]["events"][0];
        assert_eq!((loaded["before"]["device_bytes"].as_u64(), loaded["after"]["device_bytes"].as_u64()), (Some(100), Some(700)));
        assert!(!r.awaits_sample());

        // A measurement that began before the change ended says nothing about "after".
        let early = Instant::now();
        std::thread::sleep(Duration::from_millis(2));
        r.unloaded("a", 600, r.change());
        r.sampled(early, memory(700));
        assert!(r.awaits_sample());
        assert!(r.json()[0]["events"][1]["after"].is_null());

        r.sampled(Instant::now(), memory(120));
        r.sampled(Instant::now(), memory(500));
        let unloaded = &r.json()[0]["events"][1];
        assert_eq!((unloaded["before"]["device_bytes"].as_u64(), unloaded["after"]["device_bytes"].as_u64()), (Some(700), Some(120)));
        assert!(!r.awaits_sample());
    }

    #[test]
    fn runs_are_counted_while_and_after_they_run() {
        let r = Registry::new();
        load(&r, "a", 1, 0);
        assert!(r.json()[0]["last_used_ms"].is_null());
        r.start("a");
        r.start("a");
        r.end("a");
        let v = &r.json()[0];
        assert_eq!((v["running"].as_u64(), v["runs"].as_u64()), (Some(1), Some(2)));
        assert!(v["last_used_ms"].is_u64());
    }

    #[test]
    fn changes_are_kept_for_a_day() {
        let r = Registry::new();
        load(&r, "a", 1, 0);
        r.unloaded("a", 1, r.change());
        let (since, loaded) = {
            let mut state = r.state();
            let e = &mut state.models[0];
            let after = |e: &Entry, s: u64| e.events[1].at + KEPT - Duration::from_secs(s);
            let (young, old) = (after(e, 1), after(e, 0));
            e.forget(young);
            assert!(e.events.iter().any(|x| x.kind == "unloaded"));
            e.forget(old);
            assert!(e.events.is_empty());
            (e.since_ms, e.loaded_ms)
        };
        let v = &r.json()[0];
        assert_eq!(v["state"], "system_ram");
        assert_eq!((v["since_ms"].as_u64(), v["loaded_ms"].as_u64()), (Some(since), Some(loaded)));
        assert!(loaded > 0 && since >= loaded);
    }

    /// What a model's thread pays per request, with full histories and status requests running.
    /// `cargo test --release -p velox-serve report_cost -- --ignored --nocapture`
    #[test]
    #[ignore = "a measurement"]
    fn report_cost() {
        let r = std::sync::Arc::new(Registry::new());
        for m in 0..10 {
            let id = m.to_string();
            load(&r, &id, 1, 0);
            (0..MOST).for_each(|_| r.unloaded(&id, 1, r.change()));
        }
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let reader = {
            let (r, stop) = (r.clone(), stop.clone());
            std::thread::spawn(move || {
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    std::hint::black_box(r.json());
                }
            })
        };
        let mut took: Vec<Duration> = (0..200_000)
            .map(|_| {
                let t = Instant::now();
                r.start("9");
                r.end("9");
                t.elapsed()
            })
            .collect();
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        reader.join().unwrap();
        took.sort();
        let at = |q: f64| took[((took.len() - 1) as f64 * q) as usize];
        println!("start + end: p50 {:?}, p99 {:?}, p99.9 {:?}, max {:?}", at(0.5), at(0.99), at(0.999), at(1.0));
    }

    #[test]
    fn histories_are_bounded_and_unknown_models_ignored() {
        let r = Registry::new();
        r.unloaded("nobody", 1, r.change());
        assert!(r.json().is_empty());
        load(&r, "a", 1, 0);
        for _ in 0..MOST {
            r.unloaded("a", 1, r.change());
            r.reloaded("a", 1, r.change());
        }
        let v = &r.json()[0];
        let events = v["events"].as_array().unwrap();
        assert_eq!(events.len(), MOST);
        assert_eq!(events[MOST - 1]["event"], "reloaded");
    }
}
