// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Client of an external KV manager behind vLLM's KV-connector contract.
//!
//! One connection per attention-DP rank carries newline-delimited JSON. The
//! scheduler registers prompts, looks up external hits and leaves one step
//! per pass; the pass driver performs the step's loads before the modeled
//! forward and its saves after it.
//!
//! The client owns the call order: a pass may leave a step, `start_load`
//! sends it and `wait_for_save` ends it before the next pass. Any other
//! order, like any failed call, is an error that every later call returns.

use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail, ensure};
use rustc_hash::FxHashSet;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

const PROTOCOL_VERSION: u32 = 1;
const WORKER_ERROR: &str = "worker error";

/// Connection to the external KV manager's connector worker.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KvConnectorConfig {
    /// Unix socket path. `{worker}` and `{dp_rank}` are replaced with the
    /// rank's identity; every rank needs its own socket.
    pub endpoint: String,
    /// Limit for one reply, which for a step covers all of its loads or saves.
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
}

const fn default_timeout_ms() -> u64 {
    30_000
}

impl KvConnectorConfig {
    pub(crate) fn validate(&self) -> Result<()> {
        ensure!(
            !self.endpoint.is_empty(),
            "kv_connector.endpoint must be nonempty"
        );
        ensure!(
            self.timeout_ms > 0,
            "kv_connector.timeout_ms must be positive"
        );
        Ok(())
    }
}

/// A request admitted or resumed in this pass. `local + external` tokens are
/// computed before the pass and `scheduled` are computed by it.
#[derive(Debug, PartialEq, Eq, Serialize)]
pub(crate) struct AdmittedStep {
    pub id: Uuid,
    pub local: usize,
    pub external: usize,
    pub scheduled: usize,
}

/// A prefill continued by this pass, after `computed` tokens.
#[derive(Debug, PartialEq, Eq, Serialize)]
pub(crate) struct RunningStep {
    pub id: Uuid,
    pub computed: usize,
    pub scheduled: usize,
}

#[derive(Debug, Default, Serialize)]
struct Step {
    new: Vec<AdmittedStep>,
    resumed: Vec<AdmittedStep>,
    running: Vec<RunningStep>,
    finished: Vec<Uuid>,
}

/// Where the connection is in a pass's `set_step`, `start_load`,
/// `wait_for_save` sequence.
enum Phase {
    Idle,
    StepPending(Step),
    Loaded,
}

#[derive(Serialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum Message<'a> {
    Hello {
        v: u32,
        dp_rank: u32,
        block_size: usize,
    },
    Request {
        id: Uuid,
        tokens: &'a [u32],
    },
    Lookup {
        id: Uuid,
        local: usize,
        len: usize,
    },
    StartLoad {
        step: &'a Step,
    },
    WaitForSave,
    Close {
        finished: &'a [Uuid],
        /// The run's first failure, so that the worker reports a failed run.
        #[serde(skip_serializing_if = "Option::is_none")]
        error: Option<&'a str>,
    },
}

#[derive(Deserialize)]
struct Reply {
    error: Option<String>,
    external: Option<usize>,
    /// The worker's protocol version, in its reply to `hello`.
    v: Option<u32>,
}

struct Connection {
    stream: BufReader<UnixStream>,
    buffer: Vec<u8>,
    phase: Phase,
    finished: Vec<Uuid>,
    /// Unfinished requests the worker has seen in a step. Admitting one of
    /// them again resumes it; any other admission is new to the worker.
    told: FxHashSet<Uuid>,
    /// The first failure. Every later call returns it: after a lost message
    /// the worker's state no longer matches the scheduler's.
    error: Option<String>,
}

impl Connection {
    fn check(&self) -> Result<()> {
        match &self.error {
            Some(error) => bail!("kv_connector: {error}"),
            None => Ok(()),
        }
    }

    fn fail(&mut self, error: impl std::fmt::Display) -> anyhow::Error {
        let error = self.error.get_or_insert_with(|| error.to_string());
        anyhow!("kv_connector: {error}")
    }

    fn send(&mut self, message: &Message) -> Result<()> {
        self.check()?;
        self.write(message).map_err(|error| self.fail(error))
    }

    fn write(&mut self, message: &Message) -> Result<(), String> {
        self.buffer.clear();
        serde_json::to_writer(&mut self.buffer, message).expect("protocol messages serialize");
        self.buffer.push(b'\n');
        let Err(error) = self.stream.get_mut().write_all(&self.buffer) else {
            return Ok(());
        };
        // A worker that fails on a message without a reply writes its reason
        // and closes, which is what breaks this write.
        Err(match self.read() {
            Err(reason) if reason.starts_with(WORKER_ERROR) => reason,
            _ => format!("send failed: {error}"),
        })
    }

    fn read(&mut self) -> Result<Reply, String> {
        self.buffer.clear();
        match self.stream.read_until(b'\n', &mut self.buffer) {
            Ok(0) => Err("worker closed the connection".to_string()),
            Ok(_) => match serde_json::from_slice::<Reply>(&self.buffer) {
                Ok(Reply {
                    error: Some(error), ..
                }) => Err(format!("{WORKER_ERROR}: {error}")),
                Ok(reply) => Ok(reply),
                Err(error) => Err(format!("malformed reply: {error}")),
            },
            Err(error) => Err(format!("no reply: {error}")),
        }
    }

    fn call(&mut self, message: &Message) -> Result<Reply> {
        self.send(message)?;
        self.read().map_err(|error| self.fail(error))
    }
}

/// One rank's connection to the connector worker.
pub struct KvConnector(Mutex<Connection>);

impl KvConnector {
    /// Connect one rank to its own endpoint and announce its geometry.
    pub(crate) fn connect(
        config: &KvConnectorConfig,
        worker: u64,
        dp_rank: u32,
        block_size: usize,
    ) -> Result<Arc<Self>> {
        let endpoint = config
            .endpoint
            .replace("{worker}", &worker.to_string())
            .replace("{dp_rank}", &dp_rank.to_string());
        Self::open(
            UnixStream::connect(&endpoint)
                .with_context(|| format!("connecting kv_connector endpoint {endpoint}"))?,
            config.timeout_ms,
            dp_rank,
            block_size,
        )
        .with_context(|| format!("kv_connector endpoint {endpoint}"))
    }

    fn open(
        stream: UnixStream,
        timeout_ms: u64,
        dp_rank: u32,
        block_size: usize,
    ) -> Result<Arc<Self>> {
        let timeout = Some(Duration::from_millis(timeout_ms));
        stream.set_read_timeout(timeout)?;
        stream.set_write_timeout(timeout)?;
        let mut connection = Connection {
            stream: BufReader::new(stream),
            buffer: Vec::new(),
            phase: Phase::Idle,
            finished: Vec::new(),
            told: FxHashSet::default(),
            error: None,
        };
        let hello = connection.call(&Message::Hello {
            v: PROTOCOL_VERSION,
            dp_rank,
            block_size,
        })?;
        ensure!(
            hello.v == Some(PROTOCOL_VERSION),
            "kv_connector: the worker speaks protocol version {}, this engine {PROTOCOL_VERSION}",
            hello.v.map_or("none".to_string(), |v| v.to_string()),
        );
        Ok(Arc::new(Self(Mutex::new(connection))))
    }

    fn connection(&self) -> MutexGuard<'_, Connection> {
        self.0.lock().unwrap()
    }

    /// Whether the pass left a step. Reads no socket, so a driver can skip
    /// its blocking calls on a pass without one; fails after any failure.
    pub fn has_step(&self) -> Result<bool> {
        let connection = self.connection();
        connection.check()?;
        Ok(matches!(connection.phase, Phase::StepPending(_)))
    }

    /// Send the pass's step and wait until every load has finished. Returns
    /// `false` when the pass left no step. Call once per pass, before the
    /// modeled forward.
    pub fn start_load(&self) -> Result<bool> {
        let mut connection = self.connection();
        connection.check()?;
        match std::mem::replace(&mut connection.phase, Phase::Loaded) {
            Phase::Idle => {
                connection.phase = Phase::Idle;
                Ok(false)
            }
            Phase::StepPending(step) => {
                connection.call(&Message::StartLoad { step: &step })?;
                Ok(true)
            }
            Phase::Loaded => Err(connection.fail("start_load twice for one step")),
        }
    }

    /// Wait until every save of the started step has finished. Call after the
    /// modeled forward, only when [`Self::start_load`] returned `true`.
    pub fn wait_for_save(&self) -> Result<()> {
        let mut connection = self.connection();
        connection.check()?;
        if !matches!(connection.phase, Phase::Loaded) {
            return Err(connection.fail("wait_for_save without a load"));
        }
        connection.call(&Message::WaitForSave)?;
        connection.phase = Phase::Idle;
        Ok(())
    }

    /// Report the remaining finished requests and end the session. A step
    /// that was not loaded and saved is an error. After any failure the
    /// worker is still sent `close`, with the failure, and the failure is
    /// returned.
    pub fn close(&self) -> Result<()> {
        let mut connection = self.connection();
        if connection.error.is_none() && !matches!(connection.phase, Phase::Idle) {
            connection.fail("close with an unconsumed step");
        }
        let finished = std::mem::take(&mut connection.finished);
        let error = connection.error.clone();
        let message = Message::Close {
            finished: &finished,
            error: error.as_deref(),
        };
        let told = connection.write(&message).and_then(|()| connection.read());
        connection.check()?;
        told.map(drop).map_err(|error| connection.fail(error))
    }

    /// Give the worker a request's prompt before its first lookup.
    pub(crate) fn register(&self, id: Uuid, tokens: &[u32]) {
        // A failure stays in the connection and fails the next lookup.
        let _ = self.connection().send(&Message::Request { id, tokens });
    }

    /// Tokens the external manager can load after `local` of the request's
    /// `len` known tokens.
    pub(crate) fn lookup(&self, id: Uuid, local: usize, len: usize) -> Result<usize> {
        let mut connection = self.connection();
        match connection
            .call(&Message::Lookup { id, local, len })?
            .external
        {
            Some(external) => Ok(external),
            None => Err(connection.fail("lookup reply has no external token count")),
        }
    }

    /// End a pass's scheduling: leave its step for [`Self::start_load`], or
    /// none when it admitted nothing and continued no prefill. Fails when the
    /// previous step was not loaded and saved. An admitted request is resumed
    /// when the worker saw it in an earlier step and new otherwise. The step
    /// carries the requests finished before the pass, so call this before the
    /// pass's own completions are reported: their saves belong to this step.
    pub(crate) fn set_step(
        &self,
        admitted: Vec<AdmittedStep>,
        running: Vec<RunningStep>,
    ) -> Result<bool> {
        let mut connection = self.connection();
        connection.check()?;
        match connection.phase {
            Phase::Idle => {}
            Phase::StepPending(_) => {
                return Err(connection.fail("set_step while the previous step is pending"));
            }
            Phase::Loaded => {
                return Err(
                    connection.fail("set_step while the previous step is loaded and not saved")
                );
            }
        }
        if admitted.is_empty() && running.is_empty() {
            return Ok(false);
        }
        let mut step = Step {
            running,
            finished: std::mem::take(&mut connection.finished),
            ..Step::default()
        };
        for admitted in admitted {
            if connection.told.insert(admitted.id) {
                step.new.push(admitted);
            } else {
                step.resumed.push(admitted);
            }
        }
        connection.phase = Phase::StepPending(step);
        Ok(true)
    }

    /// Queue a finished, cancelled or rejected request for the next step.
    pub(crate) fn finished(&self, id: Uuid) {
        let mut connection = self.connection();
        connection.told.remove(&id);
        connection.finished.push(id);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::thread::JoinHandle;

    use serde_json::{Value, json};

    use super::*;

    /// A connector whose peer answers each message that expects a reply with
    /// `reply(message)`, and returns every message it received at EOF. Like
    /// the worker, it reports an error for any message and then leaves.
    pub(crate) fn scripted(
        timeout_ms: u64,
        mut reply: impl FnMut(&Value) -> Option<Value> + Send + 'static,
    ) -> (Result<Arc<KvConnector>>, JoinHandle<Vec<Value>>) {
        let (client, server) = UnixStream::pair().unwrap();
        let worker = std::thread::spawn(move || {
            let mut writer = server.try_clone().unwrap();
            let mut received = Vec::new();
            for line in BufReader::new(server).lines() {
                let Ok(line) = line else { break };
                let message: Value = serde_json::from_str(&line).unwrap();
                let answer = reply(&message);
                let failed = answer
                    .as_ref()
                    .is_some_and(|answer| answer["error"].is_string());
                let expects_reply = message["op"] != "request";
                received.push(message);
                match answer {
                    // The client may have given up on this reply and left.
                    Some(answer) if expects_reply || failed => {
                        if writeln!(writer, "{answer}").is_err() || failed {
                            break;
                        }
                    }
                    Some(_) => {}
                    None => break,
                }
            }
            received
        });
        (KvConnector::open(client, timeout_ms, 1, 4), worker)
    }

    /// A worker that reports `external(id)` loadable tokens for every lookup.
    pub(crate) fn worker(
        mut external: impl FnMut(&Value) -> usize + Send + 'static,
    ) -> (Arc<KvConnector>, JoinHandle<Vec<Value>>) {
        let (connector, worker) = scripted(30_000, move |message| {
            Some(if message["op"] == "lookup" {
                json!({"external": external(message)})
            } else {
                json!({"ok": true, "v": PROTOCOL_VERSION})
            })
        });
        (connector.unwrap(), worker)
    }

    #[test]
    fn the_first_failure_fails_the_lookup_and_every_later_call() {
        type Script = fn(&Value) -> Option<Value>;
        const OK: fn() -> Value = || json!({"ok": true, "v": PROTOCOL_VERSION});
        let cases: [(&str, Script); 4] = [
            ("worker error: no such request", |message| {
                Some(if message["op"] == "lookup" {
                    json!({"error": "no such request"})
                } else {
                    OK()
                })
            }),
            // Reported for a message without a reply: the worker has left
            // before the lookup, whose write fails.
            ("worker error: bad prompt", |message| {
                Some(if message["op"] == "request" {
                    json!({"error": "bad prompt"})
                } else {
                    OK()
                })
            }),
            ("no external token count", |_| Some(OK())),
            ("worker closed the connection", |message| {
                (message["op"] != "lookup").then(OK)
            }),
        ];
        for (expected, script) in cases {
            let (connector, peer) = scripted(30_000, script);
            let connector = connector.unwrap();
            connector.register(Uuid::from_u128(1), &[7; 8]);
            while expected.ends_with("bad prompt") && !peer.is_finished() {
                std::thread::yield_now();
            }
            for result in [
                connector.lookup(Uuid::from_u128(1), 0, 8).map(drop),
                connector.set_step(Vec::new(), Vec::new()).map(drop),
                connector.has_step().map(drop),
                connector.start_load().map(drop),
                connector.wait_for_save(),
                connector.close(),
            ] {
                let error = result.unwrap_err().to_string();
                assert!(error.contains(expected), "{expected:?} not in {error:?}");
            }
            drop(connector);
            // Only `close` follows the failure on the wire, where the worker
            // still reads: hello, request, lookup, close.
            let received = peer.join().unwrap();
            let ops: Vec<_> = received[3.min(received.len())..]
                .iter()
                .map(|message| message["op"].as_str().unwrap())
                .collect();
            assert!(ops.is_empty() || ops == ["close"], "{expected}: {ops:?}");
        }

        // A hello the worker rejects, and a worker of another version.
        for (reply, expected) in [
            (json!({"error": "version 1 only"}), "version 1 only"),
            (json!({"ok": true, "v": 2}), "protocol version 2"),
        ] {
            let (rejected, _) = scripted(30_000, move |_| Some(reply.clone()));
            let error = format!("{:#}", rejected.err().unwrap());
            assert!(error.contains(expected), "{error}");
        }
    }

    /// One new admission of request 1.
    fn admitted() -> Vec<AdmittedStep> {
        let (id, local, external, scheduled) = (Uuid::from_u128(1), 0, 0, 4);
        vec![AdmittedStep {
            id,
            local,
            external,
            scheduled,
        }]
    }

    #[test]
    fn a_call_out_of_order_fails_the_run_and_close_still_reaches_the_worker() {
        type Calls = fn(&KvConnector, Vec<AdmittedStep>) -> Result<()>;
        let cases: [(&str, Calls); 5] = [
            ("set_step while the previous step is pending", |c, step| {
                c.set_step(step, Vec::new()).map(drop)
            }),
            (
                "set_step while the previous step is loaded and not saved",
                |c, step| {
                    c.start_load()?;
                    c.set_step(step, Vec::new()).map(drop)
                },
            ),
            ("start_load twice for one step", |c, _| {
                c.start_load()?;
                c.start_load().map(drop)
            }),
            ("wait_for_save without a load", |c, _| c.wait_for_save()),
            ("close with an unconsumed step", |c, _| c.close()),
        ];
        for (expected, calls) in cases {
            let (connector, peer) = worker(|_| 0);
            connector.set_step(admitted(), Vec::new()).unwrap();
            // The failure is returned by the call, by a later call, and by
            // `close`, which the worker still receives.
            for result in [
                calls(&connector, admitted()),
                connector.has_step().map(drop),
                connector.close(),
            ] {
                let error = result.unwrap_err().to_string();
                assert!(error.contains(expected), "{expected:?} not in {error:?}");
            }
            drop(connector);
            let received = peer.join().unwrap();
            let close = received.last().unwrap();
            assert_eq!(
                (&close["op"], &close["error"]),
                (&json!("close"), &json!(expected))
            );
        }
    }

    #[test]
    fn an_admission_is_resumed_until_the_request_finishes() {
        let (connector, peer) = worker(|_| 0);
        let id = Uuid::from_u128(1);
        // Admitted, admitted again, finished, admitted under the same ID.
        for finished in [false, false, true] {
            if finished {
                connector.finished(id);
            }
            connector.set_step(admitted(), Vec::new()).unwrap();
            connector.start_load().unwrap();
            connector.wait_for_save().unwrap();
        }
        drop(connector);
        let counts: Vec<_> = peer
            .join()
            .unwrap()
            .iter()
            .filter(|message| message["op"] == "start_load")
            .map(|message| {
                let count = |name| message["step"][name].as_array().unwrap().len();
                (count("new"), count("resumed"))
            })
            .collect();
        assert_eq!(counts, [(1, 0), (0, 1), (1, 0)]);
    }
}
