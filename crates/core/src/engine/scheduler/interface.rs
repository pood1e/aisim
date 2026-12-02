// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Copyright contributors to the vLLM project.
// The first group of `Scheduler` methods adapts and modifies the names and
// call order of vLLM v0.34.0 (62d4bc3c7e33b1b6c906e233e6af2d3506c482ca),
// vllm/v1/core/sched/interface.py; see THIRD_PARTY_NOTICES.md.

//! The scheduler interface one rank's engine loop drives.
//!
//! The first group of methods follows vLLM's `SchedulerInterface`
//! (`vllm/v1/core/sched/interface.py`, v0.34.0) in name and call order. The
//! second group exists because a simulated scheduler has no wall clock and no
//! worker threads, and because P/D handoff is commanded from outside the
//! rank. Every method of that group but [`Scheduler::resolve_pass`] and
//! [`Scheduler::is_drained`] has a default, so a scheduler that needs none of
//! the rest implements eight methods.
//! Tiers and observers that the replay shares between ranks are wired into a
//! scheduler when it is built, not through this interface.

use uuid::Uuid;

use super::{
    EnginePassResult, MockerMetrics, SchedulerCommand, SchedulerCommandEffects,
    SchedulerLifecycleEvent,
};
use crate::engine::common::protocols::DirectRequest;
use crate::engine::{HandoffId, HostCacheMetrics, IterationMs, KvEvent, RankWork};

/// The P/D handoff commands of [`SchedulerCommand`].
#[derive(Debug)]
pub(crate) enum HandoffCommand {
    SubmitPrefill {
        handoff_id: HandoffId,
        request: DirectRequest,
    },
    ReleaseSource {
        handoff_id: HandoffId,
    },
    CancelSource {
        handoff_id: HandoffId,
    },
    ReserveDestination {
        handoff_id: HandoffId,
        request: DirectRequest,
    },
    ActivateDestination {
        handoff_id: HandoffId,
    },
    CancelDestination {
        handoff_id: HandoffId,
    },
}

impl From<HandoffCommand> for SchedulerCommand {
    fn from(command: HandoffCommand) -> Self {
        match command {
            HandoffCommand::SubmitPrefill {
                handoff_id,
                request,
            } => Self::SubmitHandoffPrefill {
                handoff_id,
                request,
            },
            HandoffCommand::ReleaseSource { handoff_id } => Self::ReleaseSource { handoff_id },
            HandoffCommand::CancelSource { handoff_id } => Self::CancelSource { handoff_id },
            HandoffCommand::ReserveDestination {
                handoff_id,
                request,
            } => Self::ReserveDestination {
                handoff_id,
                request,
            },
            HandoffCommand::ActivateDestination { handoff_id } => {
                Self::ActivateDestination { handoff_id }
            }
            HandoffCommand::CancelDestination { handoff_id } => {
                Self::CancelDestination { handoff_id }
            }
        }
    }
}

/// One rank's scheduler: its request queues and the KV cache it allocates
/// from, with whatever lower tiers it connects.
///
/// The rank's engine loop calls, per pass: [`Self::has_requests`], then
/// [`Self::schedule`] and [`Self::resolve_pass`] at the instant the pass
/// starts, then [`Self::update_from_output`] when its forward ends.
pub(crate) trait Scheduler: Send + Sync {
    // ---- vLLM `SchedulerInterface` ----

    /// vLLM `add_request`. Returns `Submitted` with the request's ID and must
    /// leave the scheduler unchanged on error. `allow_immediate_admission` is
    /// false while a pass of the rank's group is in flight.
    fn add_request(
        &mut self,
        request: DirectRequest,
        allow_immediate_admission: bool,
        now_ms: Option<f64>,
    ) -> anyhow::Result<SchedulerCommandEffects>;

    /// vLLM `finish_requests` for one client abort. Returns `Noop` for an
    /// unknown request and lists a removed one in `retired_requests`. One ID
    /// per call keeps the command error-atomic.
    fn finish_request(
        &mut self,
        request_id: Uuid,
        allow_immediate_admission: bool,
        now_ms: Option<f64>,
    ) -> anyhow::Result<SchedulerCommandEffects>;

    /// vLLM `has_requests`, in the role it has in the engine loop: whether to
    /// take a step now. Where vLLM spins on requests that wait for a
    /// transfer, a scheduler that knows when the transfer ends returns false
    /// and reports that time through [`Self::next_internal_deadline_ms`].
    fn has_requests(&self) -> bool;

    /// vLLM `schedule`: commit one pass at `now_ms` and return its model
    /// work. Idle work leaves the pass to the scheduler's own pricing.
    /// `throttle_prefills` asks an attention-DP rank to defer new prefills to
    /// the group's next cadence step; see [`throttles_prefills`].
    fn schedule(&mut self, now_ms: f64, throttle_prefills: bool) -> anyhow::Result<RankWork>;

    /// vLLM `update_from_output`: the forward the latest pass launched ended
    /// at `now_ms`, so release what the pass finished and settle the
    /// transfers that completed meanwhile. `now_ms` is the end of the slowest
    /// rank of the attention-DP group, and a rank that scheduled nothing in
    /// the group's pass is called too. The pass's outputs left earlier,
    /// through [`Self::resolve_pass`].
    fn update_from_output(&mut self, now_ms: f64);

    /// vLLM `make_stats`.
    fn make_stats(&self) -> MockerMetrics;

    // ---- simulation ----

    /// The second half of [`Self::schedule`], called once after it at the
    /// same instant: a simulated forward returns only its duration, which is
    /// known before the forward ends, but only once every rank of the group
    /// has scheduled. `iteration` is the group's shared price; `None` asks
    /// the scheduler for its own. The result carries the pass's outputs; its
    /// `end_ms` must be finite and not before the pass's `now_ms`.
    fn resolve_pass(&mut self, iteration: Option<&IterationMs>)
    -> anyhow::Result<EnginePassResult>;

    /// Whether the scheduler owns no request, hold or transfer. Not the
    /// negation of [`Self::has_requests`]: a request that waits for a
    /// transfer is neither schedulable nor drained.
    fn is_drained(&self) -> bool;

    /// Whether the only way forward is a command from outside the rank.
    fn waiting_for_external_command(&self) -> bool {
        false
    }

    /// The earliest time [`Self::process_internal_work`] has work, such as a
    /// transfer's end.
    fn next_internal_deadline_ms(&self) -> Option<f64> {
        None
    }

    /// Advance transfers to `now_ms`, between passes.
    fn process_internal_work(&mut self, _now_ms: f64) {}

    /// KV events buffered since the last call.
    fn drain_kv_events(&self) -> Vec<KvEvent> {
        Vec::new()
    }

    // ---- P/D handoff ----

    /// Hold, release, reserve or activate KV for a handoff the replay
    /// coordinates between a prefill rank and a decode rank. Error-atomic,
    /// like [`Self::add_request`].
    fn apply_handoff_command(
        &mut self,
        _command: HandoffCommand,
        _allow_immediate_admission: bool,
        _now_ms: Option<f64>,
    ) -> anyhow::Result<SchedulerCommandEffects> {
        anyhow::bail!("this scheduler does not support KV handoff commands")
    }

    /// Reserve the destinations that waited for capacity.
    fn retry_pending_destinations(&mut self) -> Vec<SchedulerLifecycleEvent> {
        Vec::new()
    }

    // ---- telemetry ----

    /// The rank's own G2, when it has one.
    fn per_rank_host_cache_metrics(&self) -> Option<HostCacheMetrics> {
        None
    }
}

/// vLLM's DP prefill balancing: whether step `wave_step` of an attention-DP
/// group's wave is off the prefill cadence, so its ranks defer new prefills.
pub(crate) fn throttles_prefills(
    wave_step: u64,
    dp_size: u32,
    prefill_schedule_interval: usize,
) -> bool {
    let interval =
        u64::try_from(prefill_schedule_interval).expect("prefill schedule interval fits in u64");
    dp_size > 1 && !wave_step.is_multiple_of(interval)
}

/// Route one scheduler command to the method of `scheduler` that owns it.
pub(crate) fn apply_command<S: Scheduler + ?Sized>(
    scheduler: &mut S,
    command: SchedulerCommand,
    allow_immediate_admission: bool,
    now_ms: Option<f64>,
) -> anyhow::Result<SchedulerCommandEffects> {
    let handoff = match command {
        SchedulerCommand::Submit(request) => {
            return scheduler.add_request(request, allow_immediate_admission, now_ms);
        }
        SchedulerCommand::CancelRequest { request_id } => {
            return scheduler.finish_request(request_id, allow_immediate_admission, now_ms);
        }
        SchedulerCommand::SubmitHandoffPrefill {
            handoff_id,
            request,
        } => HandoffCommand::SubmitPrefill {
            handoff_id,
            request,
        },
        SchedulerCommand::ReleaseSource { handoff_id } => {
            HandoffCommand::ReleaseSource { handoff_id }
        }
        SchedulerCommand::CancelSource { handoff_id } => {
            HandoffCommand::CancelSource { handoff_id }
        }
        SchedulerCommand::ReserveDestination {
            handoff_id,
            request,
        } => HandoffCommand::ReserveDestination {
            handoff_id,
            request,
        },
        SchedulerCommand::ActivateDestination { handoff_id } => {
            HandoffCommand::ActivateDestination { handoff_id }
        }
        SchedulerCommand::CancelDestination { handoff_id } => {
            HandoffCommand::CancelDestination { handoff_id }
        }
    };
    scheduler.apply_handoff_command(handoff, allow_immediate_admission, now_ms)
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::time::Duration;

    use super::*;
    use crate::engine::common::protocols::OutputSignal;
    use crate::engine::generalized::{CommandContext, RankEngine, SameTimestampRetry};
    use crate::engine::scheduler::{
        ForwardTime, KvEventVisibility, SchedulerCommandResult, SchedulerRank,
    };
    use crate::engine::{Backend, Command, CommandResult, EngineConfig, Request};

    /// One request at a time, one token per 1 ms pass, no KV cache.
    #[derive(Default)]
    struct Fifo {
        queue: VecDeque<(Uuid, usize)>,
        scheduled_at_ms: Option<f64>,
    }

    impl Scheduler for Fifo {
        fn add_request(
            &mut self,
            request: DirectRequest,
            _allow_immediate_admission: bool,
            _now_ms: Option<f64>,
        ) -> anyhow::Result<SchedulerCommandEffects> {
            let uuid = request.uuid.unwrap_or_else(Uuid::new_v4);
            self.queue
                .push_back((uuid, request.effective_max_output_tokens()));
            Ok(SchedulerCommandEffects::new(
                SchedulerCommandResult::Submitted(uuid),
            ))
        }

        fn finish_request(
            &mut self,
            request_id: Uuid,
            _allow_immediate_admission: bool,
            _now_ms: Option<f64>,
        ) -> anyhow::Result<SchedulerCommandEffects> {
            let before = self.queue.len();
            self.queue.retain(|(uuid, _)| *uuid != request_id);
            Ok(if self.queue.len() == before {
                SchedulerCommandEffects::new(SchedulerCommandResult::Noop)
            } else {
                SchedulerCommandEffects::new(SchedulerCommandResult::Applied).retire(request_id)
            })
        }

        fn has_requests(&self) -> bool {
            !self.queue.is_empty()
        }

        fn schedule(&mut self, now_ms: f64, _throttle_prefills: bool) -> anyhow::Result<RankWork> {
            self.scheduled_at_ms = Some(now_ms);
            Ok(RankWork::idle(0))
        }

        fn update_from_output(&mut self, _now_ms: f64) {}

        fn resolve_pass(
            &mut self,
            iteration: Option<&IterationMs>,
        ) -> anyhow::Result<EnginePassResult> {
            anyhow::ensure!(iteration.is_none(), "idle work is priced by the scheduler");
            let now_ms = self.scheduled_at_ms.take().expect("pass was scheduled");
            let (uuid, remaining) = self.queue.front_mut().expect("pass has a request");
            let uuid = *uuid;
            *remaining -= 1;
            let completed = *remaining == 0;
            if completed {
                self.queue.pop_front();
            }
            let forward_time = ForwardTime {
                prefill: Duration::ZERO,
                decode: Duration::from_millis(1),
            };
            Ok(EnginePassResult {
                forward_time,
                committed_requests: vec![uuid],
                end_ms: forward_time.end_ms(now_ms),
                end_without_selection_ms: None,
                same_timestamp_retry: SameTimestampRetry::NotApplicable,
                completed_requests: usize::from(completed),
                output_signals: vec![OutputSignal {
                    uuid,
                    token_id: Some(0),
                    completed,
                    rejected: false,
                    handoff_delay_ms: None,
                    cached_tokens: None,
                }],
                admissions: Vec::new(),
                g1_prefix_cache_lookup: None,
                pressure_events: Vec::new(),
                lifecycle_events: Vec::new(),
                mocker_metrics: self.make_stats(),
                kv_event_visibility: KvEventVisibility::PassEnd,
                kv_events: Vec::new(),
                fpm: None,
                decode_acceptance: Default::default(),
                previous_returned_ms: None,
            })
        }

        fn make_stats(&self) -> MockerMetrics {
            MockerMetrics {
                running_requests: self.queue.len().min(1) as u64,
                waiting_requests: self.queue.len().saturating_sub(1) as u64,
                ..MockerMetrics::default()
            }
        }

        fn is_drained(&self) -> bool {
            self.queue.is_empty()
        }
    }

    fn request(id: u128, output_tokens: usize) -> Request {
        serde_json::from_value(serde_json::json!({
            "request_id": Uuid::from_u128(id),
            "tokens": [1, 2, 3, 4],
            "max_output_tokens": output_tokens,
        }))
        .unwrap()
    }

    #[test]
    fn a_scheduler_with_only_the_required_methods_runs_behind_a_rank() {
        let config = EngineConfig::for_backend(Backend::Vllm);
        let mut rank = SchedulerRank::with_scheduler(Box::<Fifo>::default(), &config).unwrap();
        let context = |now_ms| CommandContext {
            now_ms,
            pass_in_flight: false,
        };
        for (id, output_tokens) in [(1, 3), (2, 5), (3, 2)] {
            let effects = rank
                .apply_command_effects(
                    Command::Submit(request(id, output_tokens)),
                    context(0.0),
                    None,
                )
                .unwrap();
            assert_eq!(
                effects.result,
                CommandResult::Submitted(Uuid::from_u128(id))
            );
        }
        let cancel = Command::CancelRequest {
            request_id: Uuid::from_u128(2),
            discard_pending_output: false,
        };
        let effects = rank
            .apply_command_effects(cancel, context(0.0), None)
            .unwrap();
        assert_eq!(effects.result, CommandResult::Applied);
        let handoff = Command::ReleaseSource {
            handoff_id: Uuid::from_u128(9).into(),
        };
        assert!(
            rank.apply_command_effects(handoff, context(0.0), None)
                .is_err()
        );

        let mut now_ms = 0.0;
        let mut outputs = Vec::new();
        while rank.is_ready() {
            let pass = rank.execute_pass(now_ms).unwrap();
            let effects = rank.complete_pass(pass.pending, pass.end_ms).unwrap();
            outputs.extend(
                effects
                    .outputs
                    .into_iter()
                    .map(|output| (output.request_id.as_u128(), output.completed)),
            );
            now_ms = pass.end_ms;
        }
        assert!(rank.is_drained());
        assert_eq!(now_ms, 5.0);
        assert_eq!(
            outputs,
            [(1, false), (1, false), (1, true), (3, false), (3, true)]
        );
    }
}
