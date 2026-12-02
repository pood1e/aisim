// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A scheduler written against the public interface runs a replay.

use std::collections::VecDeque;

use aisim_core::engine::{
    AdmissionEvent, EngineConfig, EnginePassResult, IterationMs, MockerMetrics, OutputSignal,
    RankWork, Scheduler, SchedulerCommandEffects, SchedulerCommandResult, SchedulerRequest,
    TimingModelConfig,
};
use aisim_core::replay::{
    ProviderSpec, ReplayAdapters, ReplayEngineConfig, ReplayEngineFactory, ReplayRequest,
    ReplaySpec, ReplayTopology, Replayer, WorkerPoolSpec,
};
use uuid::Uuid;

/// One request at a time, one token per 1 ms pass, no KV cache.
#[derive(Default)]
struct Fifo {
    dp_rank: u32,
    /// Each request's ID, remaining output tokens and whether it was admitted.
    queue: VecDeque<(Uuid, usize, bool)>,
    scheduled_at_ms: Option<f64>,
}

impl Scheduler for Fifo {
    fn add_request(
        &mut self,
        request: SchedulerRequest,
        _allow_immediate_admission: bool,
        _now_ms: Option<f64>,
    ) -> anyhow::Result<SchedulerCommandEffects> {
        let uuid = request.uuid.unwrap_or_else(Uuid::new_v4);
        self.queue
            .push_back((uuid, request.effective_max_output_tokens(), false));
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
        self.queue.retain(|(uuid, ..)| *uuid != request_id);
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
        Ok(RankWork::idle(self.dp_rank))
    }

    fn update_from_output(&mut self, _now_ms: f64) {}

    fn make_stats(&self) -> MockerMetrics {
        MockerMetrics {
            running_requests: self.queue.len().min(1) as u64,
            waiting_requests: self.queue.len().saturating_sub(1) as u64,
            ..MockerMetrics::default()
        }
    }

    fn resolve_pass(
        &mut self,
        iteration: Option<&IterationMs>,
    ) -> anyhow::Result<EnginePassResult> {
        anyhow::ensure!(iteration.is_none(), "idle work is priced by the scheduler");
        let now_ms = self.scheduled_at_ms.take().expect("pass was scheduled");
        let (uuid, remaining, admitted) = self.queue.front_mut().expect("pass has a request");
        let uuid = *uuid;
        let newly_admitted = !std::mem::replace(admitted, true);
        *remaining -= 1;
        let completed = *remaining == 0;
        if completed {
            self.queue.pop_front();
        }
        let mut pass = EnginePassResult::new(
            now_ms + 1.0,
            vec![OutputSignal {
                uuid,
                token_id: Some(0),
                completed,
                rejected: false,
                handoff_delay_ms: None,
                cached_tokens: None,
            }],
        );
        pass.committed_requests.push(uuid);
        if newly_admitted {
            pass.admissions.push(AdmissionEvent {
                uuid,
                reused_input_tokens: 0,
                cache_tier_attribution: None,
            });
        }
        Ok(pass)
    }

    fn is_drained(&self) -> bool {
        self.queue.is_empty()
    }
}

fn request(id: &str, output_tokens: usize) -> ReplayRequest {
    ReplayRequest {
        cache_salt: None,
        id: id.to_string(),
        arrival_time_ms: 0.0,
        input_tokens: 4,
        input_token_ids: None,
        output_tokens,
        output_token_ids: None,
        dp_rank: None,
        prefill_dp_rank: None,
        kv_hints: None,
        session_id: None,
        turn_index: None,
        metadata: serde_json::Value::Null,
    }
}

#[test]
fn a_scheduler_outside_the_crate_runs_a_replay() {
    let config = ReplayEngineConfig {
        dp_size: 1,
        tensor_parallel_size: 1,
        rank: EngineConfig {
            timing_model: TimingModelConfig::Fixed {
                prefill_ms: 1.0,
                decode_ms: 1.0,
            },
            ..EngineConfig::default()
        },
        ..ReplayEngineConfig::default()
    };
    let spec = ReplaySpec {
        version: 1,
        encoder: None,
        topology: ReplayTopology::Aggregated {
            workers: WorkerPoolSpec {
                initial_workers: 1,
                startup_delay_ms: 0.0,
            },
        },
        engine: serde_json::to_value(config).unwrap(),
        adapters: ReplayAdapters {
            placement: ProviderSpec::round_robin(),
            scaling: ProviderSpec::no_scaling(),
        },
        max_sim_time_ms: None,
        max_in_flight: None,
        record_per_request: true,
        sla: Default::default(),
        requests: vec![request("a", 3), request("b", 5), request("c", 2)],
    };
    let factory = ReplayEngineFactory::new().with_scheduler(|identity| {
        Ok(Box::new(Fifo {
            dp_rank: identity.dp_rank,
            ..Fifo::default()
        }))
    });

    let report = Replayer::new(spec, factory).unwrap().run().unwrap();

    assert_eq!(report.request_counts.completed_requests, 3);
    assert_eq!(report.request_counts.total_output_tokens, 10);
    let finished: Vec<(Option<&str>, f64)> = report
        .per_request
        .iter()
        .map(|record| (record.request_id.as_deref(), record.terminal_time_ms))
        .collect();
    assert_eq!(
        finished,
        [(Some("a"), 3.0), (Some("b"), 8.0), (Some("c"), 10.0)]
    );
}
