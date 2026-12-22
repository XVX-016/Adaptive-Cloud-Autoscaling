# Adaptive Cloud Autoscaling

Safe multi-objective reinforcement learning (DQN and PPO) for adaptive cloud VM autoscaling, balancing compute cost, latency SLA compliance, and scaling stability. Includes a FastAPI inference backend and a Next.js interactive dashboard.

## Ten-seed study

Read the [report and registration abstract](docs/REPORT.md) and [Table 8](docs/report_tables.md#table-8-ten-training-seeds) for the ten-seed results. The Evidence page and the earlier comparisons below retain training seeds 0–4. Table 8 extends the selected PPO and DQN comparisons to seeds 0–9. The same evaluation seeds are used throughout the extension.

## Overview

Cloud autoscalers must provision enough VMs to meet latency SLAs during traffic spikes while avoiding over-provisioning costs and erratic scaling oscillations. This project trains DQN and PPO agents in a custom Gymnasium environment with a 2-step VM startup delay, a safety penalty for SLA violations, and an optional scaling-stability penalty (`w_scale = 2.0`). We compare them against a tuned threshold baseline across synthetic training/unseen workloads and a real-world Azure Functions trace.

## Live Demo

- **Frontend:** https://adaptive-cloud-autoscaling.vercel.app
- **API:** https://rl-autoscaler-api.onrender.com

> Note: The Render free tier sleeps after ~15 minutes of inactivity, so the first API request can take about a minute to wake up.

## Problem and Environment

The environment (`src/env/autoscale_env.py`, configured via `configs/config.yaml`) models a discrete-time VM cluster with `episode_len = 500`, `min_vms = 1`, `max_vms = 20`, `initial_vms = 2`, `startup_delay = 2` steps, `vm_capacity = 50.0` req/step, `vm_cost_per_step = 1.0`, `sla_latency_threshold = 100.0` ms, `base_latency_ms = 10.0`, `queue_latency_factor = 0.5`, and `max_queue_len = 1000.0`.

- **State:** Observation vector including normalized CPU utilization, queue length, active VMs, episode time, and arrival-rate trend (`trend_window = 5`).
- **Actions:** Discrete `{-1, 0, +1}` (scale down by 1 VM, hold, scale up by 1 VM), clamped to `[min_vms, max_vms]`.
- **Reward terms and weights (`configs/config.yaml`):**
  - `w_cost = 0.5` (per-step VM cost)
  - `w_latency = 0.05` (per-step latency)
  - `w_sla = 1.0` with `sla_penalty = 50.0` (safety penalty when latency exceeds `100.0` ms)
  - `w_scale = 0.0` (unpenalised) or `w_scale = 2.0` (`stable` variants, penalizing scaling actions)

## Methods

- **Tuned threshold baseline:** Utilization-based reactive policy. The configured defaults are `scale_up_threshold = 0.75`, `scale_down_threshold = 0.30`, `cooldown_steps = 3`. The single tuned threshold used in every table is `0.95`, `0.10` and `1`, chosen by the two-stage protocol below.
- **DQN:** Deep Q-Network (`learning_rate = 0.0005`, `buffer_size = 50000`, `batch_size = 64`, `gamma = 0.99`, `exploration_fraction = 0.2`, `target_update_interval = 500`, `total_timesteps = 100000`).
- **PPO:** Proximal Policy Optimization (`learning_rate = 0.0003`, `n_steps = 1024`, `batch_size = 64`, `gamma = 0.99`, `gae_lambda = 0.95`, `ent_coef = 0.01`, `clip_range = 0.2`, `total_timesteps = 100000`).
- **Safety penalty:** `sla_penalty = 50.0` (`w_sla = 1.0`) to keep SLA violations below the 5% target.
- **Scaling-stability penalty:** `w_scale = 2.0` (`dqn_stable`, `ppo_stable`) to suppress excessive scaling oscillations.

## Evaluation Protocol

- **Evaluation seeds:** Fresh seeds `100–104` (`eval_seeds: [100, 101, 102, 103, 104]`).
- **Training seeds:** The original comparisons use seeds 0–4. The extension uses seeds 0–9 for default, stable and no-safety PPO and all 300k PPO and DQN comparisons.
- **Rewards:** Reported in raw environment units (`Reward (excl. scale)` excludes the `w_scale` term for fair comparison).
- **Inference parity:** Backend (`backend/`) loads exported NumPy weights without `torch` or `stable-baselines3`, verified by parity tests.

## Results

### Train Mode (`results/logs/final_results.md`)

| Policy | Total Reward | Reward (excl. scale) | Avg Cost | Avg Latency (ms) | SLA Violation (%) | Scaling Actions | Scale Flips | Constraint Satisfied |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Threshold | -2910.14 +/- 228.65 | -2910.14 +/- 228.65 | 7.28 +/- 0.28 | 16.00 +/- 2.03 | 2.76 +/- 0.64 | 29.00 +/- 3.58 | 7.80 +/- 1.17 | True |
| DQN | -2303.39 +/- 395.49 | -2303.39 +/- 395.49 | 6.98 +/- 1.01 | 13.73 +/- 5.64 | 0.86 +/- 1.65 | 308.84 +/- 130.88 | 136.76 +/- 58.46 | True |
| PPO | -2048.33 +/- 123.78 | -2048.33 +/- 123.78 | 6.27 +/- 0.32 | 12.58 +/- 1.08 | 0.66 +/- 0.50 | 418.60 +/- 112.79 | 187.32 +/- 52.31 | True |

### Safety Ablation (`no safety`, Train Mode)

| Policy | Total Reward | Reward (excl. scale) | Avg Cost | Avg Latency (ms) | SLA Violation (%) | Scaling Actions | Scale Flips | Constraint Satisfied |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DQN (no safety) | -2528.46 +/- 585.56 | -2528.46 +/- 585.56 | 6.26 +/- 0.73 | 15.88 +/- 5.79 | 2.26 +/- 2.48 | 355.60 +/- 117.92 | 155.04 +/- 63.88 | True |
| PPO (no safety) | -3377.32 +/- 689.76 | -3377.32 +/- 689.76 | 5.04 +/- 0.36 | 23.32 +/- 4.89 | 6.14 +/- 2.63 | 429.36 +/- 97.48 | 172.08 +/- 41.90 | False |

### Stable Agents (Train Mode)

| Policy | Total Reward | Reward (excl. scale) | Avg Cost | Avg Latency (ms) | SLA Violation (%) | Scaling Actions | Scale Flips | Constraint Satisfied |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Threshold (tuned) | -2968.14 +/- 232.15 | -2910.14 +/- 228.65 | 7.28 +/- 0.28 | 16.00 +/- 2.03 | 2.76 +/- 0.64 | 29.00 +/- 3.58 | 7.80 +/- 1.17 | True |
| DQN_stable | -2903.69 +/- 783.19 | -2581.21 +/- 724.11 | 7.33 +/- 1.86 | 13.99 +/- 6.48 | 1.60 +/- 3.20 | 161.24 +/- 153.42 | 63.56 +/- 74.12 | True |
| PPO_stable | -2207.81 +/- 90.91 | -2128.93 +/- 86.18 | 7.04 +/- 0.65 | 11.51 +/- 1.00 | 0.33 +/- 0.40 | 39.44 +/- 19.73 | 12.76 +/- 6.42 | True |

### Unseen Mode

| Policy | Total Reward | Reward (excl. scale) | Avg Cost | Avg Latency (ms) | SLA Violation (%) | Scaling Actions | Scale Flips | Constraint Satisfied |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Threshold | -6532.33 +/- 340.41 | -6532.33 +/- 340.41 | 8.36 +/- 0.75 | 50.53 +/- 4.11 | 12.72 +/- 1.15 | 96.60 +/- 5.46 | 14.20 +/- 0.75 | False |
| DQN | -4794.32 +/- 1875.87 | -4794.32 +/- 1875.87 | 7.64 +/- 0.82 | 32.33 +/- 17.88 | 8.30 +/- 6.51 | 347.04 +/- 65.49 | 129.44 +/- 35.98 | False |
| PPO | -5202.40 +/- 936.24 | -5202.40 +/- 936.24 | 7.14 +/- 0.21 | 33.68 +/- 6.92 | 10.30 +/- 3.21 | 434.92 +/- 81.48 | 146.32 +/- 31.49 | False |
| DQN (no safety) | -7016.22 +/- 3523.21 | -7016.22 +/- 3523.21 | 6.88 +/- 0.75 | 51.86 +/- 31.65 | 16.00 +/- 11.68 | 354.20 +/- 79.23 | 121.84 +/- 42.51 | False |
| PPO (no safety) | -8379.52 +/- 1347.53 | -8379.52 +/- 1347.53 | 6.26 +/- 0.24 | 63.09 +/- 14.28 | 20.95 +/- 4.21 | 443.52 +/- 68.38 | 127.40 +/- 26.18 | False |
| DQN_stable | -5902.07 +/- 2338.41 | -5456.95 +/- 2407.17 | 8.06 +/- 1.69 | 38.07 +/- 24.69 | 9.96 +/- 8.60 | 222.56 +/- 138.93 | 69.00 +/- 67.03 | False |
| PPO_stable | -5487.28 +/- 1519.95 | -5285.36 +/- 1526.98 | 7.65 +/- 0.52 | 33.22 +/- 12.02 | 10.17 +/- 5.37 | 100.96 +/- 34.04 | 22.72 +/- 6.92 | False |

### Safety shield (negative result)

Applying the tuned safety shield (`results/logs/shield_comparison.csv`, seeds 100-104) reduces SLA violations under workload shift (`shift_a`: 0.66%-0.72%, 5/5 seeds; `shift_b`: 2.03%-2.14%, 5/5 seeds), but fails the Amendment 2 cost criterion against the best fixed VM count (`shift_a` cost 13.60-13.88 vs `fixed_vm_N11` 10.91; `shift_b` cost 17.14-17.32 vs `fixed_vm_N14` 13.85). Over 90% of steps on `shift_a` and `shift_b` are scale-down blocks (`blocked_down_frac` 0.904-0.944 vs `forced_up_frac` 0.001-0.004), so the shield holds VMs high rather than beating baselines or fixed-VM provisioning.

### Replay Robustness (`azure_functions_2019_d01`, `frontend/public/data/replay_modes.json`, `all_steps`)

| Scale Mode | Policy | Avg VMs | SLA Violation (%) | Scaling Actions |
| --- | --- | --- | --- | --- |
| mean | static_best | 4.00 | 0.00 | 0 |
| mean | threshold | 5.00 | 0.00 | 1 |
| mean | dqn | 5.87 | 0.00 | 138 |
| mean | ppo | 6.51 | 0.00 | 476 |
| mean | dqn_stable | 6.79 | 0.00 | 20 |
| mean | ppo_stable | 6.40 | 0.00 | 1 |
| peak | static_best | 7.00 | 0.00 | 0 |
| peak | threshold | 9.00 | 0.00 | 1 |
| peak | dqn | 6.73 | 0.60 | 222 |
| peak | ppo | 8.05 | 0.00 | 436 |
| peak | dqn_stable | 8.19 | 0.00 | 39 |
| peak | ppo_stable | 9.00 | 0.00 | 1 |
| percentile | static_best | 14.00 | 2.00 | 0 |
| percentile | threshold | 19.00 | 0.00 | 1 |
| percentile | dqn | 8.84 | 98.40 | 500 |
| percentile | ppo | 12.18 | 60.20 | 476 |
| percentile | dqn_stable | 10.34 | 92.20 | 33 |
| percentile | ppo_stable | 12.07 | 56.00 | 8 |
| none | static_best | 1.00 | 100.00 | 0 |
| none | threshold | 19.99 | 100.00 | 250 |
| none | dqn | 8.58 | 100.00 | 500 |
| none | ppo | 20.00 | 100.00 | 500 |
| none | dqn_stable | 12.08 | 100.00 | 8 |
| none | ppo_stable | 17.01 | 100.00 | 3 |

### Replay Robustness (`nasa_jul95_d01`, `frontend/public/data/replay_modes.json`, `all_steps`)

| Scale Mode | Policy | Avg VMs | SLA Violation (%) | Scaling Actions |
| --- | --- | --- | --- | --- |
| mean | static_best | 6.00 | 3.40 | 0 |
| mean | threshold | 7.36 | 0.00 | 14 |
| mean | dqn | 5.55 | 0.00 | 179 |
| mean | ppo | 6.45 | 0.00 | 477 |
| mean | dqn_stable | 6.16 | 0.00 | 88 |
| mean | ppo_stable | 6.87 | 0.00 | 16 |
| peak | static_best | 6.00 | 4.00 | 0 |
| peak | threshold | 7.36 | 0.00 | 14 |
| peak | dqn | 5.57 | 0.00 | 179 |
| peak | ppo | 6.45 | 0.00 | 481 |
| peak | dqn_stable | 6.17 | 0.00 | 86 |
| peak | ppo_stable | 6.87 | 0.00 | 16 |
| percentile | static_best | 14.00 | 2.80 | 0 |
| percentile | threshold | 16.89 | 0.40 | 17 |
| percentile | dqn | 7.39 | 36.40 | 385 |
| percentile | ppo | 9.04 | 15.60 | 483 |
| percentile | dqn_stable | 7.59 | 45.60 | 96 |
| percentile | ppo_stable | 8.65 | 23.80 | 34 |
| none | static_best | 2.00 | 0.00 | 0 |
| none | threshold | 1.80 | 0.00 | 9 |
| none | dqn | 5.01 | 0.00 | 34 |
| none | ppo | 4.57 | 0.00 | 449 |
| none | dqn_stable | 4.87 | 0.00 | 161 |
| none | ppo_stable | 5.98 | 0.00 | 4 |

![Replay](docs/screenshots/replay.png)

![Evidence](docs/screenshots/evidence.png)

## Comparison with autoscaler-style baselines

Every baseline is tuned with one two-stage protocol: stage 1 scores a candidate pool on tuning seeds 0-9 (300 random-search samples with fixed search seed 42, plus the full grid for threshold); stage 2 re-evaluates the top 10 on fresh tuning seeds 10-29 and picks the best reward with SLA < 5% there. Evaluation uses seeds 100-104. There is exactly one tuned threshold (tuned on the train workload with the default reward); it is used in every table, including unseen and stable. Profile-based baselines can only use the stored percentiles 50, 75, 90 and 95. `defaults` are the documented parameters, `tuned: train` and `tuned: unseen` are tuned on that workload, and RL rows come from the existing DQN and PPO models (no retraining). Baseline rows show mean +/- std across the 5 eval seeds; RL rows show mean +/- std across the 5 model seeds. Numbers below are copied from `results/logs/baseline_comparison.csv`.

#### Train workload, default reward

| Policy | Total Reward | Reward (excl. scale) | Avg Cost | Avg Latency (ms) | SLA Violation (%) | Scaling Actions | Scale Flips | SLA < 5% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Threshold (defaults) | -6324.89 +/- 948.00 | -6324.89 +/- 948.00 | 5.76 +/- 0.31 | 50.96 +/- 11.98 | 14.44 +/- 2.80 | 76.6 +/- 2.9 | 16.8 +/- 4.0 | False |
| Threshold (tuned) | -2910.14 +/- 228.65 | -2910.14 +/- 228.65 | 7.28 +/- 0.28 | 16.00 +/- 2.03 | 2.76 +/- 0.64 | 29.0 +/- 3.6 | 7.8 +/- 1.2 | True |
| HPA-style (defaults) | -3372.26 +/- 533.56 | -3372.26 +/- 533.56 | 6.41 +/- 0.44 | 20.34 +/- 3.14 | 5.04 +/- 1.60 | 150.8 +/- 23.0 | 22.8 +/- 5.6 | False |
| HPA-style (tuned: train) | -2502.54 +/- 173.86 | -2502.54 +/- 173.86 | 8.37 +/- 0.28 | 11.59 +/- 1.06 | 0.48 +/- 0.48 | 36.8 +/- 6.1 | 8.2 +/- 1.7 | True |
| Target-tracking (defaults) | -3061.71 +/- 145.09 | -3061.71 +/- 145.09 | 7.38 +/- 0.53 | 17.10 +/- 1.39 | 3.16 +/- 0.93 | 107.4 +/- 4.0 | 22.2 +/- 4.8 | True |
| Target-tracking (tuned: train) | -2714.02 +/- 245.08 | -2714.02 +/- 245.08 | 8.69 +/- 0.67 | 12.44 +/- 1.43 | 0.92 +/- 0.84 | 117.4 +/- 2.6 | 19.8 +/- 3.2 | True |
| Step-scaling (defaults) | -3365.45 +/- 350.64 | -3365.45 +/- 350.64 | 7.58 +/- 0.49 | 18.03 +/- 1.71 | 4.08 +/- 0.89 | 127.6 +/- 4.1 | 22.8 +/- 3.9 | True |
| Step-scaling (tuned: train) | -3038.82 +/- 370.87 | -3038.82 +/- 370.87 | 7.08 +/- 0.36 | 17.56 +/- 2.06 | 3.32 +/- 1.02 | 178.6 +/- 15.6 | 30.0 +/- 4.5 | True |
| Scheduled (defaults) | -3622.31 +/- 0.50 | -3622.31 +/- 0.50 | 13.49 +/- 0.00 | 10.03 +/- 0.02 | 0.00 +/- 0.00 | 92.0 +/- 0.0 | 20.0 +/- 0.0 | True |
| Scheduled (tuned: train) | -2563.31 +/- 0.50 | -2563.31 +/- 0.50 | 9.25 +/- 0.00 | 10.03 +/- 0.02 | 0.00 +/- 0.00 | 58.0 +/- 0.0 | 10.0 +/- 0.0 | True |
| Predictive (defaults) | -3259.73 +/- 137.88 | -3259.73 +/- 137.88 | 12.04 +/- 0.55 | 10.03 +/- 0.02 | 0.00 +/- 0.00 | 293.0 +/- 20.9 | 78.2 +/- 7.3 | True |
| Predictive (tuned: train) | -2007.09 +/- 61.84 | -2007.09 +/- 61.84 | 6.94 +/- 0.22 | 10.93 +/- 0.26 | 0.00 +/- 0.00 | 150.8 +/- 28.1 | 40.6 +/- 7.6 | True |
| Static (defaults) | -5329.74 +/- 787.43 | -5329.74 +/- 787.43 | 6.00 +/- 0.00 | 39.57 +/- 7.39 | 11.36 +/- 2.49 | 2.0 +/- 0.0 | 1.0 +/- 0.0 | False |
| Static (tuned: train) | -2254.11 +/- 2.35 | -2254.11 +/- 2.35 | 8.00 +/- 0.00 | 10.14 +/- 0.09 | 0.00 +/- 0.00 | 2.0 +/- 0.0 | 1.0 +/- 0.0 | True |
| DQN | -2303.39 +/- 395.49 | -2303.39 +/- 395.49 | 6.98 +/- 1.01 | 13.73 +/- 5.64 | 0.86 +/- 1.65 | 308.8 +/- 130.9 | 136.8 +/- 58.5 | True |
| PPO | -2048.33 +/- 123.78 | -2048.33 +/- 123.78 | 6.27 +/- 0.32 | 12.58 +/- 1.08 | 0.66 +/- 0.50 | 418.6 +/- 112.8 | 187.3 +/- 52.3 | True |

#### Train workload, stable reward
| Policy | Total Reward | Reward (excl. scale) | Avg Cost | Avg Latency (ms) | SLA Violation (%) | Scaling Actions | Scale Flips | SLA < 5% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Threshold (defaults) | -6478.09 +/- 945.07 | -6324.89 +/- 948.00 | 5.76 +/- 0.31 | 50.96 +/- 11.98 | 14.44 +/- 2.80 | 76.6 +/- 2.9 | 16.8 +/- 4.0 | False |
| Threshold (tuned) | -2968.14 +/- 232.15 | -2910.14 +/- 228.65 | 7.28 +/- 0.28 | 16.00 +/- 2.03 | 2.76 +/- 0.64 | 29.0 +/- 3.6 | 7.8 +/- 1.2 | True |
| HPA-style (defaults) | -3673.86 +/- 570.11 | -3372.26 +/- 533.56 | 6.41 +/- 0.44 | 20.34 +/- 3.14 | 5.04 +/- 1.60 | 150.8 +/- 23.0 | 22.8 +/- 5.6 | False |
| HPA-style (tuned: train) | -2576.14 +/- 183.16 | -2502.54 +/- 173.86 | 8.37 +/- 0.28 | 11.59 +/- 1.06 | 0.48 +/- 0.48 | 36.8 +/- 6.1 | 8.2 +/- 1.7 | True |
| Target-tracking (defaults) | -3276.51 +/- 142.81 | -3061.71 +/- 145.09 | 7.38 +/- 0.53 | 17.10 +/- 1.39 | 3.16 +/- 0.93 | 107.4 +/- 4.0 | 22.2 +/- 4.8 | True |
| Target-tracking (tuned: train) | -2798.12 +/- 341.60 | -2677.72 +/- 338.30 | 8.33 +/- 0.51 | 12.66 +/- 2.19 | 1.12 +/- 1.09 | 60.2 +/- 2.4 | 13.6 +/- 1.5 | True |
| Step-scaling (defaults) | -3620.65 +/- 358.23 | -3365.45 +/- 350.64 | 7.58 +/- 0.49 | 18.03 +/- 1.71 | 4.08 +/- 0.89 | 127.6 +/- 4.1 | 22.8 +/- 3.9 | True |
| Step-scaling (tuned: train) | -3396.02 +/- 393.96 | -3038.82 +/- 370.87 | 7.08 +/- 0.36 | 17.56 +/- 2.06 | 3.32 +/- 1.02 | 178.6 +/- 15.6 | 30.0 +/- 4.5 | True |
| Scheduled (defaults) | -3806.31 +/- 0.50 | -3622.31 +/- 0.50 | 13.49 +/- 0.00 | 10.03 +/- 0.02 | 0.00 +/- 0.00 | 92.0 +/- 0.0 | 20.0 +/- 0.0 | True |
| Scheduled (tuned: train) | -2679.31 +/- 0.50 | -2565.31 +/- 0.50 | 9.26 +/- 0.00 | 10.03 +/- 0.02 | 0.00 +/- 0.00 | 57.0 +/- 0.0 | 10.0 +/- 0.0 | True |
| Predictive (defaults) | -3845.73 +/- 174.95 | -3259.73 +/- 137.88 | 12.04 +/- 0.55 | 10.03 +/- 0.02 | 0.00 +/- 0.00 | 293.0 +/- 20.9 | 78.2 +/- 7.3 | True |
| Predictive (tuned: train) | -2308.69 +/- 116.71 | -2007.09 +/- 61.84 | 6.94 +/- 0.22 | 10.93 +/- 0.26 | 0.00 +/- 0.00 | 150.8 +/- 28.1 | 40.6 +/- 7.6 | True |
| Static (defaults) | -5333.74 +/- 787.43 | -5329.74 +/- 787.43 | 6.00 +/- 0.00 | 39.57 +/- 7.39 | 11.36 +/- 2.49 | 2.0 +/- 0.0 | 1.0 +/- 0.0 | False |
| Static (tuned: train) | -2258.11 +/- 2.35 | -2254.11 +/- 2.35 | 8.00 +/- 0.00 | 10.14 +/- 0.09 | 0.00 +/- 0.00 | 2.0 +/- 0.0 | 1.0 +/- 0.0 | True |
| DQN_stable | -2903.69 +/- 783.19 | -2581.21 +/- 724.11 | 7.33 +/- 1.86 | 13.99 +/- 6.48 | 1.60 +/- 3.20 | 161.2 +/- 153.4 | 63.6 +/- 74.1 | True |
| PPO_stable | -2207.81 +/- 90.91 | -2128.93 +/- 86.18 | 7.04 +/- 0.65 | 11.51 +/- 1.00 | 0.33 +/- 0.40 | 39.4 +/- 19.7 | 12.8 +/- 6.4 | True |

#### Unseen workload, default reward
| Policy | Total Reward | Reward (excl. scale) | Avg Cost | Avg Latency (ms) | SLA Violation (%) | Scaling Actions | Scale Flips | SLA < 5% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Threshold (defaults) | -8465.67 +/- 587.27 | -8465.67 +/- 587.27 | 7.99 +/- 0.78 | 74.68 +/- 10.53 | 18.40 +/- 1.46 | 93.0 +/- 4.0 | 21.0 +/- 3.3 | False |
| Threshold (tuned) | -6532.33 +/- 340.41 | -6532.33 +/- 340.41 | 8.36 +/- 0.75 | 50.53 +/- 4.11 | 12.72 +/- 1.15 | 96.6 +/- 5.5 | 14.2 +/- 0.7 | False |
| HPA-style (defaults) | -6143.44 +/- 661.72 | -6143.44 +/- 661.72 | 9.30 +/- 0.87 | 43.56 +/- 6.84 | 10.92 +/- 2.22 | 240.8 +/- 19.8 | 31.4 +/- 2.8 | False |
| HPA-style (tuned: unseen) | -3617.23 +/- 538.04 | -3617.23 +/- 538.04 | 12.36 +/- 1.31 | 12.28 +/- 2.01 | 0.88 +/- 0.77 | 24.8 +/- 4.0 | 4.2 +/- 1.6 | True |
| HPA-style (tuned: train) | -5559.23 +/- 205.88 | -5559.23 +/- 205.88 | 9.91 +/- 0.72 | 37.27 +/- 4.90 | 8.60 +/- 0.90 | 146.0 +/- 12.2 | 15.0 +/- 1.4 | False |
| Target-tracking (defaults) | -4303.35 +/- 477.32 | -4303.35 +/- 477.32 | 10.82 +/- 1.07 | 23.58 +/- 6.61 | 4.04 +/- 1.76 | 123.0 +/- 5.2 | 25.4 +/- 2.9 | True |
| Target-tracking (tuned: unseen) | -3407.62 +/- 328.57 | -3407.62 +/- 328.57 | 10.30 +/- 0.68 | 15.27 +/- 3.06 | 1.80 +/- 1.02 | 30.8 +/- 1.2 | 10.8 +/- 1.0 | True |
| Target-tracking (tuned: train) | -4057.60 +/- 331.84 | -4057.60 +/- 331.84 | 12.99 +/- 1.40 | 14.36 +/- 3.61 | 1.80 +/- 1.28 | 139.8 +/- 7.9 | 23.4 +/- 2.0 | True |
| Step-scaling (defaults) | -4806.64 +/- 211.86 | -4806.64 +/- 211.86 | 10.97 +/- 0.90 | 25.81 +/- 4.63 | 5.68 +/- 1.05 | 145.8 +/- 6.6 | 29.0 +/- 1.3 | False |
| Step-scaling (tuned: unseen) | -4810.59 +/- 362.28 | -4810.59 +/- 362.28 | 11.26 +/- 0.93 | 26.59 +/- 7.06 | 5.32 +/- 1.49 | 100.2 +/- 4.7 | 24.2 +/- 2.7 | False |
| Step-scaling (tuned: train) | -5896.87 +/- 238.62 | -5896.87 +/- 238.62 | 9.71 +/- 0.76 | 39.95 +/- 3.29 | 9.88 +/- 0.60 | 288.6 +/- 18.7 | 34.6 +/- 2.6 | False |
| Scheduled (defaults) | -3644.44 +/- 6.94 | -3644.44 +/- 6.94 | 13.56 +/- 0.00 | 10.18 +/- 0.28 | 0.00 +/- 0.00 | 117.0 +/- 0.0 | 25.0 +/- 0.0 | True |
| Scheduled (tuned: unseen) | -2583.93 +/- 7.44 | -2583.93 +/- 7.44 | 9.32 +/- 0.00 | 10.20 +/- 0.30 | 0.00 +/- 0.00 | 74.0 +/- 0.0 | 13.0 +/- 0.0 | True |
| Scheduled (tuned: train) | -4923.37 +/- 1094.52 | -4923.37 +/- 1094.52 | 9.21 +/- 0.00 | 28.07 +/- 8.89 | 7.68 +/- 3.50 | 74.0 +/- 0.0 | 14.0 +/- 0.0 | False |
| Predictive (defaults) | -4512.76 +/- 121.56 | -4512.76 +/- 121.56 | 14.48 +/- 0.71 | 14.49 +/- 1.35 | 2.12 +/- 0.71 | 310.8 +/- 14.4 | 53.4 +/- 7.0 | True |
| Predictive (tuned: unseen) | -3589.64 +/- 461.03 | -3589.64 +/- 461.03 | 9.92 +/- 0.87 | 16.76 +/- 2.19 | 2.76 +/- 1.02 | 268.8 +/- 14.7 | 81.4 +/- 7.2 | True |
| Predictive (tuned: train) | -4225.95 +/- 559.92 | -4225.95 +/- 559.92 | 8.84 +/- 0.62 | 22.21 +/- 2.42 | 5.84 +/- 1.69 | 284.0 +/- 27.0 | 60.4 +/- 13.1 | False |
| Static (defaults) | -13751.52 +/- 3196.55 | -13751.52 +/- 3196.55 | 6.00 +/- 0.00 | 138.44 +/- 36.21 | 35.16 +/- 9.19 | 2.0 +/- 0.0 | 1.0 +/- 0.0 | False |
| Static (tuned: unseen) | -3000.69 +/- 0.28 | -3000.69 +/- 0.28 | 11.00 +/- 0.00 | 10.01 +/- 0.01 | 0.00 +/- 0.00 | 2.0 +/- 0.0 | 1.0 +/- 0.0 | True |
| Static (tuned: train) | -7989.12 +/- 2000.39 | -7989.12 +/- 2000.39 | 8.00 +/- 0.00 | 63.94 +/- 21.03 | 17.56 +/- 5.96 | 2.0 +/- 0.0 | 1.0 +/- 0.0 | False |
| DQN | -4794.32 +/- 1875.87 | -4794.32 +/- 1875.87 | 7.64 +/- 0.82 | 32.33 +/- 17.88 | 8.30 +/- 6.51 | 347.0 +/- 65.5 | 129.4 +/- 36.0 | False |
| PPO | -5202.40 +/- 936.24 | -5202.40 +/- 936.24 | 7.14 +/- 0.21 | 33.68 +/- 6.92 | 10.30 +/- 3.21 | 434.9 +/- 81.5 | 146.3 +/- 31.5 | False |

#### Unseen workload, stable reward
| Policy | Total Reward | Reward (excl. scale) | Avg Cost | Avg Latency (ms) | SLA Violation (%) | Scaling Actions | Scale Flips | SLA < 5% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Threshold (defaults) | -8651.67 +/- 591.65 | -8465.67 +/- 587.27 | 7.99 +/- 0.78 | 74.68 +/- 10.53 | 18.40 +/- 1.46 | 93.0 +/- 4.0 | 21.0 +/- 3.3 | False |
| Threshold (tuned) | -6725.53 +/- 335.00 | -6532.33 +/- 340.41 | 8.36 +/- 0.75 | 50.53 +/- 4.11 | 12.72 +/- 1.15 | 96.6 +/- 5.5 | 14.2 +/- 0.7 | False |
| HPA-style (defaults) | -6625.04 +/- 687.01 | -6143.44 +/- 661.72 | 9.30 +/- 0.87 | 43.56 +/- 6.84 | 10.92 +/- 2.22 | 240.8 +/- 19.8 | 31.4 +/- 2.8 | False |
| HPA-style (tuned: unseen) | -3666.84 +/- 536.79 | -3617.23 +/- 538.04 | 12.36 +/- 1.31 | 12.28 +/- 2.01 | 0.88 +/- 0.77 | 24.8 +/- 4.0 | 4.2 +/- 1.6 | True |
| HPA-style (tuned: train) | -5851.23 +/- 213.91 | -5559.23 +/- 205.88 | 9.91 +/- 0.72 | 37.27 +/- 4.90 | 8.60 +/- 0.90 | 146.0 +/- 12.2 | 15.0 +/- 1.4 | False |
| Target-tracking (defaults) | -4549.35 +/- 481.34 | -4303.35 +/- 477.32 | 10.82 +/- 1.07 | 23.58 +/- 6.61 | 4.04 +/- 1.76 | 123.0 +/- 5.2 | 25.4 +/- 2.9 | True |
| Target-tracking (tuned: unseen) | -3469.22 +/- 330.24 | -3407.62 +/- 328.57 | 10.30 +/- 0.68 | 15.27 +/- 3.06 | 1.80 +/- 1.02 | 30.8 +/- 1.2 | 10.8 +/- 1.0 | True |
| Target-tracking (tuned: train) | -3566.46 +/- 457.00 | -3434.06 +/- 456.07 | 12.24 +/- 1.21 | 11.39 +/- 1.45 | 0.36 +/- 0.72 | 66.2 +/- 2.3 | 13.8 +/- 1.6 | True |
| Step-scaling (defaults) | -5098.24 +/- 214.84 | -4806.64 +/- 211.86 | 10.97 +/- 0.90 | 25.81 +/- 4.63 | 5.68 +/- 1.05 | 145.8 +/- 6.6 | 29.0 +/- 1.3 | False |
| Step-scaling (tuned: unseen) | -5010.99 +/- 360.93 | -4810.59 +/- 362.28 | 11.26 +/- 0.93 | 26.59 +/- 7.06 | 5.32 +/- 1.49 | 100.2 +/- 4.7 | 24.2 +/- 2.7 | False |
| Step-scaling (tuned: train) | -6474.07 +/- 275.21 | -5896.87 +/- 238.62 | 9.71 +/- 0.76 | 39.95 +/- 3.29 | 9.88 +/- 0.60 | 288.6 +/- 18.7 | 34.6 +/- 2.6 | False |
| Scheduled (defaults) | -3878.44 +/- 6.94 | -3644.44 +/- 6.94 | 13.56 +/- 0.00 | 10.18 +/- 0.28 | 0.00 +/- 0.00 | 117.0 +/- 0.0 | 25.0 +/- 0.0 | True |
| Scheduled (tuned: unseen) | -2731.93 +/- 7.44 | -2583.93 +/- 7.44 | 9.32 +/- 0.00 | 10.20 +/- 0.30 | 0.00 +/- 0.00 | 74.0 +/- 0.0 | 13.0 +/- 0.0 | True |
| Scheduled (tuned: train) | -2733.62 +/- 7.81 | -2585.62 +/- 7.81 | 9.32 +/- 0.00 | 10.21 +/- 0.31 | 0.00 +/- 0.00 | 74.0 +/- 0.0 | 13.0 +/- 0.0 | True |
| Predictive (defaults) | -5134.36 +/- 119.18 | -4512.76 +/- 121.56 | 14.48 +/- 0.71 | 14.49 +/- 1.35 | 2.12 +/- 0.71 | 310.8 +/- 14.4 | 53.4 +/- 7.0 | True |
| Predictive (tuned: unseen) | -4127.24 +/- 476.80 | -3589.64 +/- 461.03 | 9.92 +/- 0.87 | 16.76 +/- 2.19 | 2.76 +/- 1.02 | 268.8 +/- 14.7 | 81.4 +/- 7.2 | True |
| Predictive (tuned: train) | -4793.95 +/- 601.75 | -4225.95 +/- 559.92 | 8.84 +/- 0.62 | 22.21 +/- 2.42 | 5.84 +/- 1.69 | 284.0 +/- 27.0 | 60.4 +/- 13.1 | False |
| Static (defaults) | -13755.52 +/- 3196.55 | -13751.52 +/- 3196.55 | 6.00 +/- 0.00 | 138.44 +/- 36.21 | 35.16 +/- 9.19 | 2.0 +/- 0.0 | 1.0 +/- 0.0 | False |
| Static (tuned: unseen) | -3004.69 +/- 0.28 | -3000.69 +/- 0.28 | 11.00 +/- 0.00 | 10.01 +/- 0.01 | 0.00 +/- 0.00 | 2.0 +/- 0.0 | 1.0 +/- 0.0 | True |
| Static (tuned: train) | -7993.12 +/- 2000.39 | -7989.12 +/- 2000.39 | 8.00 +/- 0.00 | 63.94 +/- 21.03 | 17.56 +/- 5.96 | 2.0 +/- 0.0 | 1.0 +/- 0.0 | False |
| DQN_stable | -5902.07 +/- 2338.41 | -5456.95 +/- 2407.17 | 8.06 +/- 1.69 | 38.07 +/- 24.69 | 9.96 +/- 8.60 | 222.6 +/- 138.9 | 69.0 +/- 67.0 | False |
| PPO_stable | -5487.28 +/- 1519.95 | -5285.36 +/- 1526.98 | 7.65 +/- 0.52 | 33.22 +/- 12.02 | 10.17 +/- 5.37 | 101.0 +/- 34.0 | 22.7 +/- 6.9 | False |

**Reading:** The cost verdict uses avg cost, which `conclusion()` in `src/eval/compare_report.py` ranks on; the reward verdict uses reward (excl. scale). In the train/default table the best baseline under 5% SLA is predictive tuned on train (`-2007.09 +/- 61.84`, cost `6.94 +/- 0.22`, SLA `0.00%`). PPO reaches `-2048.33 +/- 123.78` at cost `6.27 +/- 0.32` and `0.66%` SLA. On reward (excl. scale) the gap is `41.24`, smaller than PPO's std (`123.78`), so the two are not distinguishable; on avg cost PPO is `0.67` cheaper, larger than the larger std (`0.32`), so PPO is cheaper. With the stable reward predictive keeps the better reward (`-2007.09 +/- 61.84` against `PPO_stable` `-2128.93 +/- 86.18`; gap `121.84` > `86.18`), while `PPO_stable` cost `7.04 +/- 0.65` is not cheaper than `6.94 +/- 0.22` beyond noise (gap `0.10`). On the unseen workload no RL agent meets the 5% limit (DQN `8.30%`, PPO `10.30%`, DQN_stable `9.96%`, PPO_stable `10.17%`), and the tuned threshold fails too (`12.72%`). The best baseline under 5% on unseen is scheduled tuned on unseen (`-2583.93`, cost `9.32`, `0.00%`), but it saw that workload during tuning. Among baselines tuned on train only, target-tracking tuned on train is the only one under 5% (`-4057.60 +/- 331.84`, cost `12.99`, SLA `1.80%`).

## Generalisation to unseen workloads

Domain randomisation ablates training steps, not just the workload. `PPO_fixed300k` spends the same 300,032 steps on the single train workload; the randomised variants draw workload parameters at every reset. Each PPO row uses 5 model seeds and evaluation seeds 100-104. Numbers are copied from `results/logs/robust_comparison_v2.csv`.

| Variant | Train SLA % | Unseen SLA % | shift_a SLA % | shift_b SLA % | Unseen reward |
| --- | --- | --- | --- | --- | --- |
| PPO_stable (100k) | 0.33 ± 0.40 (5/5) | 10.17 ± 5.37 (1/5) | 19.93 ± 7.31 (0/5) | 32.49 ± 10.42 (0/5) | -5285.36 ± 1526.98 |
| PPO_fixed300k (control) | 0.21 ± 0.24 (5/5) | 13.27 ± 4.70 (0/5) | 22.46 ± 5.50 (0/5) | 37.02 ± 6.40 (0/5) | -6128.92 ± 1474.16 |
| PPO_rand_base | 0.00 ± 0.00 (5/5) | 3.81 ± 1.65 (3/5) | 13.16 ± 2.31 (0/5) | 27.16 ± 3.27 (0/5) | -3469.84 ± 467.37 |
| PPO_rand_no_time | 0.00 ± 0.00 (5/5) | 1.82 ± 1.06 (5/5) | 10.08 ± 1.71 (0/5) | 20.02 ± 3.54 (0/5) | -3032.08 ± 230.27 |
| PPO_rand_plus | 0.00 ± 0.00 (5/5) | 2.49 ± 0.69 (5/5) | 10.83 ± 1.73 (0/5) | 28.13 ± 4.28 (0/5) | -3113.62 ± 164.24 |

The unseen workload lies inside the randomised training ranges; shift_a and shift_b lie outside and are not solved. Bootstrap CIs over the 5 model seeds, `PPO_rand_plus` minus `PPO_fixed300k` on unseen: SLA -10.77 points, 95% CI [-15.34, -7.25]; reward +3010.12, 95% CI [+1934.36, +4450.81]. Both intervals exclude 0, so randomisation, not more steps, explains the unseen improvement. Criterion (b) holds for `PPO_rand_plus` (-2220.24 ± 67.32, 4 of 5 seeds at or above -2250) and `PPO_rand_base`, but not for `PPO_rand_no_time` (-2300.24 ± 68.77). Scheduled tuned on `randomized_train` still beats the best randomised PPO on unseen reward (-2585.62 ± 7.81 against -3032.08 ± 230.27). Table 8 supersedes this preliminary comparison and includes all three randomised DQN variants and their fixed control over ten training seeds.

## Findings

- **PPO and PPO_stable beat the tuned threshold on the training workload:** `PPO` reaches `-2048.33 +/- 123.78` reward, `6.27 +/- 0.32` avg cost and `0.66 +/- 0.50%` SLA violations, against the single tuned threshold (`-2910.14 +/- 228.65`, `7.28 +/- 0.28`, `2.76 +/- 0.64%`). `PPO_stable` reaches `-2128.93 +/- 86.18` reward (excl. scale), `7.04 +/- 0.65` cost and `0.33 +/- 0.40%` SLA.
- **The profiled predictive baseline is the strongest reward baseline on train:** predictive tuned on train reaches `-2007.09 +/- 61.84` reward (excl. scale) at `6.94 +/- 0.22` cost and `0.00%` SLA. On the default reward the gap to PPO is `41.24`, smaller than PPO's std (`123.78`), so the two are not distinguishable; PPO is cheaper on avg cost (`6.27` against `6.94`). On the stable reward predictive is better on reward by more than the stds (`121.84` against `86.18`), and `PPO_stable` is not cheaper beyond noise (`7.04` against `6.94`).
- **Without the safety penalty, PPO exceeds the 5% SLA limit:** `PPO (no safety)` reaches `5.17 +/- 2.87%` SLA violations (`Constraint Satisfied: False`), whereas `PPO` with the safety penalty stays at `0.66 +/- 0.50%`.
- **Unpenalised agents scale far more often than the tuned threshold; the stability penalty removes that at higher cost:** `DQN` (`308.84 +/- 130.88`) and `PPO` (`418.60 +/- 112.79`) take about 10.6x and 14.4x as many scaling actions as the tuned `Threshold` (`29.00 +/- 3.58`). Adding `w_scale = 2.0` drops `PPO_stable` to `39.44 +/- 19.73` scaling actions, with avg cost rising from `6.27 +/- 0.32` to `7.04 +/- 0.65`.
- **On the unseen workload the agents fail the 5% limit, and only one no-peeking baseline transfers:** `DQN` (`8.30 +/- 6.51%`), `PPO` (`10.30 +/- 3.21%`), `DQN_stable` (`9.96 +/- 8.60%`) and `PPO_stable` (`10.17 +/- 5.37%`) all exceed 5% SLA, as does the tuned threshold (`12.72%`). Among baselines tuned on train, only target-tracking stays under 5% (`-4057.60 +/- 331.84` reward excl. scale at `12.99` avg cost). It has a better reward than DQN (`-4794.32 +/- 1875.87`), but DQN is cheaper (`7.64` against `12.99`) while failing SLA. We do not claim better generalisation.
- **On the Azure trace the hindsight-optimal static count is a strong reference:** In `mean` mode the best fixed count is `4` VMs (`0.00%` SLA, `0` actions) against `DQN` `5.87`, `PPO` `6.51` and `PPO_stable` `6.40` avg VMs (std not reported for a single run), all at `0.00%` SLA. In `peak` mode it is `7` VMs at `0.00%` SLA against `PPO_stable` `9.00`. In `percentile` mode it is `14` VMs at `2.00%` SLA, while every RL agent fails (`dqn` `98.40%`, `ppo` `60.20%`, `dqn_stable` `92.20%`, `ppo_stable` `56.00%`) and `threshold` holds `0.00%` SLA at `19.00` avg VMs with `1` action. In `none` mode every policy fails at `100.00%` SLA. The Azure trace is a smooth sum of many functions and does not test burst handling.

## Limitations

- Single-cluster discrete VM model (`+1 / 0 / -1` step actions) with a fixed 2-step startup delay.
- Out-of-distribution workloads (`unseen` and `percentile`/`none` Azure scale modes) cause SLA failures when traffic exceeds the training range. On unseen, the agents fail at `8.30%` (DQN) to `10.17%` (PPO_stable) SLA, and the tuned threshold fails at `12.72%`. Only target-tracking tuned on train stays under 5% there (`1.80%` SLA at `-4057.60` reward excl. scale).
- The Azure Functions trace aggregates many apps into a smooth per-minute curve, so it does not evaluate sharp per-service bursts. A fixed VM count is a strong reference on that smooth trace: `4` VMs in `mean` mode at `0.00%` SLA, against `5.87-6.51` avg VMs for the agents.

## Reproduce

```bash
# Training (all agents)
python -m src.agents.train_all

# Evaluation
python -m src.eval.run_all_eval

# Export models and dashboard data
python scripts/export_artifacts.py

# Tests (root + backend)
python -m pytest tests backend/tests

# Backend (local)
uvicorn backend.app.main:app --reload --port 8000

# Smoke test against local backend
python scripts/smoke_test.py

# Frontend (local)
cd frontend && npm install && npm run build && npm run start
```

## Repo Structure

- `configs/` — `config.yaml` (all environment, reward, baseline, and training hyperparameters)
- `src/` — Gymnasium environment, baseline, training, evaluation, and NumPy export
- `backend/` — Self-contained FastAPI app (NumPy-only inference, no `torch`/`stable-baselines3`)
- `frontend/` — Next.js (App Router, TypeScript, Tailwind, Recharts) dashboard
- `results/` — Saved models, plots, and `results/logs/final_results.md`
- `scripts/` — `smoke_test.py` and helper scripts
- `tests/` — Unit and parity tests

## Deployment

- **Backend:** Render (`backend/` root directory, `uvicorn app.main:app --host 0.0.0.0 --port $PORT`).
- **Frontend:** Vercel (`frontend/` root directory, `NEXT_PUBLIC_API_URL` pointing to the Render API).

## References

- Garí et al., "Reinforcement Learning-based Application Autoscaling in the Cloud: A Survey", arXiv:2001.09957 (verify before submission)
- Shahrad et al., "Serverless in the Wild: Characterizing and Optimizing the Serverless Workload at a Large Cloud Provider", USENIX ATC 2020
- Qiu et al., FIRM, OSDI 2020
- Qiu et al., AWARE (verify before submission)
- DRe-SCale (`github.com/SidAg26/DRe-SCale`) (verify before submission)
- "When Does Deep RL Beat Calibrated Baselines?" (venue unverified; verify before submission)
- Azure Public Dataset (CC-BY)
- Internet Traffic Archive NASA HTTP logs (July 1995; credit J. Dumoulin, KSC, and M. Arlitt and C. Williamson, University of Saskatchewan)

## Acknowledgements and Data Licences

- **Azure Public Dataset:** Licensed under CC-BY (Shahrad et al., USENIX ATC 2020).
