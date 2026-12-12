# Adaptive Cloud Autoscaling

Safe multi-objective reinforcement learning (DQN and PPO) for adaptive cloud VM autoscaling, balancing compute cost, latency SLA compliance, and scaling stability. Includes a FastAPI inference backend and a Next.js interactive dashboard.

## Overview

Cloud autoscalers must provision enough VMs to meet latency SLAs during traffic spikes while avoiding over-provisioning costs and erratic scaling oscillations. This project trains DQN and PPO agents in a custom Gymnasium environment with a 2-step VM startup delay, a safety penalty for SLA violations, and an optional scaling-stability penalty (`w_scale = 2.0`). We compare them against a tuned threshold baseline across synthetic training/unseen workloads and a real-world Azure Functions trace.

## Live Demo

- **Frontend:** https://adaptive-cloud-autoscaling.vercel.app
- **API:** https://rl-autoscaler-api.onrender.com

> Note: The Render free tier sleeps after ~15 minutes of inactivity, so the first API request can take about a minute to wake up.

![Home](docs/screenshots/home.png)

## Problem and Environment

The environment (`src/env/autoscaler_env.py`, configured via `configs/config.yaml`) models a discrete-time VM cluster with `episode_len = 500`, `min_vms = 1`, `max_vms = 20`, `initial_vms = 2`, `startup_delay = 2` steps, `vm_capacity = 50.0` req/step, `vm_cost_per_step = 1.0`, `sla_latency_threshold = 100.0` ms, `base_latency_ms = 10.0`, `queue_latency_factor = 0.5`, and `max_queue_len = 1000.0`.

- **State:** Observation vector including normalized queue length, active VMs, pending VMs (startup delay), current latency, and arrival-rate trend (`trend_window = 5`).
- **Actions:** Discrete `{-1, 0, +1}` (scale down by 1 VM, hold, scale up by 1 VM), clamped to `[min_vms, max_vms]`.
- **Reward terms and weights (`configs/config.yaml`):**
  - `w_cost = 0.5` (per-step VM cost)
  - `w_latency = 0.05` (per-step latency)
  - `w_sla = 1.0` with `sla_penalty = 50.0` (safety penalty when latency exceeds `100.0` ms)
  - `w_scale = 0.0` (unpenalised) or `w_scale = 2.0` (`stable` variants, penalizing scaling actions)

![Simulator](docs/screenshots/simulator.png)

## Methods

- **Tuned threshold baseline:** Utilization-based reactive policy. The configured defaults are `scale_up_threshold = 0.75`, `scale_down_threshold = 0.30`, `cooldown_steps = 3`; the values tuned on the train workload are `0.90`, `0.10` and `1`, found by grid search over the full search ranges in `configs/config.yaml`.
- **DQN:** Deep Q-Network (`learning_rate = 0.0005`, `buffer_size = 50000`, `batch_size = 64`, `gamma = 0.99`, `exploration_fraction = 0.2`, `target_update_interval = 500`, `total_timesteps = 100000`).
- **PPO:** Proximal Policy Optimization (`learning_rate = 0.0003`, `n_steps = 1024`, `batch_size = 64`, `gamma = 0.99`, `gae_lambda = 0.95`, `ent_coef = 0.01`, `clip_range = 0.2`, `total_timesteps = 100000`).
- **Safety penalty:** `sla_penalty = 50.0` (`w_sla = 1.0`) to keep SLA violations below the 5% target.
- **Scaling-stability penalty:** `w_scale = 2.0` (`dqn_stable`, `ppo_stable`) to suppress excessive scaling oscillations.

## Evaluation Protocol

- **Evaluation seeds:** Fresh seeds `100–104` (`eval_seeds: [100, 101, 102, 103, 104]`).
- **Training seeds:** `5` seeds (`0–4`) for main and stable agents; `3` seeds for safety-ablation (`no safety`) runs.
- **Rewards:** Reported in raw environment units (`Reward (excl. scale)` excludes the `w_scale` term for fair comparison).
- **Inference parity:** Backend (`backend/`) loads exported NumPy weights without `torch` or `stable-baselines3`, verified by parity tests.

## Results

### Train Mode (`results/logs/final_results.md`)

| Policy | Total Reward | Reward (excl. scale) | Avg Cost | Avg Latency (ms) | SLA Violation (%) | Scaling Actions | Scale Flips | Constraint Satisfied |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Threshold | -2949.91 +/- 245.05 | -2949.91 +/- 245.05 | 7.45 +/- 0.34 | 15.87 +/- 1.93 | 2.76 +/- 0.64 | 30.80 +/- 4.66 | 7.80 +/- 1.17 | True |
| DQN | -2303.39 +/- 395.49 | -2303.39 +/- 395.49 | 6.98 +/- 1.01 | 13.73 +/- 5.64 | 0.86 +/- 1.65 | 308.84 +/- 130.88 | 136.76 +/- 58.46 | True |
| PPO | -2048.33 +/- 123.78 | -2048.33 +/- 123.78 | 6.27 +/- 0.32 | 12.58 +/- 1.08 | 0.66 +/- 0.50 | 418.60 +/- 112.79 | 187.32 +/- 52.31 | True |

### Safety Ablation (`no safety`, Train Mode)

| Policy | Total Reward | Reward (excl. scale) | Avg Cost | Avg Latency (ms) | SLA Violation (%) | Scaling Actions | Scale Flips | Constraint Satisfied |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Threshold | -2949.91 +/- 245.05 | -2949.91 +/- 245.05 | 7.45 +/- 0.34 | 15.87 +/- 1.93 | 2.76 +/- 0.64 | 30.80 +/- 4.66 | 7.80 +/- 1.17 | True |
| DQN | -2303.39 +/- 395.49 | -2303.39 +/- 395.49 | 6.98 +/- 1.01 | 13.73 +/- 5.64 | 0.86 +/- 1.65 | 308.84 +/- 130.88 | 136.76 +/- 58.46 | True |
| PPO | -2048.33 +/- 123.78 | -2048.33 +/- 123.78 | 6.27 +/- 0.32 | 12.58 +/- 1.08 | 0.66 +/- 0.50 | 418.60 +/- 112.79 | 187.32 +/- 52.31 | True |

### Stable Agents (Train Mode)

| Policy | Total Reward | Reward (excl. scale) | Avg Cost | Avg Latency (ms) | SLA Violation (%) | Scaling Actions | Scale Flips | Constraint Satisfied |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Threshold (stable) | -3424.82 +/- 358.99 | -3234.82 +/- 360.71 | 8.80 +/- 0.60 | 15.75 +/- 2.88 | 2.56 +/- 1.05 | 95.00 +/- 6.78 | 14.00 +/- 4.10 | True |
| DQN_stable | -2903.69 +/- 783.19 | -2581.21 +/- 724.11 | 7.33 +/- 1.86 | 13.99 +/- 6.48 | 1.60 +/- 3.20 | 161.24 +/- 153.42 | 63.56 +/- 74.12 | True |
| PPO_stable | -2207.81 +/- 90.91 | -2128.93 +/- 86.18 | 7.04 +/- 0.65 | 11.51 +/- 1.00 | 0.33 +/- 0.40 | 39.44 +/- 19.73 | 12.76 +/- 6.42 | True |

### Unseen Mode

| Policy | Total Reward | Reward (excl. scale) | Avg Cost | Avg Latency (ms) | SLA Violation (%) | Scaling Actions | Scale Flips | Constraint Satisfied |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Threshold | -6485.89 +/- 325.07 | -6485.89 +/- 325.07 | 8.55 +/- 0.78 | 49.93 +/- 3.64 | 12.40 +/- 1.11 | 99.00 +/- 5.10 | 14.20 +/- 0.75 | False |
| Threshold (tuned on unseen) | -5199.32 +/- 279.33 | -5199.32 +/- 279.33 | 16.85 +/- 0.33 | 15.92 +/- 3.54 | 2.36 +/- 0.53 | 237.40 +/- 3.26 | 23.40 +/- 2.87 | True |
| DQN | -4794.32 +/- 1875.87 | -4794.32 +/- 1875.87 | 7.64 +/- 0.82 | 32.33 +/- 17.88 | 8.30 +/- 6.51 | 347.04 +/- 65.49 | 129.44 +/- 35.98 | False |
| PPO | -5202.40 +/- 936.24 | -5202.40 +/- 936.24 | 7.14 +/- 0.21 | 33.68 +/- 6.92 | 10.30 +/- 3.21 | 434.92 +/- 81.48 | 146.32 +/- 31.49 | False |
| DQN (no safety) | -6331.40 +/- 3249.28 | -6331.40 +/- 3249.28 | 7.05 +/- 0.70 | 46.40 +/- 30.25 | 13.64 +/- 10.68 | 335.33 +/- 97.84 | 111.93 +/- 52.46 | False |
| PPO (no safety) | -7766.41 +/- 1024.24 | -7766.41 +/- 1024.24 | 6.39 +/- 0.16 | 57.55 +/- 12.27 | 18.92 +/- 3.03 | 416.33 +/- 76.04 | 117.93 +/- 29.43 | False |
| Threshold (stable) | -5722.10 +/- 322.01 | -5446.10 +/- 311.73 | 11.16 +/- 1.07 | 31.03 +/- 2.99 | 7.52 +/- 1.23 | 138.00 +/- 7.77 | 18.20 +/- 1.83 | False |
| DQN_stable | -5902.07 +/- 2338.41 | -5456.95 +/- 2407.17 | 8.06 +/- 1.69 | 38.07 +/- 24.69 | 9.96 +/- 8.60 | 222.56 +/- 138.93 | 69.00 +/- 67.03 | False |
| PPO_stable | -5487.28 +/- 1519.95 | -5285.36 +/- 1526.98 | 7.65 +/- 0.52 | 33.22 +/- 12.02 | 10.17 +/- 5.37 | 100.96 +/- 34.04 | 22.72 +/- 6.92 | False |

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
| mean | threshold | 7.71 | 0.00 | 16 |
| mean | dqn | 5.55 | 0.00 | 179 |
| mean | ppo | 6.45 | 0.00 | 477 |
| mean | dqn_stable | 6.16 | 0.00 | 88 |
| mean | ppo_stable | 6.87 | 0.00 | 16 |
| peak | static_best | 6.00 | 4.00 | 0 |
| peak | threshold | 7.73 | 0.00 | 16 |
| peak | dqn | 5.57 | 0.00 | 179 |
| peak | ppo | 6.45 | 0.00 | 481 |
| peak | dqn_stable | 6.17 | 0.00 | 86 |
| peak | ppo_stable | 6.87 | 0.00 | 16 |
| percentile | static_best | 14.00 | 2.80 | 0 |
| percentile | threshold | 17.86 | 0.20 | 18 |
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

Every baseline is tuned by random search (300 samples, search seed 42) on tuning seeds 0-4 and evaluated on fresh seeds 100-104. The search ranges span the physical limits (utilisation 0.10-0.95, VMs 1-20, cooldown up to 20 steps, stabilisation up to 1200 s, consecutive steps up to 30, lead up to 20 steps, headroom 0.8-2.0), so a tuned value sits on an edge only when the optimum is at that limit. Profile-based baselines can only use the stored percentiles 50, 75, 90 and 95. `defaults` are the documented parameters, `tuned: train` and `tuned: unseen` are tuned on that workload, and RL rows come from the existing DQN and PPO models (no retraining). Baseline rows show mean +/- std across the 5 eval seeds; RL rows show mean +/- std across the 5 model seeds. Numbers below are copied from `results/logs/baseline_comparison.csv`.

#### Train workload, default reward

| Policy | Total Reward | Reward (excl. scale) | Avg Cost | Avg Latency (ms) | SLA Violation (%) | Scaling Actions | Scale Flips | SLA < 5% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Threshold (defaults) | -6324.89 +/- 948.00 | -6324.89 +/- 948.00 | 5.76 +/- 0.31 | 50.96 +/- 11.98 | 14.44 +/- 2.80 | 76.6 +/- 2.9 | 16.8 +/- 4.0 | False |
| Threshold (tuned: train) | -2949.91 +/- 245.05 | -2949.91 +/- 245.05 | 7.45 +/- 0.34 | 15.87 +/- 1.93 | 2.76 +/- 0.64 | 30.8 +/- 4.7 | 7.8 +/- 1.2 | True |
| HPA-style (defaults) | -3372.26 +/- 533.56 | -3372.26 +/- 533.56 | 6.41 +/- 0.44 | 20.34 +/- 3.14 | 5.04 +/- 1.60 | 150.8 +/- 23.0 | 22.8 +/- 5.6 | False |
| HPA-style (tuned: train) | -2665.22 +/- 83.29 | -2665.22 +/- 83.29 | 9.09 +/- 0.37 | 11.27 +/- 0.50 | 0.44 +/- 0.32 | 36.6 +/- 7.1 | 6.6 +/- 1.4 | True |
| Target-tracking (defaults) | -3061.71 +/- 145.09 | -3061.71 +/- 145.09 | 7.38 +/- 0.53 | 17.10 +/- 1.39 | 3.16 +/- 0.93 | 107.4 +/- 4.0 | 22.2 +/- 4.8 | True |
| Target-tracking (tuned: train) | -2723.43 +/- 275.25 | -2723.43 +/- 275.25 | 8.07 +/- 0.52 | 13.85 +/- 2.59 | 1.44 +/- 0.96 | 68.8 +/- 2.4 | 14.0 +/- 1.8 | True |
| Step-scaling (defaults) | -3365.45 +/- 350.64 | -3365.45 +/- 350.64 | 7.58 +/- 0.49 | 18.03 +/- 1.71 | 4.08 +/- 0.89 | 127.6 +/- 4.1 | 22.8 +/- 3.9 | True |
| Step-scaling (tuned: train) | -3038.82 +/- 370.87 | -3038.82 +/- 370.87 | 7.08 +/- 0.36 | 17.56 +/- 2.06 | 3.32 +/- 1.02 | 178.6 +/- 15.6 | 30.0 +/- 4.5 | True |
| Scheduled (defaults) | -3622.31 +/- 0.50 | -3622.31 +/- 0.50 | 13.49 +/- 0.00 | 10.03 +/- 0.02 | 0.00 +/- 0.00 | 92.0 +/- 0.0 | 20.0 +/- 0.0 | True |
| Scheduled (tuned: train) | -2556.81 +/- 0.50 | -2556.81 +/- 0.50 | 9.22 +/- 0.00 | 10.03 +/- 0.02 | 0.00 +/- 0.00 | 59.0 +/- 0.0 | 10.0 +/- 0.0 | True |
| Predictive (defaults) | -3259.73 +/- 137.88 | -3259.73 +/- 137.88 | 12.04 +/- 0.55 | 10.03 +/- 0.02 | 0.00 +/- 0.00 | 293.0 +/- 20.9 | 78.2 +/- 7.3 | True |
| Predictive (tuned: train) | -2006.28 +/- 65.22 | -2006.28 +/- 65.22 | 6.93 +/- 0.22 | 10.97 +/- 0.39 | 0.00 +/- 0.00 | 153.8 +/- 28.6 | 43.6 +/- 7.7 | True |
| Static (defaults) | -5329.74 +/- 787.43 | -5329.74 +/- 787.43 | 6.00 +/- 0.00 | 39.57 +/- 7.39 | 11.36 +/- 2.49 | 2.0 +/- 0.0 | 1.0 +/- 0.0 | False |
| Static (tuned: train) | -2254.11 +/- 2.35 | -2254.11 +/- 2.35 | 8.00 +/- 0.00 | 10.14 +/- 0.09 | 0.00 +/- 0.00 | 2.0 +/- 0.0 | 1.0 +/- 0.0 | True |
| DQN | -2303.39 +/- 395.49 | -2303.39 +/- 395.49 | 6.98 +/- 1.01 | 13.73 +/- 5.64 | 0.86 +/- 1.65 | 308.8 +/- 130.9 | 136.8 +/- 58.5 | True |
| PPO | -2048.33 +/- 123.78 | -2048.33 +/- 123.78 | 6.27 +/- 0.32 | 12.58 +/- 1.08 | 0.66 +/- 0.50 | 418.6 +/- 112.8 | 187.3 +/- 52.3 | True |

#### Train workload, stable reward

| Policy | Total Reward | Reward (excl. scale) | Avg Cost | Avg Latency (ms) | SLA Violation (%) | Scaling Actions | Scale Flips | SLA < 5% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Threshold (defaults) | -6478.09 +/- 945.07 | -6324.89 +/- 948.00 | 5.76 +/- 0.31 | 50.96 +/- 11.98 | 14.44 +/- 2.80 | 76.6 +/- 2.9 | 16.8 +/- 4.0 | False |
| Threshold (tuned: train) | -3011.52 +/- 250.24 | -2949.91 +/- 245.05 | 7.45 +/- 0.34 | 15.87 +/- 1.93 | 2.76 +/- 0.64 | 30.8 +/- 4.7 | 7.8 +/- 1.2 | True |
| HPA-style (defaults) | -3673.86 +/- 570.11 | -3372.26 +/- 533.56 | 6.41 +/- 0.44 | 20.34 +/- 3.14 | 5.04 +/- 1.60 | 150.8 +/- 23.0 | 22.8 +/- 5.6 | False |
| HPA-style (tuned: train) | -2738.42 +/- 93.17 | -2665.22 +/- 83.29 | 9.09 +/- 0.37 | 11.27 +/- 0.50 | 0.44 +/- 0.32 | 36.6 +/- 7.1 | 6.6 +/- 1.4 | True |
| Target-tracking (defaults) | -3276.51 +/- 142.81 | -3061.71 +/- 145.09 | 7.38 +/- 0.53 | 17.10 +/- 1.39 | 3.16 +/- 0.93 | 107.4 +/- 4.0 | 22.2 +/- 4.8 | True |
| Target-tracking (tuned: train) | -2875.57 +/- 268.03 | -2710.77 +/- 262.20 | 8.16 +/- 0.53 | 13.19 +/- 1.65 | 1.36 +/- 1.05 | 82.4 +/- 3.7 | 15.4 +/- 3.1 | True |
| Step-scaling (defaults) | -3620.65 +/- 358.23 | -3365.45 +/- 350.64 | 7.58 +/- 0.49 | 18.03 +/- 1.71 | 4.08 +/- 0.89 | 127.6 +/- 4.1 | 22.8 +/- 3.9 | True |
| Step-scaling (tuned: train) | -3396.02 +/- 393.96 | -3038.82 +/- 370.87 | 7.08 +/- 0.36 | 17.56 +/- 2.06 | 3.32 +/- 1.02 | 178.6 +/- 15.6 | 30.0 +/- 4.5 | True |
| Scheduled (defaults) | -3806.31 +/- 0.50 | -3622.31 +/- 0.50 | 13.49 +/- 0.00 | 10.03 +/- 0.02 | 0.00 +/- 0.00 | 92.0 +/- 0.0 | 20.0 +/- 0.0 | True |
| Scheduled (tuned: train) | -2674.81 +/- 0.50 | -2556.81 +/- 0.50 | 9.22 +/- 0.00 | 10.03 +/- 0.02 | 0.00 +/- 0.00 | 59.0 +/- 0.0 | 10.0 +/- 0.0 | True |
| Predictive (defaults) | -3845.73 +/- 174.95 | -3259.73 +/- 137.88 | 12.04 +/- 0.55 | 10.03 +/- 0.02 | 0.00 +/- 0.00 | 293.0 +/- 20.9 | 78.2 +/- 7.3 | True |
| Predictive (tuned: train) | -2313.88 +/- 120.90 | -2006.28 +/- 65.22 | 6.93 +/- 0.22 | 10.97 +/- 0.39 | 0.00 +/- 0.00 | 153.8 +/- 28.6 | 43.6 +/- 7.7 | True |
| Static (defaults) | -5333.74 +/- 787.43 | -5329.74 +/- 787.43 | 6.00 +/- 0.00 | 39.57 +/- 7.39 | 11.36 +/- 2.49 | 2.0 +/- 0.0 | 1.0 +/- 0.0 | False |
| Static (tuned: train) | -2258.11 +/- 2.35 | -2254.11 +/- 2.35 | 8.00 +/- 0.00 | 10.14 +/- 0.09 | 0.00 +/- 0.00 | 2.0 +/- 0.0 | 1.0 +/- 0.0 | True |
| DQN_stable | -2903.69 +/- 783.19 | -2581.21 +/- 724.11 | 7.33 +/- 1.86 | 13.99 +/- 6.48 | 1.60 +/- 3.20 | 161.2 +/- 153.4 | 63.6 +/- 74.1 | True |
| PPO_stable | -2207.81 +/- 90.91 | -2128.93 +/- 86.18 | 7.04 +/- 0.65 | 11.51 +/- 1.00 | 0.33 +/- 0.40 | 39.4 +/- 19.7 | 12.8 +/- 6.4 | True |

#### Unseen workload, default reward

| Policy | Total Reward | Reward (excl. scale) | Avg Cost | Avg Latency (ms) | SLA Violation (%) | Scaling Actions | Scale Flips | SLA < 5% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Threshold (defaults) | -8465.67 +/- 587.27 | -8465.67 +/- 587.27 | 7.99 +/- 0.78 | 74.68 +/- 10.53 | 18.40 +/- 1.46 | 93.0 +/- 4.0 | 21.0 +/- 3.3 | False |
| Threshold (tuned: unseen) | -5102.93 +/- 306.46 | -5102.93 +/- 306.46 | 16.46 +/- 0.47 | 15.92 +/- 3.54 | 2.36 +/- 0.53 | 194.8 +/- 4.7 | 23.4 +/- 2.9 | True |
| Threshold (tuned: train) | -6485.89 +/- 325.07 | -6485.89 +/- 325.07 | 8.55 +/- 0.78 | 49.93 +/- 3.64 | 12.40 +/- 1.11 | 99.0 +/- 5.1 | 14.2 +/- 0.7 | False |
| HPA-style (defaults) | -6143.44 +/- 661.72 | -6143.44 +/- 661.72 | 9.30 +/- 0.87 | 43.56 +/- 6.84 | 10.92 +/- 2.22 | 240.8 +/- 19.8 | 31.4 +/- 2.8 | False |
| HPA-style (tuned: unseen) | -3662.78 +/- 672.58 | -3662.78 +/- 672.58 | 11.51 +/- 1.57 | 14.64 +/- 3.48 | 1.68 +/- 0.92 | 26.0 +/- 4.8 | 3.6 +/- 0.8 | True |
| HPA-style (tuned: train) | -4308.71 +/- 696.90 | -4308.71 +/- 696.90 | 12.80 +/- 1.26 | 17.19 +/- 4.30 | 2.72 +/- 1.39 | 54.2 +/- 11.7 | 6.2 +/- 1.6 | True |
| Target-tracking (defaults) | -4303.35 +/- 477.32 | -4303.35 +/- 477.32 | 10.82 +/- 1.07 | 23.58 +/- 6.61 | 4.04 +/- 1.76 | 123.0 +/- 5.2 | 25.4 +/- 2.9 | True |
| Target-tracking (tuned: unseen) | -3283.56 +/- 492.11 | -3283.56 +/- 492.11 | 11.22 +/- 1.03 | 12.79 +/- 3.13 | 0.64 +/- 0.83 | 55.2 +/- 3.8 | 13.8 +/- 1.6 | True |
| Target-tracking (tuned: train) | -3497.70 +/- 311.50 | -3497.70 +/- 311.50 | 11.87 +/- 1.15 | 12.40 +/- 1.69 | 0.88 +/- 0.93 | 78.0 +/- 3.6 | 15.0 +/- 1.3 | True |
| Step-scaling (defaults) | -4806.64 +/- 211.86 | -4806.64 +/- 211.86 | 10.97 +/- 0.90 | 25.81 +/- 4.63 | 5.68 +/- 1.05 | 145.8 +/- 6.6 | 29.0 +/- 1.3 | False |
| Step-scaling (tuned: unseen) | -5099.65 +/- 286.27 | -5099.65 +/- 286.27 | 11.16 +/- 0.88 | 31.17 +/- 2.94 | 6.12 +/- 0.82 | 77.6 +/- 4.3 | 23.6 +/- 2.6 | False |
| Step-scaling (tuned: train) | -5896.87 +/- 238.62 | -5896.87 +/- 238.62 | 9.71 +/- 0.76 | 39.95 +/- 3.29 | 9.88 +/- 0.60 | 288.6 +/- 18.7 | 34.6 +/- 2.6 | False |
| Scheduled (defaults) | -3644.44 +/- 6.94 | -3644.44 +/- 6.94 | 13.56 +/- 0.00 | 10.18 +/- 0.28 | 0.00 +/- 0.00 | 117.0 +/- 0.0 | 25.0 +/- 0.0 | True |
| Scheduled (tuned: unseen) | -2582.55 +/- 8.89 | -2582.55 +/- 8.89 | 9.31 +/- 0.00 | 10.24 +/- 0.36 | 0.00 +/- 0.00 | 74.0 +/- 0.0 | 13.0 +/- 0.0 | True |
| Scheduled (tuned: train) | -2627.07 +/- 24.10 | -2627.07 +/- 24.10 | 9.25 +/- 0.00 | 12.58 +/- 0.96 | 0.00 +/- 0.00 | 74.0 +/- 0.0 | 14.0 +/- 0.0 | True |
| Predictive (defaults) | -4512.76 +/- 121.56 | -4512.76 +/- 121.56 | 14.48 +/- 0.71 | 14.49 +/- 1.35 | 2.12 +/- 0.71 | 310.8 +/- 14.4 | 53.4 +/- 7.0 | True |
| Predictive (tuned: unseen) | -3611.29 +/- 453.78 | -3611.29 +/- 453.78 | 10.15 +/- 0.88 | 16.60 +/- 2.71 | 2.64 +/- 0.90 | 261.4 +/- 15.8 | 76.4 +/- 5.6 | True |
| Predictive (tuned: train) | -4131.09 +/- 346.15 | -4131.09 +/- 346.15 | 8.88 +/- 0.64 | 21.63 +/- 1.35 | 5.48 +/- 0.79 | 283.2 +/- 28.1 | 60.4 +/- 13.0 | False |
| Static (defaults) | -13751.52 +/- 3196.55 | -13751.52 +/- 3196.55 | 6.00 +/- 0.00 | 138.44 +/- 36.21 | 35.16 +/- 9.19 | 2.0 +/- 0.0 | 1.0 +/- 0.0 | False |
| Static (tuned: unseen) | -3000.69 +/- 0.28 | -3000.69 +/- 0.28 | 11.00 +/- 0.00 | 10.01 +/- 0.01 | 0.00 +/- 0.00 | 2.0 +/- 0.0 | 1.0 +/- 0.0 | True |
| Static (tuned: train) | -7989.12 +/- 2000.39 | -7989.12 +/- 2000.39 | 8.00 +/- 0.00 | 63.94 +/- 21.03 | 17.56 +/- 5.96 | 2.0 +/- 0.0 | 1.0 +/- 0.0 | False |
| DQN | -4794.32 +/- 1875.87 | -4794.32 +/- 1875.87 | 7.64 +/- 0.82 | 32.33 +/- 17.88 | 8.30 +/- 6.51 | 347.0 +/- 65.5 | 129.4 +/- 36.0 | False |
| PPO | -5202.40 +/- 936.24 | -5202.40 +/- 936.24 | 7.14 +/- 0.21 | 33.68 +/- 6.92 | 10.30 +/- 3.21 | 434.9 +/- 81.5 | 146.3 +/- 31.5 | False |

#### Unseen workload, stable reward

| Policy | Total Reward | Reward (excl. scale) | Avg Cost | Avg Latency (ms) | SLA Violation (%) | Scaling Actions | Scale Flips | SLA < 5% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Threshold (defaults) | -8651.67 +/- 591.65 | -8465.67 +/- 587.27 | 7.99 +/- 0.78 | 74.68 +/- 10.53 | 18.40 +/- 1.46 | 93.0 +/- 4.0 | 21.0 +/- 3.3 | False |
| Threshold (tuned: unseen) | -5276.31 +/- 405.22 | -4961.91 +/- 410.45 | 15.16 +/- 0.74 | 17.32 +/- 3.92 | 2.96 +/- 1.02 | 157.2 +/- 5.7 | 21.4 +/- 1.9 | True |
| Threshold (tuned: train) | -6683.89 +/- 319.67 | -6485.89 +/- 325.07 | 8.55 +/- 0.78 | 49.93 +/- 3.64 | 12.40 +/- 1.11 | 99.0 +/- 5.1 | 14.2 +/- 0.7 | False |
| HPA-style (defaults) | -6625.04 +/- 687.01 | -6143.44 +/- 661.72 | 9.30 +/- 0.87 | 43.56 +/- 6.84 | 10.92 +/- 2.22 | 240.8 +/- 19.8 | 31.4 +/- 2.8 | False |
| HPA-style (tuned: unseen) | -3714.78 +/- 681.13 | -3662.78 +/- 672.58 | 11.51 +/- 1.57 | 14.64 +/- 3.48 | 1.68 +/- 0.92 | 26.0 +/- 4.8 | 3.6 +/- 0.8 | True |
| HPA-style (tuned: train) | -4417.11 +/- 693.89 | -4308.71 +/- 696.90 | 12.80 +/- 1.26 | 17.19 +/- 4.30 | 2.72 +/- 1.39 | 54.2 +/- 11.7 | 6.2 +/- 1.6 | True |
| Target-tracking (defaults) | -4549.35 +/- 481.34 | -4303.35 +/- 477.32 | 10.82 +/- 1.07 | 23.58 +/- 6.61 | 4.04 +/- 1.76 | 123.0 +/- 5.2 | 25.4 +/- 2.9 | True |
| Target-tracking (tuned: unseen) | -3509.92 +/- 515.26 | -3435.92 +/- 515.21 | 11.90 +/- 1.06 | 12.43 +/- 3.17 | 0.60 +/- 0.86 | 37.0 +/- 1.7 | 12.0 +/- 1.7 | True |
| Target-tracking (tuned: train) | -3841.41 +/- 377.60 | -3649.41 +/- 368.46 | 12.26 +/- 1.20 | 12.54 +/- 1.92 | 1.08 +/- 0.98 | 96.0 +/- 6.2 | 19.8 +/- 1.0 | True |
| Step-scaling (defaults) | -5098.24 +/- 214.84 | -4806.64 +/- 211.86 | 10.97 +/- 0.90 | 25.81 +/- 4.63 | 5.68 +/- 1.05 | 145.8 +/- 6.6 | 29.0 +/- 1.3 | False |
| Step-scaling (tuned: unseen) | -5254.85 +/- 289.73 | -5099.65 +/- 286.27 | 11.16 +/- 0.88 | 31.17 +/- 2.94 | 6.12 +/- 0.82 | 77.6 +/- 4.3 | 23.6 +/- 2.6 | False |
| Step-scaling (tuned: train) | -6474.07 +/- 275.21 | -5896.87 +/- 238.62 | 9.71 +/- 0.76 | 39.95 +/- 3.29 | 9.88 +/- 0.60 | 288.6 +/- 18.7 | 34.6 +/- 2.6 | False |
| Scheduled (defaults) | -3878.44 +/- 6.94 | -3644.44 +/- 6.94 | 13.56 +/- 0.00 | 10.18 +/- 0.28 | 0.00 +/- 0.00 | 117.0 +/- 0.0 | 25.0 +/- 0.0 | True |
| Scheduled (tuned: unseen) | -2730.55 +/- 8.89 | -2582.55 +/- 8.89 | 9.31 +/- 0.00 | 10.24 +/- 0.36 | 0.00 +/- 0.00 | 74.0 +/- 0.0 | 13.0 +/- 0.0 | True |
| Scheduled (tuned: train) | -2775.07 +/- 24.10 | -2627.07 +/- 24.10 | 9.25 +/- 0.00 | 12.58 +/- 0.96 | 0.00 +/- 0.00 | 74.0 +/- 0.0 | 14.0 +/- 0.0 | True |
| Predictive (defaults) | -5134.36 +/- 119.18 | -4512.76 +/- 121.56 | 14.48 +/- 0.71 | 14.49 +/- 1.35 | 2.12 +/- 0.71 | 310.8 +/- 14.4 | 53.4 +/- 7.0 | True |
| Predictive (tuned: unseen) | -4134.09 +/- 474.13 | -3611.29 +/- 453.78 | 10.15 +/- 0.88 | 16.60 +/- 2.71 | 2.64 +/- 0.90 | 261.4 +/- 15.8 | 76.4 +/- 5.6 | True |
| Predictive (tuned: train) | -4697.49 +/- 398.44 | -4131.09 +/- 346.15 | 8.88 +/- 0.64 | 21.63 +/- 1.35 | 5.48 +/- 0.79 | 283.2 +/- 28.1 | 60.4 +/- 13.0 | False |
| Static (defaults) | -13755.52 +/- 3196.55 | -13751.52 +/- 3196.55 | 6.00 +/- 0.00 | 138.44 +/- 36.21 | 35.16 +/- 9.19 | 2.0 +/- 0.0 | 1.0 +/- 0.0 | False |
| Static (tuned: unseen) | -3004.69 +/- 0.28 | -3000.69 +/- 0.28 | 11.00 +/- 0.00 | 10.01 +/- 0.01 | 0.00 +/- 0.00 | 2.0 +/- 0.0 | 1.0 +/- 0.0 | True |
| Static (tuned: train) | -7993.12 +/- 2000.39 | -7989.12 +/- 2000.39 | 8.00 +/- 0.00 | 63.94 +/- 21.03 | 17.56 +/- 5.96 | 2.0 +/- 0.0 | 1.0 +/- 0.0 | False |
| DQN_stable | -5902.07 +/- 2338.41 | -5456.95 +/- 2407.17 | 8.06 +/- 1.69 | 38.07 +/- 24.69 | 9.96 +/- 8.60 | 222.6 +/- 138.9 | 69.0 +/- 67.0 | False |
| PPO_stable | -5487.28 +/- 1519.95 | -5285.36 +/- 1526.98 | 7.65 +/- 0.52 | 33.22 +/- 12.02 | 10.17 +/- 5.37 | 101.0 +/- 34.0 | 22.7 +/- 6.9 | False |

**Reading:** In the train/default table the best baseline under 5% SLA is predictive tuned on train: reward `-2006.28 +/- 65.22`, cost `6.93 +/- 0.22`, SLA `0.00 +/- 0.00%`. `PPO` reaches `-2048.33 +/- 123.78`, cost `6.27 +/- 0.32`, SLA `0.66 +/- 0.50%`. The reward gap is `42.05`, smaller than PPO's std of `123.78`, so the two are not distinguishable on reward. On cost PPO is `0.66` cheaper, which is larger than the larger std (`0.32`), so PPO is cheaper. With the stable reward, predictive tuned on train keeps the better reward (`-2006.28 +/- 65.22` against `PPO_stable` `-2128.93 +/- 86.18`; gap `122.65`, larger than the larger std `86.18`), while the costs are not distinguishable (`6.93 +/- 0.22` against `7.04 +/- 0.65`). Static tuned on train costs `8.00 +/- 0.00` at `0.00%` SLA, and target-tracking tuned on train costs `8.07 +/- 0.52` at `1.44 +/- 0.56%` SLA. On the unseen workload no RL agent meets the 5% limit (DQN 8.30%, PPO 10.30%, DQN_stable 9.96%, PPO_stable 10.17%), so there is no RL row to compare. The threshold tuned on train fails there too (`12.40%` SLA). Baselines that stay under 5% on unseen are scheduled tuned on unseen (`9.31 +/- 0.00` avg VMs, `0.00%` SLA), target-tracking tuned on unseen (`11.22 +/- 1.03`, `0.64%`) and HPA-style tuned on unseen (`11.51 +/- 1.57`, `1.68%`). Tuning on train does not always transfer: scheduled and target-tracking tuned on train still pass, while predictive tuned on train fails (`5.48%` SLA) and static tuned on train fails (`17.56%` SLA). These are re-implemented baselines in a simulator, not AWS or Kubernetes software, and not a real cluster. One step is assumed to be 60 seconds.

## Findings

- **PPO and PPO_stable beat the tuned threshold on the training workload, but not the tuned predictive baseline:** `PPO` achieves `-2048.33 +/- 123.78` total reward, `6.27 +/- 0.32` avg cost, and `0.66 +/- 0.50%` SLA violations, and `PPO_stable` achieves `-2128.93 +/- 86.18` reward (excl. scale), `7.04 +/- 0.65` avg cost, and `0.33 +/- 0.40%` SLA violations. The tuned `Threshold` reaches `-2949.91 +/- 245.05` reward, `7.45 +/- 0.34` avg cost, and `2.76 +/- 0.64%` SLA violations. Predictive tuned on train reaches `-2006.28 +/- 65.22` reward at `6.93 +/- 0.22` cost and `0.00%` SLA. The reward gap to `PPO` is `42.05` against a larger std of `123.78` (not distinguishable); the gap to `PPO_stable` is `122.65` against a larger std of `86.18` (a real gap, and predictive is better).
- **Without the safety penalty, PPO exceeds the 5% SLA limit:** `PPO (no safety)` reaches `5.17 +/- 2.87%` SLA violations (`Constraint Satisfied: False`), whereas `PPO` with the safety penalty stays at `0.66 +/- 0.50%`.
- **Unpenalised agents scale 10-14x more often than the tuned threshold; the stability penalty removes that at higher cost:** `DQN` (`308.84 +/- 130.88`) and `PPO` (`418.60 +/- 112.79`) take 10.0x and 13.6x as many scaling actions as the tuned `Threshold` (`30.80 +/- 4.66`). Adding `w_scale = 2.0` drops `PPO_stable` to `39.44 +/- 19.73` scaling actions, with avg cost rising from `6.27 +/- 0.32` to `7.04 +/- 0.65`.
- **On the unseen workload the agents fail the 5% limit, and reactive baselines transfer better:** `DQN` (`8.30 +/- 6.51%`), `PPO` (`10.30 +/- 3.21%`), `DQN_stable` (`9.96 +/- 8.60%`) and `PPO_stable` (`10.17 +/- 5.37%`) all exceed 5% SLA, as does the threshold tuned on train (`12.40%`). Scheduled tuned on unseen (`9.31 +/- 0.00` avg VMs, `0.00%` SLA) and target-tracking tuned on unseen (`11.22 +/- 1.03`, `0.64%` SLA) stay under the limit, but static tuned on train (`17.56%`) and predictive tuned on train (`5.48%`) do not. We do not claim better generalisation.
- **On the Azure trace the hindsight-optimal static count is a strong reference:** In `mean` mode the best fixed count is `4` VMs (`0.00%` SLA, `0` actions) against `DQN` `5.87`, `PPO` `6.51` and `PPO_stable` `6.40` avg VMs (std not reported for a single run), all at `0.00%` SLA, so the fixed count costs 32-39% less than the agents. In `peak` mode it is `7` VMs at `0.00%` SLA against `PPO_stable` `9.00`. In `percentile` mode it is `14` VMs at `2.00%` SLA, while every RL agent fails (`dqn` `98.40%`, `ppo` `60.20%`, `dqn_stable` `92.20%`, `ppo_stable` `56.00%`) and `threshold` holds `0.00%` SLA at `19.00` avg VMs with `1` action. In `none` mode every policy fails at `100.00%` SLA.
- **The Azure trace is a smooth sum of many functions and does not test burst handling.**

## Limitations

- Single-cluster discrete VM model (`+1 / 0 / -1` step actions) with a fixed 2-step startup delay.
- Out-of-distribution workloads (`unseen` and `percentile`/`none` Azure scale modes) cause SLA failures when traffic exceeds the training range. On unseen, the agents fail at `8.30%` (DQN) to `10.17%` (PPO_stable) SLA.
- The Azure Functions trace aggregates many apps into a smooth per-minute curve, so it does not evaluate sharp per-service bursts. A fixed VM count is a strong reference on that smooth trace: `4` VMs in `mean` mode at `0.00%` SLA, against `5.87-6.51` avg VMs for the agents.

## Reproduce

```bash
# Training (all agents)
python -m src.train

# Evaluation
python -m src.evaluate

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
