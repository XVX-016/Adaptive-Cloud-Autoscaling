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

- **Tuned threshold baseline:** Utilization-based reactive policy (`scale_up_threshold = 0.75`, `scale_down_threshold = 0.30`, `cooldown_steps = 3`).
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
| Threshold | -3234.82 +/- 360.71 | -3234.82 +/- 360.71 | 8.80 +/- 0.60 | 15.75 +/- 2.88 | 2.56 +/- 1.05 | 95.00 +/- 6.78 | 14.00 +/- 4.10 | True |
| DQN | -2303.39 +/- 395.49 | -2303.39 +/- 395.49 | 6.98 +/- 1.01 | 13.73 +/- 5.64 | 0.86 +/- 1.65 | 308.84 +/- 130.88 | 136.76 +/- 58.46 | True |
| PPO | -2048.33 +/- 123.78 | -2048.33 +/- 123.78 | 6.27 +/- 0.32 | 12.58 +/- 1.08 | 0.66 +/- 0.50 | 418.60 +/- 112.79 | 187.32 +/- 52.31 | True |

### Safety Ablation (`no safety`, Train Mode)

| Policy | Total Reward | Reward (excl. scale) | Avg Cost | Avg Latency (ms) | SLA Violation (%) | Scaling Actions | Scale Flips | Constraint Satisfied |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DQN (no safety) | -2479.24 +/- 577.78 | -2479.24 +/- 577.78 | 6.28 +/- 0.79 | 15.48 +/- 5.89 | 2.09 +/- 2.49 | 310.13 +/- 121.02 | 129.73 +/- 68.60 | True |
| PPO (no safety) | -3127.28 +/- 758.42 | -3127.28 +/- 758.42 | 5.20 +/- 0.35 | 21.32 +/- 5.12 | 5.17 +/- 2.87 | 382.27 +/- 101.45 | 150.80 +/- 42.29 | False |

### Stable Agents (Train Mode)

| Policy | Total Reward | Reward (excl. scale) | Avg Cost | Avg Latency (ms) | SLA Violation (%) | Scaling Actions | Scale Flips | Constraint Satisfied |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Threshold (stable) | -3424.82 +/- 358.99 | -3234.82 +/- 360.71 | 8.80 +/- 0.60 | 15.75 +/- 2.88 | 2.56 +/- 1.05 | 95.00 +/- 6.78 | 14.00 +/- 4.10 | True |
| DQN_stable | -2903.69 +/- 783.19 | -2581.21 +/- 724.11 | 7.33 +/- 1.86 | 13.99 +/- 6.48 | 1.60 +/- 3.20 | 161.24 +/- 153.42 | 63.56 +/- 74.12 | True |
| PPO_stable | -2207.81 +/- 90.91 | -2128.93 +/- 86.18 | 7.04 +/- 0.65 | 11.51 +/- 1.00 | 0.33 +/- 0.40 | 39.44 +/- 19.73 | 12.76 +/- 6.42 | True |

### Unseen Mode

| Policy | Total Reward | Reward (excl. scale) | Avg Cost | Avg Latency (ms) | SLA Violation (%) | Scaling Actions | Scale Flips | Constraint Satisfied |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Threshold | -5446.10 +/- 311.73 | -5446.10 +/- 311.73 | 11.16 +/- 1.07 | 31.03 +/- 2.99 | 7.52 +/- 1.23 | 138.00 +/- 7.77 | 18.20 +/- 1.83 | False |
| Threshold (tuned on unseen) | -5446.10 +/- 311.73 | -5446.10 +/- 311.73 | 11.16 +/- 1.07 | 31.03 +/- 2.99 | 7.52 +/- 1.23 | 138.00 +/- 7.77 | 18.20 +/- 1.83 | False |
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
| mean | static_best | 6.00 | 0.00 | 0 |
| mean | threshold | 7.43 | 0.00 | 4 |
| mean | dqn | 5.87 | 0.00 | 138 |
| mean | ppo | 6.51 | 0.00 | 476 |
| mean | dqn_stable | 6.79 | 0.00 | 20 |
| mean | ppo_stable | 6.40 | 0.00 | 1 |
| peak | static_best | 10.00 | 0.00 | 0 |
| peak | threshold | 13.43 | 0.00 | 7 |
| peak | dqn | 6.73 | 0.60 | 222 |
| peak | ppo | 8.05 | 0.00 | 436 |
| peak | dqn_stable | 8.19 | 0.00 | 39 |
| peak | ppo_stable | 9.00 | 0.00 | 1 |
| percentile | static_best | 20.00 | 0.00 | 0 |
| percentile | threshold | 19.99 | 0.00 | 232 |
| percentile | dqn | 8.84 | 98.40 | 500 |
| percentile | ppo | 12.18 | 60.20 | 476 |
| percentile | dqn_stable | 10.34 | 92.20 | 33 |
| percentile | ppo_stable | 12.07 | 56.00 | 8 |
| none | static_best | 20.00 | 100.00 | 0 |
| none | threshold | 19.99 | 100.00 | 250 |
| none | dqn | 8.58 | 100.00 | 500 |
| none | ppo | 20.00 | 100.00 | 500 |
| none | dqn_stable | 12.08 | 100.00 | 8 |
| none | ppo_stable | 17.01 | 100.00 | 3 |

### Replay Robustness (`nasa_jul95_d01`, `frontend/public/data/replay_modes.json`, `all_steps`)

| Scale Mode | Policy | Avg VMs | SLA Violation (%) | Scaling Actions |
| --- | --- | --- | --- | --- |
| mean | static_best | 6.00 | 3.40 | 0 |
| mean | threshold | 9.38 | 0.00 | 50 |
| mean | dqn | 5.55 | 0.00 | 179 |
| mean | ppo | 6.45 | 0.00 | 477 |
| mean | dqn_stable | 6.16 | 0.00 | 88 |
| mean | ppo_stable | 6.87 | 0.00 | 16 |
| peak | static_best | 6.00 | 4.00 | 0 |
| peak | threshold | 9.38 | 0.00 | 50 |
| peak | dqn | 5.57 | 0.00 | 179 |
| peak | ppo | 6.45 | 0.00 | 481 |
| peak | dqn_stable | 6.17 | 0.00 | 86 |
| peak | ppo_stable | 6.87 | 0.00 | 16 |
| percentile | static_best | 13.00 | 7.40 | 0 |
| percentile | threshold | 17.43 | 0.20 | 88 |
| percentile | dqn | 7.39 | 36.40 | 385 |
| percentile | ppo | 9.04 | 15.60 | 483 |
| percentile | dqn_stable | 7.59 | 45.60 | 96 |
| percentile | ppo_stable | 8.65 | 23.80 | 34 |
| none | static_best | 2.00 | 0.00 | 0 |
| none | threshold | 2.12 | 0.00 | 59 |
| none | dqn | 5.01 | 0.00 | 34 |
| none | ppo | 4.57 | 0.00 | 449 |
| none | dqn_stable | 4.87 | 0.00 | 161 |
| none | ppo_stable | 5.98 | 0.00 | 4 |

![Replay](docs/screenshots/replay.png)

![Evidence](docs/screenshots/evidence.png)

## Findings

- **PPO and PPO_stable beat the tuned threshold on the training workload:** `PPO` achieves `-2048.33 +/- 123.78` total reward, `6.27 +/- 0.32` avg cost, and `0.66 +/- 0.50%` SLA violations, and `PPO_stable` achieves `-2128.93 +/- 86.18` reward (excl. scale), `7.04 +/- 0.65` avg cost, and `0.33 +/- 0.40%` SLA violations, compared to `Threshold` at `-3234.82 +/- 360.71` reward, `8.80 +/- 0.60` avg cost, and `2.56 +/- 1.05%` SLA violations.
- **Without the safety penalty, PPO exceeds the 5% SLA limit:** `PPO (no safety)` reaches `5.17 +/- 2.87%` SLA violations (`Constraint Satisfied: False`), whereas `PPO` with the safety penalty stays at `0.66 +/- 0.50%`.
- **Unpenalised agents scale ~3–4x more often than the baseline; the stability penalty removes that at higher cost:** `DQN` (`308.84`) and `PPO` (`418.60`) take 3.25x and 4.41x as many scaling actions as `Threshold` (`95.00`). Adding `w_scale = 2.0` drops `PPO_stable` to `39.44` scaling actions (with avg cost increasing from `6.27` to `7.04`).
- **On the unseen workload, every policy—including the baseline—exceeds 5% SLA:** `Threshold` (`7.52%`), `DQN` (`8.30%`), `PPO` (`10.30%`), `DQN_stable` (`9.96%`), and `PPO_stable` (`10.17%`) all fail the 5% constraint (`Constraint Satisfied: False`). We do not claim better generalisation.
- **On the Azure trace, results depend on the scale mapping:** In `percentile` mode, load exceeds the training range and all RL agents fail (`dqn`: `98.40%` SLA, `ppo`: `60.20%`, `dqn_stable`: `92.20%`, `ppo_stable`: `56.00%`), while `threshold` (`19.99` avg VMs) and `static_best` (`20.00` avg VMs) maintain `0.00%` SLA. In `mean` mode, `static_best` (`6.00` avg VMs, `0.00%` SLA, `0` actions) matches or beats `ppo_stable` (`6.40` avg VMs, `0.00%` SLA, `1` action) and `ppo` (`6.51` avg VMs, `0.00%` SLA, `476` actions).
- **The Azure trace is a smooth sum of many functions and does not test burst handling.**

## Limitations

- Single-cluster discrete VM model (`+1 / 0 / -1` step actions) with a fixed 2-step startup delay.
- Out-of-distribution workloads (`unseen` and `percentile`/`none` Azure scale modes) cause SLA failures when traffic exceeds the training range.
- The Azure Functions trace aggregates many apps into a smooth per-minute curve, so it does not evaluate sharp per-service bursts.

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
