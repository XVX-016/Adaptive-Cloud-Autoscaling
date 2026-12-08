# Safe Multi-Objective RL for Adaptive Cloud Autoscaling

## Live Demo
- **Frontend (Vercel)**: `https://rl-autoscaler.vercel.app` *(placeholder — replace with your Vercel URL)*
- **Backend API (Render)**: `https://rl-autoscaler-api.onrender.com` *(placeholder — replace with your Render URL)*

## Overview
This project trains Reinforcement Learning agents (DQN and PPO) to autoscale cloud virtual machines (VMs) under non-stationary workloads, balancing VM cost, request latency, and Service Level Agreement (SLA) violations, and compares them against a tuned rule-based threshold autoscaler.

## Problem and Environment
- **State** (5-D): `[cpu_util, queue_len, vm_count, time_of_day, recent_load_trend]`
- **Actions** (Discrete 3): `0 = scale down`, `1 = no-op`, `2 = scale up`
- **VM Range & Startup Delay**: `1` to `20` VMs (`initial_vms = 2`), `startup_delay = 2` steps, `episode_len = 500` steps
- **SLA Constraint**: Latency (`base_latency_ms = 10.0` + `queue_latency_factor = 0.5 * queue_len`) must stay at or below `100.0 ms`, with an overall SLA violation rate under `5%`.
- **Reward** (from `configs/config.yaml`):
  `reward = -(w_cost * cost) - (w_latency * latency) - (w_sla * sla_violation * sla_penalty) - (w_scale * is_scaling_action)`
  - `w_cost = 0.5` (`vm_cost_per_step = 1.0`)
  - `w_latency = 0.05`
  - `w_sla = 1.0` (`sla_penalty = 50.0`)
  - `w_scale = 0.0` (default) or `2.0` (`stable` variant)

## Methods
- **Threshold Baseline**: Rule-based autoscaler tuned via grid search on the training workload (`scale_up_threshold = 0.55`, `scale_down_threshold = 0.15`, `cooldown_steps = 1`).
- **DQN & PPO**: Trained with Stable-Baselines3 for `100,000` timesteps on CPU.
- **Safety Penalty**: Explicit `sla_penalty = 50.0` per step when latency exceeds `100.0 ms` (`w_sla = 1.0`); ablated by setting `w_sla = 0.0` (`no safety`).
- **Stability Penalty**: Adds `w_scale = 2.0` per non-no-op action (`_stable` models) to suppress excessive scaling oscillations.

## Evaluation Protocol
- **Training seeds**: 5 seeds (`0, 1, 2, 3, 4`) for main and stable agents; 3 seeds (`0, 1, 2`) for the no-safety ablation.
- **Evaluation seeds**: 5 fresh seeds (`100, 101, 102, 103, 104`), 500 steps per episode.
- **Rewards**: Reported in raw units (mean +/- std across seeds).

## Results

### Train Mode
| Policy | Total Reward | Reward (excl. scale) | Avg Cost | Avg Latency (ms) | SLA Violation (%) | Scaling Actions | Scale Flips | Constraint Satisfied |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Threshold | -3234.82 +/- 360.71 | -3234.82 +/- 360.71 | 8.80 +/- 0.60 | 15.75 +/- 2.88 | 2.56 +/- 1.05 | 95.00 +/- 6.78 | 14.00 +/- 4.10 | True |
| DQN | -2303.39 +/- 395.49 | -2303.39 +/- 395.49 | 6.98 +/- 1.01 | 13.73 +/- 5.64 | 0.86 +/- 1.65 | 308.84 +/- 130.88 | 136.76 +/- 58.46 | True |
| PPO | -2048.33 +/- 123.78 | -2048.33 +/- 123.78 | 6.27 +/- 0.32 | 12.58 +/- 1.08 | 0.66 +/- 0.50 | 418.60 +/- 112.79 | 187.32 +/- 52.31 | True |

### Unseen Mode
| Policy | Total Reward | Reward (excl. scale) | Avg Cost | Avg Latency (ms) | SLA Violation (%) | Scaling Actions | Scale Flips | Constraint Satisfied |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Threshold | -5446.10 +/- 311.73 | -5446.10 +/- 311.73 | 11.16 +/- 1.07 | 31.03 +/- 2.99 | 7.52 +/- 1.23 | 138.00 +/- 7.77 | 18.20 +/- 1.83 | False |
| Threshold (tuned on unseen) | -5446.10 +/- 311.73 | -5446.10 +/- 311.73 | 11.16 +/- 1.07 | 31.03 +/- 2.99 | 7.52 +/- 1.23 | 138.00 +/- 7.77 | 18.20 +/- 1.83 | False |
| DQN | -4794.32 +/- 1875.87 | -4794.32 +/- 1875.87 | 7.64 +/- 0.82 | 32.33 +/- 17.88 | 8.30 +/- 6.51 | 347.04 +/- 65.49 | 129.44 +/- 35.98 | False |
| PPO | -5202.40 +/- 936.24 | -5202.40 +/- 936.24 | 7.14 +/- 0.21 | 33.68 +/- 6.92 | 10.30 +/- 3.21 | 434.92 +/- 81.48 | 146.32 +/- 31.49 | False |

### Safety Ablation (Train Mode)
| Policy | Total Reward | Avg Cost | Avg Latency (ms) | SLA Violation (%) | Scaling Actions | Constraint Satisfied |
| --- | --- | --- | --- | --- | --- | --- |
| DQN (no safety) | -2479.24 +/- 577.78 | 6.28 +/- 0.79 | 15.48 +/- 5.89 | 2.09 +/- 2.49 | 310.13 +/- 121.02 | True |
| PPO (no safety) | -3127.28 +/- 758.42 | 5.20 +/- 0.35 | 21.32 +/- 5.12 | 5.17 +/- 2.87 | 382.27 +/- 101.45 | False |

### Stability Penalty (Train Mode)
| Policy | Total Reward | Reward (excl. scale) | Avg Cost | Avg Latency (ms) | SLA Violation (%) | Scaling Actions | Scale Flips | Constraint Satisfied |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Threshold (stable) | -3424.82 +/- 358.99 | -3234.82 +/- 360.71 | 8.80 +/- 0.60 | 15.75 +/- 2.88 | 2.56 +/- 1.05 | 95.00 +/- 6.78 | 14.00 +/- 4.10 | True |
| DQN_stable | -2903.69 +/- 783.19 | -2581.21 +/- 724.11 | 7.33 +/- 1.86 | 13.99 +/- 6.48 | 1.60 +/- 3.20 | 161.24 +/- 153.42 | 63.56 +/- 74.12 | True |
| PPO_stable | -2207.81 +/- 90.91 | -2128.93 +/- 86.18 | 7.04 +/- 0.65 | 11.51 +/- 1.00 | 0.33 +/- 0.40 | 39.44 +/- 19.73 | 12.76 +/- 6.42 | True |

### Spike Adaptation (`spike_metrics.csv`)
| Mode | Policy | N Spikes | Peak Latency (ms) | SLA Steps per Spike |
| --- | --- | --- | --- | --- |
| train | Threshold | 100 | 28.90 +/- 41.01 | 0.36 +/- 1.20 |
| train | DQN | 500 | 35.51 +/- 65.52 | 0.30 +/- 1.59 |
| train | PPO | 500 | 32.61 +/- 34.58 | 0.18 +/- 0.76 |
| unseen | Threshold | 80 | 59.66 +/- 119.56 | 1.23 +/- 3.27 |
| unseen | DQN | 400 | 97.10 +/- 111.57 | 2.04 +/- 3.59 |
| unseen | PPO | 400 | 125.99 +/- 103.84 | 2.71 +/- 3.16 |

### Plots
- ![Learning Curves](results/plots/learning_curves.png)
- ![Comparison Bars](results/plots/comparison_bars.png)
- ![Pareto Cost vs SLA](results/plots/pareto_cost_vs_sla.png)
- ![Safety Ablation](results/plots/safety_ablation.png)
- ![Spike Adaptation](results/plots/spike_adaptation.png)
- ![Unseen Generalization](results/plots/unseen_generalization.png)

## Findings
- PPO beats the tuned baseline on the training workload (`-2048.33` vs `-3234.82` total reward, `6.27` vs `8.80` avg cost, `0.66%` vs `2.56%` SLA violation).
- The safety penalty keeps PPO under the 5% SLA limit (`0.66%` with safety vs `5.17%` without safety).
- Unscaled agents scale 3-4x more than the baseline (`308.84` for DQN and `418.60` for PPO vs `95.00` for Threshold).
- The stability penalty fixes that at higher cost (`PPO_stable` drops to `39.44` scaling actions with `7.04` avg cost vs `6.27` for unscaled PPO).
- On the unseen workload, every policy, including the baseline, exceeds the 5% SLA limit (`7.52%` Threshold, `8.30%` DQN, `10.30%` PPO).

## Limitations
- Simulated workload, not real cloud traces.
- Agents exceed the 5% SLA limit on the unseen workload.
- Baseline tuned by grid search on the same workload family.
- Results are from 5 training seeds; the ablation used 3.

## Reproduce
Install training/evaluation dependencies:
```bash
pip install -r requirements.txt
```
Run the legacy Streamlit dashboard:
```bash
streamlit run src/dashboard/app.py
```

### Local Web App (Backend + Frontend)
**Backend (FastAPI):**
```bash
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

**Frontend (Next.js):**
```bash
cd frontend
cp .env.example .env.local   # sets NEXT_PUBLIC_API_URL=http://localhost:8000
npm install
npm run dev
```

## Deployment
### Backend on Render
1. Connect this repository to Render and use the root [`render.yaml`](render.yaml) Blueprint (or create a Web Service with `rootDir: backend`).
2. Render will run `pip install -r requirements.txt` and start `uvicorn app.main:app --host 0.0.0.0 --port $PORT` with health check `/api/health`.
3. Set `ALLOWED_ORIGINS` to your deployed Vercel frontend URL (e.g. `https://rl-autoscaler.vercel.app`).

### Frontend on Vercel
1. Import this repository in Vercel and set the **Root Directory** to `frontend`.
2. Add the environment variable `NEXT_PUBLIC_API_URL` pointing to your Render backend URL (e.g. `https://rl-autoscaler-api.onrender.com`).
3. Deploy.

### Smoke Test
Verify a deployed backend with the dependency-free smoke script:
```bash
python scripts/smoke_test.py --url https://rl-autoscaler-api.onrender.com
```

## Repo Structure
```
configs/config.yaml          # Environment, reward, workload, and training hyperparameters
src/env/                     # Gymnasium environment and workload generator
src/baselines/               # Rule-based threshold autoscaler and grid-search tuning
src/agents/                  # DQN and PPO training scripts
src/eval/                    # Evaluation, ablation, spike analysis, and plotting
src/dashboard/               # Streamlit dashboard (app.py, utils.py)
results/models/              # Trained SB3 model checkpoints (.zip)
results/logs/                # Evaluation CSVs, JSONs, and final_results.md
results/plots/               # Generated comparison and diagnostic figures
```

## References
1. Garí, Y., et al. (2020). *Reinforcement learning-based application autoscaling in the cloud: A survey*. Engineering Applications of Artificial Intelligence.
2. Qiu, H., et al. (2020). *FIRM: An Intelligent Fine-grained Resource Management Framework for SLO-Oriented Microservices*. OSDI 2020.
3. Qiu, H., et al. (2023). *AWARE: Automate Workload Autoscaling with Reinforcement Learning in Production Cloud Systems*. USENIX ATC 2023.
4. *DRe-SCale: Deep Reinforcement Learning for Cloud Autoscaling* (reference benchmark).
5. *Calibrated Baselines for RL Cloud Autoscaling* (benchmark paper).

## Trace Replay Note

The Azure Functions 2019 preset (`frontend/public/traces/azure_functions_2019_d01.csv`) represents serverless function traffic, not web server traffic, and percentile mapping rescales it to the environment's normalized load range. As a result, Trace Replay demonstrates how the trained policies cope with a real traffic shape rather than real capacity numbers.
