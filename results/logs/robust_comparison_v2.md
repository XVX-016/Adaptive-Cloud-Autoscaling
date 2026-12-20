# Robust comparison v2 (Task 33)

PPO rows use 5 model seeds, each evaluated on seeds 100-104; the table reports mean +/- std across the 5 model seeds. Baselines are deterministic and are scored on the 5 evaluation seeds.

## Model inventory (rand and fixed300k)

- dqn_rand_base: 1 models
  - dqn_seed0_rand_base.zip (300000 steps)
- dqn_rand_no_time: 1 models
  - dqn_seed0_rand_no_time.zip (300000 steps)
- dqn_rand_plus: 1 models
  - dqn_seed0_rand_plus.zip (300000 steps)
- ppo_fixed300k: 5 models
  - ppo_seed0_fixed300k.zip (300032 steps)
  - ppo_seed1_fixed300k.zip (300032 steps)
  - ppo_seed2_fixed300k.zip (300032 steps)
  - ppo_seed3_fixed300k.zip (300032 steps)
  - ppo_seed4_fixed300k.zip (300032 steps)
- ppo_rand_base: 5 models
  - ppo_seed0_rand_base.zip (300032 steps)
  - ppo_seed1_rand_base.zip (300032 steps)
  - ppo_seed2_rand_base.zip (300032 steps)
  - ppo_seed3_rand_base.zip (300032 steps)
  - ppo_seed4_rand_base.zip (300032 steps)
- ppo_rand_no_time: 5 models
  - ppo_seed0_rand_no_time.zip (300032 steps)
  - ppo_seed1_rand_no_time.zip (300032 steps)
  - ppo_seed2_rand_no_time.zip (300032 steps)
  - ppo_seed3_rand_no_time.zip (300032 steps)
  - ppo_seed4_rand_no_time.zip (300032 steps)
- ppo_rand_plus: 5 models
  - ppo_seed0_rand_plus.zip (300032 steps)
  - ppo_seed1_rand_plus.zip (300032 steps)
  - ppo_seed2_rand_plus.zip (300032 steps)
  - ppo_seed3_rand_plus.zip (300032 steps)
  - ppo_seed4_rand_plus.zip (300032 steps)

Confirmed: PPO has 5 seeds for each of rand_base, rand_no_time, rand_plus and fixed300k.

## train

| Policy | Reward (excl. scale) | Avg Cost | SLA Violation (%) | Scaling Actions | Seeds with SLA < 5% |
| --- | --- | --- | --- | --- | --- |
| PPO_stable | -2128.93 +/- 86.18 | 7.04 +/- 0.65 | 0.33 +/- 0.40 | 39.4 +/- 19.7 | 5 of 5 |
| PPO_fixed300k | -1965.85 +/- 76.49 | 6.46 +/- 0.19 | 0.21 +/- 0.24 | 53.9 +/- 16.5 | 5 of 5 |
| PPO_rand_base | -2167.57 +/- 32.89 | 7.64 +/- 0.13 | 0.00 +/- 0.00 | 19.9 +/- 9.1 | 5 of 5 |
| PPO_rand_no_time | -2300.24 +/- 68.77 | 8.19 +/- 0.28 | 0.00 +/- 0.00 | 8.6 +/- 1.9 | 5 of 5 |
| PPO_rand_plus | -2220.24 +/- 67.32 | 7.87 +/- 0.27 | 0.00 +/- 0.00 | 19.1 +/- 3.6 | 5 of 5 |

## unseen

| Policy | Reward (excl. scale) | Avg Cost | SLA Violation (%) | Scaling Actions | Seeds with SLA < 5% |
| --- | --- | --- | --- | --- | --- |
| PPO_stable | -5285.36 +/- 1526.98 | 7.65 +/- 0.52 | 10.17 +/- 5.37 | 101.0 +/- 34.0 | 1 of 5 |
| PPO_fixed300k | -6128.92 +/- 1474.16 | 7.10 +/- 0.18 | 13.27 +/- 4.70 | 142.5 +/- 42.9 | 0 of 5 |
| PPO_rand_base | -3469.84 +/- 467.37 | 8.07 +/- 0.15 | 3.81 +/- 1.65 | 88.9 +/- 19.0 | 3 of 5 |
| PPO_rand_no_time | -3032.08 +/- 230.27 | 8.75 +/- 0.36 | 1.82 +/- 1.06 | 63.2 +/- 18.0 | 5 of 5 |
| PPO_rand_plus | -3113.62 +/- 164.24 | 8.23 +/- 0.25 | 2.49 +/- 0.69 | 71.5 +/- 14.1 | 5 of 5 |

## heldout:shift_a

| Policy | Reward (excl. scale) | Avg Cost | SLA Violation (%) | Scaling Actions | Seeds with SLA < 5% |
| --- | --- | --- | --- | --- | --- |
| PPO_stable | -8640.33 +/- 2240.83 | 8.40 +/- 0.61 | 19.93 +/- 7.31 | 183.5 +/- 52.1 | 0 of 5 |
| PPO_fixed300k | -9368.88 +/- 1840.84 | 7.85 +/- 0.33 | 22.46 +/- 5.50 | 238.1 +/- 61.7 | 0 of 5 |
| PPO_rand_base | -6460.72 +/- 759.80 | 8.64 +/- 0.16 | 13.16 +/- 2.31 | 200.8 +/- 18.9 | 0 of 5 |
| PPO_rand_no_time | -5612.15 +/- 495.25 | 9.28 +/- 0.25 | 10.08 +/- 1.71 | 154.9 +/- 26.8 | 0 of 5 |
| PPO_rand_plus | -5710.22 +/- 470.02 | 8.67 +/- 0.19 | 10.83 +/- 1.73 | 170.6 +/- 18.2 | 0 of 5 |

## heldout:shift_b

| Policy | Reward (excl. scale) | Avg Cost | SLA Violation (%) | Scaling Actions | Seeds with SLA < 5% |
| --- | --- | --- | --- | --- | --- |
| PPO_stable | -13542.59 +/- 3773.88 | 9.91 +/- 0.87 | 32.49 +/- 10.42 | 127.4 +/- 61.0 | 0 of 5 |
| PPO_fixed300k | -15014.32 +/- 2324.02 | 9.26 +/- 0.93 | 37.02 +/- 6.40 | 217.0 +/- 83.3 | 0 of 5 |
| PPO_rand_base | -11417.28 +/- 1004.89 | 10.18 +/- 0.17 | 27.16 +/- 3.27 | 228.6 +/- 24.5 | 0 of 5 |
| PPO_rand_no_time | -9188.04 +/- 1105.22 | 10.53 +/- 0.17 | 20.02 +/- 3.54 | 214.7 +/- 26.3 | 0 of 5 |
| PPO_rand_plus | -11642.13 +/- 1257.35 | 10.10 +/- 0.14 | 28.13 +/- 4.28 | 212.2 +/- 23.6 | 0 of 5 |

## Criteria (a) and (b) per PPO row

(a) unseen SLA < 5.0% and unseen reward_excl_scale >= -4057.60. (b) train reward_excl_scale >= -2250.00.

### PPO_stable

- unseen reward: mean -5285.36, std 1526.98; per seed -3872.18, -7019.59, -3470.93, -7091.89, -4972.23
- unseen SLA %: mean 10.17, std 5.37; per seed 5.40, 16.28, 3.48, 16.40, 9.28
- (a): mean FAIL; seeds passing 1 of 5
- train reward: mean -2128.93, std 86.18; per seed -2106.74, -2125.57, -2284.10, -2018.53, -2109.72
- (b): mean PASS; seeds passing 4 of 5

### PPO_fixed300k

- unseen reward: mean -6128.92, std 1474.16; per seed -5026.74, -8866.78, -6425.78, -4846.79, -5478.51
- unseen SLA %: mean 13.27, std 4.70; per seed 9.72, 21.92, 14.44, 9.08, 11.20
- (a): mean FAIL; seeds passing 0 of 5
- train reward: mean -1965.85, std 76.49; per seed -1873.79, -1923.96, -2051.35, -1917.47, -2062.68
- (b): mean PASS; seeds passing 5 of 5

### PPO_rand_base

- unseen reward: mean -3469.84, std 467.37; per seed -3902.82, -3154.91, -3984.34, -3566.33, -2740.79
- unseen SLA %: mean 3.81, std 1.65; per seed 5.40, 2.56, 5.68, 4.04, 1.36
- (a): mean PASS; seeds passing 3 of 5
- train reward: mean -2167.57, std 32.89; per seed -2220.39, -2180.89, -2152.72, -2163.18, -2120.65
- (b): mean PASS; seeds passing 5 of 5

### PPO_rand_no_time

- unseen reward: mean -3032.08, std 230.27; per seed -3090.04, -2737.89, -3426.46, -3012.93, -2893.08
- unseen SLA %: mean 1.82, std 1.06; per seed 1.76, 0.40, 3.64, 2.00, 1.28
- (a): mean PASS; seeds passing 5 of 5
- train reward: mean -2300.24, std 68.77; per seed -2258.52, -2353.05, -2228.96, -2252.18, -2408.53
- (b): mean FAIL; seeds passing 1 of 5

### PPO_rand_plus

- unseen reward: mean -3113.62, std 164.24; per seed -3168.94, -2825.76, -3054.87, -3220.05, -3298.47
- unseen SLA %: mean 2.49, std 0.69; per seed 2.72, 1.20, 2.44, 2.88, 3.20
- (a): mean PASS; seeds passing 5 of 5
- train reward: mean -2220.24, std 67.32; per seed -2201.44, -2346.04, -2143.99, -2195.04, -2214.72
- (b): mean PASS; seeds passing 4 of 5

## Best robust PPO variant vs best tuned baseline

Best robust PPO variant (highest mean reward over unseen, shift_a and shift_b): PPO_rand_no_time.

Gap = agent minus baseline for reward, baseline minus agent for cost, so a positive gap favours the agent. 'not distinguishable' means |gap| is smaller than the larger of the two stds.

### unseen
  baseline Scheduled tuned on tuned_randomized
  - reward: agent -3032.08 +/- 230.27 vs Scheduled (tuned_randomized) -2585.62 +/- 7.81; gap -446.45; larger std 230.27; distinguishable
  - cost: agent 8.75 +/- 0.36 vs Scheduled (tuned_randomized) 9.32 +/- 0.00; gap +0.57; larger std 0.36; distinguishable
  baseline Target-tracking tuned on tuned_train
  - reward: agent -3032.08 +/- 230.27 vs Target-tracking (tuned_train) -4057.60 +/- 331.84; gap +1025.52; larger std 331.84; distinguishable
  - cost: agent 8.75 +/- 0.36 vs Target-tracking (tuned_train) 12.99 +/- 1.40; gap +4.24; larger std 1.40; distinguishable

### heldout:shift_a
  baseline Scheduled tuned on tuned_randomized
  - reward: agent -5612.15 +/- 495.25 vs Scheduled (tuned_randomized) -2756.95 +/- 218.54; gap -2855.19; larger std 495.25; distinguishable
  - cost: agent 9.28 +/- 0.25 vs Scheduled (tuned_randomized) 9.21 +/- 0.00; gap -0.06; larger std 0.25; not distinguishable
  baseline Target-tracking tuned on tuned_train
  - reward: agent -5612.15 +/- 495.25 vs Target-tracking (tuned_train) -4524.43 +/- 302.27; gap -1087.71; larger std 495.25; distinguishable
  - cost: agent 9.28 +/- 0.25 vs Target-tracking (tuned_train) 16.26 +/- 0.42; gap +6.99; larger std 0.42; distinguishable

### heldout:shift_b
  baseline Predictive tuned on tuned_randomized
  - reward: agent -9188.04 +/- 1105.22 vs Predictive (tuned_randomized) -5178.48 +/- 382.27; gap -4009.56; larger std 1105.22; distinguishable
  - cost: agent 10.53 +/- 0.17 vs Predictive (tuned_randomized) 14.82 +/- 1.09; gap +4.30; larger std 1.09; distinguishable
  baseline Target-tracking tuned on tuned_train
  - reward: agent -9188.04 +/- 1105.22 vs Target-tracking (tuned_train) -5531.18 +/- 443.70; gap -3656.86; larger std 1105.22; distinguishable
  - cost: agent 10.53 +/- 0.17 vs Target-tracking (tuned_train) 17.11 +/- 1.14; gap +6.59; larger std 1.14; distinguishable

## 95% bootstrap CI for PPO_rand_plus minus PPO_fixed300k (unseen)

10000 resamples over the 5 model seeds of each variant.

- SLA %: difference -10.77, 95% CI [-15.34, -7.25]; the interval excludes 0.
- reward_excl_scale: difference +3010.12, 95% CI [+1934.36, +4450.81]; the interval excludes 0.

## What the results do and do not support

**Supported:**

- Randomised training, not more training steps, explains the unseen improvement. The 300k fixed-workload control keeps SLA below 5% on 0 of 5 unseen seeds and has unseen reward -6128.92; PPO_rand_plus keeps SLA below 5% on 5 of 5 unseen seeds with reward -3113.62.
- Criterion (a) holds at the mean for PPO_rand_plus, PPO_rand_no_time and PPO_rand_base; PPO_rand_plus passes it on 5 of 5 seeds and PPO_rand_no_time on 5 of 5 seeds. Criterion (b) holds at the mean for PPO_rand_plus and PPO_rand_base; PPO_rand_no_time fails it (train reward -2300.24).
- PPO uses fewer VMs than the best tuned baseline on shift_b: cost 10.53 versus Predictive tuned on randomized_train.

**Not supported:**

- That a robust PPO agent beats the tuned baselines on unseen reward. Scheduled tuned on randomized_train scores -2585.62 versus -3032.08 for the best robust PPO variant, a gap larger than the std.
- That any PPO variant holds the SLA on the shifted loads. All five rows are above 5% on shift_a and shift_b on every seed.
- A fine ranking between the rand variants. A gap smaller than the spread of the 5 model seeds is not distinguishable, and 5 seeds give a wide bootstrap interval.
- A general claim about autoscalers outside this simulator. There are two held-out configs and five evaluation seeds, and the baselines are re-implementations inside our own simulator.
