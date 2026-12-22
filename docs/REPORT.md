# Adaptive cloud autoscaling under workload shift

## Registration abstract

Over ten training seeds, PPO uses about 15% fewer virtual machines than a tuned threshold rule on the training workload, with fewer SLA violations. Workload randomisation lowers SLA violations on a shifted workload from 11.5% in a matched PPO control to between 2.1% and 3.9% across PPO variants.

## Study design

Can a learned controller keep latency within the service-level agreement (SLA) while using fewer virtual machines, and does that behaviour survive a change in demand? In each 500-step simulated episode the controller can add one VM, hold or remove one. Capacity ranges from 1 to 20 VMs with a two-step startup delay. Each VM costs one unit per step. A violation is a step above 100 ms. A model passes if its average violation rate is strictly below 5%.

Proximal policy optimisation (PPO) and deep Q-learning (DQN) choose among the same three actions. The standard PPO comparisons use a 100,000-step budget. The robustness study gives PPO and DQN a 300,000-step budget each per model. Fixed controls repeat the training workload. Randomised training varies workload parameters at reset. Base keeps the control observation, no_time removes the clock and plus adds pending starts and the previous action. The unseen workload falls inside the randomisation ranges. Both held-out shifts fall outside them.

Under [Amendment 6](EXPERIMENT_PLAN.md), all five additional seeds enter the analysis alongside the original five. Each trained model contributes one average over the same five evaluation seeds. Resampling models estimates uncertainty across training runs conditional on these workloads. The five-seed results are a subset of the expanded study. Overlapping intervals alone establish neither equivalence nor a test of differences.

## Cost, latency and reward on the training workload

Default PPO uses **6.21 VMs against 7.28** for the tuned threshold rule, a reduction of about 15%. Its violation rate is 0.98% against 2.76% (Tables 8 and 1). This comparison concerns average provisioning in the simulator.

The SLA penalty reduces violations. With it, PPO averages 0.98% [0.38, 1.82]. Without it, the rate rises to 6.24% [4.50, 8.10] and **6/10 seeds exceed the limit**. The latter interval straddles 5% and 4/10 models still pass. Removing the penalty also lowers average VM use to 5.03. Neither configuration meets the unseen target in any seed.

PPO's mean reward fell from -2048.33 at five seeds to -2125.63 [-2339.80, -1979.34] at ten. The train-tuned predictive rule scores -2007.09, ahead on the point estimate and inside PPO's interval. These results give no clear reward advantage to PPO.

## What randomisation changes

At the same training budget and with the same observations, unseen violations fall from 11.48% (0/10 passing) to 3.89% (7/10) for PPO and from 10.98% (2/10) to 1.73% (10/10) for DQN. For both algorithms the base and fixed intervals are disjoint. This supports an effect of workload randomisation independent of extra training steps. Both randomised base policies use more VMs on unseen demand than their fixed controls.

PPO base remains borderline. The upper confidence bound for the mean is 4.88%, and three models miss the target. PPO plus averages 2.10% [1.65, 2.53] with 10/10 passing, and no_time also passes in 10/10. These variants change the observation as well. At five seeds no_time led plus on unseen reward (-3032.08 versus -3113.62). At ten seeds plus leads (-3002.22 versus -3108.43). Their intervals overlap. The evidence does not identify a best variant. The scheduled baseline tuned on randomised demand scores higher still (-2585.62, Table 4), using 9.32 VMs.

Applying criterion (b) to **mean training reward** at a cutoff of -2250, PPO base passes (-2123.59), plus passes narrowly (-2221.83) and no_time fails (-2277.80). Both the plus and no_time intervals cross the cutoff. All three randomised DQN means fall short.

## Where the evidence ends

DQN plus has the lowest unseen mean violation rate (1.32%, 9/10 passing). Its interval overlaps those of all randomised PPO variants on this workload. On shift_a it passes in 6/10 seeds but averages 5.73% [2.82, 9.06]. Its interval lies below even the lowest randomised PPO interval, plus at [9.55, 11.84]. This comparison is exploratory across multiple variants and workloads. **Every seed of every 300k policy fails shift_b.** The improvement within the training ranges does not establish reliable performance outside them.

The separate five-seed Lagrangian PPO experiment averaged 8.69% unseen violations (0/5 passing). The shield reduced violations at a provisioning cost that failed its fixed-capacity comparison. Trace replays measure sensitivity to demand scaling in the simulator. Neither replay nor the [read-only Kubernetes demonstration](K8S_SHADOW_PLAN.md) measures the effect of deploying a learned controller.

## Reading the evidence

All reported ± or +/- values use population SD (divisor N). For learned policies the unit is a training-seed mean. For untrained rules it is an evaluation run, even where the column says Model Seeds. Shield and trace point summaries carry no SD. Table 8 excludes the scaling penalty from reward. The default reward in Table 1 gives scaling zero weight. Older training runs may differ in hardware from the CPU extension.

Generated by `python -m scripts.make_report` from [report_tables.md](report_tables.md). Regenerate that file first with `python -m scripts.make_report_tables`. The following tables and appendix are reproduced verbatim.

## Table 8: Ten training seeds

Mean +/- population SD [95% bootstrap interval for the mean]. Each model contributes one average over evaluation seeds 100-104. Intervals use 10,000 common resamples of training seeds 0-9. Lower SLA and cost are better. Higher reward is better.

### train

| Policy | Below 5% | SLA violations (%) | Reward excl. scale | Avg cost |
| --- | --- | --- | --- | --- |
| PPO | 10/10 | 0.98 +/- 1.21 [0.38, 1.82] | -2125.63 +/- 305.83 [-2339.80, -1979.34] | 6.21 +/- 0.34 [6.00, 6.41] |
| PPO_stable | 10/10 | 0.54 +/- 0.78 [0.16, 1.10] | -2158.90 +/- 173.85 [-2281.56, -2074.06] | 6.88 +/- 0.52 [6.59, 7.22] |
| PPO_nosafety | 4/10 | 6.24 +/- 2.88 [4.50, 8.10] | -3420.00 +/- 767.12 [-3914.59, -2955.82] | 5.03 +/- 0.44 [4.75, 5.30] |
| PPO_rand_base | 10/10 | 0.00 +/- 0.00 [0.00, 0.00] | -2123.59 +/- 68.77 [-2161.86, -2077.95] | 7.46 +/- 0.29 [7.26, 7.62] |
| PPO_rand_no_time | 10/10 | 0.00 +/- 0.00 [0.00, 0.00] | -2277.80 +/- 59.02 [-2317.77, -2244.74] | 8.10 +/- 0.24 [7.96, 8.26] |
| PPO_rand_plus | 10/10 | 0.00 +/- 0.00 [0.00, 0.00] | -2221.83 +/- 54.99 [-2256.45, -2190.69] | 7.88 +/- 0.22 [7.75, 8.02] |
| PPO_fixed300k | 10/10 | 0.80 +/- 1.29 [0.12, 1.70] | -2155.90 +/- 373.92 [-2419.82, -1958.80] | 6.55 +/- 0.21 [6.42, 6.68] |
| DQN_rand_base | 10/10 | 0.04 +/- 0.12 [0.00, 0.12] | -2295.01 +/- 121.65 [-2376.77, -2225.39] | 8.12 +/- 0.48 [7.85, 8.45] |
| DQN_rand_no_time | 10/10 | 0.05 +/- 0.11 [0.00, 0.12] | -2355.39 +/- 200.86 [-2482.24, -2238.30] | 8.33 +/- 0.88 [7.80, 8.88] |
| DQN_rand_plus | 10/10 | 0.00 +/- 0.00 [0.00, 0.00] | -2354.72 +/- 256.18 [-2522.97, -2208.17] | 8.40 +/- 1.04 [7.80, 9.08] |
| DQN_fixed300k | 9/10 | 1.17 +/- 2.00 [0.27, 2.62] | -2260.66 +/- 545.47 [-2651.12, -2016.09] | 6.44 +/- 0.60 [6.07, 6.81] |

### unseen

| Policy | Below 5% | SLA violations (%) | Reward excl. scale | Avg cost |
| --- | --- | --- | --- | --- |
| PPO | 0/10 | 11.05 +/- 3.42 [9.01, 13.18] | -5428.14 +/- 1010.99 [-6057.93, -4825.50] | 7.06 +/- 0.23 [6.92, 7.21] |
| PPO_stable | 1/10 | 9.84 +/- 4.02 [7.41, 12.33] | -5192.61 +/- 1161.61 [-5915.88, -4495.03] | 7.60 +/- 0.38 [7.39, 7.86] |
| PPO_nosafety | 0/10 | 21.02 +/- 4.41 [18.39, 23.79] | -8433.89 +/- 1397.59 [-9315.46, -7599.71] | 6.27 +/- 0.29 [6.09, 6.44] |
| PPO_rand_base | 7/10 | 3.89 +/- 1.60 [2.91, 4.88] | -3463.96 +/- 433.79 [-3729.38, -3196.98] | 7.94 +/- 0.25 [7.78, 8.09] |
| PPO_rand_no_time | 10/10 | 2.20 +/- 1.18 [1.50, 2.96] | -3108.43 +/- 269.80 [-3281.32, -2952.15] | 8.58 +/- 0.35 [8.37, 8.80] |
| PPO_rand_plus | 10/10 | 2.10 +/- 0.72 [1.65, 2.53] | -3002.22 +/- 181.88 [-3113.64, -2891.98] | 8.23 +/- 0.20 [8.12, 8.36] |
| PPO_fixed300k | 0/10 | 11.48 +/- 4.10 [9.28, 14.29] | -5651.72 +/- 1292.22 [-6539.44, -4957.55] | 7.33 +/- 0.30 [7.14, 7.52] |
| DQN_rand_base | 10/10 | 1.73 +/- 1.21 [1.00, 2.48] | -2980.70 +/- 354.59 [-3195.54, -2763.88] | 8.59 +/- 0.43 [8.33, 8.86] |
| DQN_rand_no_time | 8/10 | 2.42 +/- 2.58 [0.98, 4.10] | -3259.49 +/- 640.13 [-3672.16, -2896.27] | 8.97 +/- 0.83 [8.45, 9.47] |
| DQN_rand_plus | 9/10 | 1.32 +/- 1.66 [0.43, 2.44] | -2943.25 +/- 378.83 [-3186.31, -2726.64] | 8.96 +/- 1.14 [8.27, 9.68] |
| DQN_fixed300k | 2/10 | 10.98 +/- 5.71 [7.70, 14.86] | -5527.31 +/- 1769.56 [-6734.10, -4534.33] | 7.24 +/- 0.48 [6.92, 7.50] |

### shift_a

| Policy | Below 5% | SLA violations (%) | Reward excl. scale | Avg cost |
| --- | --- | --- | --- | --- |
| PPO_rand_base | 0/10 | 13.82 +/- 2.53 [12.29, 15.41] | -6654.63 +/- 797.31 [-7151.79, -6166.30] | 8.55 +/- 0.19 [8.44, 8.68] |
| PPO_rand_no_time | 0/10 | 11.00 +/- 2.14 [9.76, 12.40] | -5859.14 +/- 624.32 [-6272.82, -5504.36] | 9.11 +/- 0.30 [8.93, 9.29] |
| PPO_rand_plus | 0/10 | 10.72 +/- 1.88 [9.55, 11.84] | -5677.19 +/- 522.65 [-5989.65, -5349.89] | 8.66 +/- 0.15 [8.58, 8.76] |
| PPO_fixed300k | 0/10 | 20.80 +/- 4.31 [18.58, 23.78] | -8881.45 +/- 1425.42 [-9872.30, -8140.36] | 8.19 +/- 0.53 [7.88, 8.54] |
| DQN_rand_base | 2/10 | 8.07 +/- 3.80 [5.65, 10.27] | -4997.27 +/- 1111.61 [-5647.56, -4304.05] | 9.03 +/- 0.54 [8.71, 9.37] |
| DQN_rand_no_time | 3/10 | 9.36 +/- 6.66 [5.36, 13.48] | -5503.27 +/- 1900.99 [-6688.62, -4375.09] | 9.48 +/- 0.77 [9.02, 9.97] |
| DQN_rand_plus | 6/10 | 5.73 +/- 5.13 [2.82, 9.06] | -4370.57 +/- 1411.84 [-5279.24, -3574.32] | 9.27 +/- 1.10 [8.61, 9.96] |
| DQN_fixed300k | 0/10 | 22.24 +/- 7.88 [17.59, 27.48] | -9384.33 +/- 2631.91 [-11152.35, -7838.84] | 7.96 +/- 0.62 [7.54, 8.30] |

### shift_b

| Policy | Below 5% | SLA violations (%) | Reward excl. scale | Avg cost |
| --- | --- | --- | --- | --- |
| PPO_rand_base | 0/10 | 27.44 +/- 2.64 [25.78, 29.00] | -11568.91 +/- 858.60 [-12074.71, -11029.10] | 10.16 +/- 0.14 [10.08, 10.25] |
| PPO_rand_no_time | 0/10 | 22.15 +/- 4.05 [19.56, 24.59] | -9842.73 +/- 1244.37 [-10591.95, -9047.68] | 10.40 +/- 0.22 [10.27, 10.54] |
| PPO_rand_plus | 0/10 | 27.89 +/- 3.08 [26.00, 29.74] | -11556.11 +/- 899.35 [-12081.56, -11010.37] | 10.10 +/- 0.11 [10.04, 10.17] |
| PPO_fixed300k | 0/10 | 32.43 +/- 8.10 [27.24, 37.33] | -13445.89 +/- 2721.28 [-15137.88, -11761.80] | 9.75 +/- 0.96 [9.11, 10.33] |
| DQN_rand_base | 0/10 | 28.60 +/- 9.63 [22.32, 34.12] | -12150.71 +/- 3109.39 [-13959.57, -10152.21] | 10.40 +/- 0.71 [9.97, 10.84] |
| DQN_rand_no_time | 0/10 | 21.49 +/- 12.32 [14.12, 29.37] | -9932.91 +/- 4016.28 [-12513.95, -7556.64] | 10.53 +/- 1.15 [9.81, 11.24] |
| DQN_rand_plus | 0/10 | 25.58 +/- 10.11 [19.18, 31.66] | -11007.78 +/- 3226.64 [-12972.25, -8998.36] | 10.56 +/- 0.69 [10.16, 10.99] |
| DQN_fixed300k | 0/10 | 35.25 +/- 8.03 [30.73, 40.49] | -14474.86 +/- 2838.47 [-16337.45, -12872.88] | 9.35 +/- 1.05 [8.63, 9.91] |

*Sources: results/logs/study_{standard,ppo,dqn}_0_1_2_3_4_5_6_7_8_9.csv*

## Appendix: Original five-seed results and supporting tables

Codex inspected partial seed-10 logs before Revision 5.2, which preceded the completed tuning results and left selection and success criteria unchanged.

## Table 1: Baselines vs RL (Default Reward)

### Train Mode

| Policy | Variant | Model Seeds | Total Reward | Avg Cost | Avg Latency (ms) | SLA Violation (%) | Scaling Actions | Safe |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Threshold | defaults | 5 | -6324.89 +/- 948.00 | 5.76 +/- 0.31 | 50.96 +/- 11.98 | 14.44 +/- 2.80 | 76.60 +/- 2.94 | False |
| Threshold | tuned | 5 | -2910.14 +/- 228.65 | 7.28 +/- 0.28 | 16.00 +/- 2.03 | 2.76 +/- 0.64 | 29.00 +/- 3.58 | True |
| HPA-style | defaults | 5 | -3372.26 +/- 533.56 | 6.41 +/- 0.44 | 20.34 +/- 3.14 | 5.04 +/- 1.60 | 150.80 +/- 23.03 | False |
| HPA-style | tuned: train | 5 | -2502.54 +/- 173.86 | 8.37 +/- 0.28 | 11.59 +/- 1.06 | 0.48 +/- 0.48 | 36.80 +/- 6.14 | True |
| Target-tracking | defaults | 5 | -3061.71 +/- 145.09 | 7.38 +/- 0.53 | 17.10 +/- 1.39 | 3.16 +/- 0.93 | 107.40 +/- 4.03 | True |
| Target-tracking | tuned: train | 5 | -2714.02 +/- 245.08 | 8.69 +/- 0.67 | 12.44 +/- 1.43 | 0.92 +/- 0.84 | 117.40 +/- 2.58 | True |
| Step-scaling | defaults | 5 | -3365.45 +/- 350.64 | 7.58 +/- 0.49 | 18.03 +/- 1.71 | 4.08 +/- 0.89 | 127.60 +/- 4.13 | True |
| Step-scaling | tuned: train | 5 | -3038.82 +/- 370.87 | 7.08 +/- 0.36 | 17.56 +/- 2.06 | 3.32 +/- 1.02 | 178.60 +/- 15.63 | True |
| Scheduled | defaults | 5 | -3622.31 +/- 0.50 | 13.49 +/- 0.00 | 10.03 +/- 0.02 | 0.00 +/- 0.00 | 92.00 +/- 0.00 | True |
| Scheduled | tuned: train | 5 | -2563.31 +/- 0.50 | 9.25 +/- 0.00 | 10.03 +/- 0.02 | 0.00 +/- 0.00 | 58.00 +/- 0.00 | True |
| Predictive | defaults | 5 | -3259.73 +/- 137.88 | 12.04 +/- 0.55 | 10.03 +/- 0.02 | 0.00 +/- 0.00 | 293.00 +/- 20.86 | True |
| Predictive | tuned: train | 5 | -2007.09 +/- 61.84 | 6.94 +/- 0.22 | 10.93 +/- 0.26 | 0.00 +/- 0.00 | 150.80 +/- 28.10 | True |
| Static | defaults | 5 | -5329.74 +/- 787.43 | 6.00 +/- 0.00 | 39.57 +/- 7.39 | 11.36 +/- 2.49 | 2.00 +/- 0.00 | False |
| Static | tuned: train | 5 | -2254.11 +/- 2.35 | 8.00 +/- 0.00 | 10.14 +/- 0.09 | 0.00 +/- 0.00 | 2.00 +/- 0.00 | True |
| DQN | rl | 5 | -2303.39 +/- 395.49 | 6.98 +/- 1.01 | 13.73 +/- 5.64 | 0.86 +/- 1.65 | 308.84 +/- 130.88 | True |
| PPO | rl | 5 | -2048.33 +/- 123.78 | 6.27 +/- 0.32 | 12.58 +/- 1.08 | 0.66 +/- 0.50 | 418.60 +/- 112.79 | True |

### Unseen Mode

| Policy | Variant | Model Seeds | Total Reward | Avg Cost | Avg Latency (ms) | SLA Violation (%) | Scaling Actions | Safe |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Threshold | defaults | 5 | -8465.67 +/- 587.27 | 7.99 +/- 0.78 | 74.68 +/- 10.53 | 18.40 +/- 1.46 | 93.00 +/- 4.00 | False |
| Threshold | tuned | 5 | -6532.33 +/- 340.41 | 8.36 +/- 0.75 | 50.53 +/- 4.11 | 12.72 +/- 1.15 | 96.60 +/- 5.46 | False |
| HPA-style | defaults | 5 | -6143.44 +/- 661.72 | 9.30 +/- 0.87 | 43.56 +/- 6.84 | 10.92 +/- 2.22 | 240.80 +/- 19.78 | False |
| HPA-style | tuned: unseen | 5 | -3617.24 +/- 538.04 | 12.36 +/- 1.31 | 12.28 +/- 2.01 | 0.88 +/- 0.77 | 24.80 +/- 3.97 | True |
| HPA-style | tuned: train | 5 | -5559.23 +/- 205.88 | 9.91 +/- 0.72 | 37.27 +/- 4.90 | 8.60 +/- 0.90 | 146.00 +/- 12.23 | False |
| Target-tracking | defaults | 5 | -4303.35 +/- 477.32 | 10.82 +/- 1.07 | 23.58 +/- 6.61 | 4.04 +/- 1.76 | 123.00 +/- 5.18 | True |
| Target-tracking | tuned: unseen | 5 | -3407.62 +/- 328.57 | 10.30 +/- 0.68 | 15.27 +/- 3.06 | 1.80 +/- 1.02 | 30.80 +/- 1.17 | True |
| Target-tracking | tuned: train | 5 | -4057.60 +/- 331.84 | 12.99 +/- 1.40 | 14.36 +/- 3.61 | 1.80 +/- 1.28 | 139.80 +/- 7.93 | True |
| Step-scaling | defaults | 5 | -4806.64 +/- 211.86 | 10.97 +/- 0.90 | 25.81 +/- 4.63 | 5.68 +/- 1.05 | 145.80 +/- 6.55 | False |
| Step-scaling | tuned: unseen | 5 | -4810.59 +/- 362.28 | 11.26 +/- 0.93 | 26.59 +/- 7.06 | 5.32 +/- 1.49 | 100.20 +/- 4.75 | False |
| Step-scaling | tuned: train | 5 | -5896.87 +/- 238.62 | 9.71 +/- 0.76 | 39.95 +/- 3.29 | 9.88 +/- 0.60 | 288.60 +/- 18.73 | False |
| Scheduled | defaults | 5 | -3644.44 +/- 6.94 | 13.56 +/- 0.00 | 10.18 +/- 0.28 | 0.00 +/- 0.00 | 117.00 +/- 0.00 | True |
| Scheduled | tuned: unseen | 5 | -2583.93 +/- 7.44 | 9.32 +/- 0.00 | 10.20 +/- 0.30 | 0.00 +/- 0.00 | 74.00 +/- 0.00 | True |
| Scheduled | tuned: train | 5 | -4923.37 +/- 1094.52 | 9.21 +/- 0.00 | 28.07 +/- 8.89 | 7.68 +/- 3.50 | 74.00 +/- 0.00 | False |
| Predictive | defaults | 5 | -4512.76 +/- 121.56 | 14.48 +/- 0.71 | 14.49 +/- 1.35 | 2.12 +/- 0.71 | 310.80 +/- 14.40 | True |
| Predictive | tuned: unseen | 5 | -3589.64 +/- 461.03 | 9.92 +/- 0.87 | 16.76 +/- 2.19 | 2.76 +/- 1.02 | 268.80 +/- 14.69 | True |
| Predictive | tuned: train | 5 | -4225.95 +/- 559.92 | 8.84 +/- 0.62 | 22.21 +/- 2.42 | 5.84 +/- 1.69 | 284.00 +/- 26.96 | False |
| Static | defaults | 5 | -13751.52 +/- 3196.55 | 6.00 +/- 0.00 | 138.44 +/- 36.21 | 35.16 +/- 9.19 | 2.00 +/- 0.00 | False |
| Static | tuned: unseen | 5 | -3000.69 +/- 0.28 | 11.00 +/- 0.00 | 10.01 +/- 0.01 | 0.00 +/- 0.00 | 2.00 +/- 0.00 | True |
| Static | tuned: train | 5 | -7989.12 +/- 2000.39 | 8.00 +/- 0.00 | 63.94 +/- 21.03 | 17.56 +/- 5.96 | 2.00 +/- 0.00 | False |
| DQN | rl | 5 | -4794.32 +/- 1875.87 | 7.64 +/- 0.82 | 32.33 +/- 17.88 | 8.30 +/- 6.51 | 347.04 +/- 65.49 | False |
| PPO | rl | 5 | -5202.40 +/- 936.24 | 7.14 +/- 0.21 | 33.68 +/- 6.92 | 10.30 +/- 3.21 | 434.92 +/- 81.48 | False |

*Source: `results/logs/baseline_comparison.csv`*

## Table 2: Safety Ablation

### Train Mode

| Policy | Model Seeds | Seeds < 5% SLA | Total Reward | Avg Cost | Avg Latency (ms) | SLA Violation (%) | Scaling Actions | Safe |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Threshold | 5 | 5/5 | -2910.14 +/- 228.65 | 7.28 +/- 0.28 | 16.00 +/- 2.03 | 2.76 +/- 0.64 | 29.00 +/- 3.58 | True |
| DQN | 5 | 5/5 | -2303.39 +/- 395.49 | 6.98 +/- 1.01 | 13.73 +/- 5.64 | 0.86 +/- 1.65 | 308.84 +/- 130.88 | True |
| PPO | 5 | 5/5 | -2048.33 +/- 123.78 | 6.27 +/- 0.32 | 12.58 +/- 1.08 | 0.66 +/- 0.50 | 418.60 +/- 112.79 | True |
| DQN (no safety) | 5 | 4/5 | -2528.46 +/- 585.56 | 6.26 +/- 0.73 | 15.88 +/- 5.79 | 2.26 +/- 2.48 | 355.60 +/- 117.92 | True |
| PPO (no safety) | 5 | 2/5 | -3377.32 +/- 689.76 | 5.04 +/- 0.36 | 23.32 +/- 4.89 | 6.14 +/- 2.63 | 429.36 +/- 97.48 | False |

### Unseen Mode

| Policy | Model Seeds | Seeds < 5% SLA | Total Reward | Avg Cost | Avg Latency (ms) | SLA Violation (%) | Scaling Actions | Safe |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Threshold | 5 | 0/5 | -6532.33 +/- 340.41 | 8.36 +/- 0.75 | 50.53 +/- 4.11 | 12.72 +/- 1.15 | 96.60 +/- 5.46 | False |
| DQN | 5 | 2/5 | -4794.32 +/- 1875.87 | 7.64 +/- 0.82 | 32.33 +/- 17.88 | 8.30 +/- 6.51 | 347.04 +/- 65.49 | False |
| PPO | 5 | 0/5 | -5202.40 +/- 936.24 | 7.14 +/- 0.21 | 33.68 +/- 6.92 | 10.30 +/- 3.21 | 434.92 +/- 81.48 | False |
| DQN (no safety) | 5 | 0/5 | -7016.22 +/- 3523.21 | 6.88 +/- 0.75 | 51.86 +/- 31.65 | 16.00 +/- 11.68 | 354.20 +/- 79.23 | False |
| PPO (no safety) | 5 | 0/5 | -8379.52 +/- 1347.53 | 6.26 +/- 0.24 | 63.09 +/- 14.28 | 20.95 +/- 4.21 | 443.52 +/- 68.38 | False |

*Sources: `results/logs/final_results.csv`, `results/logs/final_results_per_seed.csv`*

## Table 3: Stable Agents (w_scale = 2.0)

### Train Mode

| Policy | Model Seeds | Total Reward | Reward (excl. scale) | Avg Cost | Avg Latency (ms) | SLA Violation (%) | Scale Flips | Safe |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DQN_stable | 5 | -2903.69 +/- 783.19 | -2581.21 +/- 724.11 | 7.33 +/- 1.86 | 13.99 +/- 6.48 | 1.60 +/- 3.20 | 63.56 +/- 74.12 | True |
| PPO_stable | 5 | -2207.81 +/- 90.91 | -2128.93 +/- 86.18 | 7.04 +/- 0.65 | 11.51 +/- 1.00 | 0.33 +/- 0.40 | 12.76 +/- 6.42 | True |
### Unseen Mode

| Policy | Model Seeds | Total Reward | Reward (excl. scale) | Avg Cost | Avg Latency (ms) | SLA Violation (%) | Scale Flips | Safe |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DQN_stable | 5 | -5902.07 +/- 2338.41 | -5456.95 +/- 2407.17 | 8.06 +/- 1.69 | 38.07 +/- 24.69 | 9.96 +/- 8.60 | 69.00 +/- 67.03 | False |
| PPO_stable | 5 | -5487.28 +/- 1519.95 | -5285.36 +/- 1526.98 | 7.65 +/- 0.52 | 33.22 +/- 12.02 | 10.17 +/- 5.37 | 22.72 +/- 6.92 | False |


*Source: `results/logs/final_results.md`*

## Table 4: Robustness & Domain Randomization

### train

| Policy | Source | Model Seeds | Reward (excl. scale) | Avg Cost | SLA Violation (%) | Scaling Actions | Seeds < 5% SLA |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PPO_stable | existing_stable | 5 | -2128.93 +/- 86.18 | 7.04 +/- 0.65 | 0.33 +/- 0.40 | 39.44 +/- 19.73 | 5/5 |
| PPO_fixed300k | fixed300k | 5 | -1965.85 +/- 76.49 | 6.46 +/- 0.19 | 0.21 +/- 0.24 | 53.88 +/- 16.52 | 5/5 |
| PPO_rand_base | robust | 5 | -2167.57 +/- 32.89 | 7.64 +/- 0.13 | 0.00 +/- 0.00 | 19.88 +/- 9.12 | 5/5 |
| PPO_rand_no_time | robust | 5 | -2300.24 +/- 68.77 | 8.19 +/- 0.28 | 0.00 +/- 0.00 | 8.64 +/- 1.87 | 5/5 |
| PPO_rand_plus | robust | 5 | -2220.24 +/- 67.32 | 7.87 +/- 0.27 | 0.00 +/- 0.00 | 19.08 +/- 3.58 | 5/5 |

### unseen

| Policy | Source | Model Seeds | Reward (excl. scale) | Avg Cost | SLA Violation (%) | Scaling Actions | Seeds < 5% SLA |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PPO_stable | existing_stable | 5 | -5285.36 +/- 1526.98 | 7.65 +/- 0.52 | 10.17 +/- 5.37 | 100.96 +/- 34.04 | 1/5 |
| PPO_fixed300k | fixed300k | 5 | -6128.92 +/- 1474.16 | 7.10 +/- 0.18 | 13.27 +/- 4.70 | 142.52 +/- 42.90 | 0/5 |
| PPO_rand_base | robust | 5 | -3469.84 +/- 467.37 | 8.07 +/- 0.15 | 3.81 +/- 1.65 | 88.92 +/- 19.02 | 3/5 |
| PPO_rand_no_time | robust | 5 | -3032.08 +/- 230.27 | 8.75 +/- 0.36 | 1.82 +/- 1.06 | 63.16 +/- 17.97 | 5/5 |
| PPO_rand_plus | robust | 5 | -3113.62 +/- 164.24 | 8.23 +/- 0.25 | 2.49 +/- 0.69 | 71.52 +/- 14.13 | 5/5 |
| Threshold | tuned_train | 5 | -6532.33 +/- 340.41 | 8.36 +/- 0.75 | 12.72 +/- 1.15 | 96.60 +/- 5.46 | 0/5 |
| Threshold | tuned_randomized | 5 | -5468.97 +/- 296.53 | 10.56 +/- 1.22 | 8.00 +/- 1.02 | 110.20 +/- 5.98 | 0/5 |
| HPA-style | tuned_train | 5 | -5559.23 +/- 205.88 | 9.91 +/- 0.72 | 8.60 +/- 0.90 | 146.00 +/- 12.23 | 0/5 |
| HPA-style | tuned_randomized | 5 | -4083.86 +/- 457.61 | 11.97 +/- 1.27 | 2.56 +/- 1.27 | 46.80 +/- 11.27 | 5/5 |
| Target-tracking | tuned_train | 5 | -4057.60 +/- 331.84 | 12.99 +/- 1.40 | 1.80 +/- 1.28 | 139.80 +/- 7.93 | 5/5 |
| Target-tracking | tuned_randomized | 5 | -3434.06 +/- 456.07 | 12.24 +/- 1.21 | 0.36 +/- 0.72 | 66.20 +/- 2.32 | 5/5 |
| Step-scaling | tuned_train | 5 | -5896.87 +/- 238.62 | 9.71 +/- 0.76 | 9.88 +/- 0.60 | 288.60 +/- 18.73 | 0/5 |
| Step-scaling | tuned_randomized | 5 | -4717.98 +/- 396.63 | 11.18 +/- 1.13 | 5.20 +/- 1.73 | 117.60 +/- 4.67 | 2/5 |
| Scheduled | tuned_train | 5 | -4923.37 +/- 1094.52 | 9.21 +/- 0.00 | 7.68 +/- 3.50 | 74.00 +/- 0.00 | 2/5 |
| Scheduled | tuned_randomized | 5 | -2585.62 +/- 7.81 | 9.32 +/- 0.00 | 0.00 +/- 0.00 | 74.00 +/- 0.00 | 5/5 |
| Predictive | tuned_train | 5 | -4225.95 +/- 559.92 | 8.84 +/- 0.62 | 5.84 +/- 1.69 | 284.00 +/- 26.96 | 3/5 |
| Predictive | tuned_randomized | 5 | -3589.64 +/- 461.03 | 9.92 +/- 0.87 | 2.76 +/- 1.02 | 268.80 +/- 14.69 | 5/5 |
| Static | tuned_train | 5 | -7980.02 +/- 2001.11 | 7.96 +/- 0.00 | 17.56 +/- 5.96 | 8.00 +/- 0.00 | 0/5 |
| Static | tuned_randomized | 5 | -3180.99 +/- 273.79 | 9.93 +/- 0.00 | 1.36 +/- 0.86 | 10.00 +/- 0.00 | 5/5 |

### heldout:shift_a

| Policy | Source | Model Seeds | Reward (excl. scale) | Avg Cost | SLA Violation (%) | Scaling Actions | Seeds < 5% SLA |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PPO_stable | existing_stable | 5 | -8640.33 +/- 2240.83 | 8.40 +/- 0.61 | 19.93 +/- 7.31 | 183.52 +/- 52.08 | 0/5 |
| PPO_fixed300k | fixed300k | 5 | -9368.88 +/- 1840.84 | 7.85 +/- 0.33 | 22.46 +/- 5.50 | 238.12 +/- 61.71 | 0/5 |
| PPO_rand_base | robust | 5 | -6460.72 +/- 759.80 | 8.64 +/- 0.16 | 13.16 +/- 2.31 | 200.76 +/- 18.93 | 0/5 |
| PPO_rand_no_time | robust | 5 | -5612.15 +/- 495.25 | 9.28 +/- 0.25 | 10.08 +/- 1.71 | 154.92 +/- 26.78 | 0/5 |
| PPO_rand_plus | robust | 5 | -5710.22 +/- 470.02 | 8.67 +/- 0.19 | 10.83 +/- 1.73 | 170.64 +/- 18.21 | 0/5 |
| Threshold | tuned_train | 5 | -7521.97 +/- 429.64 | 10.15 +/- 0.32 | 14.52 +/- 1.63 | 109.20 +/- 7.05 | 0/5 |
| Threshold | tuned_randomized | 5 | -5693.97 +/- 425.49 | 12.84 +/- 0.56 | 6.80 +/- 1.11 | 119.20 +/- 7.88 | 0/5 |
| HPA-style | tuned_train | 5 | -6429.04 +/- 525.74 | 11.86 +/- 0.47 | 9.84 +/- 1.45 | 191.60 +/- 12.18 | 0/5 |
| HPA-style | tuned_randomized | 5 | -4471.79 +/- 330.96 | 14.36 +/- 0.54 | 2.00 +/- 0.58 | 20.60 +/- 1.36 | 5/5 |
| Target-tracking | tuned_train | 5 | -4524.44 +/- 302.27 | 16.26 +/- 0.42 | 0.60 +/- 0.76 | 150.80 +/- 3.37 | 5/5 |
| Target-tracking | tuned_randomized | 5 | -4498.64 +/- 316.91 | 15.09 +/- 0.36 | 1.52 +/- 0.72 | 70.40 +/- 1.50 | 5/5 |
| Step-scaling | tuned_train | 5 | -6180.08 +/- 663.53 | 12.21 +/- 0.48 | 8.72 +/- 1.64 | 291.80 +/- 10.01 | 0/5 |
| Step-scaling | tuned_randomized | 5 | -4967.20 +/- 254.51 | 14.16 +/- 0.59 | 3.32 +/- 0.45 | 109.40 +/- 3.93 | 5/5 |
| Scheduled | tuned_train | 5 | -8983.50 +/- 825.98 | 9.08 +/- 0.00 | 20.68 +/- 2.67 | 172.00 +/- 0.00 | 0/5 |
| Scheduled | tuned_randomized | 5 | -2756.95 +/- 218.54 | 9.21 +/- 0.00 | 0.44 +/- 0.70 | 172.00 +/- 0.00 | 5/5 |
| Predictive | tuned_train | 5 | -5459.22 +/- 317.91 | 10.31 +/- 0.36 | 8.56 +/- 0.89 | 374.80 +/- 11.43 | 0/5 |
| Predictive | tuned_randomized | 5 | -3931.93 +/- 317.14 | 12.12 +/- 0.40 | 1.96 +/- 0.85 | 368.80 +/- 11.14 | 5/5 |
| Static | tuned_train | 5 | -12543.37 +/- 922.73 | 7.96 +/- 0.00 | 30.60 +/- 2.75 | 8.00 +/- 0.00 | 0/5 |
| Static | tuned_randomized | 5 | -6260.52 +/- 501.75 | 9.93 +/- 0.00 | 11.76 +/- 1.68 | 10.00 +/- 0.00 | 0/5 |

### heldout:shift_b

| Policy | Source | Model Seeds | Reward (excl. scale) | Avg Cost | SLA Violation (%) | Scaling Actions | Seeds < 5% SLA |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PPO_stable | existing_stable | 5 | -13542.59 +/- 3773.88 | 9.91 +/- 0.87 | 32.49 +/- 10.42 | 127.40 +/- 60.99 | 0/5 |
| PPO_fixed300k | fixed300k | 5 | -15014.32 +/- 2324.02 | 9.26 +/- 0.93 | 37.02 +/- 6.40 | 217.04 +/- 83.32 | 0/5 |
| PPO_rand_base | robust | 5 | -11417.28 +/- 1004.89 | 10.18 +/- 0.17 | 27.16 +/- 3.27 | 228.60 +/- 24.53 | 0/5 |
| PPO_rand_no_time | robust | 5 | -9188.04 +/- 1105.22 | 10.53 +/- 0.17 | 20.02 +/- 3.54 | 214.72 +/- 26.34 | 0/5 |
| PPO_rand_plus | robust | 5 | -11642.13 +/- 1257.35 | 10.10 +/- 0.14 | 28.13 +/- 4.28 | 212.16 +/- 23.62 | 0/5 |
| Threshold | tuned_train | 5 | -5794.86 +/- 364.99 | 15.56 +/- 0.67 | 5.04 +/- 0.54 | 16.40 +/- 0.49 | 1/5 |
| Threshold | tuned_randomized | 5 | -6368.13 +/- 382.44 | 18.30 +/- 0.47 | 4.64 +/- 0.90 | 53.20 +/- 7.88 | 2/5 |
| HPA-style | tuned_train | 5 | -5601.78 +/- 456.59 | 18.13 +/- 0.89 | 2.64 +/- 0.73 | 19.40 +/- 1.02 | 5/5 |
| HPA-style | tuned_randomized | 5 | -5591.59 +/- 536.26 | 18.09 +/- 1.18 | 2.64 +/- 0.73 | 19.00 +/- 0.89 | 5/5 |
| Target-tracking | tuned_train | 5 | -5531.18 +/- 443.70 | 17.11 +/- 1.14 | 3.28 +/- 1.89 | 112.00 +/- 14.03 | 4/5 |
| Target-tracking | tuned_randomized | 5 | -5447.69 +/- 288.74 | 16.94 +/- 0.88 | 3.12 +/- 0.27 | 62.40 +/- 3.07 | 5/5 |
| Step-scaling | tuned_train | 5 | -6804.32 +/- 921.60 | 13.85 +/- 1.04 | 9.76 +/- 2.57 | 243.60 +/- 25.05 | 0/5 |
| Step-scaling | tuned_randomized | 5 | -5807.64 +/- 178.79 | 15.65 +/- 1.07 | 4.88 +/- 0.71 | 127.20 +/- 9.09 | 3/5 |
| Scheduled | tuned_train | 5 | -16658.57 +/- 3094.13 | 9.25 +/- 0.00 | 40.68 +/- 8.91 | 58.00 +/- 0.00 | 0/5 |
| Scheduled | tuned_randomized | 5 | -17871.17 +/- 3450.71 | 9.26 +/- 0.00 | 43.92 +/- 9.81 | 57.00 +/- 0.00 | 0/5 |
| Predictive | tuned_train | 5 | -9780.39 +/- 1204.35 | 12.09 +/- 1.17 | 19.24 +/- 3.20 | 345.00 +/- 20.62 | 0/5 |
| Predictive | tuned_randomized | 5 | -5178.48 +/- 382.27 | 14.82 +/- 1.09 | 3.84 +/- 1.10 | 249.80 +/- 15.90 | 4/5 |
| Static | tuned_train | 5 | -19473.92 +/- 3785.37 | 7.96 +/- 0.00 | 49.00 +/- 10.60 | 8.00 +/- 0.00 | 0/5 |
| Static | tuned_randomized | 5 | -15853.85 +/- 3055.62 | 9.93 +/- 0.00 | 39.28 +/- 8.93 | 10.00 +/- 0.00 | 0/5 |

*Source: `results/logs/robust_comparison_v2.csv`*

## Shield & Guard-Only Comparison

| Workload | Policy | Mode Type | Model Seeds | Reward (excl. scale) | Avg VMs | SLA Violation (%) | Actions | Flips | Seeds < 5% | Override Frac |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | PPO_rand_base | bare | 5 | -2167.57 | 7.64 | 0.00 | 19.88 | 5.88 | 5/5 | 0.0000 |
| train | PPO_rand_base_randomized | shielded | 5 | -2468.17 | 8.87 | 0.00 | 7.40 | 0.00 | 5/5 | 0.4774 |
| train | PPO_rand_no_time | bare | 5 | -2300.24 | 8.19 | 0.00 | 8.64 | 1.12 | 5/5 | 0.0000 |
| train | PPO_rand_no_time_randomized | shielded | 5 | -2467.24 | 8.86 | 0.00 | 7.40 | 0.00 | 5/5 | 0.1970 |
| train | PPO_rand_plus | bare | 5 | -2220.24 | 7.87 | 0.00 | 19.08 | 8.76 | 5/5 | 0.0000 |
| train | PPO_rand_plus_randomized | shielded | 5 | -2460.21 | 8.84 | 0.00 | 7.40 | 0.00 | 5/5 | 0.4314 |
| train | PPO_rand_plus_stress | shielded | 5 | -2588.33 | 9.35 | 0.00 | 7.80 | 0.00 | 5/5 | 0.6075 |
| train | guard_only | guard_only | 1 | -2850.86 | 8.87 | 1.24 | 7.80 | 0.00 | 1/5 | 0.0156 |
| unseen | PPO_rand_base | bare | 5 | -3469.84 | 8.07 | 3.81 | 88.92 | 21.72 | 3/5 | 0.0000 |
| unseen | PPO_rand_base_randomized | shielded | 5 | -3128.26 | 11.40 | 0.07 | 10.16 | 0.00 | 5/5 | 0.8464 |
| unseen | PPO_rand_no_time | bare | 5 | -3032.08 | 8.75 | 1.82 | 63.16 | 17.00 | 5/5 | 0.0000 |
| unseen | PPO_rand_no_time_randomized | shielded | 5 | -3147.55 | 11.48 | 0.07 | 10.20 | 0.00 | 5/5 | 0.8355 |
| unseen | PPO_rand_plus | bare | 5 | -3113.62 | 8.23 | 2.49 | 71.52 | 20.92 | 5/5 | 0.0000 |
| unseen | PPO_rand_plus_randomized | shielded | 5 | -3137.45 | 11.43 | 0.08 | 10.20 | 0.00 | 5/5 | 0.8697 |
| unseen | PPO_rand_plus_stress | shielded | 5 | -3166.87 | 11.55 | 0.08 | 10.44 | 0.00 | 5/5 | 0.8814 |
| unseen | guard_only | guard_only | 1 | -3411.03 | 11.03 | 1.24 | 10.00 | 0.00 | 1/5 | 0.0200 |
| shift_a | PPO_rand_base | bare | 5 | -6460.72 | 8.64 | 13.16 | 200.76 | 35.80 | 0/5 | 0.0000 |
| shift_a | PPO_rand_base_randomized | shielded | 5 | -3880.50 | 13.69 | 0.67 | 12.08 | 0.00 | 5/5 | 0.9473 |
| shift_a | PPO_rand_no_time | bare | 5 | -5612.15 | 9.28 | 10.08 | 154.92 | 29.32 | 0/5 | 0.0000 |
| shift_a | PPO_rand_no_time_randomized | shielded | 5 | -3923.20 | 13.88 | 0.66 | 12.28 | 0.00 | 5/5 | 0.9435 |
| shift_a | PPO_rand_plus | bare | 5 | -5710.22 | 8.67 | 10.83 | 170.64 | 35.40 | 0/5 | 0.0000 |
| shift_a | PPO_rand_plus_randomized | shielded | 5 | -3873.05 | 13.60 | 0.72 | 12.00 | 0.00 | 5/5 | 0.9482 |
| shift_a | PPO_rand_plus_stress | shielded | 5 | -3886.24 | 13.65 | 0.72 | 12.20 | 0.00 | 5/5 | 0.9482 |
| shift_a | guard_only | guard_only | 1 | -4280.62 | 12.86 | 2.56 | 11.40 | 0.00 | 1/5 | 0.0228 |
| shift_b | PPO_rand_base | bare | 5 | -11417.28 | 10.18 | 27.16 | 228.60 | 32.32 | 0/5 | 0.0000 |
| shift_b | PPO_rand_base_randomized | shielded | 5 | -5241.74 | 17.23 | 2.03 | 16.12 | 0.00 | 5/5 | 0.9102 |
| shift_b | PPO_rand_no_time | bare | 5 | -9188.04 | 10.53 | 20.02 | 214.72 | 33.20 | 0/5 | 0.0000 |
| shift_b | PPO_rand_no_time_randomized | shielded | 5 | -5265.61 | 17.32 | 2.04 | 16.20 | 0.00 | 5/5 | 0.9059 |
| shift_b | PPO_rand_plus | bare | 5 | -11642.13 | 10.10 | 28.13 | 212.16 | 32.04 | 0/5 | 0.0000 |
| shift_b | PPO_rand_plus_randomized | shielded | 5 | -5260.61 | 17.14 | 2.14 | 16.04 | 0.00 | 5/5 | 0.9064 |
| shift_b | PPO_rand_plus_stress | shielded | 5 | -5261.97 | 17.15 | 2.14 | 16.04 | 0.00 | 5/5 | 0.9064 |
| shift_b | guard_only | guard_only | 1 | -5329.63 | 14.73 | 4.24 | 13.80 | 0.00 | 1/5 | 0.0276 |

*Source: `results/logs/shield_comparison.csv`*

## Table 5: Real-World Trace Replay (NASA / Azure, excl. warmup)

### azure_functions_2019_d01

| Scale Mode | Policy | Avg VMs | SLA Violation (%) | Reward (excl. scale) | Scaling Actions |
| --- | --- | --- | --- | --- | --- |
| mean | threshold | 5.00 | 0.00 | -1440.00 | 0 |
| mean | dqn_stable | 6.75 | 0.00 | -1859.50 | 18 |
| mean | ppo_stable | 6.41 | 0.00 | -1779.00 | 1 |
| peak | threshold | 9.00 | 0.00 | -2400.00 | 0 |
| peak | dqn_stable | 8.09 | 0.00 | -2210.40 | 31 |
| peak | ppo_stable | 9.00 | 0.00 | -2400.00 | 0 |
| percentile | threshold | 19.00 | 0.00 | -4800.00 | 0 |
| percentile | dqn_stable | 10.05 | 96.04 | -36968.97 | 13 |
| percentile | ppo_stable | 12.00 | 58.33 | -22798.40 | 0 |
| none | threshold | 20.00 | 100.00 | -41040.00 | 240 |
| none | dqn_stable | 12.00 | 100.00 | -39120.00 | 0 |
| none | ppo_stable | 17.00 | 100.00 | -40320.00 | 0 |

### nasa_jul95_d01

| Scale Mode | Policy | Avg VMs | SLA Violation (%) | Reward (excl. scale) | Scaling Actions |
| --- | --- | --- | --- | --- | --- |
| mean | threshold | 7.37 | 0.00 | -2011.28 | 9 |
| mean | dqn_stable | 6.07 | 0.00 | -1704.27 | 82 |
| mean | ppo_stable | 6.82 | 0.00 | -1876.91 | 10 |
| peak | threshold | 7.37 | 0.00 | -2011.63 | 9 |
| peak | dqn_stable | 6.08 | 0.00 | -1707.79 | 80 |
| peak | ppo_stable | 6.82 | 0.00 | -1877.26 | 10 |
| percentile | threshold | 16.98 | 0.21 | -4376.40 | 11 |
| percentile | dqn_stable | 7.52 | 43.75 | -16520.40 | 92 |
| percentile | ppo_stable | 8.53 | 22.29 | -9268.36 | 31 |
| none | threshold | 1.81 | 0.00 | -674.48 | 5 |
| none | dqn_stable | 4.86 | 0.00 | -1405.50 | 145 |
| none | ppo_stable | 6.00 | 0.00 | -1680.00 | 0 |

*Source: `frontend/public/data/replay_modes.json`*

## Table 6: Lagrangian PPO vs Penalty-Based PPO

Revision 5.2 followed partial seed-10 training. Codex inspected the partial training and multiplier logs before the revision, and first inspected the completed tuning results after it. The tuning evaluation used seeds 13–29.

| Mode | Policy | Seeds < 5% SLA | Reward excl. scale | Avg cost | SLA violation (%) | Final lambda by seed |
| --- | --- | --- | --- | --- | --- | --- |
| train | PPO_fixed300k | 5/5 | -1965.85 +/- 76.49 | 6.46 +/- 0.19 | 0.21 +/- 0.24 | - |
| train | PPO_rand_plus | 5/5 | -2220.24 +/- 67.32 | 7.87 +/- 0.27 | 0.00 +/- 0.00 | - |
| train | PPO_lagrangian | 5/5 | -1999.47 +/- 58.89 | 6.62 +/- 0.32 | 0.22 +/- 0.27 | s0=0.007324, s1=3.754883, s2=0.000000, s3=0.000000, s4=0.239258 |
| unseen | PPO_fixed300k | 0/5 | -6128.92 +/- 1474.16 | 7.10 +/- 0.18 | 13.27 +/- 4.70 | - |
| unseen | PPO_rand_plus | 5/5 | -3113.62 +/- 164.24 | 8.23 +/- 0.25 | 2.49 +/- 0.69 | - |
| unseen | PPO_lagrangian | 0/5 | -4734.52 +/- 439.72 | 7.25 +/- 0.17 | 8.69 +/- 1.58 | s0=0.007324, s1=3.754883, s2=0.000000, s3=0.000000, s4=0.239258 |
| shift_a | PPO_fixed300k | 0/5 | -9368.88 +/- 1840.84 | 7.85 +/- 0.33 | 22.46 +/- 5.50 | - |
| shift_a | PPO_rand_plus | 0/5 | -5710.22 +/- 470.02 | 8.67 +/- 0.19 | 10.83 +/- 1.73 | - |
| shift_a | PPO_lagrangian | 0/5 | -8539.69 +/- 633.54 | 7.95 +/- 0.08 | 20.30 +/- 1.90 | s0=0.007324, s1=3.754883, s2=0.000000, s3=0.000000, s4=0.239258 |
| shift_b | PPO_fixed300k | 0/5 | -15014.32 +/- 2324.02 | 9.26 +/- 0.93 | 37.02 +/- 6.40 | - |
| shift_b | PPO_rand_plus | 0/5 | -11642.13 +/- 1257.35 | 10.10 +/- 0.14 | 28.13 +/- 4.28 | - |
| shift_b | PPO_lagrangian | 0/5 | -13669.06 +/- 242.79 | 9.68 +/- 0.09 | 33.86 +/- 0.77 | s0=0.007324, s1=3.754883, s2=0.000000, s3=0.000000, s4=0.239258 |

*Sources: `lagrangian_comparison.csv`, `robust_comparison_v2.csv`*

## Table 7: Randomised DQN, fixed-workload DQN and randomised PPO

| Mode | Policy | Seeds < 5% SLA | Reward excl. scale | Avg cost | SLA violation (%) |
| --- | --- | --- | --- | --- | --- |
| train | PPO_rand_base | 5/5 | -2167.57 +/- 32.89 | 7.64 +/- 0.13 | 0.00 +/- 0.00 |
| train | PPO_rand_no_time | 5/5 | -2300.24 +/- 68.77 | 8.19 +/- 0.28 | 0.00 +/- 0.00 |
| train | PPO_rand_plus | 5/5 | -2220.24 +/- 67.32 | 7.87 +/- 0.27 | 0.00 +/- 0.00 |
| train | DQN_rand_base | 5/5 | -2283.87 +/- 86.21 | 8.12 +/- 0.35 | 0.00 +/- 0.00 |
| train | DQN_rand_no_time | 5/5 | -2366.58 +/- 252.79 | 8.33 +/- 1.14 | 0.07 +/- 0.14 |
| train | DQN_rand_plus | 5/5 | -2204.54 +/- 162.42 | 7.78 +/- 0.66 | 0.00 +/- 0.00 |
| train | DQN_fixed300k | 5/5 | -2086.24 +/- 152.63 | 6.56 +/- 0.41 | 0.52 +/- 0.59 |
| unseen | PPO_rand_base | 3/5 | -3469.84 +/- 467.37 | 8.07 +/- 0.15 | 3.81 +/- 1.65 |
| unseen | PPO_rand_no_time | 5/5 | -3032.08 +/- 230.27 | 8.75 +/- 0.36 | 1.82 +/- 1.06 |
| unseen | PPO_rand_plus | 5/5 | -3113.62 +/- 164.24 | 8.23 +/- 0.25 | 2.49 +/- 0.69 |
| unseen | DQN_rand_base | 5/5 | -2995.96 +/- 271.63 | 8.62 +/- 0.30 | 1.75 +/- 0.87 |
| unseen | DQN_rand_no_time | 3/5 | -3409.96 +/- 825.84 | 8.69 +/- 0.96 | 3.14 +/- 3.40 |
| unseen | DQN_rand_plus | 4/5 | -2879.77 +/- 510.53 | 8.01 +/- 0.50 | 1.82 +/- 2.05 |
| unseen | DQN_fixed300k | 1/5 | -4860.16 +/- 848.62 | 7.45 +/- 0.30 | 8.81 +/- 2.84 |
| shift_a | PPO_rand_base | 0/5 | -6460.72 +/- 759.80 | 8.64 +/- 0.16 | 13.16 +/- 2.31 |
| shift_a | PPO_rand_no_time | 0/5 | -5612.15 +/- 495.25 | 9.28 +/- 0.25 | 10.08 +/- 1.71 |
| shift_a | PPO_rand_plus | 0/5 | -5710.22 +/- 470.02 | 8.67 +/- 0.19 | 10.83 +/- 1.73 |
| shift_a | DQN_rand_base | 0/5 | -5516.97 +/- 791.65 | 9.01 +/- 0.42 | 9.86 +/- 2.56 |
| shift_a | DQN_rand_no_time | 2/5 | -5526.89 +/- 2495.77 | 9.23 +/- 0.83 | 9.42 +/- 8.63 |
| shift_a | DQN_rand_plus | 3/5 | -4175.73 +/- 1421.13 | 8.34 +/- 0.41 | 5.76 +/- 5.10 |
| shift_a | DQN_fixed300k | 0/5 | -8360.84 +/- 1551.46 | 8.24 +/- 0.37 | 19.09 +/- 4.73 |
| shift_b | PPO_rand_base | 0/5 | -11417.28 +/- 1004.89 | 10.18 +/- 0.17 | 27.16 +/- 3.27 |
| shift_b | PPO_rand_no_time | 0/5 | -9188.04 +/- 1105.22 | 10.53 +/- 0.17 | 20.02 +/- 3.54 |
| shift_b | PPO_rand_plus | 0/5 | -11642.13 +/- 1257.35 | 10.10 +/- 0.14 | 28.13 +/- 4.28 |
| shift_b | DQN_rand_base | 0/5 | -13163.61 +/- 2014.41 | 10.32 +/- 0.45 | 31.86 +/- 5.90 |
| shift_b | DQN_rand_no_time | 0/5 | -10592.20 +/- 4438.94 | 10.30 +/- 1.30 | 23.51 +/- 13.64 |
| shift_b | DQN_rand_plus | 0/5 | -11986.56 +/- 1936.17 | 10.08 +/- 0.22 | 28.94 +/- 5.94 |
| shift_b | DQN_fixed300k | 0/5 | -13706.58 +/- 2136.81 | 9.86 +/- 0.50 | 33.10 +/- 5.91 |

*Sources: `robust_comparison_dqn.csv`, `robust_comparison_v2.csv`*
