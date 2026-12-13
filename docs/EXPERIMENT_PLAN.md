# Experiment Plan: Generalisation Infrastructure (Task 28)

## Hypothesis

Policies tuned only on the train workload learn the calendar shape of that
one workload. They do not learn a scaling rule that transfers. Training on a
randomised workload distribution (domain randomisation) will give a policy
that keeps SLA under 5% on a shifted workload without strong calendar
over-provisioning, while losing little reward in distribution.

We first check the diagnostic. If the tuned Scheduled baseline passes unseen
only because it keeps VMs above the required count nearly every step, then
"generalisation" of a rule-based baseline is mostly calendar
over-provisioning, not adaptation. The RL policies are measured against that
fact.

## Variants

- `base`: the 5D observation (cpu, queue, vms, time_of_day, trend).
- `no_time`: drops `time_of_day`. Forces the policy to use feedback signals
  only; it cannot use the calendar.
- `plus`: base + pending VM count normalised + previous action one-hot.
  Gives the policy memory of its own actions and of VMs still starting up.

Each variant is trained twice:

- `train_only`: the fixed train workload (existing run).
- `randomized`: workload parameters drawn at every reset from
  `randomized_train` in `configs/config.yaml`.

## Randomised training ranges

| parameter | train | unseen | randomised range |
| --- | --- | --- | --- |
| base_rate | 120.0 | 120.0 | [100.0, 140.0] |
| cycle_amplitude | 80.0 | 130.0 | [60.0, 140.0] |
| cycle_period | 100 | 75 | [60, 120] |
| spike_prob | 0.03 | 0.06 | [0.02, 0.08] |
| spike_magnitude | 200.0 | 280.0 | [150.0, 300.0] |
| spike_duration | 8 | 10 | [5, 15] |

The cycle period range has values on both sides of 100. Every range brackets
the train value and overlaps the unseen value.

## Held-out configs (outside every range)

- `shift_a`: base_rate=120.0, cycle_amplitude=170.0, cycle_period=30,
  spike_prob=0.10, spike_magnitude=280.0, spike_duration=10.
  Short period (well below the range), larger amplitude, more spikes.
- `shift_b`: base_rate=190.0, cycle_amplitude=80.0, cycle_period=100,
  spike_prob=0.05, spike_magnitude=420.0, spike_duration=12.
  Higher base load and larger spikes.

Evaluation seeds are 100-104. They are never used for training, and the
randomised env asserts this.

## Pre-registered success criteria

These criteria are fixed before any run:

(a) On the original unseen workload, SLA < 5% and reward_excl_scale at
least as good as the best baseline tuned on the train workload that keeps
SLA < 5% on unseen (value: -4057.60 +/- 331.84, from the regenerated table).
(b) in-distribution reward not worse than -2250;
(c) otherwise reported as a negative result.

## Amendment 1 (2026-12-13)

Baselines are also tuned on the `randomized_train` distribution, with the same
two-stage protocol: stage 1 on tuning seeds 0-9, stage 2 on fresh tuning seeds
10-29, stable reward, and workload parameters drawn per episode as in
`RandomizedWorkloadEnv`. These rows are reported next to the RL rows in
`results/logs/robust_comparison.csv`. This amendment does not alter criteria
(a)-(c).

Note for scheduled and predictive: their profile bins are indexed by time of
day, but randomised episodes use different cycle periods, so one bin mixes
cycles of different periods. Their tuned values on this distribution are a
compromise over periods, not a fit to one period.

## Results 1 (2026-12-13)

Source: `results/logs/robust_comparison_v2.md`. Each PPO row uses 5 model
seeds (0-4) and evaluation seeds 100-104. The numbers are mean +/- std across
the 5 model seeds. Baselines are deterministic and are scored on the 5
evaluation seeds. The criteria below are unchanged from the pre-registration.

### Criterion (a): unseen SLA < 5% and unseen reward >= -4057.60

| Variant | Unseen reward | Unseen SLA % | Seeds passing | Outcome |
| --- | --- | --- | --- | --- |
| PPO_stable | -5285.36 +/- 1526.98 | 10.17 +/- 5.37 | 1 of 5 | FAIL |
| PPO_fixed300k (control) | -6128.92 +/- 1474.16 | 13.27 +/- 4.70 | 0 of 5 | FAIL |
| PPO_rand_base | -3469.84 +/- 467.37 | 3.81 +/- 1.65 | 3 of 5 | PASS at mean |
| PPO_rand_no_time | -3032.08 +/- 230.27 | 1.82 +/- 1.06 | 5 of 5 | PASS |
| PPO_rand_plus | -3113.62 +/- 164.24 | 2.49 +/- 0.69 | 5 of 5 | PASS |

### Criterion (b): train reward >= -2250

| Variant | Train reward | Seeds passing | Outcome |
| --- | --- | --- | --- |
| PPO_stable | -2128.93 +/- 86.18 | 4 of 5 | PASS at mean |
| PPO_fixed300k (control) | -1965.85 +/- 76.49 | 5 of 5 | PASS |
| PPO_rand_base | -2167.57 +/- 32.89 | 5 of 5 | PASS |
| PPO_rand_no_time | -2300.24 +/- 68.77 | 1 of 5 | FAIL |
| PPO_rand_plus | -2220.24 +/- 67.32 | 4 of 5 | PASS at mean |

### Criterion (c): a failed criterion is reported as a negative result

- `PPO_stable` fails (a): unseen SLA 10.17% and unseen reward -5285.36.
  Negative result on generalisation, consistent with the earlier run.
- `PPO_fixed300k` fails (a) on every seed: 13.27% SLA, reward -6128.92, and
  0 of 5 seeds under 5%. Negative result for the control.
- `PPO_rand_no_time` passes (a) on every seed but fails (b): train reward
  -2300.24, below -2250. Negative result on criterion (b), though it is the
  best robust variant on held-out reward.
- `PPO_rand_base` passes both criteria at the mean, but only 3 of 5 seeds
  pass (a), so the pass is not seed-stable.
- `PPO_rand_plus` passes (a) and (b) at the mean, with 5 of 5 seeds passing
  (a) and 4 of 5 passing (b). This is the one variant that supports the
  hypothesis without a failed criterion.

### Fixed-workload control (300k steps)

`PPO_fixed300k` uses the same budget and algorithm as the randomised runs,
but trains on the single train workload. It scores -1965.85 +/- 76.49 on
train, better than every randomised variant, and -6128.92 +/- 1474.16 on
unseen with 13.27% SLA. Randomised training with the same budget reaches
-3032.08 (rand_no_time) and 1.82% unseen SLA. The improvement is therefore
not explained by more training steps.

### Bootstrap CIs (10,000 resamples over the 5 model seeds)

- `PPO_rand_plus` minus `PPO_fixed300k`, unseen SLA %: -10.77, 95% CI
  [-15.34, -7.25]. The interval excludes 0.
- `PPO_rand_plus` minus `PPO_fixed300k`, unseen reward: +3010.12, 95% CI
  [+1934.36, +4450.81]. The interval excludes 0.

### Not supported

- **Interpolation, not extrapolation.** The unseen workload lies inside the
  randomised training ranges (every range brackets the train value and
  overlaps the unseen value), and randomised training succeeds on it. The
  two shifted configs lie outside every range and are not solved: all five
  PPO rows are above 5% SLA on 0 of 5 seeds, at 10.08-22.46% on `shift_a`
  and 20.02-37.02% on `shift_b`. Tuned baselines do keep the SLA on the
  shifted loads (Scheduled tuned on `randomized_train`: 0.44% on `shift_a`;
  Predictive tuned on `randomized_train`: 3.84% on `shift_b`), so the
  failure is specific to the learned policies. The result is a claim about
  interpolation inside a known range, not about unseen shapes in general.
- **A robust PPO agent does not beat the best tuned baseline on unseen
  reward.** Scheduled tuned on `randomized_train` scores -2585.62 +/- 7.81
  against -3032.08 +/- 230.27 for the best randomised PPO variant. The gap
  is 446.45, larger than the larger std (230.27), so it is distinguishable
  in favour of the baseline.
- **DQN domain randomisation is not shown to work.** The three DQN rand
  variants exist with one model seed each (seed 0, 300,000 steps). One seed
  cannot support a generalisation claim, so no DQN result enters (a)-(c).
- **No fine ranking among the randomised variants.** Gaps smaller than the
  spread of 5 model seeds are not distinguishable, and the bootstrap
  intervals are wide.
- **No claim outside this simulator.** There are two held-out configs and
  five evaluation seeds, and all baselines are re-implementations inside our
  own simulator.
