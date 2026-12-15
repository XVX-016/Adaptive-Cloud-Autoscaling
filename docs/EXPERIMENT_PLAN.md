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

## Amendment 2 (2026-12-13)

Mechanism: a rule wrapped around a policy's action: force scale-up when
utilization (or queue) is above a guard, and block scale-down while
utilization is above a lower guard.
Tuning: guards tuned only on the randomized_train distribution (stage 1 seeds
0-9, stage 2 seeds 10-29, reward_excl_scale with SLA < 5%). Never tuned on
shift_a, shift_b, or evaluation seeds.
Success: for at least 4 of 5 PPO seeds, mean SLA under 5% on both shift
configs, and cost below the best fixed VM count on that config (10.91 for
shift_a, 13.85 for shift_b).
Key control: the same guards around an always-no-op policy. A shield that
forces scale-up and blocks scale-down is nearly a threshold policy, so if the
"guard only" row does as well as shielded PPO, the agent contributes nothing
and the result must say so.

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
## Amendment 3 (2026-12-13)

Guards are additionally tuned on a stress mixture: 8 corner
configurations of randomized_train (period, amplitude and
spike_prob each at their range minimum or maximum, other
parameters at range midpoints), cycled over the workload seeds.
Corners are inside the training ranges; shift_a, shift_b and
evaluation seeds are never used. Selection rule: same as
before, with the SLA constraint evaluated on the stress
episodes.

## Amendment 4 (2026-12-14)

Guard sampling ranges are set to `up_guard [0.5, 0.95]`, `down_guard [0.2, 0.8]`, `queue_guard [0.1, 0.9]`, with `down_guard <= up_guard`. Reason: the first tuning run selected `up_guard ~0.11`, which forces scale-up at almost any utilisation, a degenerate shield; the earlier range `[0.1, 0.9]` was chosen by the implementer and never pre-registered. No held-out or evaluation-seed result was used for this change.

## Results 2 (2026-12-15)

Evaluation of the tuned safety shield (`results/logs/shield_comparison.csv`, seeds 100-104, `ObsVariantWrapper` path-equivalence verified to `< 1e-12` against `results/logs/robust_comparison_v2.csv`):

### Amendment 2 Criterion Check (FAIL on cost)
Fixed-VM cost bars: `shift_a` = 10.91 (`fixed_vm_N11`), `shift_b` = 13.85 (`fixed_vm_N14`). All shielded variants satisfy SLA < 5% (5/5 seeds) on both `shift_a` and `shift_b`, but **FAIL** on cost:
- `PPO_rand_base_randomized`: **FAIL** | `shift_a` SLA = 0.67% (5/5), cost = 13.69 (< 10.91) | `shift_b` SLA = 2.03% (5/5), cost = 17.23 (< 13.85)
- `PPO_rand_no_time_randomized`: **FAIL** | `shift_a` SLA = 0.66% (5/5), cost = 13.88 (< 10.91) | `shift_b` SLA = 2.04% (5/5), cost = 17.32 (< 13.85)
- `PPO_rand_plus_randomized`: **FAIL** | `shift_a` SLA = 0.72% (5/5), cost = 13.60 (< 10.91) | `shift_b` SLA = 2.14% (5/5), cost = 17.14 (< 13.85)
- `PPO_rand_plus_stress`: **FAIL** | `shift_a` SLA = 0.72% (5/5), cost = 13.65 (< 10.91) | `shift_b` SLA = 2.14% (5/5), cost = 17.15 (< 13.85)

### Guard-Only Control
`guard_only` (no-op base policy + `rand_base` randomized guards):
- `train`: SLA = 1.24% (1/5), avg_VMs = 8.87, override_frac = 0.0156 (forced_up = 0.0156, blocked_down = 0.0000)
- `unseen`: SLA = 1.24% (1/5), avg_VMs = 11.03, override_frac = 0.0200 (forced_up = 0.0200, blocked_down = 0.0000)
- `shift_a`: SLA = 2.56% (1/5), avg_VMs = 12.86, override_frac = 0.0228 (forced_up = 0.0228, blocked_down = 0.0000)
- `shift_b`: SLA = 4.24% (1/5), avg_VMs = 14.73, override_frac = 0.0276 (forced_up = 0.0276, blocked_down = 0.0000)

### Override Split & Mechanism Finding
The shield **mostly blocks scale-down** rather than forcing scale-up:
- On `shift_a`, `override_frac` is 0.9435-0.9482 across all shielded variants, of which `blocked_down_frac` is 0.9406-0.9444 and `forced_up_frac` is only 0.0030-0.0043.
- On `shift_b`, `override_frac` is 0.9059-0.9102, of which `blocked_down_frac` is 0.9041-0.9080 and `forced_up_frac` is 0.0011-0.0023.
- Even on `train` and `unseen`, `blocked_down_frac` accounts for >98% of all overrides (0.1947-0.6052 on `train`; 0.8318-0.8763 on `unseen`).

### Edge Flags
- `up_guard_near_edge: true` on all variants (`rand_base`, `rand_no_time`, `rand_plus` in both `randomized` and `stress` tuning), with `up_guard = 0.9466` (or `0.9199` for `rand_plus` stress) near the 0.95 upper bound. `down_guard_near_edge: false`, `queue_guard_near_edge: false`.

### Exploratory Grid (Post-hoc, for understanding only)
Post-hoc grid on `shift_a` and `shift_b` (`up_guard` in `[0.5, 0.6, 0.7, 0.8, 0.9]`, `down_guard = up_guard - 0.15`, `queue_guard = 0.5`):
- `shift_a`: SLA drops from 10.08-13.16% (bare) to 0.40-0.68% (5/5 seeds) across all grid points, but `avg_VMs` is 13.80-19.21 (all above the 10.91 fixed-VM bar).
- `shift_b`: SLA drops from 20.02-28.13% (bare) to 0.44-2.14% (5/5 seeds) across all grid points, but `avg_VMs` is 17.29-19.11 (all above the 13.85 fixed-VM bar).

### Not Supported
- The safety shield does **not** beat fixed-VM provisioning (`fixed_vm_N11` on `shift_a`, `fixed_vm_N14` on `shift_b`) on cost.
- The safety shield does **not** improve over tuned baselines on cost+SLA combined.
- The safety shield does **not** achieve generalisation under workload shift without over-provisioning.
