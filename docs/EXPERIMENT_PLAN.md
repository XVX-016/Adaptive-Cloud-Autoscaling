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

## Amendment 5: Lagrangian PPO (2026-12-21)

- **Hypothesis**: A PPO whose SLA limit (5% of steps) is enforced by a learned multiplier, instead of a fixed penalty, meets the limit on the unseen workload in more seeds than the penalty-based `PPO_rand_plus` (5/5 train, 5/5 unseen).
- **Design**:
  - Randomised training variant `"plus"`, 300,000 steps, training seeds 0-4, evaluation seeds 100-104, using the same evaluation code.
  - The SLA penalty term (`w_sla * sla_violation * sla_penalty`) is removed from the reward; `lambda >= 0` is updated from the measured SLA fraction.
  - Proposed Lagrangian hyperparameters (to be tuned only on seeds 10-29, never 100-104):
    - `lambda_init = 0.0`: starts with zero SLA penalty so the policy explores cost/latency trade-offs before ramping up constraint pressure.
    - `lambda_lr = 0.05`: small dual step size relative to episode-scale SLA excess (in `[-0.05, +0.95]`) to avoid oscillating between over-provisioning and SLA violations.
    - `lambda_update_interval = 2048` steps (1 PPO rollout): aligns dual updates with on-policy rollout collection so the multiplier reflects the current policy's SLA fraction.
    - `lambda_clip = [0.0, 20.0]`: enforces non-negativity (`lambda >= 0`) and caps the maximum per-violation penalty to prevent reward scale explosion.
- **Success criteria**:
  - (a) `train` SLA < 5% in 5/5 seeds.
  - (b) `unseen` SLA < 5% in at least 4/5 seeds with reward at least -4057.60.
  - (c) Held-out `shift_a` and `shift_b` are reported, but have no success criterion.
- **Known risks**: The constraint is on average SLA fraction, so it is still soft.


### Revision 5.1 (written before any Lagrangian run)

Supersedes the **Hypothesis**, **Proposed Lagrangian hyperparameters** (dual update, `lambda_lr`, and `lambda_clip`), and **Success criteria** (clarifying the reward metric) in **Amendment 5** above. Reason: with `lambda_lr = 0.05` and 146 PPO rollouts over 300,000 steps (`300,000 / 2048 ≈ 146`), `lambda` could move by at most `~7` over the entire run, far below the baseline's fixed penalty of `50`, and `lambda_clip = [0.0, 20.0]` would cap it below `50` even if reached.

- **Hypothesis**: A learned multiplier achieves the 5% SLA limit without a hand-set penalty weight (non-inferiority to `PPO_rand_plus`). Cost is a reported secondary result with no criterion.
- **Dual update**: `lambda <- clip(lambda + eta * (sla_fraction - 0.05), 0, 100)`, updated once per PPO rollout (`2048` steps), with `lambda_init = 0.0`. The original `eta = 0.05` could move `lambda` by at most `~7` over the run, far below the baseline's fixed penalty of `50`.
- **Tuning grid for `eta`**: `{1, 5, 25, 100}`. Train 3 tuning models per `eta` (seeds `10, 11, 12`, `300,000` steps). Evaluate them on randomised-training episodes with seeds `10-29`. Never use `unseen`, `shift_a`, `shift_b`, or seeds `100-104` for selection.
- **Selection rule**: Choose the `eta` where all 3 models have SLA < 5%, then the lowest mean cost. If none qualify, choose the lowest mean SLA.
- **Success criteria**:
  - (a) `train` SLA < 5% in 5/5 seeds.
  - (b) `unseen` SLA < 5% in >= 4/5 seeds with reward (excl. scale, same metric as Table 4) >= `-4057.60`.
  - (c) Held-out `shift_a` and `shift_b` are reported only (no success criterion).

### Revision 5.2 (2026-12-22, after partial tuning training)

Evaluate tuning models only on seeds 13 through 29. RandomizedWorkloadEnv derives
workloads from the seed and episode index. Evaluating on seeds 10 through 12
could replay a tuning model's own training episode zero. Keep the grid, selection
rule and success criteria unchanged. Seed 10 training logs already existed for
all four rates. No tuning CSV was present at revision time.

Implementation clarification: the configured PPO rollout is 1,024 steps.
The specified 2,048-step dual update covers two rollouts.

## Results 3 - Lagrangian PPO

### Run history and comparability

Codex wrote Revision 5.2 after partial seed-10 training and before generating
or inspecting the completed tuning results for this run. Before the revision,
Codex inspected the last rows of the partial training and multiplier logs,
including intermediate rewards and SLA measurements. No tuning CSV was present.
That absence cannot establish what anyone inspected in earlier sessions.

The original training logs ended at 170,000, 165,000, 155,000 and 145,000
steps for eta 1, 5, 25 and 100 respectively. No seed-10 Lagrangian model
archives or sidecars were present to resume or evaluate. Codex trained seed 10
from scratch at all four rates to reach the same 300,000-step target as seeds
11 and 12. The new logs use the `_rev52` suffix to preserve the partial logs.
The suffix identifies the log files, not a change to the training algorithm.

The owner authorised Codex to run and monitor the full CPU workflow without
the planned pauses. The runner applied Revision 5.1 automatically on evaluation
seeds 13–29. All four rates qualified. Eta 25 had the lowest mean cost and
went directly into final training without an intervening manual review.

The comparison reuses the existing PPO rows from `robust_comparison_v2.csv`.
The local robust trainer now explicitly selects CPU for DQN and PPO and refuses
to overwrite existing outputs. This run used that trainer for the new DQN
models only. Lagrangian PPO used its separate CPU trainer. No baseline PPO
model was retrained for this comparison.

### Outcomes

- (a) met. Train SLA below 5% for 5/5 seeds.
- (b) not met. Unseen SLA below 5% for 0/5 seeds. Mean reward excluding scaling was -4734.521000.
- (c) Report only. Mean SLA violations were 20.304000% on shift_a and 33.864000% on shift_b.
- Secondary unseen cost averaged 7.246240 versus 8.228640 for PPO_rand_plus.
- The constraint applies to the average SLA fraction and remains soft.

## Amendment 6 (2026-12-22, before training seeds 5-9)

Extend the existing five-seed study after observing its results. Train every
seed 5-9 for PPO default, stable and no-safety (100,000 steps each), and for
PPO and DQN randomised base, no_time, plus and fixed-workload base controls
(300,000 steps each). Include the optional DQN extension in full. Exclude
Lagrangian PPO. Complete and report all five new seeds per variant regardless
of results. Retry technical failures only. No early stopping, seed selection
or retuning. Report any change in conclusions. Preserve the five-seed results
in an appendix.

Evaluate training seeds 0-9 on evaluation seeds 100-104 with the standard
reward excluding scaling, including for no-safety. Use train and unseen for
the 100k models and also shift_a and shift_b for all 300k models. Average
each model over its five evaluation episodes first. For SLA violation percent,
reward excluding scaling and average cost, report the ten-model mean,
population standard deviation and percentile 95% bootstrap interval for the
mean (10,000 resamples of ten training seeds with replacement, NumPy
default_rng(20261222), common indices across variants, linear 2.5th and
97.5th percentiles). Count models strictly below 5% SLA as x/10. Keep existing
criteria unchanged. New training uses CPU. Earlier device choices may differ.

## Results 4 - Ten training seeds (2026-12-22)

All 55 new jobs finished. Table 8 in docs/report_tables.md uses 110 models
and 380 model-workload means. Re-evaluating seeds 0-4 reproduced their
published metrics to the recorded precision. The intervals describe variation
over training seeds conditional on evaluation seeds 100-104. The extension
was planned after the first five results and includes those same models.

- The PPO conclusions for criteria (a) and (b) are unchanged at the mean.
  Randomised plus met the unseen SLA and reward thresholds in 10/10 seeds.
  Its mean train reward was -2221.83, with 7/10 meeting -2250 (previously
  4/5). Its train reward interval includes -2250. Randomised base met both
  mean criteria but only 7/10 met (a). No-time met (a) in 10/10 but missed
  (b) at -2277.80. Fixed 300k met (a) in 0/10 and stable in 1/10.
- On unseen, the mean reward ordering of PPO plus and no-time reversed.
  Plus averaged -3002.22 and no-time -3108.43. Their intervals overlap.
  The fixed control had higher train reward than every randomised PPO
  variant at five seeds. At ten seeds randomised base averaged -2123.59
  versus -2155.90 for the control. These are descriptive comparisons.
- Default PPO met the train SLA in 10/10 versus 4/10 without the SLA penalty,
  preserving the earlier 5/5 versus 2/5 proportions. Neither met the unseen
  SLA in any seed. No-safety reduced mean train cost from 6.21 to 5.03.
- Randomised base DQN met the unseen SLA in 10/10 versus 2/10 for fixed
  300k. Plus had the lowest unseen mean violation rate (1.32%) but met the
  limit in 9/10. Its unseen cost rose from 8.01 at five seeds to 8.96,
  above randomised base at 8.59. Fixed DQN now misses the train SLA in
  one seed. All three randomised DQN train reward means fall below -2250.
- No 300k group achieved mean SLA violations below 5% on either held-out
  shift. On shift_a, DQN base changed from 0/5 to 2/10 below the limit,
  no-time from 2/5 to 3/10 and plus from 3/5 to 6/10. Plus averaged 5.73%
  with a 95% interval of 2.82-9.06%. No tested PPO seed passed shift_a.
  No tested seed passed shift_b. The unseen workload lies inside the
  training ranges and does not establish transfer beyond them.

### Reproduction

Use CPU and run the five new seeds 5 through 9 with the same training
commands as seeds 0 through 4. With all model files present, run
`python -m src.eval.run_all_eval --model-seeds 0 1 2 3 4 5 6 7 8 9`
and `python -m scripts.make_report_tables`. The table command alone
reconstructs the tables from the committed CSVs. The study CSVs are
separate from all earlier evaluation files.
