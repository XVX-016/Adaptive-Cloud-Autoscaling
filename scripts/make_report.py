"""Build the study narrative and reproduce the generated tables verbatim."""

from pathlib import Path

DOCS = Path("docs")


def row(section: str, prefix: str) -> list[str]:
    """Require an unambiguous match within one table and workload."""
    line, = [line for line in section.splitlines() if line.startswith("| " + prefix + " |")]
    return line.strip("| ").split(" | ")


def mean(cell: str) -> float:
    """Read the printed mean at source precision."""
    return float(cell.split()[0])


def interval(cell: str) -> str:
    """Retain the original confidence limits."""
    return cell[cell.index("["):]


def render(source: str) -> str:
    """Resolve all reported figures against the generated table sections."""
    tables = source[source.index("## Table 8:"):]
    study, appendix = tables.split("## Appendix:")
    modes = {part.splitlines()[0]: part for part in study.split("### ")[1:]}
    train, unseen = modes["train"], modes["unseen"]
    original = appendix.split("### Train Mode")[1].split("### Unseen Mode")[0]
    threshold = row(original, "Threshold | tuned")
    predictive = row(original, "Predictive | tuned: train")
    old = row(original, "PPO | rl")
    ppo, off = row(train, "PPO"), row(train, "PPO_nosafety")
    saving = 100 * (1 - mean(ppo[4]) / mean(threshold[4]))
    base, nt, plus = [row(unseen, "PPO_rand_" + v) for v in ("base", "no_time", "plus")]
    fixed, dfix, db, dp = [row(unseen, p) for p in
                           ("PPO_fixed300k", "DQN_fixed300k", "DQN_rand_base", "DQN_rand_plus")]
    ta, tn, tp = [row(train, r[0]) for r in (base, nt, plus)]
    five = appendix.split("## Table 7:")[1]
    old_nt, old_plus = [row(five, "unseen | " + r[0]) for r in (nt, plus)]
    shift = row(modes["shift_a"], dp[0])
    pa = row(modes["shift_a"], plus[0])
    scheduled = row(appendix.split("## Table 4:")[1].split("### unseen")[1].split("### heldout")[0],
                    "Scheduled | tuned_randomized")
    lag = row(appendix.split("## Table 6:")[1], "unseen | PPO_lagrangian")
    azure = appendix.split("### azure_functions_2019_d01")[1].split("### nasa_jul95_d01")[0]
    azure_mean = row(azure, "mean | ppo_stable")
    azure_pct = row(azure, "percentile | ppo_stable")
    shadow = (DOCS / "K8S_SHADOW_PLAN.md").read_text(encoding="utf8")
    findings = shadow.split("## Outcome of the two-session feasibility check")[1].split("### Reproduction and records")[0]
    return f"""# Adaptive cloud autoscaling under workload shift

## Registration abstract

Over ten training seeds, PPO uses about {saving:.0f}% fewer virtual machines than a tuned threshold rule on the training workload, with fewer SLA violations. Workload randomisation lowers SLA violations on a shifted workload from {mean(fixed[2]):.1f}% in a matched PPO control to between {mean(plus[2]):.1f}% and {mean(base[2]):.1f}% across PPO variants.

## 1. Introduction

A cloud service must decide how much capacity to keep idle. Removing a virtual machine (VM) saves money immediately, but replacing it takes time. A controller that waits for a queue to form can miss a latency target even if it requests more capacity as soon as it sees congestion. Conversely, a controller can keep the queue short simply by running an expensive surplus of machines.

This project studies that trade-off in a discrete-time simulator. It asks three questions.

1. How do the cost and latency of a learned controller compare with tuned rules on the training workload?
2. How does an explicit penalty for violating the latency target affect provisioning and compliance?
3. At a fixed training budget, does exposure to variable demand improve performance on a new workload, and where does that improvement break down?

The central comparison pairs each learning algorithm with a fixed-workload control. A separate observation study asks whether the controller benefits from seeing pending capacity and its own last action. Reporting individual model pass counts alongside means makes it possible to distinguish a policy family that usually meets the target from one whose average conceals unreliable runs.

## 2. Related work

### Autoscaling and workload changes

[Qiu et al. (2023), AWARE](https://www.usenix.org/conference/atc23/presentation/qiu-haoran), study the practical difficulty of adapting and serving reinforcement learning policies in production clouds. Here the narrower question is how much adaptation can be avoided by varying demand during training. Policies remain fixed during evaluation. This design isolates behaviour learned before the workload changes and leaves online adaptation for future work.

[Tobin et al. (2017)](https://arxiv.org/abs/1703.06907) use domain randomisation to expose a model to different simulated conditions. We apply that idea to demand cycles and bursts. A new combination of familiar parameters tests interpolation. A burst larger than any seen during training tests extrapolation. The distinction determines how far the results can be generalised.

### Learning objectives and evaluation

Deep Q-learning estimates the return associated with each available action ([Mnih et al., 2013](https://arxiv.org/abs/1312.5602)). Proximal policy optimisation updates a policy directly, using a clipped objective to limit incentives for large changes ([Schulman et al., 2017](https://arxiv.org/abs/1707.06347)). Both can choose among a small set of scaling actions. Comparing them tests whether the benefit of workload variation depends on one learning algorithm.

[Achiam et al. (2017)](https://proceedings.mlr.press/v70/achiam17a.html) distinguish optimising a return from satisfying an explicit constraint. That distinction motivates reporting violations separately from reward. Our adaptive penalty experiment uses a multiplier update and makes no claim to the guarantees of constrained policy optimisation. Following the emphasis on uncertainty in [Agarwal et al. (2021)](https://arxiv.org/abs/2108.13264), we report intervals and show how the findings changed when the number of training seeds doubled.

## 3. Methodology

### 3.1 Simulator and performance measures

The service-level agreement (SLA) sets a latency threshold of 100 ms. In each 500-step simulated episode the controller can add one VM, hold or remove one. Capacity ranges from 1 to 20 VMs with a two-step startup delay. Each VM costs one unit per step. A violation is a step above 100 ms. A model passes if its average violation rate is strictly below 5%.

Each episode starts with two active VMs and an empty queue. A scale-down takes effect immediately. A scale-up enters a two-step countdown that includes the requesting step, so capacity first becomes available on the next step. Each active VM serves up to 50 request units per step. If arrivals are A, the previous queue is Q and active capacity is 50V, the new queue is `min(1000, max(0, Q + A − 50V))`. The latency proxy is 10 ms plus 0.5 ms per queued unit. A queue of exactly 180 therefore meets the threshold. A larger queue violates it.

The [environment](../src/env/autoscale_env.py) assigns the following per-step reward, where V is active VM count, L is latency in milliseconds and I denotes an indicator.

```text
r = −0.5 V − 0.05 L − p I(L > 100) − w I(action ≠ hold)
```

Default training uses p = 50 and w = 0. The no-safety ablation sets p = 0 while retaining the continuous latency cost. Stable training and the matched robustness experiments use p = 50 and w = 2. The last term charges a scaling request even at a capacity boundary. Table 8 evaluates every model with p = 50 and w = 0, summing reward over the episode. Average cost measures VMs per step. Higher reward can therefore coexist with higher cost if latency improves enough.

### 3.2 Workloads and observations

The [workload generator](../src/env/workload.py) draws Poisson arrivals with a sinusoidal mean floored at one. When no spike is active, a Bernoulli draw can start a burst of fixed size and duration. The [configuration](../configs/config.yaml) defines the following parameters. Period and duration are in steps.

| Workload | Base | Amplitude | Period | Spike probability | Spike size | Duration |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Training | 120 | 80 | 100 | 0.03 | 200 | 8 |
| Randomised range | 100–140 | 60–140 | 60–120 | 0.02–0.08 | 150–300 | 5–15 |
| Unseen | 120 | 130 | 75 | 0.06 | 280 | 10 |
| shift_a | 120 | 170 | 30 | 0.10 | 280 | 10 |
| shift_b | 190 | 80 | 100 | 0.05 | 420 | 12 |

The base observation contains normalised CPU utilisation, queue length, active VMs, time and a recent demand trend. It omits pending starts, so two identical observations can precede different changes in capacity. The plus variant exposes pending starts and encodes the previous action with three indicators. The no_time variant tests whether removing the clock helps when the demand cycle changes.

### 3.3 Training and controls

Proximal policy optimisation (PPO) and deep Q-learning (DQN) choose among the same three actions. The standard PPO comparisons use a 100,000-step budget. The robustness study gives PPO and DQN a 300,000-step budget each per model. Fixed controls repeat the training workload. Randomised training varies workload parameters at reset. Base keeps the control observation, no_time removes the clock and plus adds pending starts and the previous action. The unseen workload falls inside the randomisation ranges. Both held-out shifts fall outside them.

The [robust trainer](../src/agents/train_robust.py) uses Stable-Baselines3 multilayer perceptrons with reward normalisation, a discount factor of 0.99 and batches of 64. PPO collects 1,024 steps per rollout at a learning rate of 0.0003. DQN uses a 50,000-transition replay buffer and a learning rate of 0.0005. Budgets refer to requested steps because PPO completes whole rollouts.

The threshold rule scales in response to utilisation and observes a cooldown. Predictive and scheduled rules provide stronger comparisons than an untuned threshold alone. The two-stage search scores candidates on workload seeds 0–9, then evaluates the top ten on seeds 10–29. Selection favours the highest reward meeting the violation target. We retain the training-tuned threshold for comparison and label the scheduled comparator separately because it was tuned on randomised demand.

The supplementary Lagrangian experiment replaces the fixed penalty with a multiplier initially set to zero. Every 2,048 steps it adds the learning rate times the difference between the observed violation fraction and 0.05, clipping the multiplier to [0, 100]. All four rates (1, 5, 25 and 100) met the tuning condition across model seeds 10–12 on evaluation seeds 13–29. Rate 25 had the lowest mean cost. Table 6 records the five final models and the timing of the protocol revision.

### 3.4 Evaluation and uncertainty

Under [Amendment 6](EXPERIMENT_PLAN.md), all five additional seeds enter the analysis alongside the original five. Each trained model contributes one average over the same five evaluation seeds. Resampling models estimates uncertainty across training runs conditional on these workloads. The five-seed results are a subset of the expanded study. Overlapping intervals alone establish neither equivalence nor a test of differences.

The extension covers 110 models. Three standard PPO configurations run on two workloads and eight robustness configurations run on four, giving 380 model-workload means. Each mean combines five deterministic-policy episodes on seeds 100–104. The analysis resamples ten model indices with replacement 10,000 times using a common index matrix across variants and NumPy seed 20261222. The 2.5th and 97.5th percentiles of the resampled means form the intervals. Table 8 counts SLA passes only.

The [experiment plan](EXPERIMENT_PLAN.md) also defines two joint requirements for the PPO robustness study. Criterion (a) requires unseen violations below 5% and reward of at least -4057.60. Criterion (b) requires training reward of at least -2250. We evaluate both at the group mean and report seed sensitivity separately.

## 4. Results

### 4.1 Cost, latency and reward on the training workload

Default PPO uses **{mean(ppo[4]):.2f} VMs against {mean(threshold[4]):.2f}** for the tuned threshold rule, a reduction of about {saving:.0f}%. Its violation rate is {mean(ppo[2]):.2f}% against {mean(threshold[6]):.2f}% (Tables 8 and 1). This comparison concerns average provisioning in the simulator.

The SLA penalty reduces violations. With it, PPO averages {mean(ppo[2]):.2f}% {interval(ppo[2])}. Without it, the rate rises to {mean(off[2]):.2f}% {interval(off[2])} and **{10-int(off[1].split('/')[0])}/10 seeds exceed the limit**. The latter interval straddles 5% and {off[1]} models still pass. Removing the penalty also lowers average VM use to {mean(off[4]):.2f}. Neither configuration meets the unseen target in any seed.

PPO's mean reward fell from {mean(old[3]):.2f} at five seeds to {mean(ppo[3]):.2f} {interval(ppo[3])} at ten. The train-tuned predictive rule scores {mean(predictive[3]):.2f}, ahead on the point estimate and inside PPO's interval. These results give no clear reward advantage to PPO.

### 4.2 What randomisation changes

All three randomised PPO variants meet criterion (a) at the mean. The fixed control misses both components. The [per-seed analysis](EXPERIMENT_PLAN.md#results-4---ten-training-seeds-2026-12-22) records 7/10 joint passes for base and 10/10 for each of plus and no_time.

At the same training budget and with the same observations, unseen violations fall from {mean(fixed[2]):.2f}% ({fixed[1]} passing) to {mean(base[2]):.2f}% ({base[1]}) for PPO and from {mean(dfix[2]):.2f}% ({dfix[1]}) to {mean(db[2]):.2f}% ({db[1]}) for DQN. For both algorithms the base and fixed intervals are disjoint. This supports an effect of workload randomisation independent of extra training steps. Both randomised base policies use more VMs on unseen demand than their fixed controls.

PPO base remains borderline. The upper confidence bound for the mean is {interval(base[2]).split(', ')[1][:-1]}%, and three models miss the target. PPO plus averages {mean(plus[2]):.2f}% {interval(plus[2])} with {plus[1]} passing, and no_time also passes in {nt[1]}. These variants change the observation as well. At five seeds no_time led plus on unseen reward ({mean(old_nt[3]):.2f} versus {mean(old_plus[3]):.2f}). At ten seeds plus leads ({mean(plus[3]):.2f} versus {mean(nt[3]):.2f}). Their intervals overlap. The evidence does not identify a best variant. The scheduled baseline tuned on randomised demand scores higher still ({mean(scheduled[3]):.2f}, Table 4), using {mean(scheduled[4]):.2f} VMs.

Applying criterion (b) to **mean training reward** at a cutoff of -2250, PPO base passes ({mean(ta[3]):.2f}), plus passes narrowly ({mean(tp[3]):.2f}) and no_time fails ({mean(tn[3]):.2f}). Both the plus and no_time intervals cross the cutoff. All three randomised DQN means fall short.

### 4.3 Held-out workload shifts

DQN plus has the lowest unseen mean violation rate ({mean(dp[2]):.2f}%, {dp[1]} passing). Its interval overlaps those of all randomised PPO variants on this workload. On shift_a it passes in {shift[1]} seeds but averages {mean(shift[2]):.2f}% {interval(shift[2])}. Its interval lies below even the lowest randomised PPO interval, plus at {interval(pa[2])}. This comparison is exploratory across multiple variants and workloads. **Every seed of every 300k policy fails shift_b.** The improvement within the training ranges does not establish reliable performance outside them.

### 4.4 Supplementary experiments

The separate five-seed Lagrangian PPO experiment averaged {mean(lag[5]):.2f}% unseen violations ({lag[2]} passing). The shield reduced violations at a provisioning cost that failed its fixed-capacity comparison. Trace replays measure sensitivity to demand scaling in the simulator. On the Azure trace, stable PPO moves from {mean(azure_mean[3]):.2f}% violations under mean scaling to {mean(azure_pct[3]):.2f}% under percentile scaling (Table 5). The trace alone does not determine the apparent difficulty of the task.

## 5. Discussion

The training comparison depends on what the operator values. Against the tuned threshold, PPO reduces both average provisioning and violations. Against the predictive rule, PPO saves capacity while the predictive rule achieves a higher mean reward. Selecting a comparator changes the practical conclusion. A claim that learning generally outperforms tuned rules would go beyond these results.

The penalty experiment shows why latency and cost must be read together. The no-safety controller still pays for latency, but it can save capacity by tolerating occasional long queues. Crossing 100 ms adds a discrete cost under the default reward. This gives the controller an incentive to maintain headroom near the threshold. The observed increase in provisioning is consistent with that explanation, although the experiment does not directly identify what the policy learned.

The matched controls address whether additional optimisation steps explain the unseen improvement. With the same budget, both algorithms benefit from varied training demand. For PPO base the reduction is {mean(fixed[2])-mean(base[2]):.2f} percentage points at an additional {mean(base[4])-mean(fixed[4]):.2f} VMs on average. DQN base reduces violations by {mean(dfix[2])-mean(db[2]):.2f} points at an additional {mean(db[4])-mean(dfix[4]):.2f} VMs. This trade-off matters when spare capacity is expensive.

The shifts expose different limits. In shift_a, demand cycles faster and bursts start more often. In shift_b, the higher background rate leaves less spare capacity when large bursts arrive. Since the controller can request only one additional VM per step, a sudden increase can outpace its response. These are plausible explanations for the failures. Several parameters change together, so the experiment cannot attribute a failure to one factor.

## 6. Limitations and future work

- **Training diversity.** The [reset implementation](../src/agents/randomized_env.py) reuses the fixed control’s seed across ordinary resets. Randomised training changes both the parameters and the underlying arrival sequence. A further control should redraw arrivals every episode while keeping parameters fixed. That would separate the contribution of fresh stochastic samples from variation in the workload parameters.
- **Statistical scope.** Amendment 6 followed inspection of the first five models per group. The extension includes every planned additional seed, but it is not an independent replication. Ten seeds provide limited information about rare failures. A new evaluation could reserve more workload seeds and estimate paired differences directly.
- **Measurement.** A capped queue discards excess demand from the next step’s backlog. The latency proxy cannot describe individual request tails or dropped work. The VM cost assumes identical machines and linear billing. Future tests should track dropped demand and separate queueing time from service time.
- **Generalisability.** The synthetic workloads share a generator, and trace replays depend on the conversion from observed traffic to simulator units. Further evaluation should hold out entire demand shapes and vary startup delay. A mean pass on one workload offers no guarantee for a deployment.

## 7. Conclusion

On the training workload, PPO used about {saving:.0f}% fewer VMs than the tuned threshold and violated the latency target less often. Removing the explicit penalty reduced VM use but left six of ten models above the violation limit. At equal training budgets, randomised PPO and DQN improved compliance on a new combination of familiar workload parameters. That improvement cost additional capacity and did not extend reliably beyond the training ranges. The strongest result is the benefit of varied training demand within those ranges. The evidence gives no consistent winner among observation variants or across all learned and tuned controllers.

## Reproduction and table conventions

All reported ± or +/- values use population SD (divisor N). For learned policies the unit is a training-seed mean. For untrained rules it is an evaluation run, even where the column says Model Seeds. Shield and trace point summaries carry no SD. Table 8 excludes the scaling penalty from reward. The default reward in Table 1 gives scaling zero weight. Older training runs may differ in hardware from the CPU extension.

Generated by `python -m scripts.make_report` from [report_tables.md](report_tables.md). Regenerate that file first with `python -m scripts.make_report_tables`. The following tables and appendix are reproduced verbatim.

{tables}
## Appendix B. Kubernetes shadow experiment

The horizontal pod autoscaler (HPA) controlled the service during a single Azure trace replay. PPO no_time seed 0 made read-only recommendations. Its NumPy export matched the training implementation on 2,000 of 2,000 test observations. The observer mapped CPU usage relative to requests, in-flight requests, ready replicas and recent offered demand to the four policy inputs. In-flight requests include work already being served, so they only approximate the simulator queue. See the [protocol and reproduction instructions](K8S_SHADOW_PLAN.md).
{findings.rstrip()}
"""


def build_report() -> bytes:
    """Use the source line endings so the table block stays byte-identical."""
    source = (DOCS / "report_tables.md").read_bytes()
    ending = b"\r\n" if b"\r\n" in source else b"\n"
    narrative = render(source.decode("utf8").replace("\r\n", "\n"))
    return narrative.encode("utf8").replace(b"\n", ending)


if __name__ == "__main__":
    (DOCS / "REPORT.md").write_bytes(build_report())
