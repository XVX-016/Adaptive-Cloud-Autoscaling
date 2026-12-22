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
    return f"""# Adaptive cloud autoscaling under workload shift

## Registration abstract

Over ten training seeds, PPO uses about {saving:.0f}% fewer virtual machines than a tuned threshold rule on the training workload, with fewer SLA violations. Workload randomisation lowers SLA violations on a shifted workload from {mean(fixed[2]):.1f}% in a matched PPO control to between {mean(plus[2]):.1f}% and {mean(base[2]):.1f}% across PPO variants.

## Study design

Can a learned controller keep latency within the service-level agreement (SLA) while using fewer virtual machines, and does that behaviour survive a change in demand? In each 500-step simulated episode the controller can add one VM, hold or remove one. Capacity ranges from 1 to 20 VMs with a two-step startup delay. Each VM costs one unit per step. A violation is a step above 100 ms. A model passes if its average violation rate is strictly below 5%.

Proximal policy optimisation (PPO) and deep Q-learning (DQN) choose among the same three actions. The standard PPO comparisons use a 100,000-step budget. The robustness study gives PPO and DQN a 300,000-step budget each per model. Fixed controls repeat the training workload. Randomised training varies workload parameters at reset. Base keeps the control observation, no_time removes the clock and plus adds pending starts and the previous action. The unseen workload falls inside the randomisation ranges. Both held-out shifts fall outside them.

Under [Amendment 6](EXPERIMENT_PLAN.md), all five additional seeds enter the analysis alongside the original five. Each trained model contributes one average over the same five evaluation seeds. Resampling models estimates uncertainty across training runs conditional on these workloads. The five-seed results are a subset of the expanded study. Overlapping intervals alone establish neither equivalence nor a test of differences.

## Cost, latency and reward on the training workload

Default PPO uses **{mean(ppo[4]):.2f} VMs against {mean(threshold[4]):.2f}** for the tuned threshold rule, a reduction of about {saving:.0f}%. Its violation rate is {mean(ppo[2]):.2f}% against {mean(threshold[6]):.2f}% (Tables 8 and 1). This comparison concerns average provisioning in the simulator.

The SLA penalty reduces violations. With it, PPO averages {mean(ppo[2]):.2f}% {interval(ppo[2])}. Without it, the rate rises to {mean(off[2]):.2f}% {interval(off[2])} and **{10-int(off[1].split('/')[0])}/10 seeds exceed the limit**. The latter interval straddles 5% and {off[1]} models still pass. Removing the penalty also lowers average VM use to {mean(off[4]):.2f}. Neither configuration meets the unseen target in any seed.

PPO's mean reward fell from {mean(old[3]):.2f} at five seeds to {mean(ppo[3]):.2f} {interval(ppo[3])} at ten. The train-tuned predictive rule scores {mean(predictive[3]):.2f}, ahead on the point estimate and inside PPO's interval. These results give no clear reward advantage to PPO.

## What randomisation changes

At the same training budget and with the same observations, unseen violations fall from {mean(fixed[2]):.2f}% ({fixed[1]} passing) to {mean(base[2]):.2f}% ({base[1]}) for PPO and from {mean(dfix[2]):.2f}% ({dfix[1]}) to {mean(db[2]):.2f}% ({db[1]}) for DQN. For both algorithms the base and fixed intervals are disjoint. This supports an effect of workload randomisation independent of extra training steps. Both randomised base policies use more VMs on unseen demand than their fixed controls.

PPO base remains borderline. The upper confidence bound for the mean is {interval(base[2]).split(', ')[1][:-1]}%, and three models miss the target. PPO plus averages {mean(plus[2]):.2f}% {interval(plus[2])} with {plus[1]} passing, and no_time also passes in {nt[1]}. These variants change the observation as well. At five seeds no_time led plus on unseen reward ({mean(old_nt[3]):.2f} versus {mean(old_plus[3]):.2f}). At ten seeds plus leads ({mean(plus[3]):.2f} versus {mean(nt[3]):.2f}). Their intervals overlap. The evidence does not identify a best variant. The scheduled baseline tuned on randomised demand scores higher still ({mean(scheduled[3]):.2f}, Table 4), using {mean(scheduled[4]):.2f} VMs.

Applying criterion (b) to **mean training reward** at a cutoff of -2250, PPO base passes ({mean(ta[3]):.2f}), plus passes narrowly ({mean(tp[3]):.2f}) and no_time fails ({mean(tn[3]):.2f}). Both the plus and no_time intervals cross the cutoff. All three randomised DQN means fall short.

## Where the evidence ends

DQN plus has the lowest unseen mean violation rate ({mean(dp[2]):.2f}%, {dp[1]} passing). Its interval overlaps those of all randomised PPO variants on this workload. On shift_a it passes in {shift[1]} seeds but averages {mean(shift[2]):.2f}% {interval(shift[2])}. Its interval lies below even the lowest randomised PPO interval, plus at {interval(pa[2])}. This comparison is exploratory across multiple variants and workloads. **Every seed of every 300k policy fails shift_b.** The improvement within the training ranges does not establish reliable performance outside them.

The separate five-seed Lagrangian PPO experiment averaged {mean(lag[5]):.2f}% unseen violations ({lag[2]} passing). The shield reduced violations at a provisioning cost that failed its fixed-capacity comparison. Trace replays measure sensitivity to demand scaling in the simulator. Neither replay nor the [read-only Kubernetes demonstration](K8S_SHADOW_PLAN.md) measures the effect of deploying a learned controller.

## Reading the evidence

All reported ± or +/- values use population SD (divisor N). For learned policies the unit is a training-seed mean. For untrained rules it is an evaluation run, even where the column says Model Seeds. Shield and trace point summaries carry no SD. Table 8 excludes the scaling penalty from reward. The default reward in Table 1 gives scaling zero weight. Older training runs may differ in hardware from the CPU extension.

Generated by `python -m scripts.make_report` from [report_tables.md](report_tables.md). Regenerate that file first with `python -m scripts.make_report_tables`. The following tables and appendix are reproduced verbatim.

{tables}"""


if __name__ == "__main__":
    (DOCS / "REPORT.md").write_text(render((DOCS / "report_tables.md").read_text(encoding="utf8")),
                                   encoding="utf8", newline="\n")
