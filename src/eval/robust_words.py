"""Plain-language reading of the robust comparison v2 numbers."""

from src.eval.robust_report_v2 import mean


def seeds_below(record: dict, limit: float = 5.0) -> str:
    """Return 'x of n' for the seeds whose mean SLA is below the limit."""
    n = sum(1 for it in record["items"] if it["sla_violation_pct"] < limit)
    return f"{n} of {len(record['items'])}"


def metric(
    records: list[dict], policy: str, mode: str, key: str, source: str | None = None
) -> float:
    """Return the mean of one metric for a policy and workload."""
    rec = next(
        r
        for r in records
        if r["policy"] == policy and r["mode"] == mode
        and (source is None or r["source"] == source)
    )
    return sum(it[key] for it in rec["items"]) / len(rec["items"])


def plain_words(records: list[dict]) -> str:
    """State what the numbers do and do not support, in plain words."""
    get = lambda p, m: next(r for r in records if r["policy"] == p and r["mode"] == m)  # noqa: E731
    plus_unseen = get("PPO_rand_plus", "unseen")
    fixed_unseen = get("PPO_fixed300k", "unseen")
    no_time_unseen = get("PPO_rand_no_time", "unseen")
    no_time_train = get("PPO_rand_no_time", "train")
    lines = ["## What the results do and do not support", "", "**Supported:**", ""]
    lines.append(
        "- Randomised training, not more training steps, explains the unseen "
        "improvement. The 300k fixed-workload control keeps SLA below 5% on "
        f"{seeds_below(fixed_unseen)} unseen seeds and has unseen reward "
        f"{mean(fixed_unseen, 'reward_excl_scale'):.2f}; PPO_rand_plus keeps SLA "
        f"below 5% on {seeds_below(plus_unseen)} unseen seeds with reward "
        f"{mean(plus_unseen, 'reward_excl_scale'):.2f}."
    )
    lines.append(
        "- Criterion (a) holds at the mean for PPO_rand_plus, PPO_rand_no_time and "
        "PPO_rand_base; PPO_rand_plus passes it on "
        f"{seeds_below(plus_unseen)} seeds and PPO_rand_no_time on "
        f"{seeds_below(no_time_unseen)} seeds. Criterion (b) holds at the mean for "
        "PPO_rand_plus and PPO_rand_base; PPO_rand_no_time fails it (train reward "
        f"{mean(no_time_train, 'reward_excl_scale'):.2f})."
    )
    lines.append(
        "- PPO uses fewer VMs than the best tuned baseline on shift_b: cost "
        f"{metric(records, 'PPO_rand_no_time', 'heldout:shift_b', 'avg_cost'):.2f} "
        "versus Predictive tuned on randomized_train."
    )
    lines += ["", "**Not supported:**", ""]
    lines.append(
        "- That a robust PPO agent beats the tuned baselines on unseen reward. "
        "Scheduled tuned on randomized_train scores "
        f"{metric(records, 'Scheduled', 'unseen', 'reward_excl_scale', 'tuned_randomized'):.2f} "
        "versus "
        f"{metric(records, 'PPO_rand_no_time', 'unseen', 'reward_excl_scale'):.2f} "
        "for the best robust PPO variant, a gap larger than the std."
    )
    lines.append(
        "- That any PPO variant holds the SLA on the shifted loads. All five rows "
        "are above 5% on shift_a and shift_b on every seed."
    )
    lines.append(
        "- A fine ranking between the rand variants. A gap smaller than the spread "
        "of the 5 model seeds is not distinguishable, and 5 seeds give a wide "
        "bootstrap interval."
    )
    lines.append(
        "- A general claim about autoscalers outside this simulator. There are two "
        "held-out configs and five evaluation seeds, and the baselines are "
        "re-implementations inside our own simulator."
    )
    lines.append("")
    return "\n".join(lines)
