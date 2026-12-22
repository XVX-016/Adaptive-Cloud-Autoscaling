"""Summarise the recorded shadow trajectory without cluster access."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("k8s")


def windows(data: pd.DataFrame) -> pd.DataFrame:
    """Find the earliest change of both series in a shared direction within each run."""
    bad = data.violation.eq(1)
    changes = data[["recommended", "hpa_desired"]].diff()
    rows = []
    for _, group in data[bad].groupby((~bad).cumsum()[bad]):
        first, last = group.index[0], group.index[-1]
        matches = []
        for direction in (1, -1):
            mask = direction * changes.loc[first:last] > 0
            if mask.any().all():
                policy, hpa = mask.idxmax()
                matches.append((max(policy, hpa), policy, hpa, direction))
        row = {"start": first, "end": last, "direction": "no match",
               "policy_step": None, "hpa_step": None, "policy_minus_hpa_s": None}
        if matches:
            _, policy, hpa, sign = min(matches)
            dt = data.utc[policy] - data.utc[hpa]
            row.update(direction="up" if sign > 0 else "down", policy_step=policy,
                       hpa_step=hpa, policy_minus_hpa_s=round(dt.total_seconds(), 3))
        rows.append(row)
    return pd.DataFrame(rows, columns=["start", "end", "direction", "policy_step",
                                       "hpa_step", "policy_minus_hpa_s"])


def plot(data: pd.DataFrame) -> None:
    """Plot observed and recommended counts with the load generator outcomes."""
    fig, (ax, load) = plt.subplots(2, 1, figsize=(11, 6), sharex=True, layout="constrained")
    seconds = (data.utc - data.utc.iloc[0]).dt.total_seconds()
    for key, label, color, style in [
        ("recommended", "PPO suggestion", "#ae4770", "-"),
        ("hpa_desired", "HPA desired", "#135796", "--"),
        ("ready", "Ready", "#168060", ":"),
    ]:
        ax.step(seconds, data[key], where="post", label=label, color=color, ls=style, lw=1.8)
    ax.set(title="Local Azure trace replay   /   HPA controlled all scaling", ylabel="Replicas",
           ylim=(0, 21), yticks=range(0, 21, 4))
    for key, label, color in [("requests", "Offered", "#384359"),
                              ("completions", "HTTP 204", "#168060"),
                              ("errors", "Errors", "#ae4770")]:
        load.plot(seconds, data[key], label=label, color=color, lw=1.2)
    load.set(ylabel="Requests per 1.5 s", xlabel="Seconds since first sample")
    for axis in (ax, load):
        axis.legend(loc="upper right", ncol=3, frameon=False)
        axis.grid(axis="y", alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
        axis.margins(x=.01, y=.18)
    fig.savefig(ROOT / "replicas.png", dpi=150)
    plt.close(fig)


def main() -> None:
    """Check completeness and calculate descriptive counts from the log."""
    data = pd.read_csv(ROOT / "steps.csv", parse_dates=["utc"])
    assert np.array_equal(data.step, np.arange(500)) and data.utc.is_monotonic_increasing
    assert data.requests.sum() == data.completions.sum() + data.errors.sum() + data.inflight.iloc[-1]
    pairs = data.dropna(subset=["recommended", "hpa_desired"])
    exact = (pairs.recommended == pairs.hpa_desired).sum()
    events = windows(data)
    events.to_csv(ROOT / "windows.csv", index=False)
    print(f"Agreement {exact}/{len(pairs)}, repeated {data.repeated.sum()}/{data.repeated.count()}")
    print(f"p95 above 100ms {data.violation.sum()}/{data.violation.count()}")
    print(f"Unfinished {data.inflight.iloc[-1]}, matches {events.policy_step.count()}/{len(events)}")
    print(data[["requests", "completions", "errors"]].sum())
    print(data[["ready", "hpa_desired", "metric_age_s", "read_delay_s"]].describe())
    print("Pod count mismatches", (data.cpu_samples != data.ready).sum())
    plot(data)


if __name__ == "__main__":
    main()
