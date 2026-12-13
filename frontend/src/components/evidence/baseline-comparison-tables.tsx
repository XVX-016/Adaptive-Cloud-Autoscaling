"use client";

import * as React from "react";
import { cn } from "@/lib/utils";
import { formatNum } from "@/lib/types";

export interface BaselineComparisonRow {
  mode: string;
  reward: string;
  policy: string;
  variant: string;
  n: number;
  total_reward_mean: number;
  total_reward_std: number;
  reward_excl_scale_mean: number;
  reward_excl_scale_std: number;
  avg_cost_mean: number;
  avg_cost_std: number;
  avg_latency_mean: number;
  avg_latency_std: number;
  sla_violation_pct_mean: number;
  sla_violation_pct_std: number;
  scaling_actions_mean: number;
  scaling_actions_std: number;
  scale_flips_mean: number;
  scale_flips_std: number;
  constraint_satisfied: boolean;
}

const MODES = ["train", "unseen"] as const;
const REWARDS = ["default", "stable"] as const;

function label(row: BaselineComparisonRow): string {
  if (row.variant === "rl") return row.policy;
  return `${row.policy} (${row.variant})`;
}

export function BaselineComparisonTables({
  rows,
}: {
  rows: BaselineComparisonRow[];
}) {
  const [mode, setMode] = React.useState<string>("train");
  const [reward, setReward] = React.useState<string>("default");

  const visible = rows.filter((r) => r.mode === mode && r.reward === reward);

  const tabClass = (active: boolean) =>
    cn(
      "rounded-md px-3 py-1 text-xs font-medium capitalize transition-colors",
      active
        ? "bg-indigo-600 text-white"
        : "text-neutral-600 dark:text-neutral-400 hover:text-neutral-900 dark:hover:text-neutral-100"
    );

  return (
    <section
      id="baseline-comparison"
      className="rounded-lg border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 p-4 sm:p-6 space-y-4"
    >
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h3 className="text-base font-semibold text-neutral-900 dark:text-neutral-100">
            Comparison with autoscaler-style baselines
          </h3>
          <p className="text-xs text-neutral-500 dark:text-neutral-400">
            Fresh seeds 100-104. Baseline rows are mean ± std across eval seeds;
            RL rows are mean ± std across model seeds. SLA ≥ 5% highlighted in red.
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          <div className="flex gap-1 rounded-lg border border-neutral-200 dark:border-neutral-800 p-1 bg-neutral-50 dark:bg-neutral-950">
            {MODES.map((m) => (
              <button
                key={m}
                type="button"
                onClick={() => setMode(m)}
                className={tabClass(mode === m)}
              >
                {m}
              </button>
            ))}
          </div>
          <div className="flex gap-1 rounded-lg border border-neutral-200 dark:border-neutral-800 p-1 bg-neutral-50 dark:bg-neutral-950">
            {REWARDS.map((r) => (
              <button
                key={r}
                type="button"
                onClick={() => setReward(r)}
                className={tabClass(reward === r)}
              >
                {r}
              </button>
            ))}
          </div>
        </div>
      </div>

      {visible.length === 0 ? (
        <div className="py-6 text-center text-sm text-neutral-500 dark:text-neutral-400">
          No rows found.
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-neutral-200 dark:border-neutral-800 text-neutral-500 dark:text-neutral-400">
                <th className="py-2 pr-4 font-medium">Policy</th>
                <th className="py-2 px-3 font-medium whitespace-nowrap">Reward</th>
                <th className="py-2 px-3 font-medium whitespace-nowrap">
                  Reward (excl. scale)
                </th>
                <th className="py-2 px-3 font-medium whitespace-nowrap">Avg Cost</th>
                <th className="py-2 px-3 font-medium whitespace-nowrap">Latency (ms)</th>
                <th className="py-2 px-3 font-medium whitespace-nowrap">SLA %</th>
                <th className="py-2 px-3 font-medium whitespace-nowrap">Actions</th>
                <th className="py-2 px-3 font-medium whitespace-nowrap">Flips</th>
                <th className="py-2 pl-3 font-medium whitespace-nowrap">SLA &lt; 5%</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-neutral-100 dark:divide-neutral-800/60">
              {visible.map((row) => {
                const violated =
                  !row.constraint_satisfied || row.sla_violation_pct_mean >= 5;
                return (
                  <tr
                    key={`${row.policy}-${row.variant}`}
                    className={cn(violated && "bg-red-50/70 dark:bg-red-950/25")}
                  >
                    <td className="py-2.5 pr-4 font-medium text-neutral-900 dark:text-neutral-100 whitespace-nowrap">
                      {label(row)}
                    </td>
                    <td className="py-2.5 px-3 tabular-nums text-neutral-700 dark:text-neutral-300 whitespace-nowrap">
                      {formatNum(row.total_reward_mean, 2)} ± {formatNum(row.total_reward_std, 2)}
                    </td>
                    <td className="py-2.5 px-3 tabular-nums text-neutral-700 dark:text-neutral-300 whitespace-nowrap">
                      {formatNum(row.reward_excl_scale_mean, 2)} ± {formatNum(row.reward_excl_scale_std, 2)}
                    </td>
                    <td className="py-2.5 px-3 tabular-nums text-neutral-700 dark:text-neutral-300 whitespace-nowrap">
                      {formatNum(row.avg_cost_mean, 2)} ± {formatNum(row.avg_cost_std, 2)}
                    </td>
                    <td className="py-2.5 px-3 tabular-nums text-neutral-700 dark:text-neutral-300 whitespace-nowrap">
                      {formatNum(row.avg_latency_mean, 2)} ± {formatNum(row.avg_latency_std, 2)}
                    </td>
                    <td
                      className={cn(
                        "py-2.5 px-3 tabular-nums whitespace-nowrap",
                        violated
                          ? "text-red-600 dark:text-red-400 font-semibold"
                          : "text-neutral-700 dark:text-neutral-300"
                      )}
                    >
                      {formatNum(row.sla_violation_pct_mean, 2)} ± {formatNum(row.sla_violation_pct_std, 2)}
                    </td>
                    <td className="py-2.5 px-3 tabular-nums text-neutral-700 dark:text-neutral-300 whitespace-nowrap">
                      {formatNum(row.scaling_actions_mean, 1)} ± {formatNum(row.scaling_actions_std, 1)}
                    </td>
                    <td className="py-2.5 px-3 tabular-nums text-neutral-700 dark:text-neutral-300 whitespace-nowrap">
                      {formatNum(row.scale_flips_mean, 1)} ± {formatNum(row.scale_flips_std, 1)}
                    </td>
                    <td className="py-2.5 pl-3 whitespace-nowrap">
                      <span
                        className={cn(
                          "inline-flex items-center rounded-md px-2 py-0.5 text-[11px] font-medium",
                          violated
                            ? "bg-red-100 text-red-700 dark:bg-red-950/60 dark:text-red-300"
                            : "bg-emerald-50 text-emerald-700 dark:bg-emerald-950/50 dark:text-emerald-300"
                        )}
                      >
                        {violated ? "No" : "Yes"}
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      <p className="text-xs leading-relaxed text-neutral-500 dark:text-neutral-400">
        Best-baseline vs best-RL claims use two metrics. On avg cost, PPO is cheaper
        than predictive tuned on train (6.27 ± 0.32 against 6.93 ± 0.22), and
        PPO_stable is not cheaper beyond noise (7.04 ± 0.65 against 6.93 ± 0.22). On
        reward (excl. scale), PPO and predictive tuned are not distinguishable (gap
        42.05 against a std of 123.78), and predictive tuned is better than PPO_stable
        by more than the stds (gap 122.65 against 86.18). Predictive tuned is a
        time-of-day lookup table (EWMA weight 0, maximum headroom). Baselines tuned on
        the unseen workload itself saw that workload during tuning; the fair transfer
        comparison is the "tuned on train" rows.
      </p>

      <p className="text-xs leading-relaxed text-neutral-500 dark:text-neutral-400">
        HPA-style, target-tracking-style, step-scaling and predictive policies are
        re-implementations of documented behaviour in our simulator. They are not AWS
        or Kubernetes software, and the simulator is not a real cluster. One step is
        assumed to be 60 seconds.
      </p>
    </section>
  );
}
