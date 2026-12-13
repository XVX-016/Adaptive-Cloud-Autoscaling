"use client";

import * as React from "react";
import { ResultRow, formatNum, policyLabel } from "@/lib/types";
import { cn } from "@/lib/utils";

interface ResultsTablesProps {
  rows: ResultRow[];
}

const MODES = ["train", "unseen", "ablation", "stable"] as const;

const METRIC_LABELS: Record<string, string> = {
  total_reward: "Total Reward",
  reward_excl_scale: "Reward (excl. scale)",
  avg_cost: "Avg Cost",
  avg_latency: "Avg Latency",
  sla_violation_pct: "SLA Violation %",
  scaling_actions: "Scaling Actions",
  scale_flips: "Scale Flips",
};

export function ResultsTables({ rows }: ResultsTablesProps) {
  const [activeMode, setActiveMode] = React.useState<string>("train");

  const modeRows = React.useMemo(
    () => rows.filter((r) => r.mode === activeMode),
    [rows, activeMode]
  );

  const policies = React.useMemo(
    () => Array.from(new Set(modeRows.map((r) => r.policy))),
    [modeRows]
  );

  const metrics = React.useMemo(
    () => Array.from(new Set(modeRows.map((r) => r.metric))),
    [modeRows]
  );

  return (
    <div className="rounded-lg border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 p-4 sm:p-6 space-y-4">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h3 className="text-base font-semibold text-neutral-900 dark:text-neutral-100">
            Evaluation Metrics by Mode
          </h3>
          <p className="text-xs text-neutral-500 dark:text-neutral-400">
            Highlighted rows indicate constraint_satisfied = false (&gt;5% SLA violation)
          </p>
        </div>

        <div className="flex flex-wrap gap-1 rounded-lg border border-neutral-200 dark:border-neutral-800 p-1 bg-neutral-50 dark:bg-neutral-950">
          {MODES.map((m) => (
            <button
              key={m}
              type="button"
              onClick={() => setActiveMode(m)}
              className={cn(
                "rounded-md px-3 py-1 text-xs font-medium capitalize transition-colors",
                activeMode === m
                  ? "bg-indigo-600 text-white"
                  : "text-neutral-600 dark:text-neutral-400 hover:text-neutral-900 dark:hover:text-neutral-100"
              )}
            >
              {m}
            </button>
          ))}
        </div>
      </div>

      {policies.length === 0 ? (
        <div className="py-6 text-center text-sm text-neutral-500 dark:text-neutral-400">
          No rows found for mode &ldquo;{activeMode}&rdquo;.
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-neutral-200 dark:border-neutral-800 text-neutral-500 dark:text-neutral-400">
                <th className="py-2 pr-4 font-medium">Policy</th>
                {metrics.map((m) => (
                  <th key={m} className="py-2 px-3 font-medium whitespace-nowrap">
                    {METRIC_LABELS[m] ?? m}
                  </th>
                ))}
                <th className="py-2 pl-3 font-medium">Constraint</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-neutral-100 dark:divide-neutral-800/60">
              {policies.map((policy) => {
                const pRows = modeRows.filter((r) => r.policy === policy);
                const satisfied = pRows.every((r) => r.constraint_satisfied);
                return (
                  <tr
                    key={policy}
                    className={cn(
                      !satisfied && "bg-red-50/70 dark:bg-red-950/25"
                    )}
                  >
                    <td className="py-2.5 pr-4 font-medium text-neutral-900 dark:text-neutral-100 whitespace-nowrap">
                      {policyLabel(policy)}
                    </td>
                    {metrics.map((m) => {
                      const cell = pRows.find((r) => r.metric === m);
                      return (
                        <td
                          key={m}
                          className="py-2.5 px-3 text-neutral-700 dark:text-neutral-300 whitespace-nowrap tabular-nums"
                        >
                          {cell
                            ? `${formatNum(cell.mean, 2)} ± ${formatNum(cell.std, 2)}`
                            : "—"}
                        </td>
                      );
                    })}
                    <td className="py-2.5 pl-3 whitespace-nowrap">
                      <span
                        className={cn(
                          "inline-flex items-center rounded-md px-2 py-0.5 text-[11px] font-medium",
                          satisfied
                            ? "bg-emerald-50 text-emerald-700 dark:bg-emerald-950/50 dark:text-emerald-300"
                            : "bg-red-100 text-red-700 dark:bg-red-950/60 dark:text-red-300"
                        )}
                      >
                        {satisfied ? "Satisfied" : "Violated"}
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
