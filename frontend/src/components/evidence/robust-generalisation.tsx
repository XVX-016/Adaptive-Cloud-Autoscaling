"use client";

import * as React from "react";
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  Cell,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
} from "recharts";
import { cn } from "@/lib/utils";
import { formatNum } from "@/lib/types";

export interface RobustRow {
  mode: string;
  policy: string;
  source: string;
  kind: string;
  n: number;
  reward_excl_scale_mean: number;
  reward_excl_scale_std: number;
  avg_cost_mean: number;
  avg_cost_std: number;
  sla_violation_pct_mean: number;
  sla_violation_pct_std: number;
  scaling_actions_mean: number;
  scaling_actions_std: number;
  seeds_under_sla: number;
}

const MODES = ["train", "unseen", "heldout:shift_a", "heldout:shift_b"];

const MODE_LABELS: Record<string, string> = {
  train: "Train",
  unseen: "Unseen (inside ranges)",
  "heldout:shift_a": "shift_a (outside)",
  "heldout:shift_b": "shift_b (outside)",
};

const POLICIES = [
  "PPO_stable",
  "PPO_fixed300k",
  "PPO_rand_base",
  "PPO_rand_no_time",
  "PPO_rand_plus",
];

const POLICY_LABELS: Record<string, string> = {
  PPO_stable: "PPO_stable (100k)",
  PPO_fixed300k: "PPO_fixed300k (control)",
  PPO_rand_base: "PPO_rand_base",
  PPO_rand_no_time: "PPO_rand_no_time",
  PPO_rand_plus: "PPO_rand_plus",
};

const POLICY_COLORS: Record<string, string> = {
  PPO_stable: "#a1a1aa",
  PPO_fixed300k: "#d97706",
  PPO_rand_base: "#818cf8",
  PPO_rand_no_time: "#4f46e5",
  PPO_rand_plus: "#0ea5e9",
};

function cell(row: RobustRow | undefined): string {
  if (!row) return "—";
  return `${formatNum(row.sla_violation_pct_mean, 2)} ± ${formatNum(
    row.sla_violation_pct_std,
    2
  )} · ${row.seeds_under_sla}/${row.n}`;
}

export function RobustGeneralisation({ rows }: { rows: RobustRow[] }) {
  const byKey = React.useMemo(() => {
    const map = new Map<string, RobustRow>();
    rows.forEach((r) => map.set(`${r.mode}|${r.policy}`, r));
    return map;
  }, [rows]);

  const chartData = React.useMemo(
    () =>
      POLICIES.map((policy) => {
        const row = byKey.get(`unseen|${policy}`);
        return {
          policy,
          label: POLICY_LABELS[policy],
          sla: row?.sla_violation_pct_mean ?? 0,
          seeds: row?.seeds_under_sla ?? 0,
          color: POLICY_COLORS[policy],
        };
      }),
    [byKey]
  );

  return (
    <section
      id="generalisation"
      className="rounded-lg border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 p-4 sm:p-6 space-y-4"
    >
      <div>
        <h3 className="text-base font-semibold text-neutral-900 dark:text-neutral-100">
          Generalisation to unseen workloads
        </h3>
        <p className="text-xs text-neutral-500 dark:text-neutral-400">
          SLA % mean ± std, then the number of model seeds below 5%. Cells on the
          held-out loads where no seed passes are highlighted.
        </p>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead>
            <tr className="border-b border-neutral-200 dark:border-neutral-800 text-neutral-500 dark:text-neutral-400">
              <th className="py-2 pr-4 font-medium">Variant</th>
              {MODES.map((mode) => (
                <th key={mode} className="py-2 px-3 font-medium whitespace-nowrap">
                  {MODE_LABELS[mode]}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-neutral-100 dark:divide-neutral-800/60">
            {POLICIES.map((policy) => (
              <tr key={policy}>
                <td className="py-2.5 pr-4 font-medium text-neutral-900 dark:text-neutral-100 whitespace-nowrap">
                  {POLICY_LABELS[policy]}
                </td>
                {MODES.map((mode) => {
                  const row = byKey.get(`${mode}|${policy}`);
                  const none = row !== undefined && row.seeds_under_sla === 0;
                  const all = row !== undefined && row.seeds_under_sla === row.n;
                  return (
                    <td
                      key={mode}
                      className={cn(
                        "py-2.5 px-3 tabular-nums whitespace-nowrap",
                        none
                          ? "bg-red-50/70 dark:bg-red-950/25 text-red-600 dark:text-red-400 font-medium"
                          : all
                            ? "bg-emerald-50/60 dark:bg-emerald-950/20 text-emerald-700 dark:text-emerald-300"
                            : "text-neutral-700 dark:text-neutral-300"
                      )}
                    >
                      {cell(row)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div>
        <h4 className="text-sm font-medium text-neutral-900 dark:text-neutral-100">
          Unseen SLA violation per variant
        </h4>
        <p className="text-xs text-neutral-500 dark:text-neutral-400">
          The fixed-workload 300k control is included; dashed line marks the 5% target.
        </p>
        <div className="mt-3 h-64 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData} margin={{ top: 16, right: 16, left: 0, bottom: 8 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#52525b" opacity={0.2} />
              <XAxis dataKey="label" tick={{ fontSize: 10 }} interval={0} />
              <YAxis tick={{ fontSize: 11 }} width={44} unit="%" />
              <ReferenceLine y={5} stroke="#ef4444" strokeDasharray="4 4" />
              <Tooltip
                formatter={(value) => [`${formatNum(Number(value), 2)}%`, "SLA"]}
              />
              <Bar dataKey="sla" radius={[4, 4, 0, 0]}>
                {chartData.map((entry) => (
                  <Cell key={entry.policy} fill={entry.color} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <p className="text-xs leading-relaxed text-neutral-500 dark:text-neutral-400">
        The unseen workload lies inside the randomised training ranges; shift_a and
        shift_b lie outside and are not solved.
      </p>
    </section>
  );
}
