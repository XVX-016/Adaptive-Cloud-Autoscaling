"use client";

import * as React from "react";

interface ModeMetrics {
  avg_vms: number;
  sla_violation_pct: number;
  scaling_actions: number;
}

interface PolicyReplayData {
  best_vm_count?: number;
  all_steps: ModeMetrics;
  excl_warmup: ModeMetrics;
}

export interface ReplayModesData {
  steps: number;
  warmup_steps: number;
  scale_modes: string[];
  policies: string[];
  traces: Record<
    string,
    {
      filename: string;
      num_steps: number;
      modes: Record<string, Record<string, PolicyReplayData>>;
    }
  >;
}

const POLICY_LABELS: Record<string, string> = {
  dqn: "DQN",
  ppo: "PPO",
  dqn_stable: "DQN (stable)",
  ppo_stable: "PPO (stable)",
  threshold: "Threshold",
  threshold_stable: "Threshold (stable)",
  static_best: "Static Best",
};

const MODE_LABELS: Record<string, string> = {
  mean: "mean",
  peak: "peak",
  percentile: "percentile",
  none: "none",
};

export function ReplayRobustnessTable({ data }: { data: ReplayModesData }) {
  const [exclWarmup, setExclWarmup] = React.useState(false);
  const traceKey = Object.keys(data.traces)[0];
  const trace = traceKey ? data.traces[traceKey] : null;

  if (!trace) return null;

  return (
    <section
      id="robustness-real-trace"
      className="rounded-lg border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 p-4 sm:p-6 space-y-4"
    >
      <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h3 className="text-base font-semibold text-neutral-900 dark:text-neutral-100">
            Robustness on a real trace
          </h3>
          <p className="text-xs text-neutral-500 dark:text-neutral-400">
            {trace.filename} ({trace.num_steps} steps) across scale modes. SLA &ge; 5% highlighted in red.
          </p>
        </div>

        <label className="inline-flex items-center gap-2 text-xs text-neutral-600 dark:text-neutral-400 cursor-pointer">
          <input
            type="checkbox"
            checked={exclWarmup}
            onChange={(e) => setExclWarmup(e.target.checked)}
            className="rounded border-neutral-300 dark:border-neutral-700"
          />
          Exclude first {data.warmup_steps} warmup steps
        </label>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs border-collapse">
          <thead>
            <tr className="border-b border-neutral-200 dark:border-neutral-800 text-neutral-500 dark:text-neutral-400">
              <th className="py-2 pr-4 font-medium" rowSpan={2}>
                Policy
              </th>
              {data.scale_modes.map((mode) => (
                <th
                  key={mode}
                  colSpan={3}
                  className="py-2 px-2 text-center font-medium border-l border-neutral-200 dark:border-neutral-800"
                >
                  {MODE_LABELS[mode] ?? mode}
                </th>
              ))}
            </tr>
            <tr className="border-b border-neutral-200 dark:border-neutral-800 text-neutral-500 dark:text-neutral-400">
              {data.scale_modes.map((mode) => (
                <React.Fragment key={mode}>
                  <th className="py-1.5 px-2 text-right font-normal border-l border-neutral-200 dark:border-neutral-800">
                    Avg VMs
                  </th>
                  <th className="py-1.5 px-2 text-right font-normal">SLA %</th>
                  <th className="py-1.5 px-2 text-right font-normal">Actions</th>
                </React.Fragment>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-neutral-100 dark:divide-neutral-800/70">
            {data.policies.map((policy) => (
              <tr key={policy} className="hover:bg-neutral-50 dark:hover:bg-neutral-800/40">
                <td className="py-2 pr-4 font-medium text-neutral-900 dark:text-neutral-100 whitespace-nowrap">
                  {POLICY_LABELS[policy] ?? policy}
                </td>
                {data.scale_modes.map((mode) => {
                  const entry = trace.modes[mode]?.[policy];
                  const m = exclWarmup ? entry?.excl_warmup : entry?.all_steps;
                  if (!m) {
                    return (
                      <React.Fragment key={mode}>
                        <td className="py-2 px-2 text-right border-l border-neutral-200 dark:border-neutral-800">—</td>
                        <td className="py-2 px-2 text-right">—</td>
                        <td className="py-2 px-2 text-right">—</td>
                      </React.Fragment>
                    );
                  }
                  const slaViolated = m.sla_violation_pct >= 5;
                  return (
                    <React.Fragment key={mode}>
                      <td className="py-2 px-2 text-right font-mono text-neutral-700 dark:text-neutral-300 border-l border-neutral-200 dark:border-neutral-800">
                        {m.avg_vms.toFixed(2)}
                      </td>
                      <td
                        className={`py-2 px-2 text-right font-mono ${
                          slaViolated
                            ? "text-red-600 dark:text-red-400 font-semibold"
                            : "text-neutral-700 dark:text-neutral-300"
                        }`}
                      >
                        {m.sla_violation_pct.toFixed(2)}%
                      </td>
                      <td className="py-2 px-2 text-right font-mono text-neutral-700 dark:text-neutral-300">
                        {m.scaling_actions}
                      </td>
                    </React.Fragment>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <p className="text-xs leading-relaxed text-neutral-500 dark:text-neutral-400">
        The Azure trace is the sum of many functions, so it is nearly flat and does not test burst handling; the percentile mapping puts load above the training range (training max 438).
      </p>
    </section>
  );
}
