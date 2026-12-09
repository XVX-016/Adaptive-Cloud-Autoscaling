"use client";

import { useEffect, useMemo, useState } from "react";
import { DollarSign, Info } from "lucide-react";
import { PolicyRollout } from "@/lib/api";
import { formatNum, getPolicyStyle } from "@/lib/types";

interface ReplayModesData {
  traces?: Record<
    string,
    {
      modes?: Record<
        string,
        {
          static_best?: {
            best_vm_count?: number;
            all_steps?: {
              avg_vms?: number;
            };
          };
        }
      >;
    }
  >;
}

interface CostEstimatorCardProps {
  results: Record<string, PolicyRollout>;
  policies: string[];
  traceId?: string;
  scaleMode?: string;
}

export function CostEstimatorCard({
  results,
  policies,
  traceId,
  scaleMode,
}: CostEstimatorCardProps) {
  const [costPerVmHour, setCostPerVmHour] = useState<number>(0.096);
  const [hoursPerMonth, setHoursPerMonth] = useState<number>(730);
  const [trafficMultiplier, setTrafficMultiplier] = useState<number>(1.0);
  const [replayModes, setReplayModes] = useState<ReplayModesData | null>(null);

  useEffect(() => {
    let active = true;
    fetch("/data/replay_modes.json")
      .then((res) => (res.ok ? res.json() : null))
      .then((data: ReplayModesData | null) => {
        if (active && data) setReplayModes(data);
      })
      .catch(() => {
        // Ignore if unavailable
      });
    return () => {
      active = false;
    };
  }, []);

  const staticBestAvgVms = useMemo(() => {
    if (!traceId || !scaleMode || !replayModes?.traces) return null;
    const avgVms =
      replayModes.traces[traceId]?.modes?.[scaleMode]?.static_best?.all_steps
        ?.avg_vms;
    return typeof avgVms === "number" ? avgVms : null;
  }, [replayModes, traceId, scaleMode]);

  const estimates = useMemo(() => {
    const mult = Math.max(0, trafficMultiplier);
    const rate = Math.max(0, costPerVmHour);
    const hrs = Math.max(0, hoursPerMonth);

    const rows = policies
      .map((p) => {
        const rollout = results[p];
        if (!rollout || rollout.vm_count.length === 0) return null;
        const avgVms =
          rollout.vm_count.reduce((sum, v) => sum + v, 0) /
          rollout.vm_count.length;
        const monthlyCost = avgVms * mult * rate * hrs;
        return {
          policy: p,
          avgVms,
          monthlyCost,
          isStaticOracle: false,
        };
      })
      .filter((r): r is NonNullable<typeof r> => r !== null);

    if (staticBestAvgVms !== null) {
      rows.push({
        policy: "static_best",
        avgVms: staticBestAvgVms,
        monthlyCost: staticBestAvgVms * mult * rate * hrs,
        isStaticOracle: true,
      });
    }

    const thresholdRow =
      rows.find((r) => r.policy === "threshold") ??
      rows.find((r) => r.policy.toLowerCase().includes("threshold"));
    const baselineCost = thresholdRow?.monthlyCost ?? null;
    const staticRow = rows.find((r) => r.isStaticOracle);
    const staticCost = staticRow?.monthlyCost ?? null;

    return rows.map((r) => {
      let diffPctThreshold: number | null = null;
      if (baselineCost !== null && baselineCost > 0) {
        diffPctThreshold = ((r.monthlyCost - baselineCost) / baselineCost) * 100;
      }
      let diffPctStatic: number | null = null;
      if (staticCost !== null && staticCost > 0) {
        diffPctStatic = ((r.monthlyCost - staticCost) / staticCost) * 100;
      }
      return {
        ...r,
        diffPctThreshold,
        diffPctStatic,
      };
    });
  }, [results, policies, costPerVmHour, hoursPerMonth, trafficMultiplier, staticBestAvgVms]);

  return (
    <div className="rounded-lg border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 p-5 space-y-4">
      <div className="flex flex-col gap-1 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex items-center gap-2">
          <DollarSign className="h-4 w-4 text-emerald-600 dark:text-emerald-400" />
          <h2 className="text-xl font-semibold text-neutral-900 dark:text-neutral-100">
            Monthly Cost Estimator
          </h2>
        </div>
        <span className="text-xs font-medium text-neutral-600 dark:text-neutral-400">
          Illustrative estimate based on your assumptions
        </span>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <label className="block space-y-1">
          <span className="text-xs font-medium text-neutral-600 dark:text-neutral-400">
            $/VM-hour
          </span>
          <input
            type="number"
            min={0}
            step={0.01}
            value={costPerVmHour}
            onChange={(e) => setCostPerVmHour(Number(e.target.value) || 0)}
            className="w-full rounded-md border border-neutral-300 dark:border-neutral-700 bg-white dark:bg-neutral-950 px-3 py-1.5 text-sm text-neutral-900 dark:text-neutral-100 focus:outline-none focus:ring-2 focus:ring-indigo-500"
          />
        </label>

        <label className="block space-y-1">
          <span className="text-xs font-medium text-neutral-600 dark:text-neutral-400">
            Hours per month
          </span>
          <input
            type="number"
            min={1}
            step={1}
            value={hoursPerMonth}
            onChange={(e) => setHoursPerMonth(Number(e.target.value) || 0)}
            className="w-full rounded-md border border-neutral-300 dark:border-neutral-700 bg-white dark:bg-neutral-950 px-3 py-1.5 text-sm text-neutral-900 dark:text-neutral-100 focus:outline-none focus:ring-2 focus:ring-indigo-500"
          />
        </label>

        <label className="block space-y-1">
          <span className="text-xs font-medium text-neutral-600 dark:text-neutral-400">
            Traffic multiplier
          </span>
          <input
            type="number"
            min={0.1}
            step={0.1}
            value={trafficMultiplier}
            onChange={(e) => setTrafficMultiplier(Number(e.target.value) || 0)}
            className="w-full rounded-md border border-neutral-300 dark:border-neutral-700 bg-white dark:bg-neutral-950 px-3 py-1.5 text-sm text-neutral-900 dark:text-neutral-100 focus:outline-none focus:ring-2 focus:ring-indigo-500"
          />
        </label>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-left text-sm border-collapse">
          <thead>
            <tr className="border-b border-neutral-200 dark:border-neutral-800 text-xs text-neutral-500 dark:text-neutral-400">
              <th className="py-2 pr-4 font-medium">Policy</th>
              <th className="py-2 pr-4 font-medium">Avg VMs</th>
              <th className="py-2 pr-4 font-medium">Est. Monthly Cost</th>
              <th className="py-2 pr-4 font-medium">% vs Tuned Threshold</th>
              <th className="py-2 font-medium">% vs Static (oracle)</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-neutral-100 dark:divide-neutral-800/60">
            {estimates.map((row) => {
              const style = getPolicyStyle(row.policy);
              return (
                <tr key={row.policy}>
                  <td className="py-2 pr-4 font-medium text-neutral-900 dark:text-neutral-100">
                    <span className="inline-flex items-center gap-2">
                      <span
                        className="h-2.5 w-2.5 rounded-full"
                        style={{
                          backgroundColor: row.isStaticOracle
                            ? "#737373"
                            : style.color,
                        }}
                      />
                      {row.isStaticOracle
                        ? "Hindsight-optimal static (oracle)"
                        : style.label}
                      {row.isStaticOracle && (
                        <span
                          title="Best fixed VM count chosen with knowledge of this exact trace; not achievable in practice."
                          className="inline-flex items-center text-neutral-400 hover:text-neutral-600 dark:hover:text-neutral-200 cursor-help"
                        >
                          <Info className="h-3.5 w-3.5" />
                        </span>
                      )}
                    </span>
                  </td>
                  <td className="py-2 pr-4 font-mono tabular-nums text-neutral-700 dark:text-neutral-300">
                    {formatNum(row.avgVms, 2)}
                  </td>
                  <td className="py-2 pr-4 font-mono tabular-nums font-medium text-neutral-900 dark:text-neutral-100">
                    ${formatNum(row.monthlyCost, 2)}
                  </td>
                  <td className="py-2 pr-4 font-mono tabular-nums text-neutral-700 dark:text-neutral-300">
                    {row.diffPctThreshold === null
                      ? "—"
                      : row.diffPctThreshold === 0
                      ? "0.00% (baseline)"
                      : `${row.diffPctThreshold > 0 ? "+" : ""}${formatNum(row.diffPctThreshold, 2)}%`}
                  </td>
                  <td className="py-2 font-mono tabular-nums text-neutral-700 dark:text-neutral-300">
                    {row.diffPctStatic === null
                      ? "—"
                      : row.isStaticOracle
                      ? "0.00% (oracle)"
                      : `${row.diffPctStatic > 0 ? "+" : ""}${formatNum(row.diffPctStatic, 2)}%`}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="text-xs text-neutral-500 dark:text-neutral-400">
        Costs use the load after scale-mapping, not the raw Azure volume. Illustrative only.
      </p>
    </div>
  );
}
