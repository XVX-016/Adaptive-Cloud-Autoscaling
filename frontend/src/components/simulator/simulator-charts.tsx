"use client";

import { useMemo } from "react";
import { useTheme } from "next-themes";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { PolicyRollout } from "@/lib/api";
import { getPolicyStyle } from "@/lib/types";

interface SimulatorChartsProps {
  results: Record<string, PolicyRollout>;
  policies: string[];
  slaThreshold: number;
  currentStep: number;
  totalSteps: number;
}

export function SimulatorCharts({
  results,
  policies,
  slaThreshold,
  currentStep,
  totalSteps,
}: SimulatorChartsProps) {
  const chartData = useMemo(() => {
    const firstPolicy = policies.find((p) => results[p]);
    if (!firstPolicy) return [];
    const baseLoad = results[firstPolicy].load;
    const limit = Math.min(currentStep + 1, totalSteps);
    const rows: Record<string, number>[] = [];

    for (let i = 0; i < limit; i++) {
      const row: Record<string, number> = {
        step: i,
        load: Number(baseLoad[i]?.toFixed(3) ?? 0),
      };
      for (const p of policies) {
        const rollout = results[p];
        if (!rollout) continue;
        row[`vm_${p}`] = rollout.vm_count[i] ?? 0;
        row[`lat_${p}`] = Number((rollout.latency[i] ?? 0).toFixed(4));
      }
      rows.push(row);
    }
    return rows;
  }, [results, policies, currentStep, totalSteps]);

  const { resolvedTheme } = useTheme();
  const isDark = resolvedTheme === "dark";
  const gridStroke = isDark ? "#262626" : "#e5e5e5";
  const loadStroke = isDark ? "#a1a1aa" : "#52525b";

  const xDomain: [number, number] = [0, Math.max(0, totalSteps - 1)];

  return (
    <div className="space-y-4">
      {/* Chart 1: Workload / Load */}
      <div className="rounded-lg border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 p-4">
        <h3 className="mb-2 text-sm font-medium text-neutral-800 dark:text-neutral-200">
          Incoming Workload (Load)
        </h3>
        <div className="h-48 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart
              data={chartData}
              syncId="simulator-sync"
              margin={{ top: 8, right: 16, left: 0, bottom: 0 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} opacity={0.6} />
              <XAxis
                dataKey="step"
                type="number"
                domain={xDomain}
                tick={{ fontSize: 11 }}
                stroke="#737373"
              />
              <YAxis tick={{ fontSize: 11 }} stroke="#737373" width={48} />
              <Tooltip
                contentStyle={{
                  backgroundColor: "rgba(23, 23, 23, 0.92)",
                  border: "1px solid #404040",
                  borderRadius: "6px",
                  color: "#f5f5f5",
                  fontSize: "12px",
                }}
              />
              <ReferenceLine x={currentStep} stroke="#a3a3a3" strokeDasharray="2 2" />
              <Line
                type="monotone"
                dataKey="load"
                name="Load"
                stroke={loadStroke}
                strokeWidth={2}
                dot={false}
                isAnimationActive={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Chart 2: VM Count per Policy */}
      <div className="rounded-lg border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 p-4">
        <h3 className="mb-2 text-sm font-medium text-neutral-800 dark:text-neutral-200">
          Active VMs per Policy
        </h3>
        <div className="h-56 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart
              data={chartData}
              syncId="simulator-sync"
              margin={{ top: 8, right: 16, left: 0, bottom: 0 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} opacity={0.6} />
              <XAxis
                dataKey="step"
                type="number"
                domain={xDomain}
                tick={{ fontSize: 11 }}
                stroke="#737373"
              />
              <YAxis
                tick={{ fontSize: 11 }}
                stroke="#737373"
                width={48}
                allowDecimals={false}
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: "rgba(23, 23, 23, 0.92)",
                  border: "1px solid #404040",
                  borderRadius: "6px",
                  color: "#f5f5f5",
                  fontSize: "12px",
                }}
              />
              <Legend wrapperStyle={{ fontSize: "12px" }} />
              <ReferenceLine x={currentStep} stroke="#a3a3a3" strokeDasharray="2 2" />
              {policies.map((p) => {
                const style = getPolicyStyle(p);
                return (
                  <Line
                    key={p}
                    type="stepAfter"
                    dataKey={`vm_${p}`}
                    name={style.label}
                    stroke={style.color}
                    strokeWidth={2}
                    strokeDasharray={style.dashed ? "5 4" : undefined}
                    dot={false}
                    isAnimationActive={false}
                  />
                );
              })}
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Chart 3: Latency per Policy with SLA Line */}
      <div className="rounded-lg border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 p-4">
        <h3 className="mb-2 text-sm font-medium text-neutral-800 dark:text-neutral-200">
          Latency per Policy (SLA Threshold: {slaThreshold})
        </h3>
        <div className="h-56 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart
              data={chartData}
              syncId="simulator-sync"
              margin={{ top: 8, right: 16, left: 0, bottom: 0 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} opacity={0.6} />
              <XAxis
                dataKey="step"
                type="number"
                domain={xDomain}
                tick={{ fontSize: 11 }}
                stroke="#737373"
                label={{
                  value: "Timestep",
                  position: "insideBottomRight",
                  offset: -4,
                  fontSize: 11,
                  fill: "#737373",
                }}
              />
              <YAxis tick={{ fontSize: 11 }} stroke="#737373" width={48} />
              <Tooltip
                contentStyle={{
                  backgroundColor: "rgba(23, 23, 23, 0.92)",
                  border: "1px solid #404040",
                  borderRadius: "6px",
                  color: "#f5f5f5",
                  fontSize: "12px",
                }}
              />
              <Legend wrapperStyle={{ fontSize: "12px" }} />
              <ReferenceLine
                y={slaThreshold}
                stroke="#dc2626"
                strokeDasharray="6 4"
                strokeWidth={1.5}
                label={{
                  value: `SLA (${slaThreshold})`,
                  position: "insideTopRight",
                  fill: "#dc2626",
                  fontSize: 11,
                }}
              />
              <ReferenceLine x={currentStep} stroke="#a3a3a3" strokeDasharray="2 2" />
              {policies.map((p) => {
                const style = getPolicyStyle(p);
                return (
                  <Line
                    key={p}
                    type="monotone"
                    dataKey={`lat_${p}`}
                    name={style.label}
                    stroke={style.color}
                    strokeWidth={2}
                    strokeDasharray={style.dashed ? "5 4" : undefined}
                    dot={false}
                    isAnimationActive={false}
                  />
                );
              })}
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}
