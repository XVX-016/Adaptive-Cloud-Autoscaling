"use client";

import * as React from "react";
import {
  ResponsiveContainer,
  ComposedChart,
  Line,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from "recharts";
import { CurvesData, getPolicyStyle, formatNum } from "@/lib/types";

interface LearningCurvesChartProps {
  curves: CurvesData;
}

export function LearningCurvesChart({ curves }: LearningCurvesChartProps) {
  const keys = Object.keys(curves);

  const mergedData = React.useMemo(() => {
    const byStep = new Map<number, Record<string, number | [number, number]>>();
    for (const key of keys) {
      for (const pt of curves[key] ?? []) {
        const entry = byStep.get(pt.timestep) ?? { timestep: pt.timestep };
        entry[`${key}_mean`] = pt.mean;
        entry[`${key}_band`] = [pt.mean - pt.std, pt.mean + pt.std];
        byStep.set(pt.timestep, entry);
      }
    }
    return Array.from(byStep.values()).sort(
      (a, b) => Number(a.timestep) - Number(b.timestep)
    );
  }, [curves, keys]);

  if (keys.length === 0 || mergedData.length === 0) {
    return (
      <div className="rounded-lg border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 p-6 text-center text-sm text-neutral-500 dark:text-neutral-400">
        No learning curve data available.
      </div>
    );
  }

  return (
    <div className="rounded-lg border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 p-4 sm:p-6 space-y-3">
      <div>
        <h3 className="text-base font-semibold text-neutral-900 dark:text-neutral-100">
          Learning Curves (Mean ± Std)
        </h3>
        <p className="text-xs text-neutral-500 dark:text-neutral-400">
          Evaluation reward across training timesteps
        </p>
      </div>
      <div className="h-72 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={mergedData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#52525b" opacity={0.2} />
            <XAxis
              dataKey="timestep"
              tick={{ fontSize: 11 }}
              tickFormatter={(v) => `${Math.round(Number(v) / 1000)}k`}
            />
            <YAxis domain={[-6000, 0]} allowDataOverflow tick={{ fontSize: 11 }} width={56} />
            <Tooltip
              contentStyle={{
                fontSize: "12px",
                borderRadius: "8px",
                border: "1px solid #e4e4e7",
              }}
              formatter={(value, name) => {
                if (Array.isArray(value)) {
                  return [`${formatNum(Number(value[0]), 1)} to ${formatNum(Number(value[1]), 1)}`, String(name)];
                }
                return [formatNum(Number(value), 1), String(name)];
              }}
            />
            <Legend wrapperStyle={{ fontSize: "12px" }} />
            {keys.map((key) => {
              const style = getPolicyStyle(key);
              return (
                <Area
                  key={`${key}_band`}
                  type="monotone"
                  dataKey={`${key}_band`}
                  stroke="none"
                  fill={style.color}
                  fillOpacity={0.12}
                  legendType="none"
                  name={`${style.label} ± std`}
                />
              );
            })}
            {keys.map((key) => {
              const style = getPolicyStyle(key);
              return (
                <Line
                  key={`${key}_mean`}
                  type="monotone"
                  dataKey={`${key}_mean`}
                  stroke={style.color}
                  strokeWidth={2}
                  strokeDasharray={style.dashed ? "5 5" : undefined}
                  dot={false}
                  name={style.label}
                />
              );
            })}
          </ComposedChart>
        </ResponsiveContainer>
      </div>
      <p className="mt-2 text-xs text-neutral-500 dark:text-neutral-400">
        y-axis clipped; early DQN values go lower.
      </p>
    </div>
  );
}
