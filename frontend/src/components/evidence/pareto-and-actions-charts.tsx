"use client";

import * as React from "react";
import {
  ResponsiveContainer,
  ScatterChart,
  Scatter,
  BarChart,
  Bar,
  Cell,
  LabelList,
  Legend,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
} from "recharts";
import { ResultRow, getPolicyStyle, formatNum, policyLabel } from "@/lib/types";

interface ParetoAndActionsChartsProps {
  rows: ResultRow[];
  mode?: string;
}

interface ScatterPoint {
  policy: string;
  label: string;
  cost: number;
  sla: number;
  color: string;
}

interface ScatterTooltipProps {
  active?: boolean;
  payload?: ReadonlyArray<{ payload?: ScatterPoint }>;
}

function ScatterTooltip({ active, payload }: ScatterTooltipProps) {
  const point = payload?.[0]?.payload;
  if (!active || !point) return null;
  return (
    <div className="rounded-md border border-neutral-200 dark:border-neutral-700 bg-white dark:bg-neutral-900 px-3 py-2 text-xs shadow-sm">
      <div className="font-medium text-neutral-900 dark:text-neutral-100">
        {point.label}
      </div>
      <div className="font-mono tabular-nums text-neutral-600 dark:text-neutral-400">
        Avg cost: {formatNum(point.cost, 2)}
      </div>
      <div className="font-mono tabular-nums text-neutral-600 dark:text-neutral-400">
        SLA: {formatNum(point.sla, 2)}%
      </div>
    </div>
  );
}

export function ParetoAndActionsCharts({ rows, mode = "train" }: ParetoAndActionsChartsProps) {
  const modeRows = React.useMemo(
    () => rows.filter((r) => r.mode === mode),
    [rows, mode]
  );

  const policies = React.useMemo(
    () => Array.from(new Set(modeRows.map((r) => r.policy))),
    [modeRows]
  );

  const scatterData = React.useMemo<ScatterPoint[]>(() => {
    return policies
      .map((policy) => {
        const cost = modeRows.find((r) => r.policy === policy && r.metric === "avg_cost");
        const sla = modeRows.find((r) => r.policy === policy && r.metric === "sla_violation_pct");
        if (!cost || !sla) return null;
        return {
          policy,
          label: policyLabel(policy),
          cost: cost.mean,
          sla: sla.mean,
          color: getPolicyStyle(policy).color,
        };
      })
      .filter((x): x is ScatterPoint => x !== null);
  }, [policies, modeRows]);

  const actionsData = React.useMemo(() => {
    return policies
      .map((policy) => {
        const actions = modeRows.find(
          (r) => r.policy === policy && r.metric === "scaling_actions"
        );
        if (!actions) return null;
        return {
          policy,
          label: policyLabel(policy),
          actions: actions.mean,
          color: getPolicyStyle(policy).color,
        };
      })
      .filter((x): x is NonNullable<typeof x> => x !== null);
  }, [policies, modeRows]);

  if (scatterData.length === 0 && actionsData.length === 0) {
    return null;
  }

  const actionsHeight = Math.max(260, actionsData.length * 28);

  return (
    <div className="grid gap-6 lg:grid-cols-2">
      <div className="rounded-lg border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 p-4 sm:p-6 space-y-3">
        <div>
          <h3 className="text-base font-semibold text-neutral-900 dark:text-neutral-100">
            Cost vs. SLA Violation ({mode})
          </h3>
          <p className="text-xs text-neutral-500 dark:text-neutral-400">
            Lower-left is better; dashed line marks the 5% SLA target
          </p>
        </div>
        <div className="h-80 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <ScatterChart margin={{ top: 16, right: 24, left: 0, bottom: 8 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#52525b" opacity={0.2} />
              <XAxis
                type="number"
                dataKey="cost"
                name="Avg Cost"
                tick={{ fontSize: 11 }}
              />
              <YAxis
                type="number"
                dataKey="sla"
                name="SLA %"
                tick={{ fontSize: 11 }}
                width={44}
              />
              <ReferenceLine y={5} stroke="#ef4444" strokeDasharray="4 4" />
              <Tooltip content={(props) => <ScatterTooltip {...(props as ScatterTooltipProps)} />} />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              {scatterData.map((point) => (
                <Scatter
                  key={point.policy}
                  name={point.label}
                  data={[point]}
                  fill={point.color}
                >
                  <LabelList
                    dataKey="label"
                    position="top"
                    fontSize={9}
                    fill="#71717a"
                  />
                </Scatter>
              ))}
            </ScatterChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="rounded-lg border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 p-4 sm:p-6 space-y-3">
        <div>
          <h3 className="text-base font-semibold text-neutral-900 dark:text-neutral-100">
            Scaling Actions ({mode})
          </h3>
          <p className="text-xs text-neutral-500 dark:text-neutral-400">
            Mean scaling actions per episode
          </p>
        </div>
        <div className="w-full" style={{ height: actionsHeight }}>
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={actionsData}
              layout="vertical"
              margin={{ top: 8, right: 24, left: 8, bottom: 8 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#52525b" opacity={0.2} />
              <XAxis type="number" tick={{ fontSize: 11 }} />
              <YAxis
                type="category"
                dataKey="label"
                width={150}
                interval={0}
                tick={{ fontSize: 10 }}
              />
              <Tooltip
                formatter={(value) => [formatNum(Number(value), 1), "Scaling Actions"]}
              />
              <Bar dataKey="actions" radius={[0, 4, 4, 0]}>
                {actionsData.map((entry) => (
                  <Cell key={entry.policy} fill={entry.color} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}
