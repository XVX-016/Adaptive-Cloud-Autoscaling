"use client";

import * as React from "react";
import {
  ResponsiveContainer,
  ScatterChart,
  Scatter,
  BarChart,
  Bar,
  Cell,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
} from "recharts";
import { ResultRow, getPolicyStyle, formatNum } from "@/lib/types";

interface ParetoAndActionsChartsProps {
  rows: ResultRow[];
  mode?: string;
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

  const scatterData = React.useMemo(() => {
    return policies
      .map((policy) => {
        const cost = modeRows.find((r) => r.policy === policy && r.metric === "avg_cost");
        const sla = modeRows.find((r) => r.policy === policy && r.metric === "sla_violation_pct");
        if (!cost || !sla) return null;
        return {
          policy,
          cost: cost.mean,
          sla: sla.mean,
          color: getPolicyStyle(policy).color,
        };
      })
      .filter((x): x is NonNullable<typeof x> => x !== null);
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
          actions: actions.mean,
          color: getPolicyStyle(policy).color,
        };
      })
      .filter((x): x is NonNullable<typeof x> => x !== null);
  }, [policies, modeRows]);

  if (scatterData.length === 0 && actionsData.length === 0) {
    return null;
  }

  return (
    <div className="grid gap-6 lg:grid-cols-2">
      <div className="rounded-lg border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 p-4 sm:p-6 space-y-3">
        <div>
          <h3 className="text-base font-semibold text-neutral-900 dark:text-neutral-100">
            Cost vs. SLA Violation ({mode})
          </h3>
          <p className="text-xs text-neutral-500 dark:text-neutral-400">
            Lower-left is better; dashed line marks 5% SLA target
          </p>
        </div>
        <div className="h-64 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <ScatterChart margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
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
              <Tooltip
                cursor={{ strokeDasharray: "3 3" }}
                formatter={(value, name) => [formatNum(Number(value), 2), String(name)]}
              />
              <Scatter data={scatterData} name="Policies">
                {scatterData.map((entry) => (
                  <Cell key={entry.policy} fill={entry.color} />
                ))}
              </Scatter>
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
        <div className="h-64 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={actionsData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#52525b" opacity={0.2} />
              <XAxis dataKey="policy" tick={{ fontSize: 11 }} />
              <YAxis tick={{ fontSize: 11 }} width={44} />
              <Tooltip formatter={(value) => [formatNum(Number(value), 1), "Scaling Actions"]} />
              <Bar dataKey="actions" radius={[4, 4, 0, 0]}>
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
