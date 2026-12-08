"use client";

import * as React from "react";
import Link from "next/link";
import { ArrowRight, Activity, DollarSign, ShieldCheck, Sliders } from "lucide-react";
import { ResultRow, formatNum } from "@/lib/types";

interface StatCardProps {
  title: string;
  ppoValue: string;
  thresholdValue: string;
  deltaText: string;
  icon: React.ReactNode;
}

function StatCard({ title, ppoValue, thresholdValue, deltaText, icon }: StatCardProps) {
  const isMissing = (v: string) => v === "n/a";
  return (
    <div className="rounded-lg border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 p-4 flex flex-col gap-2">
      <div className="flex items-center justify-between text-xs font-medium text-neutral-500 dark:text-neutral-400">
        <span>{title}</span>
        <span className="text-indigo-600 dark:text-indigo-400">{icon}</span>
      </div>
      <div
        className="text-2xl font-semibold tracking-tight text-neutral-900 dark:text-neutral-100"
        title={isMissing(ppoValue) ? "Metric not available in results.json" : undefined}
      >
        {ppoValue}
      </div>
      <div className="flex items-center justify-between text-xs text-neutral-500 dark:text-neutral-400">
        <span title={isMissing(thresholdValue) ? "Metric not available in results.json" : undefined}>
          Threshold: {thresholdValue}
        </span>
        <span
          className="font-medium text-indigo-600 dark:text-indigo-400"
          title={isMissing(deltaText) ? "Delta unavailable" : undefined}
        >
          {deltaText}
        </span>
      </div>
    </div>
  );
}

export default function HomePage() {
  const [rows, setRows] = React.useState<ResultRow[] | null>(null);
  const [error, setError] = React.useState<string | null>(null);

  React.useEffect(() => {
    let active = true;
    fetch("/data/results.json")
      .then((res) => {
        if (!res.ok) throw new Error(`Failed to load results (${res.status})`);
        return res.json();
      })
      .then((data: ResultRow[]) => {
        if (active) setRows(data);
      })
      .catch((err: unknown) => {
        if (active) setError(err instanceof Error ? err.message : "Failed to load data");
      });
    return () => {
      active = false;
    };
  }, []);

  const getMetric = (policy: string, metric: string): ResultRow | undefined =>
    rows?.find((r) => r.mode === "train" && r.policy === policy && r.metric === metric);

  const metricsConfig = [
    { key: "avg_cost", title: "Avg Cost", decimals: 2, icon: <DollarSign className="h-4 w-4" /> },
    { key: "sla_violation_pct", title: "SLA Violation %", decimals: 2, icon: <ShieldCheck className="h-4 w-4" /> },
    { key: "scaling_actions", title: "Scaling Actions", decimals: 1, icon: <Sliders className="h-4 w-4" /> },
    { key: "reward_excl_scale", title: "Reward (excl. scale)", decimals: 1, icon: <Activity className="h-4 w-4" /> },
  ];

  return (
    <div className="mx-auto max-w-6xl px-4 py-10 sm:px-6 space-y-10">
      <section className="grid gap-8 lg:grid-cols-12 lg:items-center">
        <div className="lg:col-span-6 space-y-6">
          <div className="inline-flex items-center rounded-lg border border-indigo-200 dark:border-indigo-900 bg-indigo-50 dark:bg-indigo-950/50 px-3 py-1 text-xs font-medium text-indigo-700 dark:text-indigo-300">
            Safe Multi-Objective RL
          </div>
          <h1 className="text-3xl font-semibold tracking-tight text-neutral-900 dark:text-neutral-100 sm:text-4xl">
            Adaptive Cloud Autoscaling
          </h1>
          <p className="text-base leading-relaxed text-neutral-600 dark:text-neutral-400">
            Training reinforcement learning agents to minimize cloud compute cost while
            satisfying latency SLA constraints and avoiding erratic scaling oscillations.
          </p>
          <div className="flex flex-wrap gap-3">
            <Link
              href="/simulator"
              className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2.5 text-sm font-medium text-white hover:bg-indigo-700 transition-colors"
            >
              Open Simulator
              <ArrowRight className="h-4 w-4" />
            </Link>
            <Link
              href="/evidence"
              className="inline-flex items-center gap-2 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 px-4 py-2.5 text-sm font-medium text-neutral-900 dark:text-neutral-100 hover:bg-neutral-100 dark:hover:bg-neutral-800 transition-colors"
            >
              View Evidence
            </Link>
          </div>
        </div>

        <div className="lg:col-span-6">
          <div className="overflow-hidden rounded-lg border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 p-2">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src="/plots/comparison_bars.png"
              alt="Policy comparison across cost, SLA violation, and scaling actions"
              className="w-full h-auto rounded"
            />
          </div>
        </div>
      </section>

      <section className="space-y-4">
        <div className="flex items-center justify-between">
          <h2 className="text-lg font-semibold text-neutral-900 dark:text-neutral-100">
            PPO (stable) vs. Tuned Threshold
          </h2>
          <span className="text-xs text-neutral-500 dark:text-neutral-400">
            Train workload · computed from results.json
          </span>
        </div>

        {error ? (
          <div className="rounded-lg border border-red-200 dark:border-red-900 bg-red-50 dark:bg-red-950/30 p-4 text-sm text-red-700 dark:text-red-300">
            {error}
          </div>
        ) : rows === null ? (
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {[0, 1, 2, 3].map((i) => (
              <div
                key={i}
                className="h-28 animate-pulse rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-100 dark:bg-neutral-900"
              />
            ))}
          </div>
        ) : rows.length === 0 ? (
          <div className="rounded-lg border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 p-6 text-center text-sm text-neutral-500 dark:text-neutral-400">
            No evaluation metrics found in results.json.
          </div>
        ) : (
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {metricsConfig.map((m) => {
              const ppo = getMetric("PPO", m.key);
              const thr = getMetric("Threshold", m.key);
              const ppoVal = ppo ? formatNum(ppo.mean, m.decimals) : "n/a";
              const thrVal = thr ? formatNum(thr.mean, m.decimals) : "n/a";
              const diff =
                ppo && thr ? ppo.mean - thr.mean : Number.NaN;
              const deltaText = Number.isFinite(diff)
                ? `${diff >= 0 ? "+" : ""}${formatNum(diff, m.decimals)}`
                : "n/a";

              return (
                <StatCard
                  key={m.key}
                  title={m.title}
                  ppoValue={ppoVal}
                  thresholdValue={thrVal}
                  deltaText={deltaText}
                  icon={m.icon}
                />
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
}
