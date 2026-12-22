"use client";

import * as React from "react";
import Link from "next/link";
import { Download, Terminal, FileText, ClipboardList } from "lucide-react";
import { ResultRow, CurvesData } from "@/lib/types";
import { ResultsTables } from "@/components/evidence/results-tables";
import { LearningCurvesChart } from "@/components/evidence/learning-curves-chart";
import { ParetoAndActionsCharts } from "@/components/evidence/pareto-and-actions-charts";
import { ReplayRobustnessTable, ReplayModesData } from "@/components/evidence/replay-robustness-table";
import {
  BaselineComparisonTables,
  BaselineComparisonRow,
} from "@/components/evidence/baseline-comparison-tables";
import {
  RobustGeneralisation,
  RobustRow,
} from "@/components/evidence/robust-generalisation";

interface RubricRow {
  criterion: string;
  view: { label: string; href?: string }[];
  repoPath: string;
}

const RUBRIC_ROWS: RubricRow[] = [
  {
    criterion: "Problem Definition",
    view: [{ label: "Home (/)", href: "/" }],
    repoPath: "src/env/autoscale_env.py",
  },
  {
    criterion: "Novelty",
    view: [
      { label: "Evidence (/evidence)", href: "/evidence" },
      { label: "Safety ablation" },
      { label: "Stability penalty" },
      { label: "Baseline comparison" },
    ],
    repoPath: "configs/config.yaml",
  },
  {
    criterion: "Method",
    view: [
      { label: "README Methods" },
      { label: "src/agents/" },
    ],
    repoPath: "src/agents/",
  },
  {
    criterion: "Experiments",
    view: [{ label: "Evidence (/evidence)", href: "/evidence" }],
    repoPath: "src/eval/",
  },
  {
    criterion: "Reproducibility",
    view: [{ label: "README Reproduce" }],
    repoPath: "tests/",
  },
  {
    criterion: "Limitations",
    view: [
      { label: "Limitations (/limitations)", href: "/limitations" },
      { label: "README Limitations" },
    ],
    repoPath: "README.md",
  },
];

export default function EvidencePage() {
  const [results, setResults] = React.useState<ResultRow[] | null>(null);
  const [curves, setCurves] = React.useState<CurvesData | null>(null);
  const [replayModes, setReplayModes] = React.useState<ReplayModesData | null>(null);
  const [comparison, setComparison] = React.useState<BaselineComparisonRow[] | null>(null);
  const [robust, setRobust] = React.useState<RobustRow[] | null>(null);
  const [error, setError] = React.useState<string | null>(null);

  React.useEffect(() => {
    let active = true;
    Promise.all([
      fetch("/data/results.json").then((r) => {
        if (!r.ok) throw new Error("Failed to load results.json");
        return r.json();
      }),
      fetch("/data/curves.json").then((r) => {
        if (!r.ok) throw new Error("Failed to load curves.json");
        return r.json();
      }),
      fetch("/data/replay_modes.json").then((r) => {
        if (!r.ok) throw new Error("Failed to load replay_modes.json");
        return r.json();
      }),
      fetch("/data/baseline_comparison.json").then((r) => {
        if (!r.ok) throw new Error("Failed to load baseline_comparison.json");
        return r.json();
      }),
      fetch("/data/robust.json").then((r) => {
        if (!r.ok) throw new Error("Failed to load robust.json");
        return r.json();
      }),
    ])
      .then(([resData, curData, replayData, compData, robustData]) => {
        if (!active) return;
        setResults(resData);
        setCurves(curData);
        setReplayModes(replayData);
        setComparison(compData);
        setRobust(robustData);
      })
      .catch((err: unknown) => {
        if (active) setError(err instanceof Error ? err.message : "Failed to load evidence data");
      });

    return () => {
      active = false;
    };
  }, []);

  return (
    <div className="mx-auto max-w-6xl px-4 py-10 sm:px-6 space-y-8">
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div className="space-y-2">
          <h1 className="text-4xl font-semibold tracking-tight text-neutral-900 dark:text-neutral-100">
            Evidence
          </h1>
          <p className="text-base leading-[1.6] text-neutral-600 dark:text-neutral-400">
            These tables use training seeds 0–4.{" "}
            <a
              className="underline underline-offset-4"
              href="https://github.com/XVX-016/Adaptive-Cloud-Autoscaling/blob/main/docs/report_tables.md#table-8-ten-training-seeds"
            >
              Table 8 in the report
            </a>{" "}
            extends selected PPO and DQN comparisons to ten training seeds (0–9).
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          <a
            href="/data/results.json"
            download="results.json"
            className="inline-flex items-center gap-1.5 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 px-3 py-1.5 text-xs font-medium text-neutral-700 dark:text-neutral-300 hover:bg-neutral-100 dark:hover:bg-neutral-800 transition-colors"
          >
            <Download className="h-3.5 w-3.5" />
            results.json
          </a>
          <a
            href="/data/curves.json"
            download="curves.json"
            className="inline-flex items-center gap-1.5 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 px-3 py-1.5 text-xs font-medium text-neutral-700 dark:text-neutral-300 hover:bg-neutral-100 dark:hover:bg-neutral-800 transition-colors"
          >
            <Download className="h-3.5 w-3.5" />
            curves.json
          </a>
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-red-200 dark:border-red-900 bg-red-50 dark:bg-red-950/30 p-4 text-sm text-red-700 dark:text-red-300">
          {error}
        </div>
      )}

      {!error && (results === null || curves === null) && (
        <div className="space-y-4">
          <div className="h-64 animate-pulse rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-100 dark:bg-neutral-900" />
          <div className="h-64 animate-pulse rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-100 dark:bg-neutral-900" />
        </div>
      )}

      {results && <ResultsTables rows={results} />}

      {comparison && <BaselineComparisonTables rows={comparison} />}

      {robust && <RobustGeneralisation rows={robust} />}

      {curves && <LearningCurvesChart curves={curves} />}

      {results && <ParetoAndActionsCharts rows={results} mode="train" />}

      {replayModes && <ReplayRobustnessTable data={replayModes} />}

      <div className="grid gap-6 lg:grid-cols-2">
        <div className="rounded-lg border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 p-4 sm:p-6 space-y-3">
          <div className="flex items-center gap-2 text-base font-semibold text-neutral-900 dark:text-neutral-100">
            <FileText className="h-4 w-4 text-indigo-600 dark:text-indigo-400" />
            <h3>Evaluation Protocol</h3>
          </div>
          <ul className="space-y-2 text-sm text-neutral-600 dark:text-neutral-400 list-disc pl-5">
            <li>Fixed random seeds across NumPy, PyTorch, and Gymnasium environments.</li>
            <li>Fresh evaluation seeds separated from training seeds.</li>
            <li>Raw-unit rewards reported alongside SLA violation and scaling counts.</li>
            <li>Five training seeds for the main and ablation results shown here.</li>
          </ul>
        </div>

        <div className="rounded-lg border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 p-4 sm:p-6 space-y-3">
          <div className="flex items-center gap-2 text-base font-semibold text-neutral-900 dark:text-neutral-100">
            <Terminal className="h-4 w-4 text-indigo-600 dark:text-indigo-400" />
            <h3>Reproduce</h3>
          </div>
          <pre className="overflow-x-auto rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-950 p-3 text-xs text-neutral-800 dark:text-neutral-200">
{`# Train every agent (DQN, PPO, stable variants)
python -m src.agents.train_all

# Evaluate and write results tables
python -m src.eval.run_all_eval

# Export models and dashboard data
python scripts/export_artifacts.py

# Tests (root + backend)
python -m pytest tests backend/tests

# Frontend build
cd frontend && npm install && npm run build`}
          </pre>
        </div>
      </div>

      {/* Rubric Map */}
      <div className="rounded-lg border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 p-4 sm:p-6 space-y-4">
        <div className="flex items-center gap-2 text-base font-semibold text-neutral-900 dark:text-neutral-100">
          <ClipboardList className="h-4 w-4 text-indigo-600 dark:text-indigo-400" />
          <h3>Rubric Map</h3>
        </div>
        <p className="text-xs text-neutral-600 dark:text-neutral-400">
          Quick index mapping typical evaluation criteria to the corresponding pages and repository files.
        </p>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm border-collapse">
            <thead>
              <tr className="border-b border-neutral-200 dark:border-neutral-800 text-xs text-neutral-500 dark:text-neutral-400">
                <th className="py-2 pr-4 font-medium">Criterion</th>
                <th className="py-2 pr-4 font-medium">Where to View (App)</th>
                <th className="py-2 font-medium">Repository File</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-neutral-100 dark:divide-neutral-800/60 text-xs sm:text-sm">
              {RUBRIC_ROWS.map((row) => (
                <tr key={row.criterion}>
                  <td className="py-2.5 pr-4 font-medium text-neutral-900 dark:text-neutral-100">
                    {row.criterion}
                  </td>
                  <td className="py-2.5 pr-4 space-x-1">
                    {row.view.map((item, idx) => (
                      <React.Fragment key={item.label}>
                        {idx > 0 && <span className="text-neutral-400">·</span>}
                        {item.href ? (
                          <Link
                            href={item.href}
                            className="text-indigo-600 dark:text-indigo-400 hover:underline"
                          >
                            {item.label}
                          </Link>
                        ) : (
                          <span className="text-neutral-600 dark:text-neutral-400">
                            {item.label}
                          </span>
                        )}
                      </React.Fragment>
                    ))}
                  </td>
                  <td className="py-2.5 font-mono text-xs text-neutral-600 dark:text-neutral-400">
                    {row.repoPath}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
