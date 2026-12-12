"use client";

import * as React from "react";
import Link from "next/link";
import { Download, Terminal, FileText, ClipboardList } from "lucide-react";
import { ResultRow, CurvesData, SpikeRow, formatNum } from "@/lib/types";
import { ResultsTables } from "@/components/evidence/results-tables";
import { LearningCurvesChart } from "@/components/evidence/learning-curves-chart";
import { ParetoAndActionsCharts } from "@/components/evidence/pareto-and-actions-charts";
import { ReplayRobustnessTable, ReplayModesData } from "@/components/evidence/replay-robustness-table";
import {
  BaselineComparisonTables,
  BaselineComparisonRow,
} from "@/components/evidence/baseline-comparison-tables";

export default function EvidencePage() {
  const [results, setResults] = React.useState<ResultRow[] | null>(null);
  const [curves, setCurves] = React.useState<CurvesData | null>(null);
  const [spikes, setSpikes] = React.useState<SpikeRow[] | null>(null);
  const [replayModes, setReplayModes] = React.useState<ReplayModesData | null>(null);
  const [comparison, setComparison] = React.useState<BaselineComparisonRow[] | null>(null);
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
      fetch("/data/spikes.json").then((r) => {
        if (!r.ok) throw new Error("Failed to load spikes.json");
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
    ])
      .then(([resData, curData, spkData, replayData, compData]) => {
        if (!active) return;
        setResults(resData);
        setCurves(curData);
        setSpikes(spkData);
        setReplayModes(replayData);
        setComparison(compData);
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
            Quantitative evaluation across train, unseen, ablation, and stable modes.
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
          <a
            href="/data/spikes.json"
            download="spikes.json"
            className="inline-flex items-center gap-1.5 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 px-3 py-1.5 text-xs font-medium text-neutral-700 dark:text-neutral-300 hover:bg-neutral-100 dark:hover:bg-neutral-800 transition-colors"
          >
            <Download className="h-3.5 w-3.5" />
            spikes.json
          </a>
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-red-200 dark:border-red-900 bg-red-50 dark:bg-red-950/30 p-4 text-sm text-red-700 dark:text-red-300">
          {error}
        </div>
      )}

      {!error && (results === null || curves === null || spikes === null) && (
        <div className="space-y-4">
          <div className="h-64 animate-pulse rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-100 dark:bg-neutral-900" />
          <div className="h-64 animate-pulse rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-100 dark:bg-neutral-900" />
        </div>
      )}

      {results && <ResultsTables rows={results} />}

      {comparison && <BaselineComparisonTables rows={comparison} />}

      {curves && <LearningCurvesChart curves={curves} />}

      {results && <ParetoAndActionsCharts rows={results} mode="train" />}

      {replayModes && <ReplayRobustnessTable data={replayModes} />}

      {spikes && (
        <div className="rounded-lg border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 p-4 sm:p-6 space-y-4">
          <div>
            <h3 className="text-base font-semibold text-neutral-900 dark:text-neutral-100">
              Spike Adaptation Metrics
            </h3>
            <p className="text-xs text-neutral-500 dark:text-neutral-400">
              Note: detected spike windows overlap across episodes.
            </p>
          </div>
          {spikes.length === 0 ? (
            <p className="text-sm text-neutral-500 dark:text-neutral-400">
              No spike metrics available.
            </p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-neutral-200 dark:border-neutral-800 text-neutral-500 dark:text-neutral-400">
                    <th className="py-2 pr-4 font-medium">Mode</th>
                    <th className="py-2 px-3 font-medium">Policy</th>
                    <th className="py-2 px-3 font-medium">Spike Windows</th>
                    <th className="py-2 px-3 font-medium">Peak Latency (mean ± std)</th>
                    <th className="py-2 pl-3 font-medium">SLA Steps (mean ± std)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-neutral-100 dark:divide-neutral-800/60">
                  {spikes.map((s) => (
                    <tr key={`${s.mode}-${s.policy}`}>
                      <td className="py-2.5 pr-4 capitalize text-neutral-700 dark:text-neutral-300">
                        {s.mode}
                      </td>
                      <td className="py-2.5 px-3 font-medium text-neutral-900 dark:text-neutral-100">
                        {s.policy}
                      </td>
                      <td className="py-2.5 px-3 tabular-nums text-neutral-700 dark:text-neutral-300">
                        {s.n_spikes}
                      </td>
                      <td className="py-2.5 px-3 tabular-nums text-neutral-700 dark:text-neutral-300">
                        {formatNum(s.peak_latency_mean, 2)} ± {formatNum(s.peak_latency_std, 2)}
                      </td>
                      <td className="py-2.5 pl-3 tabular-nums text-neutral-700 dark:text-neutral-300">
                        {formatNum(s.sla_steps_mean, 2)} ± {formatNum(s.sla_steps_std, 2)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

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
            <li>5 training seeds for main runs; 3 seeds for ablation runs.</li>
          </ul>
        </div>

        <div className="rounded-lg border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 p-4 sm:p-6 space-y-3">
          <div className="flex items-center gap-2 text-base font-semibold text-neutral-900 dark:text-neutral-100">
            <Terminal className="h-4 w-4 text-indigo-600 dark:text-indigo-400" />
            <h3>Reproduce</h3>
          </div>
          <pre className="overflow-x-auto rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-950 p-3 text-xs text-neutral-800 dark:text-neutral-200">
{`python scripts/train.py --config configs/config.yaml
python scripts/evaluate.py --config configs/config.yaml
python scripts/export_web_data.py`}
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
              <tr>
                <td className="py-2.5 pr-4 font-medium text-neutral-900 dark:text-neutral-100">Problem Definition</td>
                <td className="py-2.5 pr-4">
                  <Link href="/" className="text-indigo-600 dark:text-indigo-400 hover:underline">
                    Overview (/)
                  </Link>
                </td>
                <td className="py-2.5 font-mono text-xs text-neutral-600 dark:text-neutral-400">
                  src/env/autoscale_env.py
                </td>
              </tr>
              <tr>
                <td className="py-2.5 pr-4 font-medium text-neutral-900 dark:text-neutral-100">Novelty</td>
                <td className="py-2.5 pr-4">
                  <Link href="/simulator" className="text-indigo-600 dark:text-indigo-400 hover:underline">
                    Simulator (/simulator)
                  </Link>
                </td>
                <td className="py-2.5 font-mono text-xs text-neutral-600 dark:text-neutral-400">
                  configs/config.yaml
                </td>
              </tr>
              <tr>
                <td className="py-2.5 pr-4 font-medium text-neutral-900 dark:text-neutral-100">Method</td>
                <td className="py-2.5 pr-4">
                  <Link href="/simulator" className="text-indigo-600 dark:text-indigo-400 hover:underline">
                    Simulator (/simulator)
                  </Link>
                </td>
                <td className="py-2.5 font-mono text-xs text-neutral-600 dark:text-neutral-400">
                  src/agents/
                </td>
              </tr>
              <tr>
                <td className="py-2.5 pr-4 font-medium text-neutral-900 dark:text-neutral-100">Experiments</td>
                <td className="py-2.5 pr-4">
                  <Link href="/evidence" className="text-indigo-600 dark:text-indigo-400 hover:underline">
                    Evidence (/evidence)
                  </Link>
                </td>
                <td className="py-2.5 font-mono text-xs text-neutral-600 dark:text-neutral-400">
                  scripts/evaluate.py
                </td>
              </tr>
              <tr>
                <td className="py-2.5 pr-4 font-medium text-neutral-900 dark:text-neutral-100">Reproducibility</td>
                <td className="py-2.5 pr-4">
                  <Link href="/evidence" className="text-indigo-600 dark:text-indigo-400 hover:underline">
                    Evidence (/evidence)
                  </Link>
                </td>
                <td className="py-2.5 font-mono text-xs text-neutral-600 dark:text-neutral-400">
                  scripts/train.py
                </td>
              </tr>
              <tr>
                <td className="py-2.5 pr-4 font-medium text-neutral-900 dark:text-neutral-100">Limitations</td>
                <td className="py-2.5 pr-4">
                  <Link href="/limitations" className="text-indigo-600 dark:text-indigo-400 hover:underline">
                    Limitations (/limitations)
                  </Link>
                  {" · "}
                  <Link href="/replay" className="text-indigo-600 dark:text-indigo-400 hover:underline">
                    Replay (/replay)
                  </Link>
                </td>
                <td className="py-2.5 font-mono text-xs text-neutral-600 dark:text-neutral-400">
                  backend/app/main.py
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
