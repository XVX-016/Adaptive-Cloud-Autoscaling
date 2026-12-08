"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  AlertTriangle,
  FileSpreadsheet,
  Info,
  Loader2,
  Pause,
  Play,
  RotateCcw,
  Upload,
} from "lucide-react";
import {
  fetchMeta,
  MetaResponse,
  PolicyRollout,
  runReplay,
} from "@/lib/api";
import { formatNum, getPolicyStyle } from "@/lib/types";
import {
  DEFAULT_RESAMPLE_STEPS,
  parseAndValidateTraceCsv,
  ParsedTrace,
} from "@/lib/trace-parser";
import { SimulatorCharts } from "@/components/simulator/simulator-charts";
import { CostEstimatorCard } from "@/components/replay/cost-estimator-card";

const DEFAULT_POLICIES = ["threshold", "dqn", "ppo"];
const SPEED_OPTIONS = [1, 2, 4, 8];

const PRESET_TRACES = [
  {
    id: "azure_functions_2019_d01",
    label: "Azure Functions 2019, day 1 (real trace)",
    path: "/traces/azure_functions_2019_d01.csv",
    note: "Per-minute total invocations across a sample of Azure Functions apps, July 2019. Source: Azure Public Dataset, CC-BY. Shahrad et al., 'Serverless in the Wild', USENIX ATC 2020.",
  },
  {
    id: "synthetic_sample",
    label: "Synthetic Sample (synthetic traffic, 60 rows, diurnal + burst)",
    path: "/traces/synthetic_sample.csv",
    note: null as string | null,
  },
];

export default function ReplayPage() {
  const [meta, setMeta] = useState<MetaResponse | null>(null);
  const [metaLoading, setMetaLoading] = useState(true);
  const [selectedPolicies, setSelectedPolicies] =
    useState<string[]>(DEFAULT_POLICIES);

  const [sourceMode, setSourceMode] = useState<"preset" | "upload">("preset");
  const [selectedPreset, setSelectedPreset] = useState<string>(
    PRESET_TRACES[0].path
  );
  const [uploadedFileName, setUploadedFileName] = useState<string | null>(null);
  const [parsedTrace, setParsedTrace] = useState<ParsedTrace | null>(null);
  const [traceError, setTraceError] = useState<string | null>(null);

  const [results, setResults] = useState<Record<string, PolicyRollout> | null>(
    null
  );
  const [runPolicies, setRunPolicies] = useState<string[]>([]);
  const [running, setRunning] = useState(false);
  const [wakingUp, setWakingUp] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Scrubber & playback state
  const [currentStep, setCurrentStep] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [speed, setSpeed] = useState(2);

  const totalSteps = useMemo(() => {
    if (!results || runPolicies.length === 0) return 0;
    const first = results[runPolicies[0]];
    return first ? first.load.length : 0;
  }, [results, runPolicies]);

  // Load /api/meta on mount
  useEffect(() => {
    let cancelled = false;
    setMetaLoading(true);
    fetchMeta({
      onColdStart: () => {
        if (!cancelled) setWakingUp(true);
      },
    })
      .then((data) => {
        if (cancelled) return;
        setMeta(data);
        setWakingUp(false);
        setMetaLoading(false);
        setSelectedPolicies((prev) => {
          const valid = prev.filter((p) => data.policies.includes(p));
          return valid.length > 0
            ? valid
            : data.policies.filter((p) => DEFAULT_POLICIES.includes(p));
        });
      })
      .catch((err) => {
        if (cancelled) return;
        setWakingUp(false);
        setMetaLoading(false);
        setError(
          err instanceof Error ? err.message : "Failed to load metadata."
        );
      });
    return () => {
      cancelled = true;
    };
  }, []);

  // Load preset trace when selected
  useEffect(() => {
    if (sourceMode !== "preset" || !selectedPreset) return;
    let cancelled = false;
    setTraceError(null);
    fetch(selectedPreset)
      .then((res) => {
        if (!res.ok) {
          throw new Error(`Failed to load preset trace (${res.status}).`);
        }
        return res.text();
      })
      .then((text) => {
        if (cancelled) return;
        const parsed = parseAndValidateTraceCsv(text, DEFAULT_RESAMPLE_STEPS);
        setParsedTrace(parsed);
      })
      .catch((err) => {
        if (cancelled) return;
        setParsedTrace(null);
        setTraceError(
          err instanceof Error ? err.message : "Failed to parse preset trace."
        );
      });
    return () => {
      cancelled = true;
    };
  }, [sourceMode, selectedPreset]);

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setSourceMode("upload");
    setUploadedFileName(file.name);
    setTraceError(null);

    const reader = new FileReader();
    reader.onload = () => {
      try {
        const text = String(reader.result ?? "");
        const parsed = parseAndValidateTraceCsv(text, DEFAULT_RESAMPLE_STEPS);
        setParsedTrace(parsed);
      } catch (err) {
        setParsedTrace(null);
        setTraceError(
          err instanceof Error ? err.message : "Failed to parse uploaded CSV."
        );
      }
    };
    reader.onerror = () => {
      setParsedTrace(null);
      setTraceError("Failed to read the selected file.");
    };
    reader.readAsText(file);
  };

  const togglePolicy = (policy: string) => {
    setSelectedPolicies((prev) => {
      if (prev.includes(policy)) {
        if (prev.length === 1) return prev;
        return prev.filter((p) => p !== policy);
      }
      return [...prev, policy];
    });
  };

  const handleRunReplay = useCallback(async () => {
    if (!parsedTrace || selectedPolicies.length === 0) return;
    setRunning(true);
    setError(null);
    setWakingUp(false);
    setIsPlaying(false);

    try {
      const res = await runReplay(
        {
          load: parsedTrace.resampled,
          policies: selectedPolicies,
          scale_mode: "percentile",
        },
        {
          onColdStart: () => setWakingUp(true),
        }
      );
      setWakingUp(false);
      setResults(res.results);
      setRunPolicies(selectedPolicies);
      const first = res.results[selectedPolicies[0]];
      const steps = first ? first.load.length : 0;
      setCurrentStep(Math.max(0, steps - 1));
    } catch (err) {
      setWakingUp(false);
      setError(err instanceof Error ? err.message : "Replay failed.");
    } finally {
      setRunning(false);
    }
  }, [parsedTrace, selectedPolicies]);

  // Playback timer
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  useEffect(() => {
    if (!isPlaying || totalSteps === 0) {
      if (timerRef.current) clearInterval(timerRef.current);
      return;
    }
    const intervalMs = Math.max(40, Math.round(250 / speed));
    timerRef.current = setInterval(() => {
      setCurrentStep((prev) => {
        if (prev >= totalSteps - 1) {
          setIsPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, intervalMs);

    return () => {
      if (timerRef.current) clearInterval(timerRef.current);
    };
  }, [isPlaying, speed, totalSteps]);

  const slaThreshold = meta?.env.sla_latency_threshold ?? 0.25;

  return (
    <div className="mx-auto max-w-6xl px-4 py-10 sm:px-6 space-y-6">
      {/* Header */}
      <div className="space-y-1">
        <h1 className="text-2xl font-semibold tracking-tight text-neutral-900 dark:text-neutral-100">
          Trace Replay
        </h1>
        <p className="text-sm text-neutral-600 dark:text-neutral-400">
          Test trained autoscaling policies on external or custom request-rate
          traces.
        </p>
      </div>

      {/* Transfer Warning Banner */}
      <div className="rounded-lg border border-amber-200 dark:border-amber-900/70 bg-amber-50 dark:bg-amber-950/30 p-4 flex items-start gap-3 text-sm text-amber-900 dark:text-amber-200">
        <AlertTriangle className="h-5 w-5 shrink-0 mt-0.5 text-amber-600 dark:text-amber-400" />
        <div className="space-y-1.5">
          <p className="font-medium">
            Agents were trained on synthetic traffic. This replay tests
            transfer. Results may be worse than the benchmark, and are reported
            as they come.
          </p>
          <p className="text-xs text-amber-800 dark:text-amber-300/90 flex items-start gap-1.5">
            <Info className="h-3.5 w-3.5 shrink-0 mt-0.5" />
            <span>
              <strong>Scaling method: percentile mapping.</strong> Raw{" "}
              <code>requests</code> values are resampled to{" "}
              {DEFAULT_RESAMPLE_STEPS} fixed steps and mapped by empirical
              percentile onto the environment&apos;s normalized load range so
              policies observe demand within their trained operating scale.
            </span>
          </p>
        </div>
      </div>

      {/* Controls Card */}
      <div className="rounded-lg border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 p-5 space-y-5">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          {/* Trace Source */}
          <div className="space-y-3">
            <h2 className="text-sm font-semibold text-neutral-900 dark:text-neutral-100">
              1. Select or Upload Trace CSV
            </h2>
            <div className="flex gap-2">
              <button
                type="button"
                onClick={() => setSourceMode("preset")}
                className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium border transition-colors ${
                  sourceMode === "preset"
                    ? "border-indigo-500 bg-indigo-50 dark:bg-indigo-950/40 text-indigo-700 dark:text-indigo-300"
                    : "border-neutral-200 dark:border-neutral-800 text-neutral-700 dark:text-neutral-300 hover:bg-neutral-100 dark:hover:bg-neutral-800"
                }`}
              >
                <FileSpreadsheet className="h-3.5 w-3.5" />
                Preset Trace
              </button>
              <label
                className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium border cursor-pointer transition-colors ${
                  sourceMode === "upload"
                    ? "border-indigo-500 bg-indigo-50 dark:bg-indigo-950/40 text-indigo-700 dark:text-indigo-300"
                    : "border-neutral-200 dark:border-neutral-800 text-neutral-700 dark:text-neutral-300 hover:bg-neutral-100 dark:hover:bg-neutral-800"
                }`}
              >
                <Upload className="h-3.5 w-3.5" />
                Upload CSV
                <input
                  type="file"
                  accept=".csv,text/csv"
                  onChange={handleFileUpload}
                  className="hidden"
                />
              </label>
            </div>

            {sourceMode === "preset" ? (
              <div className="space-y-1.5">
                <select
                  value={selectedPreset}
                  onChange={(e) => setSelectedPreset(e.target.value)}
                  className="w-full rounded-md border border-neutral-300 dark:border-neutral-700 bg-white dark:bg-neutral-950 px-3 py-2 text-sm text-neutral-900 dark:text-neutral-100"
                >
                  {PRESET_TRACES.map((t) => (
                    <option key={t.id} value={t.path}>
                      {t.label}
                    </option>
                  ))}
                </select>
                {PRESET_TRACES.find((p) => p.path === selectedPreset)?.note && (
                  <p className="text-xs text-neutral-500 dark:text-neutral-400">
                    {PRESET_TRACES.find((p) => p.path === selectedPreset)?.note}
                  </p>
                )}
              </div>
            ) : (
              <div className="text-xs text-neutral-600 dark:text-neutral-400">
                {uploadedFileName ? (
                  <span>
                    Selected file: <strong>{uploadedFileName}</strong>
                  </span>
                ) : (
                  <span>
                    Choose a CSV with columns{" "}
                    <code>timestamp,requests</code> (max 5000 rows).
                  </span>
                )}
              </div>
            )}

            {traceError && (
              <div className="rounded-md border border-red-200 dark:border-red-900 bg-red-50 dark:bg-red-950/30 p-3 text-xs text-red-700 dark:text-red-300 flex items-start gap-2">
                <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
                <span>{traceError}</span>
              </div>
            )}

            {parsedTrace && !traceError && (
              <p className="text-xs text-emerald-700 dark:text-emerald-400">
                Validated {parsedTrace.rawRows} rows → resampled to{" "}
                {parsedTrace.resampled.length} fixed steps
                {parsedTrace.minutesPerStep !== null && (
                  <> (1 step = {formatNum(parsedTrace.minutesPerStep, 2)} minutes)</>
                )}
                .
              </p>
            )}
          </div>

          {/* Policy Selection */}
          <div className="space-y-3">
            <h2 className="text-sm font-semibold text-neutral-900 dark:text-neutral-100">
              2. Select Policies
            </h2>
            {metaLoading ? (
              <div className="h-10 animate-pulse rounded bg-neutral-100 dark:bg-neutral-800" />
            ) : (
              <div className="flex flex-wrap gap-2">
                {(meta?.policies ?? DEFAULT_POLICIES).map((policy) => {
                  const active = selectedPolicies.includes(policy);
                  const style = getPolicyStyle(policy);
                  return (
                    <button
                      key={policy}
                      type="button"
                      onClick={() => togglePolicy(policy)}
                      className={`inline-flex items-center gap-2 rounded-md border px-3 py-1.5 text-xs font-medium transition-colors ${
                        active
                          ? "border-indigo-500 bg-indigo-50 dark:bg-indigo-950/40 text-indigo-700 dark:text-indigo-300"
                          : "border-neutral-200 dark:border-neutral-800 text-neutral-600 dark:text-neutral-400 hover:bg-neutral-100 dark:hover:bg-neutral-800"
                      }`}
                    >
                      <span
                        className="h-2 w-2 rounded-full"
                        style={{ backgroundColor: style.color }}
                      />
                      {style.label}
                    </button>
                  );
                })}
              </div>
            )}

            <div className="pt-2">
              <button
                type="button"
                onClick={handleRunReplay}
                disabled={
                  running ||
                  metaLoading ||
                  !parsedTrace ||
                  !!traceError ||
                  selectedPolicies.length === 0
                }
                className="inline-flex items-center gap-2 rounded-md bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-700 disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
              >
                {running ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    Running Replay...
                  </>
                ) : (
                  <>
                    <Play className="h-4 w-4" />
                    Run Replay
                  </>
                )}
              </button>
            </div>
          </div>
        </div>

        {wakingUp && (
          <div className="rounded-md border border-indigo-200 dark:border-indigo-900 bg-indigo-50 dark:bg-indigo-950/30 p-3 text-xs text-indigo-800 dark:text-indigo-200">
            Simulation server is waking up from cold start — retrying
            automatically...
          </div>
        )}

        {error && (
          <div className="rounded-md border border-red-200 dark:border-red-900 bg-red-50 dark:bg-red-950/30 p-3 text-xs text-red-700 dark:text-red-300 flex items-start gap-2">
            <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
            <span>{error}</span>
          </div>
        )}
      </div>

      {/* Results */}
      {results && runPolicies.length > 0 && (
        <div className="space-y-6">
          {/* Playback Scrubber */}
          <div className="rounded-lg border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 p-4 flex flex-wrap items-center gap-4">
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => {
                  if (currentStep >= totalSteps - 1) setCurrentStep(0);
                  setIsPlaying((p) => !p);
                }}
                className="inline-flex items-center gap-1.5 rounded-md border border-neutral-200 dark:border-neutral-700 px-3 py-1.5 text-xs font-medium text-neutral-700 dark:text-neutral-200 hover:bg-neutral-100 dark:hover:bg-neutral-800"
              >
                {isPlaying ? (
                  <>
                    <Pause className="h-3.5 w-3.5" /> Pause
                  </>
                ) : (
                  <>
                    <Play className="h-3.5 w-3.5" /> Play
                  </>
                )}
              </button>
              <button
                type="button"
                onClick={() => {
                  setIsPlaying(false);
                  setCurrentStep(0);
                }}
                className="inline-flex items-center gap-1 rounded-md border border-neutral-200 dark:border-neutral-700 px-2.5 py-1.5 text-xs font-medium text-neutral-700 dark:text-neutral-200 hover:bg-neutral-100 dark:hover:bg-neutral-800"
                title="Reset to step 0"
              >
                <RotateCcw className="h-3.5 w-3.5" />
              </button>
            </div>

            <div className="flex-1 min-w-[180px] flex items-center gap-3">
              <input
                type="range"
                min={0}
                max={Math.max(0, totalSteps - 1)}
                value={currentStep}
                onChange={(e) => {
                  setIsPlaying(false);
                  setCurrentStep(Number(e.target.value));
                }}
                className="w-full accent-indigo-600"
              />
              <span className="text-xs font-mono text-neutral-600 dark:text-neutral-400 whitespace-nowrap">
                Step {currentStep + 1} / {totalSteps}
              </span>
            </div>

            <div className="flex items-center gap-1">
              {SPEED_OPTIONS.map((s) => (
                <button
                  key={s}
                  type="button"
                  onClick={() => setSpeed(s)}
                  className={`rounded px-2 py-1 text-xs font-medium ${
                    speed === s
                      ? "bg-indigo-600 text-white"
                      : "bg-neutral-100 dark:bg-neutral-800 text-neutral-600 dark:text-neutral-300"
                  }`}
                >
                  {s}x
                </button>
              ))}
            </div>
          </div>

          {/* Simulator Charts */}
          <SimulatorCharts
            results={results}
            policies={runPolicies}
            slaThreshold={slaThreshold}
            currentStep={currentStep}
            totalSteps={totalSteps}
          />

          {/* Summary Metric Cards */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {runPolicies.map((policy) => {
              const rollout = results[policy];
              if (!rollout) return null;
              const style = getPolicyStyle(policy);
              const s = rollout.summary;
              return (
                <div
                  key={policy}
                  className="rounded-lg border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 p-4 space-y-3"
                >
                  <div className="flex items-center gap-2">
                    <span
                      className="h-2.5 w-2.5 rounded-full"
                      style={{ backgroundColor: style.color }}
                    />
                    <h3 className="text-sm font-semibold text-neutral-900 dark:text-neutral-100">
                      {style.label}
                    </h3>
                  </div>
                  <dl className="grid grid-cols-2 gap-2 text-xs">
                    <div>
                      <dt className="text-neutral-500 dark:text-neutral-400">
                        Total Cost
                      </dt>
                      <dd className="font-semibold text-neutral-900 dark:text-neutral-100">
                        {formatNum(s.total_cost, 2)}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-neutral-500 dark:text-neutral-400">
                        Avg Latency
                      </dt>
                      <dd className="font-semibold text-neutral-900 dark:text-neutral-100">
                        {formatNum(s.avg_latency, 3)}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-neutral-500 dark:text-neutral-400">
                        SLA Violation
                      </dt>
                      <dd className="font-semibold text-neutral-900 dark:text-neutral-100">
                        {formatNum(s.sla_violation_pct, 2)}%
                      </dd>
                    </div>
                    <div>
                      <dt className="text-neutral-500 dark:text-neutral-400">
                        Scaling Actions
                      </dt>
                      <dd className="font-semibold text-neutral-900 dark:text-neutral-100">
                        {s.scaling_actions} ({s.scale_flips} flips)
                      </dd>
                    </div>
                  </dl>
                </div>
              );
            })}
          </div>

          {/* Cost Estimator Card */}
          <CostEstimatorCard results={results} policies={runPolicies} />
        </div>
      )}
    </div>
  );
}
