"use client";

import { Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import {
  AlertCircle,
  ChevronDown,
  ChevronUp,
  Loader2,
  Pause,
  Play,
  RotateCcw,
  Share2,
} from "lucide-react";
import {
  fetchMeta,
  MetaResponse,
  PolicyRollout,
  runSimulation,
} from "@/lib/api";
import { formatNum, getPolicyStyle } from "@/lib/types";
import { SimulatorCharts } from "@/components/simulator/simulator-charts";

import robust from "../../../public/data/robust.json";

const shifts = robust.filter(
  (row) => row.policy === "PPO_rand_plus" && row.mode.startsWith("heldout:")
);

const DEFAULT_POLICIES = ["threshold", "dqn", "ppo"];
const SPEED_OPTIONS = [1, 2, 4, 8];

function SimulatorContent() {
  const router = useRouter();
  const searchParams = useSearchParams();

  // Initialize from URL query string
  const initialMode =
    searchParams.get("mode") === "unseen" ? "unseen" : "train";
  const seedParam = searchParams.get("seed");
  const initialSeedRaw = seedParam !== null && seedParam !== "" ? Number(seedParam) : Number.NaN;
  const initialSeed =
    Number.isFinite(initialSeedRaw) && initialSeedRaw >= 0
      ? Math.floor(initialSeedRaw)
      : 100;
  const initialPoliciesParam = searchParams.get("policies");
  const initialPolicies = initialPoliciesParam
    ? initialPoliciesParam.split(",").filter(Boolean)
    : DEFAULT_POLICIES;

  const [meta, setMeta] = useState<MetaResponse | null>(null);
  const [metaLoading, setMetaLoading] = useState(true);
  const [mode, setMode] = useState<"train" | "unseen">(initialMode);
  const [seed, setSeed] = useState<number>(initialSeed);
  const [selectedPolicies, setSelectedPolicies] =
    useState<string[]>(initialPolicies);

  const [results, setResults] = useState<Record<string, PolicyRollout> | null>(
    null
  );
  const [runPolicies, setRunPolicies] = useState<string[]>([]);
  const [running, setRunning] = useState(false);
  const [wakingUp, setWakingUp] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copiedLink, setCopiedLink] = useState(false);

  // Scrubber & playback state
  const [currentStep, setCurrentStep] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [speed, setSpeed] = useState(2);
  const [howToOpen, setHowToOpen] = useState(false);

  const totalSteps = useMemo(() => {
    if (!results || runPolicies.length === 0) return 0;
    const first = results[runPolicies[0]];
    return first ? first.load.length : 0;
  }, [results, runPolicies]);

  // Load /api/meta on mount
  useEffect(() => {
    let cancelled = false;
    setMetaLoading(true);
    setError(null);
    setWakingUp(false);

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
        // Filter selectedPolicies to valid ones from meta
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
          err instanceof Error
            ? err.message
            : "Failed to load simulator metadata."
        );
      });

    return () => {
      cancelled = true;
    };
  }, []);

  // Sync selections to URL query string
  const syncUrl = useCallback(
    (nextMode: "train" | "unseen", nextSeed: number, nextPolicies: string[]) => {
      const params = new URLSearchParams();
      params.set("mode", nextMode);
      params.set("seed", String(nextSeed));
      if (nextPolicies.length > 0) {
        params.set("policies", nextPolicies.join(","));
      }
      router.replace(`/simulator?${params.toString()}`, { scroll: false });
    },
    [router]
  );

  const handleTogglePolicy = (policy: string) => {
    setSelectedPolicies((prev) => {
      const next = prev.includes(policy)
        ? prev.filter((p) => p !== policy)
        : [...prev, policy];
      syncUrl(mode, seed, next);
      return next;
    });
  };

  const handleModeChange = (nextMode: "train" | "unseen") => {
    setMode(nextMode);
    syncUrl(nextMode, seed, selectedPolicies);
  };

  const handleSeedChange = (val: string) => {
    const parsed = Number(val);
    const nextSeed =
      Number.isFinite(parsed) && parsed >= 0 ? Math.floor(parsed) : 0;
    setSeed(nextSeed);
    syncUrl(mode, nextSeed, selectedPolicies);
  };

  const handleRun = async () => {
    if (selectedPolicies.length === 0) {
      setError("Select at least one policy to run the simulation.");
      return;
    }
    setRunning(true);
    setError(null);
    setWakingUp(false);
    setIsPlaying(false);
    syncUrl(mode, seed, selectedPolicies);

    try {
      const res = await runSimulation(
        {
          mode,
          seed,
          policies: selectedPolicies,
        },
        {
          onColdStart: () => setWakingUp(true),
        }
      );
      setWakingUp(false);
      setResults(res.results);
      const ordered = selectedPolicies.filter((p) => res.results[p]);
      setRunPolicies(ordered);
      const len = ordered.length > 0 ? res.results[ordered[0]].load.length : 0;
      setCurrentStep(Math.max(0, len - 1));
    } catch (err) {
      setWakingUp(false);
      setError(
        err instanceof Error ? err.message : "Simulation request failed."
      );
    } finally {
      setRunning(false);
    }
  };

  // Playback timer
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  useEffect(() => {
    if (!isPlaying || totalSteps <= 1) {
      if (timerRef.current) clearInterval(timerRef.current);
      return;
    }
    const intervalMs = Math.max(25, Math.round(160 / speed));
    timerRef.current = setInterval(() => {
      setCurrentStep((prev) => {
        if (prev >= totalSteps - 1) {
          setIsPlaying(false);
          return totalSteps - 1;
        }
        return prev + 1;
      });
    }, intervalMs);

    return () => {
      if (timerRef.current) clearInterval(timerRef.current);
    };
  }, [isPlaying, speed, totalSteps]);

  const handlePlayPause = () => {
    if (totalSteps <= 1) return;
    if (!isPlaying && currentStep >= totalSteps - 1) {
      setCurrentStep(0);
    }
    setIsPlaying((prev) => !prev);
  };

  const handleCopyLink = async () => {
    try {
      await navigator.clipboard.writeText(window.location.href);
      setCopiedLink(true);
      setTimeout(() => setCopiedLink(false), 2000);
    } catch {
      // ignore clipboard errors
    }
  };

  const slaThreshold = meta?.env.sla_latency_threshold ?? 1.0;

  return (
    <div className="mx-auto max-w-6xl px-4 py-10 sm:px-6 space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="space-y-2">
          <h1 className="text-4xl font-semibold tracking-tight text-neutral-900 dark:text-neutral-100">
            Interactive Simulator
          </h1>
          <p className="text-base leading-[1.6] text-neutral-600 dark:text-neutral-400">
            Compare autoscaling policies on deterministic workload episodes.
          </p>
        </div>
        <button
          type="button"
          onClick={handleCopyLink}
          className="inline-flex items-center gap-1.5 rounded-md border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 px-3 py-1.5 text-xs font-medium text-neutral-700 dark:text-neutral-300 hover:bg-neutral-50 dark:hover:bg-neutral-800 transition-colors"
        >
          <Share2 className="h-3.5 w-3.5" />
          {copiedLink ? "Link copied" : "Share link"}
        </button>
      </div>

      {/* Controls Panel */}
      <div className="rounded-lg border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 p-4 space-y-4">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
          {/* Mode */}
          <div>
            <label
              htmlFor="sim-mode"
              className="block text-xs font-medium text-neutral-600 dark:text-neutral-400 mb-1.5"
            >
              Workload Mode
            </label>
            <select
              id="sim-mode"
              value={mode}
              onChange={(e) =>
                handleModeChange(e.target.value as "train" | "unseen")
              }
              className="w-full rounded-md border border-neutral-300 dark:border-neutral-700 bg-white dark:bg-neutral-950 px-3 py-2 text-sm text-neutral-900 dark:text-neutral-100 focus:outline-none focus:ring-2 focus:ring-indigo-500"
            >
              {(meta?.modes ?? ["train", "unseen"]).map((m) => (
                <option key={m} value={m}>
                  {m === "train" ? "Train (in-distribution)" : "Unseen (out-of-distribution)"}
                </option>
              ))}
            </select>
          </div>

          {/* Seed */}
          <div>
            <label
              htmlFor="sim-seed"
              className="block text-xs font-medium text-neutral-600 dark:text-neutral-400 mb-1.5"
            >
              Episode Seed
            </label>
            <input
              id="sim-seed"
              type="number"
              min={0}
              max={1000000}
              value={seed}
              onChange={(e) => handleSeedChange(e.target.value)}
              className="w-full rounded-md border border-neutral-300 dark:border-neutral-700 bg-white dark:bg-neutral-950 px-3 py-2 text-sm text-neutral-900 dark:text-neutral-100 focus:outline-none focus:ring-2 focus:ring-indigo-500"
            />
            <p className="mt-1 text-[11px] text-neutral-500 dark:text-neutral-400">
              Evaluation seeds are 100-104; seeds 0-4 were used in training.
            </p>
          </div>

          {/* Run Button */}
          <div className="flex items-end">
            <button
              type="button"
              onClick={handleRun}
              disabled={running || metaLoading || selectedPolicies.length === 0}
              className="w-full inline-flex items-center justify-center gap-2 rounded-md bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-500 disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
            >
              {running ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Running...
                </>
              ) : (
                "Run Simulation"
              )}
            </button>
          </div>
        </div>

        {/* Policy Checkboxes */}
        <div>
          <span className="block text-xs font-medium text-neutral-600 dark:text-neutral-400 mb-2">
            Policies
          </span>
          {metaLoading ? (
            <div className="flex items-center gap-2 text-xs text-neutral-500">
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
              Loading policies from /api/meta...
            </div>
          ) : (
            <div className="flex flex-wrap gap-3">
              {(meta?.policies ?? DEFAULT_POLICIES).map((policy) => {
                const style = getPolicyStyle(policy);
                const checked = selectedPolicies.includes(policy);
                return (
                  <label
                    key={policy}
                    className="inline-flex items-center gap-2 rounded-md border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-950 px-3 py-1.5 text-xs font-medium text-neutral-800 dark:text-neutral-200 cursor-pointer select-none hover:border-neutral-300 dark:hover:border-neutral-700"
                  >
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => handleTogglePolicy(policy)}
                      className="rounded border-neutral-300 text-indigo-600 focus:ring-indigo-500"
                    />
                    <span
                      className="inline-block h-2.5 w-2.5 rounded-full"
                      style={{ backgroundColor: style.color }}
                    />
                    <span>{style.label}</span>
                  </label>
                );
              })}
              {meta?.policies.includes("ppo_rand_plus") && (
                <p className="basis-full text-xs leading-5 text-neutral-600 dark:text-neutral-400">
                  <strong>PPO (rand+)</strong> trained on randomised ranges that include
                  the &ldquo;unseen&rdquo; workload. It missed the SLA target on both held-out
                  workloads. Across training seeds, the average share of steps over
                  the latency limit was {shifts.map((row) =>
                    row.sla_violation_pct_mean + "% on " + row.mode.split(":")[1]
                  ).join(" and ")}.
                </p>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Cold-Start Banner */}
      {wakingUp && (
        <div className="flex items-center gap-3 rounded-lg border border-amber-200 dark:border-amber-900/60 bg-amber-50 dark:bg-amber-950/40 p-4 text-sm text-amber-800 dark:text-amber-200">
          <Loader2 className="h-4 w-4 animate-spin shrink-0" />
          <span>
            Waking up the server, this can take up to a minute on the free tier
          </span>
        </div>
      )}

      {/* Friendly Error State */}
      {error && (
        <div className="flex items-start gap-3 rounded-lg border border-red-200 dark:border-red-900/60 bg-red-50 dark:bg-red-950/40 p-4 text-sm text-red-800 dark:text-red-200">
          <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
          <div>
            <p className="font-medium">Could not complete simulation</p>
            <p className="mt-0.5 text-xs opacity-90">{error}</p>
          </div>
        </div>
      )}

      {/* Results Section */}
      {results && runPolicies.length > 0 && (
        <div className="space-y-6">
          {/* Playback & Step Scrubber */}
          <div className="flex flex-wrap items-center gap-4 rounded-lg border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 px-4 py-3">
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={handlePlayPause}
                className="inline-flex items-center gap-1.5 rounded-md bg-neutral-900 dark:bg-neutral-100 px-3 py-1.5 text-xs font-medium text-white dark:text-neutral-900 hover:opacity-90 transition-opacity"
              >
                {isPlaying ? (
                  <>
                    <Pause className="h-3.5 w-3.5" />
                    Pause
                  </>
                ) : (
                  <>
                    <Play className="h-3.5 w-3.5" />
                    Play
                  </>
                )}
              </button>
              <button
                type="button"
                onClick={() => {
                  setIsPlaying(false);
                  setCurrentStep(0);
                }}
                title="Reset to step 0"
                className="inline-flex items-center justify-center rounded-md border border-neutral-200 dark:border-neutral-700 p-1.5 text-neutral-600 dark:text-neutral-300 hover:bg-neutral-100 dark:hover:bg-neutral-800"
              >
                <RotateCcw className="h-3.5 w-3.5" />
              </button>
            </div>

            <div className="flex flex-1 items-center gap-3 min-w-[200px]">
              <input
                type="range"
                min={0}
                max={Math.max(0, totalSteps - 1)}
                value={currentStep}
                onChange={(e) => {
                  setIsPlaying(false);
                  setCurrentStep(Number(e.target.value));
                }}
                aria-label="Step scrubber"
                className="w-full accent-indigo-600 cursor-pointer"
              />
              <span className="text-xs font-mono text-neutral-600 dark:text-neutral-400 whitespace-nowrap">
                Step {currentStep} / {Math.max(0, totalSteps - 1)}
              </span>
            </div>

            <div className="flex items-center gap-1.5">
              <span className="text-xs text-neutral-500">Speed:</span>
              {SPEED_OPTIONS.map((s) => (
                <button
                  key={s}
                  type="button"
                  onClick={() => setSpeed(s)}
                  className={`rounded px-2 py-1 text-xs font-medium transition-colors ${
                    speed === s
                      ? "bg-indigo-600 text-white"
                      : "bg-neutral-100 dark:bg-neutral-800 text-neutral-700 dark:text-neutral-300 hover:bg-neutral-200 dark:hover:bg-neutral-700"
                  }`}
                >
                  {s}x
                </button>
              ))}
            </div>
            {meta?.model_seeds && Object.keys(meta.model_seeds).length > 0 && (
              <p className="mt-3 text-xs text-neutral-500 dark:text-neutral-400">
                Best-seed checkpoints loaded from{" "}
                <code className="font-mono text-[11px]">/api/meta</code>:{" "}
                {Object.entries(meta.model_seeds)
                  .map(([policy, modelSeed]) => `${getPolicyStyle(policy).label} (seed ${modelSeed})`)
                  .join(", ")}
                .
              </p>
            )}
          </div>

          {/* Three Aligned Charts */}
          <SimulatorCharts
            results={results}
            policies={runPolicies}
            slaThreshold={slaThreshold}
            currentStep={currentStep}
            totalSteps={totalSteps}
          />

          {/* Metric Cards per Policy */}
          <div>
            <h2 className="mb-3 text-sm font-medium text-neutral-800 dark:text-neutral-200">
              Episode Summary Metrics
            </h2>
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
              {runPolicies.map((policy) => {
                const rollout = results[policy];
                if (!rollout) return null;
                const { summary } = rollout;
                const style = getPolicyStyle(policy);
                const slaHigh = summary.sla_violation_pct > 5;

                return (
                  <div
                    key={policy}
                    className="rounded-lg border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 p-4 space-y-3"
                  >
                    <div className="flex items-center justify-between">
                      <div className="flex items-center gap-2">
                        <span
                          className="inline-block h-2.5 w-2.5 rounded-full"
                          style={{ backgroundColor: style.color }}
                        />
                        <h3 className="text-sm font-semibold text-neutral-900 dark:text-neutral-100">
                          {style.label}
                        </h3>
                      </div>
                      {slaHigh && (
                        <span className="inline-flex items-center gap-1 rounded-full bg-red-100 dark:bg-red-950 px-2 py-0.5 text-[11px] font-medium text-red-700 dark:text-red-300">
                          <span className="h-1.5 w-1.5 rounded-full bg-red-600" />
                          SLA &gt; 5%
                        </span>
                      )}
                    </div>

                    <div className="grid grid-cols-2 gap-3">
                      <div>
                        <p className="text-[11px] font-medium uppercase tracking-wider text-neutral-600 dark:text-neutral-400">
                          Avg Cost
                        </p>
                        <p className="mt-0.5 text-xl font-semibold font-mono tabular-nums text-neutral-900 dark:text-neutral-100">
                          {formatNum(summary.avg_cost)}
                        </p>
                      </div>
                      <div>
                        <p className="text-[11px] font-medium uppercase tracking-wider text-neutral-600 dark:text-neutral-400">
                          Avg Latency
                        </p>
                        <p className="mt-0.5 text-xl font-semibold font-mono tabular-nums text-neutral-900 dark:text-neutral-100">
                          {formatNum(summary.avg_latency, 3)}
                        </p>
                      </div>
                      <div>
                        <p className="text-[11px] font-medium uppercase tracking-wider text-neutral-600 dark:text-neutral-400">
                          SLA Violation %
                        </p>
                        <p
                          className={`mt-0.5 text-xl font-semibold font-mono tabular-nums ${
                            slaHigh
                              ? "text-red-600 dark:text-red-400"
                              : "text-neutral-900 dark:text-neutral-100"
                          }`}
                        >
                          {formatNum(summary.sla_violation_pct)}%
                        </p>
                      </div>
                      <div>
                        <p className="text-[11px] font-medium uppercase tracking-wider text-neutral-600 dark:text-neutral-400">
                          Scaling Actions
                        </p>
                        <p className="mt-0.5 text-xl font-semibold font-mono tabular-nums text-neutral-900 dark:text-neutral-100">
                          {summary.scaling_actions}
                        </p>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
            {meta?.model_seeds && Object.keys(meta.model_seeds).length > 0 && (
              <p className="mt-3 text-xs text-neutral-500 dark:text-neutral-400">
                Best-seed checkpoints loaded from{" "}
                <code className="font-mono text-[11px]">/api/meta</code>:{" "}
                {Object.entries(meta.model_seeds)
                  .map(([policy, modelSeed]) => `${getPolicyStyle(policy).label} (seed ${modelSeed})`)
                  .join(", ")}
                .
              </p>
            )}
          </div>

          {/* How to read this collapsible */}
          <div className="rounded-lg border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900">
            <button
              type="button"
              onClick={() => setHowToOpen((prev) => !prev)}
              className="flex w-full items-center justify-between px-4 py-3 text-left text-sm font-medium text-neutral-800 dark:text-neutral-200 hover:bg-neutral-50 dark:hover:bg-neutral-800/50 transition-colors rounded-lg"
            >
              <span>How to read this</span>
              {howToOpen ? (
                <ChevronUp className="h-4 w-4 text-neutral-500" />
              ) : (
                <ChevronDown className="h-4 w-4 text-neutral-500" />
              )}
            </button>
            {howToOpen && (
              <div className="border-t border-neutral-200 dark:border-neutral-800 px-4 py-3 space-y-3 text-xs leading-relaxed text-neutral-600 dark:text-neutral-400">
                <p>
                  <strong className="text-neutral-800 dark:text-neutral-200">
                    1. Incoming Workload (Load):
                  </strong>{" "}
                  Shows the normalized request arrival rate at each timestep.
                  Spikes and diurnal waves test how quickly each policy
                  anticipates or reacts to sudden demand shifts.
                </p>
                <p>
                  <strong className="text-neutral-800 dark:text-neutral-200">
                    2. Active VMs per Policy:
                  </strong>{" "}
                  Tracks the number of provisioned virtual machines over time.
                  Steadier lines indicate fewer scaling oscillations, while
                  higher counts trade extra compute cost for latency headroom.
                </p>
                <p>
                  <strong className="text-neutral-800 dark:text-neutral-200">
                    3. Latency per Policy:
                  </strong>{" "}
                  Displays request latency relative to the dashed red SLA
                  threshold ({slaThreshold}). Any step above the dashed line
                  counts as an SLA violation.
                </p>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

export default function SimulatorPage() {
  return (
    <Suspense
      fallback={
        <div className="mx-auto max-w-6xl px-4 py-10 sm:px-6 text-sm text-neutral-500">
          Loading simulator...
        </div>
      }
    >
      <SimulatorContent />
    </Suspense>
  );
}
