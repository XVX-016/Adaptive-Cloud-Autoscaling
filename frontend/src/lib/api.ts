export const API_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export interface EnvMeta {
  state_features: string[];
  actions: Record<string, string>;
  min_vms: number;
  max_vms: number;
  initial_vms: number;
  episode_len: number;
  sla_latency_threshold: number;
  reward_weights: {
    w_cost: number;
    w_latency: number;
    w_sla: number;
    sla_penalty: number;
    w_scale: number;
  };
}

export interface MetaResponse {
  policies: string[];
  modes: ("train" | "unseen")[];
  env: EnvMeta;
  model_seeds?: Record<string, number>;
}

export interface SummaryMetrics {
  total_cost: number;
  avg_cost: number;
  avg_latency: number;
  sla_violation_pct: number;
  scaling_actions: number;
  scale_flips: number;
  reward_excl_scale: number;
}

export interface PolicyRollout {
  load: number[];
  vm_count: number[];
  latency: number[];
  cost: number[];
  sla_violation: number[];
  action: number[];
  summary: SummaryMetrics;
  summary_excl_warmup?: SummaryMetrics | null;
}

export interface SimulationResponse {
  results: Record<string, PolicyRollout>;
}

export interface SimulateRequest {
  mode: "train" | "unseen";
  seed: number;
  policies: string[];
}

export interface ReplayRequest {
  load: number[];
  policies: string[];
  scale_mode: "mean" | "peak" | "percentile" | "none";
}

export interface ColdStartCallbacks {
  onColdStart?: () => void;
}

async function wait(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function wakeServerWithBackoff(): Promise<void> {
  const delays = [1500, 3000, 5000, 8000, 10000, 12000, 15000];
  for (let i = 0; i < delays.length; i++) {
    try {
      const res = await fetch(`${API_URL}/api/health`, {
        cache: "no-store",
      });
      if (res.ok) return;
    } catch {
      // Server still waking up
    }
    await wait(delays[i]);
  }
  throw new Error(
    "Unable to reach the simulation server after multiple retries. Please check that the backend is running and try again."
  );
}

export async function fetchWithColdStart<T>(
  path: string,
  init?: RequestInit,
  callbacks?: ColdStartCallbacks
): Promise<T> {
  let coldStartTriggered = false;
  const timer = setTimeout(() => {
    coldStartTriggered = true;
    callbacks?.onColdStart?.();
  }, 3000);

  try {
    const res = await fetch(`${API_URL}${path}`, {
      ...init,
      headers: {
        "Content-Type": "application/json",
        ...init?.headers,
      },
    });
    clearTimeout(timer);

    if (!res.ok) {
      const detail = await res.text().catch(() => "");
      throw new Error(
        detail ? `Server error (${res.status}): ${detail}` : `Server error (${res.status})`
      );
    }
    return (await res.json()) as T;
  } catch (err) {
    clearTimeout(timer);
    // If the initial request failed (e.g. network error / sleeping free-tier instance),
    // trigger cold-start notice and retry /api/health with backoff, then retry the request once.
    if (!coldStartTriggered) {
      callbacks?.onColdStart?.();
    }
    try {
      await wakeServerWithBackoff();
      const retryRes = await fetch(`${API_URL}${path}`, {
        ...init,
        headers: {
          "Content-Type": "application/json",
          ...init?.headers,
        },
      });
      if (!retryRes.ok) {
        const detail = await retryRes.text().catch(() => "");
        throw new Error(
          detail
            ? `Server error (${retryRes.status}): ${detail}`
            : `Server error (${retryRes.status})`
        );
      }
      return (await retryRes.json()) as T;
    } catch (retryErr) {
      if (retryErr instanceof Error) throw retryErr;
      if (err instanceof Error) throw err;
      throw new Error("Failed to connect to the simulation server.");
    }
  }
}

export async function fetchMeta(
  callbacks?: ColdStartCallbacks
): Promise<MetaResponse> {
  return fetchWithColdStart<MetaResponse>("/api/meta", { method: "GET" }, callbacks);
}

export async function runSimulation(
  body: SimulateRequest,
  callbacks?: ColdStartCallbacks
): Promise<SimulationResponse> {
  return fetchWithColdStart<SimulationResponse>(
    "/api/simulate",
    {
      method: "POST",
      body: JSON.stringify(body),
    },
    callbacks
  );
}

export async function runReplay(
  body: ReplayRequest,
  callbacks?: ColdStartCallbacks
): Promise<SimulationResponse> {
  return fetchWithColdStart<SimulationResponse>(
    "/api/replay",
    {
      method: "POST",
      body: JSON.stringify(body),
    },
    callbacks
  );
}
