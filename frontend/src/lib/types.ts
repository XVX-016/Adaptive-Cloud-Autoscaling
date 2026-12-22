export interface ResultRow {
  mode: string;
  policy: string;
  metric: string;
  mean: number;
  std: number;
  constraint_satisfied: boolean;
}

export interface CurvePoint {
  timestep: number;
  mean: number;
  std: number;
}

export type CurvesData = Record<string, CurvePoint[]>;

export interface SpikeRow {
  mode: string;
  policy: string;
  n_spikes: number;
  peak_latency_mean: number;
  peak_latency_std: number;
  sla_steps_mean: number;
  sla_steps_std: number;
}

export interface PolicyStyle {
  color: string;
  dashed: boolean;
  label: string;
}

export const POLICY_STYLES: Record<string, PolicyStyle> = {
  Threshold: { color: "#71717a", dashed: false, label: "Threshold" },
  threshold: { color: "#71717a", dashed: false, label: "Threshold" },
  DQN: { color: "#d97706", dashed: false, label: "DQN" },
  dqn: { color: "#d97706", dashed: false, label: "DQN" },
  DQN_stable: { color: "#d97706", dashed: true, label: "DQN (stable)" },
  dqn_stable: { color: "#d97706", dashed: true, label: "DQN (stable)" },
  PPO: { color: "#4f46e5", dashed: false, label: "PPO" },
  ppo: { color: "#4f46e5", dashed: false, label: "PPO" },
  PPO_stable: { color: "#4f46e5", dashed: true, label: "PPO (stable)" },
  ppo_stable: { color: "#4f46e5", dashed: true, label: "PPO (stable)" },
  ppo_rand_plus: { color: "#0ea5e9", dashed: false, label: "PPO (rand+)" },
};

export function getPolicyStyle(policy: string): PolicyStyle {
  if (POLICY_STYLES[policy]) return POLICY_STYLES[policy];
  const lower = policy.toLowerCase();
  const dashed = lower.includes("stable");
  if (lower.includes("ppo")) {
    return { color: "#4f46e5", dashed, label: policy };
  }
  if (lower.includes("dqn")) {
    return { color: "#d97706", dashed, label: policy };
  }
  return { color: "#71717a", dashed, label: policy };
}

export const POLICY_LABELS: Record<string, string> = {
  Threshold: "Threshold",
  DQN: "DQN",
  PPO: "PPO",
  "DQN (no safety)": "DQN (no safety)",
  "PPO (no safety)": "PPO (no safety)",
  DQN_stable: "DQN (stable)",
  PPO_stable: "PPO (stable)",
  ppo_rand_plus: "PPO (rand+)",
};

export function policyLabel(policy: string): string {
  return POLICY_LABELS[policy] ?? policy;
}

export function formatNum(value: number, decimals = 2): string {
  if (!Number.isFinite(value)) return "—";
  return value.toFixed(decimals);
}
