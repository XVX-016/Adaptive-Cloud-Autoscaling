import { AlertTriangle } from "lucide-react";

const LIMITATIONS = [
  {
    title: "Simulated workload",
    detail:
      "All training and evaluation runs use a synthetic queueing and traffic simulator rather than production cluster traces.",
  },
  {
    title: "Unseen workload SLA exceedance",
    detail:
      "Every policy, including the tuned threshold baseline, exceeds the 5% SLA violation target on the unseen workload.",
  },
  {
    title: "Stability penalty cost trade-off",
    detail:
      "Adding the stability penalty reduces scaling oscillations but raises average compute cost compared to unpenalized PPO.",
  },
  {
    title: "Baseline tuning on the same workload family",
    detail:
      "The threshold baseline was tuned via grid search on the same workload family used for training.",
  },
  {
    title: "Smaller seed count for ablation",
    detail:
      "Ablation experiments were run with 3 random seeds, whereas main training runs used 5 seeds.",
  },
  {
    title: "Overlapping spike windows",
    detail:
      "The spike detector flags many windows across episodes, and those evaluation windows overlap.",
  },
  {
    title: "Out-of-range load failure",
    detail:
      "Agents fail when load exceeds the training range (percentile mapping).",
  },
  {
    title: "Smooth real trace",
    detail:
      "The real trace used is smooth and doesn't test bursts.",
  },
];

export default function LimitationsPage() {
  return (
    <div className="mx-auto max-w-4xl px-4 py-10 sm:px-6 space-y-8">
      <div className="space-y-2">
        <h1 className="text-2xl font-semibold tracking-tight text-neutral-900 dark:text-neutral-100">
          Limitations
        </h1>
        <p className="text-sm text-neutral-600 dark:text-neutral-400">
          Known scope boundaries and caveats of the current evaluation.
        </p>
      </div>

      <div className="grid gap-4 sm:grid-cols-2">
        {LIMITATIONS.map((item) => (
          <div
            key={item.title}
            className="rounded-lg border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 p-5 space-y-2"
          >
            <div className="flex items-center gap-2 text-sm font-semibold text-neutral-900 dark:text-neutral-100">
              <AlertTriangle className="h-4 w-4 text-amber-600 dark:text-amber-400 shrink-0" />
              <span>{item.title}</span>
            </div>
            <p className="text-sm leading-relaxed text-neutral-600 dark:text-neutral-400">
              {item.detail}
            </p>
          </div>
        ))}
      </div>
    </div>
  );
}
