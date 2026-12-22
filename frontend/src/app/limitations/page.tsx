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
      "All four RL agents exceed the 5% SLA violation target on the unseen workload, from 8.30% (DQN) to 10.17% (PPO_stable), and the tuned threshold fails at 12.72%. Baselines tuned on the unseen workload, such as scheduled (0.00%) and target-tracking (1.80%), stay under 5%. Among baselines tuned only on the train workload, target-tracking is the only one under 5% (1.80%). Baselines tuned on the unseen workload itself saw that workload during tuning; the fair transfer comparison is the 'tuned on train' rows.",
  },
  {
    title: "Stability penalty cost trade-off",
    detail:
      "Adding the stability penalty reduces scaling oscillations but raises average compute cost compared to unpenalized PPO.",
  },
  {
    title: "Unseen success is interpolation",
    detail:
      "In the original five-seed study, the unseen workload lies inside the randomised training ranges, so randomised PPO holds the SLA there (PPO_rand_plus 2.49% and PPO_rand_no_time 1.82%, 5 of 5 seeds under 5%). The two shifted configs lie outside every range and are not solved: every PPO variant is above 5% SLA on every seed (10.08-22.46% on shift_a, 20.02-37.02% on shift_b). This is not evidence for unseen workload shapes in general.",
  },
  {
    title: "Baseline tuning on the same workload family",
    detail:
      "Baselines are tuned on the same workload family used for training. Their search ranges span the physical limits, so a tuned value sits on an edge only at a hard limit.",
  },
  {
    title: "Comparisons against re-implemented baselines",
    detail:
      "Comparisons are against re-implemented baselines in a simulator; results may not transfer to real autoscalers or clusters.",
  },
  {
    title: "Training seed coverage",
    detail:
      "The dashboard shows the original five training seeds. Table 8 extends selected comparisons to ten seeds with the same five evaluation workloads.",
  },
  {
    title: "Overlapping spike windows",
    detail:
      "The spike detector flags many windows across episodes, and those evaluation windows overlap.",
  },
  {
    title: "Out-of-range load failure",
    detail:
      "Agents fail when load exceeds the training range (percentile mapping), and in replay `percentile` mode every agent exceeds 15% SLA.",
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
