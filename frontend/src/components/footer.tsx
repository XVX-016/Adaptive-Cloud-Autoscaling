import Link from "next/link";

export function Footer() {
  return (
    <footer className="border-t border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-950">
      <div className="mx-auto flex max-w-6xl flex-col gap-2 px-4 py-6 text-xs text-neutral-500 dark:text-neutral-400 sm:flex-row sm:items-center sm:justify-between sm:px-6">
        <p>Safe Multi-Objective RL for Adaptive Cloud Autoscaling</p>
        <div className="flex items-center gap-4">
          <Link
            href="https://github.com/XVX-016/Adaptive-Cloud-Autoscaling"
            target="_blank"
            rel="noopener noreferrer"
            className="hover:text-indigo-600 dark:hover:text-indigo-400 transition-colors"
          >
            GitHub Repository
          </Link>
          <Link
            href="/limitations"
            className="hover:text-indigo-600 dark:hover:text-indigo-400 transition-colors"
          >
            Limitations
          </Link>
        </div>
      </div>
    </footer>
  );
}
