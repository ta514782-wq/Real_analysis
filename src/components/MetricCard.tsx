interface MetricCardProps {
  label: string;
  value: string;
  unit?: string;
  detail?: string;
  tone?: 'default' | 'cyan' | 'emerald' | 'amber' | 'rose';
  className?: string;
}

const TONE_VALUE_CLASS: Record<NonNullable<MetricCardProps['tone']>, string> = {
  default: 'text-slate-900 dark:text-slate-100',
  cyan: 'text-cyan-700 dark:text-cyan-400',
  emerald: 'text-emerald-700 dark:text-emerald-400',
  amber: 'text-amber-700 dark:text-amber-400',
  rose: 'text-rose-700 dark:text-rose-400',
};

export function MetricCard({
  label,
  value,
  unit,
  detail,
  tone = 'default',
  className = '',
}: MetricCardProps) {
  return (
    <div
      className={`rounded-lg border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-[#0F141D] ${className}`}
    >
      <div className="text-xs font-medium tracking-wide text-slate-600 dark:text-slate-400">
        {label}
      </div>
      <div className="mt-1.5 flex items-baseline gap-1.5 min-w-0">
        <span
          className={`truncate font-mono text-xl font-semibold tabular-nums tracking-tight sm:text-2xl ${TONE_VALUE_CLASS[tone]}`}
        >
          {value}
        </span>
        {unit && (
          <span className="shrink-0 font-mono text-xs text-slate-500 dark:text-slate-500">
            {unit}
          </span>
        )}
      </div>
      {detail && (
        <div className="mt-1.5 truncate font-mono text-xs text-slate-500 dark:text-slate-400">
          {detail}
        </div>
      )}
    </div>
  );
}
