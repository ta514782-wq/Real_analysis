interface MetricCardProps {
  label: string;
  value: string;
  unit?: string;
  detail?: string;
  tone?: 'default' | 'blue' | 'cyan' | 'emerald' | 'teal' | 'amber' | 'rose';
  className?: string;
}

const TONE_VALUE_CLASS: Record<NonNullable<MetricCardProps['tone']>, string> = {
  default: 'text-slate-900 dark:text-slate-100',
  blue: 'text-blue-700 dark:text-blue-400',
  cyan: 'text-blue-700 dark:text-blue-400',
  emerald: 'text-teal-700 dark:text-teal-400',
  teal: 'text-teal-700 dark:text-teal-400',
  amber: 'text-amber-700 dark:text-amber-400',
  rose: 'text-red-700 dark:text-red-400',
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
      className={`rounded-lg border border-slate-200 bg-white px-4 py-3.5 dark:border-slate-800 dark:bg-[#151B26] ${className}`}
    >
      <div className="text-xs font-medium text-slate-600 dark:text-slate-400">
        {label}
      </div>
      <div className="mt-1 flex items-baseline gap-1.5 min-w-0">
        <span
          className={`truncate font-mono text-lg font-semibold tabular-nums tracking-tight sm:text-xl ${TONE_VALUE_CLASS[tone]}`}
        >
          {value}
        </span>
        {unit && (
          <span className="shrink-0 font-mono text-xs text-slate-500 dark:text-slate-400">
            {unit}
          </span>
        )}
      </div>
      {detail && (
        <div className="mt-1 truncate font-mono text-[11px] text-slate-500 dark:text-slate-400">
          {detail}
        </div>
      )}
    </div>
  );
}
