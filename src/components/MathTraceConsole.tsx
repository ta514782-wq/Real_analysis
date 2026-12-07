import { Copy, Check, Terminal, Trash2 } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import type { GradientDescentResult1D, GradientDescentResult2D } from '../core/optimizers';

export type MathLogTone = 'info' | 'converged' | 'warn' | 'error';

export interface MathLogEntry {
  id: string;
  timestamp: string;
  tone: MathLogTone;
  tag: 'EVAL' | 'STEP' | 'CONV' | 'WARN' | 'ERR';
  message: string;
}

export function formatConsoleTimestamp(date = new Date()): string {
  const hh = String(date.getHours()).padStart(2, '0');
  const mm = String(date.getMinutes()).padStart(2, '0');
  const ss = String(date.getSeconds()).padStart(2, '0');
  const ms = String(date.getMilliseconds()).padStart(3, '0');
  return `${hh}:${mm}:${ss}.${ms}`;
}

export function formatTraceScalar(value: number): string {
  if (!Number.isFinite(value)) return 'Undefined';
  const abs = Math.abs(value);
  if (abs === 0) return '0.0000';
  if (abs >= 1e-3 && abs < 1e4) {
    return value.toFixed(4);
  }
  return value.toExponential(3);
}

/**
 * Builds timestamped analytical trace events for a completed 1D or 2D optimization run.
 */
export function buildSimulationTraceEvents(
  params: {
    res1D: GradientDescentResult1D | null;
    res2D: GradientDescentResult2D | null;
    error: string | null;
  },
  now = new Date()
): MathLogEntry[] {
  const ts = formatConsoleTimestamp(now);
  const nonce = `${now.getTime()}-${Math.random().toString(36).slice(2, 7)}`;

  if (params.error) {
    return [
      {
        id: `${nonce}-err`,
        timestamp: ts,
        tone: 'error',
        tag: 'ERR',
        message: `Evaluation halted: ${params.error}`,
      },
    ];
  }

  const events: MathLogEntry[] = [];

  if (params.res1D) {
    const res = params.res1D;
    events.push({
      id: `${nonce}-init`,
      timestamp: ts,
      tone: 'info',
      tag: 'EVAL',
      message: `1D (${res.descentMode}) on f(x) = ${res.expression} | x0=${res.x0}, α=${res.alpha}, tol=${res.tolerance.toExponential(1)}`,
    });

    const hist = res.history;
    const stride = hist.length > 60 ? 10 : hist.length > 20 ? 5 : hist.length > 8 ? 2 : 1;
    hist.forEach((row, idx) => {
      const isBoundary = idx === 0 || idx === hist.length - 1;
      if (!isBoundary && row.iteration % stride !== 0) return;
      events.push({
        id: `${nonce}-s-${row.iteration}`,
        timestamp: ts,
        tone: 'info',
        tag: 'STEP',
        message: `Step ${row.iteration}: Gradient norm ${formatTraceScalar(row.absGrad)} · x=${row.x.toFixed(4)} · f(x)=${formatTraceScalar(row.fx)}`,
      });
    });

    const statusTone: MathLogTone =
      res.status === 'converged_grad' || res.status === 'converged_step'
        ? 'converged'
        : res.status === 'diverged' || res.status === 'numerical_error'
        ? 'error'
        : 'warn';
    events.push({
      id: `${nonce}-done`,
      timestamp: ts,
      tone: statusTone,
      tag: statusTone === 'converged' ? 'CONV' : statusTone === 'error' ? 'ERR' : 'WARN',
      message: `${res.statusLabel} (total steps=${res.totalIterations}) — ${res.explanation}`,
    });
    return events;
  }

  if (params.res2D) {
    const res = params.res2D;
    events.push({
      id: `${nonce}-init`,
      timestamp: ts,
      tone: 'info',
      tag: 'EVAL',
      message: `2D (${res.algorithm.toUpperCase()}) on f(x,y) = ${res.expression} | X0=(${res.x0}, ${res.y0}), α=${res.alpha}, tol=${res.tolerance.toExponential(1)}`,
    });

    const hist = res.history;
    const stride = hist.length > 60 ? 10 : hist.length > 20 ? 5 : hist.length > 8 ? 2 : 1;
    hist.forEach((row, idx) => {
      const isBoundary = idx === 0 || idx === hist.length - 1;
      if (!isBoundary && row.iteration % stride !== 0) return;
      events.push({
        id: `${nonce}-s-${row.iteration}`,
        timestamp: ts,
        tone: 'info',
        tag: 'STEP',
        message: `Step ${row.iteration}: Gradient norm ${formatTraceScalar(row.gradNorm)} · X=(${row.x.toFixed(4)}, ${row.y.toFixed(4)}) · f(X)=${formatTraceScalar(row.fxy)}`,
      });
    });

    const statusTone: MathLogTone =
      res.status === 'converged_grad' || res.status === 'converged_step'
        ? 'converged'
        : res.status === 'diverged' || res.status === 'numerical_error'
        ? 'error'
        : 'warn';
    events.push({
      id: `${nonce}-done`,
      timestamp: ts,
      tone: statusTone,
      tag: statusTone === 'converged' ? 'CONV' : statusTone === 'error' ? 'ERR' : 'WARN',
      message: `${res.statusLabel} (total steps=${res.totalIterations}) — ${res.explanation}`,
    });
  }

  return events;
}

const TAG_CLASS: Record<MathLogEntry['tag'], string> = {
  EVAL: 'text-cyan-700 dark:text-cyan-400',
  STEP: 'text-slate-500 dark:text-slate-400',
  CONV: 'text-emerald-700 dark:text-emerald-400',
  WARN: 'text-amber-700 dark:text-amber-400',
  ERR: 'text-rose-700 dark:text-rose-400',
};

const MSG_CLASS: Record<MathLogTone, string> = {
  info: 'text-slate-800 dark:text-slate-200',
  converged: 'text-emerald-800 dark:text-emerald-300',
  warn: 'text-amber-800 dark:text-amber-200',
  error: 'text-rose-800 dark:text-rose-300',
};

interface MathTraceConsoleProps {
  entries: MathLogEntry[];
  onClear: () => void;
  highlighted?: boolean;
}

export function MathTraceConsole({
  entries,
  onClear,
  highlighted = false,
}: MathTraceConsoleProps) {
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    el.scrollTop = el.scrollHeight;
  }, [entries.length]);

  const handleCopy = async () => {
    if (entries.length === 0) return;
    const text = entries
      .map((entry) => `[${entry.timestamp}] [${entry.tag}] ${entry.message}`)
      .join('\n');
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      // Clipboard API may be unavailable in restricted contexts; fail silently.
    }
  };

  return (
    <div
      className={`eval-surface-transition rounded-lg border border-slate-200 bg-white dark:border-slate-800 dark:bg-[#0F141D] ${
        highlighted ? 'eval-surface-active' : ''
      }`}
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-4 py-2.5 dark:border-slate-800">
        <div className="flex items-center gap-2">
          <Terminal className="h-4 w-4 text-cyan-600 dark:text-cyan-400" />
          <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
            Mathematical Event Console
          </h3>
          <span className="font-mono text-xs text-slate-500 tabular-nums">
            ({entries.length} {entries.length === 1 ? 'entry' : 'entries'})
          </span>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={handleCopy}
            disabled={entries.length === 0}
            className="flex min-h-[36px] items-center gap-1 rounded border border-slate-300 bg-slate-50 px-2.5 py-1 font-mono text-xs text-slate-700 transition-colors hover:border-slate-400 hover:text-slate-900 disabled:cursor-not-allowed disabled:opacity-40 dark:border-slate-700 dark:bg-[#0B0F17] dark:text-slate-300 dark:hover:border-slate-600 dark:hover:text-slate-100"
          >
            {copied ? (
              <>
                <Check className="h-3 w-3 text-emerald-600 dark:text-emerald-400" />
                Copied
              </>
            ) : (
              <>
                <Copy className="h-3 w-3" />
                Copy
              </>
            )}
          </button>
          <button
            type="button"
            onClick={onClear}
            disabled={entries.length === 0}
            className="flex min-h-[36px] items-center gap-1 rounded border border-slate-300 bg-slate-50 px-2.5 py-1 font-mono text-xs text-slate-700 transition-colors hover:border-slate-400 hover:text-slate-900 disabled:cursor-not-allowed disabled:opacity-40 dark:border-slate-700 dark:bg-[#0B0F17] dark:text-slate-300 dark:hover:border-slate-600 dark:hover:text-slate-100"
          >
            <Trash2 className="h-3 w-3" />
            Clear
          </button>
        </div>
      </div>

      <div
        ref={scrollRef}
        role="log"
        aria-label="Mathematical optimization event log"
        aria-live="polite"
        className="max-h-56 min-h-[7rem] overflow-y-auto bg-slate-50 px-4 py-3 font-mono text-xs leading-relaxed tabular-nums dark:bg-[#07090E]"
      >
        {entries.length === 0 ? (
          <div className="text-slate-500">
            No mathematical events recorded. Run an optimization or inspect steps to trace updates.
          </div>
        ) : (
          <div className="space-y-1">
            {entries.map((entry) => (
              <div key={entry.id} className="flex items-baseline gap-2">
                <span className="shrink-0 text-slate-500">[{entry.timestamp}]</span>
                <span className={`shrink-0 font-semibold ${TAG_CLASS[entry.tag]}`}>
                  [{entry.tag}]
                </span>
                <span className={`min-w-0 break-words ${MSG_CLASS[entry.tone]}`}>
                  {entry.message}
                </span>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
