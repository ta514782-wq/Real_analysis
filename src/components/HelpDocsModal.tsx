import { BookOpen, X } from 'lucide-react';
import { useEffect } from 'react';

interface HelpDocsModalProps {
  open: boolean;
  onClose: () => void;
}

export function HelpDocsModal({ open, onClose }: HelpDocsModalProps) {
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/60 p-4 backdrop-blur-xs"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label="GradAI Documentation and Expression Syntax"
    >
      <div
        className="max-h-[85vh] w-full max-w-2xl overflow-y-auto rounded-xl border border-slate-200 bg-white p-5 shadow-2xl sm:p-6 dark:border-slate-800 dark:bg-[#0F141D]"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between gap-4 border-b border-slate-200 pb-4 dark:border-slate-800">
          <div className="flex items-center gap-2.5">
            <BookOpen className="h-5 w-5 text-cyan-600 dark:text-cyan-400" />
            <div>
              <h2 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
                GradAI Reference &amp; Mathematical Syntax
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Quick guide to expression parsing, numerical boundaries, and academic rigor
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close help"
            className="flex min-h-[40px] min-w-[40px] items-center justify-center rounded-md text-slate-500 hover:bg-slate-100 hover:text-slate-800 dark:hover:bg-slate-800 dark:hover:text-slate-200"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="mt-4 space-y-4 text-xs leading-relaxed text-slate-700 dark:text-slate-300">
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-4 dark:border-slate-800 dark:bg-[#0B0F17]">
            <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              1. Safe Expression Syntax (1D &amp; 2D)
            </h3>
            <ul className="mt-2 list-disc space-y-1 pl-5">
              <li>
                Use <span className="font-mono text-cyan-700 dark:text-cyan-300">x</span> for 1D functions or{' '}
                <span className="font-mono text-cyan-700 dark:text-cyan-300">x</span> and{' '}
                <span className="font-mono text-cyan-700 dark:text-cyan-300">y</span> for 2D surfaces.
              </li>
              <li>
                Exponentiation: <span className="font-mono">x²</span>, <span className="font-mono">x^2</span>, or{' '}
                <span className="font-mono">x**2</span>. Multiplication:{' '}
                <span className="font-mono">2·x·y</span> or <span className="font-mono">2*x*y</span> (plus Unicode minus <span className="font-mono">−</span>).
              </li>
              <li>
                Elementary functions:{' '}
                <span className="font-mono">sin, cos, tan, exp, log, ln, sqrt, abs</span>.
              </li>
            </ul>
          </div>

          <div className="rounded-lg border border-slate-200 bg-slate-50 p-4 dark:border-slate-800 dark:bg-[#0B0F17]">
            <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              2. Numerical Observation vs. Analytic Proof
            </h3>
            <ul className="mt-2 list-disc space-y-1 pl-5">
              <li>
                Stationary point searches and grid Hessian scans inspect finite domain samples. Always check analytical hypotheses before concluding global optimality.
              </li>
              <li>
                When <span className="font-mono">f&apos;&apos;(x*) ≈ 0</span> or <span className="font-mono">det(H) ≈ 0</span>, higher-order or sign-change analysis is required—zero second derivative alone does not prove an inflection point.
              </li>
              <li>
                Classical Gradient Descent halts at kinks such as <span className="font-mono">|x|</span> at 0; switch to Subgradient mode to inspect <span className="font-mono">g ∈ ∂f(x)</span>.
              </li>
            </ul>
          </div>

          <div className="rounded-lg border border-slate-200 bg-slate-50 p-4 dark:border-slate-800 dark:bg-[#0B0F17]">
            <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              3. Shortcuts &amp; Persistence
            </h3>
            <p className="mt-1.5">
              Press <span className="font-mono font-semibold">Ctrl+K</span> (or{' '}
              <span className="font-mono font-semibold">⌘K</span>) anywhere to open workspace search. Saved experiments and preferences stay locally in your browser&apos;s{' '}
              <span className="font-mono">localStorage</span> and can be exported to CSV or PDF anytime.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
