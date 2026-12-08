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
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/50 p-4"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label="GradAI Documentation and Expression Syntax"
    >
      <div
        className="max-h-[85vh] w-full max-w-2xl overflow-y-auto rounded-lg border border-slate-200 bg-white p-5 shadow-xl sm:p-6 dark:border-slate-700 dark:bg-[#151B26]"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between gap-4 border-b border-slate-200 pb-4 dark:border-slate-800">
          <div className="flex items-center gap-2.5">
            <BookOpen className="h-5 w-5 text-blue-700 dark:text-blue-400" />
            <div>
              <h2 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
                Syntax &amp; Mathematical Reference
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Expression input conventions, numerical precision limits, and shortcuts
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
          <div className="rounded-md border border-slate-200 bg-slate-50 p-4 dark:border-slate-800 dark:bg-[#0D1117]">
            <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              1. Expression Input Syntax (1D &amp; 2D)
            </h3>
            <ul className="mt-2 list-disc space-y-1 pl-5">
              <li>
                Use <span className="font-mono text-blue-700 dark:text-blue-400">x</span> for 1D functions or{' '}
                <span className="font-mono text-blue-700 dark:text-blue-400">x</span> and{' '}
                <span className="font-mono text-blue-700 dark:text-blue-400">y</span> for 2D surfaces.
              </li>
              <li>
                Exponentiation: <span className="font-mono">x²</span>, <span className="font-mono">x^2</span>, or{' '}
                <span className="font-mono">x**2</span>. Multiplication:{' '}
                <span className="font-mono">2·x·y</span> or <span className="font-mono">2*x*y</span> (Unicode minus <span className="font-mono">−</span> is also supported).
              </li>
              <li>
                Elementary functions:{' '}
                <span className="font-mono">sin, cos, tan, exp, log, ln, sqrt, abs</span>.
              </li>
            </ul>
          </div>

          <div className="rounded-md border border-slate-200 bg-slate-50 p-4 dark:border-slate-800 dark:bg-[#0D1117]">
            <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              2. Numerical Computation vs. Formal Proof
            </h3>
            <ul className="mt-2 list-disc space-y-1 pl-5">
              <li>
                Stationary point searches and grid Hessian scans inspect finite domain samples. Verify analytic hypotheses before concluding global optimality.
              </li>
              <li>
                When <span className="font-mono">f&apos;&apos;(x*) ≈ 0</span> or <span className="font-mono">det(H) ≈ 0</span>, higher-order derivative tests are required.
              </li>
              <li>
                Classical Gradient Descent halts at non-smooth kinks such as <span className="font-mono">|x|</span> at 0; switch to Subgradient mode to inspect <span className="font-mono">g ∈ ∂f(x)</span>.
              </li>
            </ul>
          </div>

          <div className="rounded-md border border-slate-200 bg-slate-50 p-4 dark:border-slate-800 dark:bg-[#0D1117]">
            <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              3. Keyboard Shortcuts &amp; Local Storage
            </h3>
            <p className="mt-1.5">
              Press <span className="font-mono font-semibold">Ctrl+K</span> (or{' '}
              <span className="font-mono font-semibold">⌘K</span>) anywhere to search modules. Experiments and preferences remain locally in browser storage and can be exported to CSV, PDF, or JSON backup anytime.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
