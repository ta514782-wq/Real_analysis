import { RotateCcw } from 'lucide-react';
import { useMemo, useState } from 'react';
import { MathTex } from '../components/MathTex';
import { MetricCard } from '../components/MetricCard';
import { PlotlyChart } from '../components/PlotlyChart';
import { analyzeExpression } from '../core/mathematics';
import {
  GradientDescentResult1D,
  GradientDescentResult2D,
  runGradientDescent1D,
  runGradientDescent2D,
} from '../core/optimizers';

interface RegimeClassification {
  label: string;
  tone: 'emerald' | 'cyan' | 'amber' | 'rose';
  note: string;
}

function classify1DRegime(res: GradientDescentResult1D): RegimeClassification {
  if (res.status === 'diverged' || res.status === 'numerical_error') {
    return {
      label: '✖ Divergent / Unstable',
      tone: 'rose',
      note: 'Step size exceeded local stability bound; iterates diverge or overflow.',
    };
  }
  // Check sign alternation in iterates (oscillation)
  let signFlips = 0;
  for (let i = 1; i < Math.min(res.history.length, 20); i++) {
    const prev = res.history[i - 1].grad;
    const curr = res.history[i].grad;
    if (prev * curr < 0) signFlips++;
  }
  if (signFlips >= 3) {
    return {
      label: '▲ Oscillatory Convergence',
      tone: 'amber',
      note: 'Gradient changes sign across consecutive steps, overshooting the minimum while damping.',
    };
  }
  if (res.status === 'max_iterations' || res.totalIterations > 250) {
    return {
      label: '▲ Slow Convergence',
      tone: 'amber',
      note: 'Monotonic descent, but small step size requires many iterations to approach limit.',
    };
  }
  return {
    label: '● Stable Convergence',
    tone: 'emerald',
    note: 'Smooth contraction toward stationary limit within tolerance.',
  };
}

function classify2DRegime(res: GradientDescentResult2D): RegimeClassification {
  if (res.status === 'diverged' || res.status === 'numerical_error') {
    return {
      label: '✖ Divergent / Unstable',
      tone: 'rose',
      note: 'Step size exceeded local curvature stability bound; sequence diverged.',
    };
  }
  if (res.status === 'max_iterations' || res.totalIterations > 250) {
    return {
      label: '▲ Slow Convergence',
      tone: 'amber',
      note: 'Slow contraction; anisotropic curvature or small alpha limits progress.',
    };
  }
  return {
    label: '● Stable Convergence',
    tone: 'emerald',
    note: 'Norm ‖∇f‖ contracted below stopping tolerance.',
  };
}

interface EmpiricalTailSummary {
  tailRatioText: string;
  empiricalSlopeText: string;
  interpretation: string;
}

/**
 * Estimates consecutive error decay ratios strictly over monotonically decreasing
 * converged tails without ever claiming a formal asymptotic proof from finite steps.
 */
function estimateEmpiricalTailRate(errors: number[], status: string): EmpiricalTailSummary {
  if (!status.startsWith('converged')) {
    return {
      tailRatioText: 'N/A',
      empiricalSlopeText: 'N/A',
      interpretation: 'Inconclusive — sequence did not reach convergence tolerance within budget.',
    };
  }
  const clean = errors.filter((e) => Number.isFinite(e) && e > 1e-13);
  if (clean.length < 5) {
    return {
      tailRatioText: 'Too few steps',
      empiricalSlopeText: 'N/A',
      interpretation: 'Too few finite tail points above 1e-13 for ratio estimation.',
    };
  }
  const tail = clean.slice(-6);
  const ratios: number[] = [];
  for (let i = 1; i < tail.length; i++) {
    const r = tail[i] / tail[i - 1];
    if (!Number.isFinite(r) || r >= 1.0) {
      return {
        tailRatioText: 'Non-monotonic',
        empiricalSlopeText: 'Inconclusive',
        interpretation:
          'Empirical tail errors are non-monotonic; no reliable finite decay ratio can be quoted.',
      };
    }
    ratios.push(r);
  }
  const avgRatio = ratios.reduce((a, b) => a + b, 0) / ratios.length;
  const logSlope = Math.log10(avgRatio);
  return {
    tailRatioText: `≈ ${avgRatio.toFixed(4)}`,
    empiricalSlopeText: `${logSlope.toFixed(3)} dec/iter`,
    interpretation:
      avgRatio < 0.99
        ? 'Numerical tail consistent with linear contraction (empirical observation only).'
        : 'Very slow tail decay (near-sublinear finite behavior; not an asymptotic proof).',
  };
}

const PRESET_OBJECTIVES = [
  { label: 'x² (Quadratic Limit Proof)', expr: 'x**2', x0: 10, y0: 0, alphas: '0.01, 0.1, 0.9, 1.1' },
  { label: 'x⁴ - 3x² + x (Non-Convex)', expr: 'x**4 - 3*x**2 + x', x0: 2.2, y0: 0, alphas: '0.01, 0.05, 0.12, 0.25' },
  { label: '0.5x² + 2sin(x)', expr: '0.5*x**2 + 2*sin(x)', x0: 3.0, y0: 0, alphas: '0.02, 0.15, 0.6, 1.2' },
  { label: 'x² + 5y² (2D Valley)', expr: 'x**2 + 5*y**2', x0: 4, y0: 2, alphas: '0.02, 0.1, 0.19, 0.25' },
];

const SERIES_COLORS = ['#38BDF8', '#10B981', '#F59E0B', '#F43F5E', '#A78BFA'];

export function ConvergenceAnalyzerView() {
  const [exprInput, setExprInput] = useState('x**2');
  const [x0Input, setX0Input] = useState('10');
  const [y0Input, setY0Input] = useState('0');
  const [alphasInput, setAlphasInput] = useState('0.01, 0.1, 0.9, 1.1');
  const [maxIter, setMaxIter] = useState(120);
  const [tolerance, setTolerance] = useState(1e-6);

  function resetDefaults() {
    setExprInput('x**2');
    setX0Input('10');
    setY0Input('0');
    setAlphasInput('0.01, 0.1, 0.9, 1.1');
    setMaxIter(120);
    setTolerance(1e-6);
  }

  const parsedExpr = useMemo(() => {
    try {
      return { data: analyzeExpression(exprInput), error: null as string | null };
    } catch (err) {
      return {
        data: null,
        error: err instanceof Error ? err.message : 'Invalid expression.',
      };
    }
  }, [exprInput]);

  const alphaList = useMemo(() => {
    return alphasInput
      .split(',')
      .map((s) => Number(s.trim()))
      .filter((n) => Number.isFinite(n) && n > 0)
      .slice(0, 5);
  }, [alphasInput]);

  const { experiments, simError } = useMemo(() => {
    if (!parsedExpr.data) return { experiments: [], simError: null as string | null };
    if (alphaList.length === 0) {
      return {
        experiments: [],
        simError: 'Enter at least one positive finite learning rate α (e.g., 0.01, 0.1).',
      };
    }
    const x0 = Number(x0Input);
    const y0 = Number(y0Input);
    if (!Number.isFinite(x0) || !Number.isFinite(y0)) {
      return { experiments: [], simError: 'Initial coordinates x0 and y0 must be finite numbers.' };
    }

    try {
      const items = alphaList.map((alpha, idx) => {
        const color = SERIES_COLORS[idx % SERIES_COLORS.length];
        if (parsedExpr.data!.dimension === 1) {
          const res = runGradientDescent1D(exprInput, x0, alpha, maxIter, tolerance);
          const tailRate = estimateEmpiricalTailRate(
            res.history.map((h) => h.absGrad),
            res.status
          );
          return {
            dim: 1 as const,
            alpha,
            color,
            res,
            regime: classify1DRegime(res),
            tailRate,
          };
        }
        const res = runGradientDescent2D(exprInput, x0, y0, alpha, maxIter, tolerance, 'gd');
        const tailRate = estimateEmpiricalTailRate(
          res.history.map((h) => h.gradNorm),
          res.status
        );
        return {
          dim: 2 as const,
          alpha,
          color,
          res,
          regime: classify2DRegime(res),
          tailRate,
        };
      });
      return { experiments: items, simError: null as string | null };
    } catch (err) {
      return {
        experiments: [],
        simError: err instanceof Error ? err.message : 'Invalid simulation parameters.',
      };
    }
  }, [parsedExpr.data, alphaList, exprInput, x0Input, y0Input, maxIter, tolerance]);

  const toleranceSensitivity = useMemo(() => {
    if (!parsedExpr.data || experiments.length === 0 || simError) return [];
    const x0 = Number(x0Input);
    const y0 = Number(y0Input);
    if (!Number.isFinite(x0) || !Number.isFinite(y0)) return [];

    // Pick first converging alpha or first alpha as representative
    const rep =
      experiments.find((e) => e.regime.tone === 'emerald')?.alpha ?? experiments[0].alpha;
    const tols = [1e-2, 1e-4, 1e-6, 1e-8];
    try {
      return tols.map((tol) => {
        if (parsedExpr.data!.dimension === 1) {
          const r = runGradientDescent1D(exprInput, x0, rep, 1000, tol);
          return {
            tol,
            alpha: rep,
            iters: r.totalIterations,
            finalVal: r.finalFx,
            finalGrad: Math.abs(r.finalGrad),
            status: r.statusLabel,
          };
        }
        const r = runGradientDescent2D(exprInput, x0, y0, rep, 1000, tol, 'gd');
        return {
          tol,
          alpha: rep,
          iters: r.totalIterations,
          finalVal: r.finalFxy,
          finalGrad: r.finalGradNorm,
          status: r.statusLabel,
        };
      });
    } catch {
      return [];
    }
  }, [parsedExpr.data, experiments, simError, exprInput, x0Input, y0Input]);

  const sequencePlot = useMemo((): { data: Plotly.Data[]; layout: Partial<Plotly.Layout> } => {
    const traces: Plotly.Data[] = experiments.map((exp) => {
      if (exp.dim === 1) {
        const hist = exp.res.history.slice(0, 60);
        return {
          x: hist.map((h) => h.iteration),
          y: hist.map((h) => h.x),
          type: 'scatter',
          mode: 'lines+markers',
          name: `α = ${exp.alpha} (${exp.regime.label.slice(2)})`,
          line: { color: exp.color, width: 2 },
          marker: { size: 4 },
        };
      }
      const hist = exp.res.history.slice(0, 60);
      return {
        x: hist.map((h) => h.iteration),
        y: hist.map((h) => h.fxy),
        type: 'scatter',
        mode: 'lines+markers',
        name: `α = ${exp.alpha}`,
        line: { color: exp.color, width: 2 },
        marker: { size: 4 },
      };
    });

    return {
      data: traces,
      layout: {
        title: {
          text:
            parsedExpr.data?.dimension === 1
              ? 'Iterate Sequence xₙ vs Iteration n (First 60 Steps)'
              : 'Objective Sequence f(Xₙ) vs Iteration n (First 60 Steps)',
          font: { size: 13, color: '#E2E8F0' },
        },
        xaxis: { title: { text: 'Iteration n' } },
        yaxis: {
          title: { text: parsedExpr.data?.dimension === 1 ? 'xₙ' : 'f(Xₙ)' },
        },
      },
    };
  }, [experiments, parsedExpr.data]);

  const errorDecayPlot = useMemo((): { data: Plotly.Data[]; layout: Partial<Plotly.Layout> } => {
    const traces: Plotly.Data[] = experiments.map((exp) => {
      if (exp.dim === 1) {
        const hist = exp.res.history;
        return {
          x: hist.map((h) => h.iteration),
          y: hist.map((h) => Math.max(h.absGrad, 1e-16)),
          type: 'scatter',
          mode: 'lines',
          name: `α = ${exp.alpha}`,
          line: { color: exp.color, width: 2 },
        };
      }
      const hist = exp.res.history;
      return {
        x: hist.map((h) => h.iteration),
        y: hist.map((h) => Math.max(h.gradNorm, 1e-16)),
        type: 'scatter',
        mode: 'lines',
        name: `α = ${exp.alpha}`,
        line: { color: exp.color, width: 2 },
      };
    });

    return {
      data: traces,
      layout: {
        title: {
          text: 'Log-Scale Gradient Norm ‖∇f(Xₙ)‖ Convergence Rate',
          font: { size: 13, color: '#E2E8F0' },
        },
        xaxis: { title: { text: 'Iteration n' } },
        yaxis: { title: { text: '‖∇f‖' }, type: 'log' },
      },
    };
  }, [experiments]);

  const bestExperiment = useMemo(() => {
    const converged = experiments.filter((e) => e.regime.tone === 'emerald');
    if (converged.length === 0) return null;
    return converged.sort((a, b) => a.res.totalIterations - b.res.totalIterations)[0];
  }, [experiments]);

  return (
    <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
      {/* Left Configuration */}
      <div className="space-y-5 xl:col-span-4">
        <div className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#0F141D]">
          <div className="flex items-start justify-between gap-2">
            <div>
              <h2 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
                Module 5 · Convergence &amp; Learning Rate Analyzer
              </h2>
              <p className="mt-1 text-xs text-slate-600 dark:text-slate-400">
                Compare learning rates, initial points, and tolerances to observe contraction, oscillation, and divergence.
              </p>
            </div>
            <button
              type="button"
              onClick={resetDefaults}
              className="inline-flex min-h-[34px] shrink-0 items-center gap-1 rounded border border-slate-300 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-700 hover:border-slate-400 dark:border-slate-700 dark:bg-[#0B0F17] dark:text-slate-300"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Reset
            </button>
          </div>

          <div className="mt-4 grid grid-cols-2 gap-1.5">
            {PRESET_OBJECTIVES.map((p) => (
              <button
                key={p.expr}
                type="button"
                onClick={() => {
                  setExprInput(p.expr);
                  setX0Input(String(p.x0));
                  setY0Input(String(p.y0));
                  setAlphasInput(p.alphas);
                }}
                className={`min-h-[36px] truncate rounded border px-2.5 py-1.5 text-left font-mono text-xs transition-colors ${
                  exprInput === p.expr
                    ? 'border-cyan-500/60 bg-cyan-50 text-cyan-800 dark:bg-cyan-500/10 dark:text-cyan-300'
                    : 'border-slate-200 bg-slate-50 text-slate-700 hover:border-slate-300 hover:text-slate-900 dark:border-slate-800 dark:bg-[#0B0F17] dark:text-slate-300 dark:hover:border-slate-700 dark:hover:text-slate-100'
                }`}
              >
                {p.label}
              </button>
            ))}
          </div>

          <div className="mt-4 space-y-3">
            <div>
              <label htmlFor="m5-expr" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                Objective Function
              </label>
              <input
                id="m5-expr"
                type="text"
                value={exprInput}
                onChange={(e) => setExprInput(e.target.value)}
                className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 font-mono text-sm text-slate-900 focus:border-cyan-500 focus:outline-none dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
              />
            </div>

            <div>
              <label htmlFor="m5-alphas" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                Learning Rates α (comma-separated, up to 5)
              </label>
              <input
                id="m5-alphas"
                type="text"
                value={alphasInput}
                onChange={(e) => setAlphasInput(e.target.value)}
                placeholder="0.01, 0.1, 0.9, 1.1"
                className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 font-mono text-sm text-slate-900 focus:border-cyan-500 focus:outline-none dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label htmlFor="m5-x0" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Initial x₀
                </label>
                <input
                  id="m5-x0"
                  type="number"
                  step="any"
                  value={x0Input}
                  onChange={(e) => setX0Input(e.target.value)}
                  className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 font-mono text-sm text-slate-900 focus:border-cyan-500 focus:outline-none dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                />
              </div>
              {parsedExpr.data?.dimension === 2 && (
                <div>
                  <label htmlFor="m5-y0" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                    Initial y₀
                  </label>
                  <input
                    id="m5-y0"
                    type="number"
                    step="any"
                    value={y0Input}
                    onChange={(e) => setY0Input(e.target.value)}
                    className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 font-mono text-sm text-slate-900 focus:border-cyan-500 focus:outline-none dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                  />
                </div>
              )}
              <div>
                <label htmlFor="m5-maxiter" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Max Iterations
                </label>
                <input
                  id="m5-maxiter"
                  type="number"
                  min={10}
                  max={2000}
                  value={maxIter}
                  onChange={(e) => setMaxIter(Number(e.target.value))}
                  className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 font-mono text-sm text-slate-900 focus:border-cyan-500 focus:outline-none dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                />
              </div>
              <div>
                <label htmlFor="m5-tol" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Tolerance ε
                </label>
                <input
                  id="m5-tol"
                  type="number"
                  step="any"
                  value={tolerance}
                  onChange={(e) => setTolerance(Number(e.target.value))}
                  className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 font-mono text-sm text-slate-900 focus:border-cyan-500 focus:outline-none dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                />
              </div>
            </div>
          </div>
        </div>

        {/* Real Analysis Caution & Formal Rates Box */}
        <div className="space-y-2.5 rounded-lg border border-slate-200 bg-white p-5 text-xs leading-relaxed text-slate-700 dark:border-slate-800 dark:bg-[#0F141D] dark:text-slate-300">
          <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
            Formal Convergence Rate Classes
          </h3>
          <div className="space-y-2 rounded border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-[#0B0F17]">
            <div>
              <span className="font-semibold text-amber-700 dark:text-amber-300">Sublinear O(1/n):</span> Convex, L-smooth (<span className="font-mono">0 &lt; α ≤ 1/L</span>).
              <MathTex block tex="f(x_n) - f(x^*) \le \frac{\|x_0 - x^*\|^2}{2\alpha n}" />
            </div>
            <div>
              <span className="font-semibold text-emerald-700 dark:text-emerald-300">Linear (Geometric):</span> μ-Strongly Convex &amp; L-smooth (<span className="font-mono">0 &lt; α &lt; 2/L</span>).
              <MathTex block tex="e_{n+1} \le q\, e_n,\quad 0 < q < 1 \quad (\text{on } x^2,\ q = |1 - 2\alpha|)" />
            </div>
            <div>
              <span className="font-semibold text-cyan-700 dark:text-cyan-300">Quadratic (Newton):</span> <span className="font-mono">f ∈ C²</span>, non-degenerate <span className="font-mono">H(x*) ≻ 0</span>.
              <MathTex block tex="e_{n+1} \le C\, e_n^2" />
            </div>
          </div>
          <p className="text-slate-600 dark:text-slate-400">
            Observed step ratios in the table are finite numerical diagnostics only—proving an asymptotic convergence class requires analytic curvature bounds (<span className="font-mono">μ, L</span>) on the whole domain.
          </p>
        </div>
      </div>

      {/* Right Stage */}
      <div className="space-y-5 xl:col-span-8">
        {(parsedExpr.error || simError) && (
          <div className="rounded-lg border border-rose-500/40 bg-rose-50 p-4 text-sm text-rose-800 dark:bg-rose-950/30 dark:text-rose-200">
            <span className="font-mono font-semibold">✖ Validation Error: </span>
            {parsedExpr.error ?? simError}
          </div>
        )}

        {experiments.length > 0 && (
          <>
            <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
              <MetricCard
                label="Tested Learning Rates"
                value={String(experiments.length)}
                detail={alphaList.map((a) => `α=${a}`).join(' · ')}
                tone="cyan"
              />
              <MetricCard
                label="Empirically Fastest α"
                value={bestExperiment ? `α = ${bestExperiment.alpha}` : 'None'}
                detail={
                  bestExperiment
                    ? `Converged in ${bestExperiment.res.totalIterations} steps`
                    : 'No tested α converged'
                }
                tone={bestExperiment ? 'emerald' : 'amber'}
              />
              <MetricCard
                label="Divergent Regimes"
                value={String(experiments.filter((e) => e.regime.tone === 'rose').length)}
                detail="Violated curvature bound"
                tone={
                  experiments.some((e) => e.regime.tone === 'rose') ? 'rose' : 'default'
                }
              />
              <MetricCard
                label="Oscillatory / Slow"
                value={String(experiments.filter((e) => e.regime.tone === 'amber').length)}
                detail="Sub-optimal contraction"
                tone="amber"
              />
            </div>

            <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
              <PlotlyChart
                data={sequencePlot.data}
                layout={sequencePlot.layout}
                height={380}
              />
              <PlotlyChart
                data={errorDecayPlot.data}
                layout={errorDecayPlot.layout}
                height={380}
              />
            </div>

            {/* Learning Rate Regime Table */}
            <div className="rounded-lg border border-slate-200 bg-white dark:border-slate-800 dark:bg-[#0F141D]">
              <div className="border-b border-slate-200 px-4 py-3 dark:border-slate-800">
                <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                  Sequence Limit, Regime &amp; Empirical Tail Ratio Comparison
                </h3>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left font-mono text-xs tabular-nums">
                  <thead className="bg-slate-50 text-slate-600 dark:bg-[#0B0F17] dark:text-slate-400">
                    <tr>
                      <th className="px-4 py-2.5 font-medium">α</th>
                      <th className="px-4 py-2.5 font-medium">Regime</th>
                      <th className="px-4 py-2.5 font-medium">Iters</th>
                      <th className="px-4 py-2.5 font-medium">Final Point</th>
                      <th className="px-4 py-2.5 font-medium">Final Loss</th>
                      <th className="px-4 py-2.5 font-medium">Tail eₙ₊₁/eₙ</th>
                      <th className="px-4 py-2.5 font-medium">Observation</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200/80 text-slate-800 dark:divide-slate-800/80 dark:text-slate-200">
                    {experiments.map((exp) => {
                      const toneCls =
                        exp.regime.tone === 'emerald'
                          ? 'text-emerald-700 dark:text-emerald-400'
                          : exp.regime.tone === 'rose'
                          ? 'text-rose-700 dark:text-rose-400'
                          : 'text-amber-700 dark:text-amber-400';
                      const finalLoss = exp.dim === 1 ? exp.res.finalFx : exp.res.finalFxy;
                      return (
                        <tr key={exp.alpha} className="hover:bg-slate-50 dark:hover:bg-slate-800/30">
                          <td className="px-4 py-2.5 font-semibold" style={{ color: exp.color }}>
                            {exp.alpha}
                          </td>
                          <td className={`px-4 py-2.5 whitespace-nowrap ${toneCls}`}>
                            {exp.regime.label}
                          </td>
                          <td className="px-4 py-2.5">{exp.res.totalIterations}</td>
                          <td className="px-4 py-2.5">
                            {exp.dim === 1
                              ? Number.isFinite(exp.res.finalX)
                                ? exp.res.finalX.toExponential(3)
                                : 'Non-finite'
                              : Number.isFinite(exp.res.finalX) && Number.isFinite(exp.res.finalY)
                              ? `(${exp.res.finalX.toFixed(3)}, ${exp.res.finalY.toFixed(3)})`
                              : 'Non-finite'}
                          </td>
                          <td className="px-4 py-2.5">
                            {Number.isFinite(finalLoss) ? finalLoss.toExponential(3) : 'Non-finite'}
                          </td>
                          <td className="px-4 py-2.5">
                            <div>{exp.tailRate.tailRatioText}</div>
                            <div className="text-[11px] text-slate-500">
                              {exp.tailRate.empiricalSlopeText}
                            </div>
                          </td>
                          <td className="px-4 py-2.5 font-sans text-slate-600 dark:text-slate-400">
                            <div>{exp.regime.note}</div>
                            <div className="mt-0.5 text-[11px] text-slate-500">
                              {exp.tailRate.interpretation}
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Tolerance Sensitivity */}
            {toleranceSensitivity.length > 0 && (
              <div className="rounded-lg border border-slate-200 bg-white dark:border-slate-800 dark:bg-[#0F141D]">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-4 py-3 dark:border-slate-800">
                  <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                    Stopping Tolerance Sensitivity (α = {toleranceSensitivity[0].alpha})
                  </h3>
                  <span className="font-mono text-xs text-slate-600 dark:text-slate-400">
                    Max 1,000 iterations
                  </span>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-left font-mono text-xs tabular-nums">
                    <thead className="bg-slate-50 text-slate-600 dark:bg-[#0B0F17] dark:text-slate-400">
                      <tr>
                        <th className="px-4 py-2.5 font-medium">Tolerance ε</th>
                        <th className="px-4 py-2.5 font-medium">Iterations Needed</th>
                        <th className="px-4 py-2.5 font-medium">Final f(X*)</th>
                        <th className="px-4 py-2.5 font-medium">Final ‖∇f‖</th>
                        <th className="px-4 py-2.5 font-medium">Status</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200/80 text-slate-800 dark:divide-slate-800/80 dark:text-slate-200">
                      {toleranceSensitivity.map((row) => (
                        <tr key={row.tol} className="hover:bg-slate-50 dark:hover:bg-slate-800/30">
                          <td className="px-4 py-2">
                            {row.tol === 1e-2
                              ? '10⁻²'
                              : row.tol === 1e-4
                              ? '10⁻⁴'
                              : row.tol === 1e-6
                              ? '10⁻⁶'
                              : row.tol === 1e-8
                              ? '10⁻⁸'
                              : row.tol.toExponential(0)}
                          </td>
                          <td className="px-4 py-2 text-cyan-700 dark:text-cyan-300">{row.iters}</td>
                          <td className="px-4 py-2">{row.finalVal.toExponential(3)}</td>
                          <td className="px-4 py-2">{row.finalGrad.toExponential(3)}</td>
                          <td className="px-4 py-2 font-sans text-slate-700 dark:text-slate-300">{row.status}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}
