import {
  Activity,
  ArrowRight,
  BookOpen,
  Calculator,
  Compass,
  LineChart,
  Sigma,
  Sliders,
  Sparkles,
} from 'lucide-react';
import { useMemo, useState } from 'react';
import { MathTex } from '../components/MathTex';
import { MetricCard } from '../components/MetricCard';
import { PlotlyChart } from '../components/PlotlyChart';
import { analyzeExpression, findStationaryPoints1D } from '../core/mathematics';
import type { ActiveWorkspaceId } from '../core/navigation';

interface AnalysisDashboardViewProps {
  onNavigate: (id: ActiveWorkspaceId) => void;
}

const OVERVIEW_PILLARS: {
  id: ActiveWorkspaceId;
  title: string;
  metric: string;
  detail: string;
  icon: typeof LineChart;
}[] = [
  {
    id: 'explorer',
    title: 'Function Explorer',
    metric: '1D & 2D AST',
    detail: 'Symbolic f(x), tangent lines & stationary points',
    icon: LineChart,
  },
  {
    id: 'numdiff',
    title: 'Derivative Laboratory',
    metric: 'O(h) vs O(h²)',
    detail: 'Finite differences & subtractive cancellation',
    icon: Sigma,
  },
  {
    id: 'theory_sequences',
    title: 'Limits and Sequences',
    metric: 'ε–N & ε–δ',
    detail: 'Convergence tubes, Cauchy tails & limit witnesses',
    icon: Calculator,
  },
  {
    id: 'theory_continuity',
    title: 'Continuity and Differentiability',
    metric: 'MVT & Kinks',
    detail: 'Non-differentiable corners & Lagrange secants',
    icon: Compass,
  },
];

const WORKSPACE_MODULES: {
  id: ActiveWorkspaceId;
  step: string;
  title: string;
  description: string;
  icon: typeof LineChart;
}[] = [
  {
    id: 'explorer',
    step: '01',
    title: 'Function Explorer',
    description: 'Enter a mathematical function, inspect domain behavior, and plot 1D/2D graphs.',
    icon: LineChart,
  },
  {
    id: 'numdiff',
    step: '02',
    title: 'Derivative Analyzer',
    description: 'Compare exact symbolic derivatives against forward, backward, and central differences.',
    icon: Sigma,
  },
  {
    id: 'theory_epsdelta',
    step: '03',
    title: 'Limit Explorer',
    description: 'Investigate function limits numerically and detect discontinuity counterexamples.',
    icon: Sliders,
  },
  {
    id: 'theory_sequences',
    step: '04',
    title: 'Sequence Analyzer',
    description: 'Explore convergence, divergence, boundedness, monotonicity, and Cauchy criteria.',
    icon: Activity,
  },
  {
    id: 'theory_taylor',
    step: '05',
    title: 'Taylor Approximation',
    description: 'Compare Taylor polynomials (k = 1..5) against f(x) and Lagrange remainder bounds.',
    icon: Sparkles,
  },
  {
    id: 'theory_epsdelta',
    step: '06',
    title: 'Epsilon-Delta Explorer',
    description: 'Visualize ε target bands and admissible δ neighborhoods around limit points.',
    icon: Compass,
  },
  {
    id: 'theory_proofs',
    step: '07',
    title: 'Proof Laboratory',
    description: 'Walk through 6 formal Real Analysis proofs step by step with reasoning checks.',
    icon: BookOpen,
  },
  {
    id: 'assessment',
    step: '08',
    title: 'Interactive Assessment',
    description: 'Test understanding across 12 Real Analysis & Optimization diagnostic questions.',
    icon: Calculator,
  },
  {
    id: 'cas_lab',
    step: '09',
    title: 'CAS, Integrals & ODEs',
    description: 'Symbolic antiderivatives, Simpson quadrature, L’Hôpital limits, RK4 ODEs, 64-digit precision & n-D Hessians.',
    icon: Sparkles,
  },
];

const QUICK_PROBES = ['x**3 - 4*x', 'sin(x) + 0.2*x**2', 'exp(-x**2) * x', 'x**4 - 3*x**2 + x'];

export function AnalysisDashboardView({ onNavigate }: AnalysisDashboardViewProps) {
  const [probeExpr, setProbeExpr] = useState('x**3 - 4*x');
  const [probeX, setProbeX] = useState(1.0);
  const [previewTab, setPreviewTab] = useState<'function_tangent' | 'sequence' | 'taylor'>(
    'function_tangent'
  );
  const [seqRatio, setSeqRatio] = useState(0.75);

  const analysis = useMemo(() => {
    try {
      const data = analyzeExpression(probeExpr, { allowedDimensions: [1] });
      const stationary = findStationaryPoints1D(data, -3.5, 3.5);
      const fx0 = data.evalF(probeX);
      const fp0 = data.evalGrad(probeX)[0];
      const fxx0 = data.evalSecondPartials(probeX).fxx;
      return { data, stationary, fx0, fp0, fxx0, error: null as string | null };
    } catch (err) {
      return {
        data: null,
        stationary: [],
        fx0: NaN,
        fp0: NaN,
        fxx0: NaN,
        error: err instanceof Error ? err.message : 'Enter a valid 1D expression f(x).',
      };
    }
  }, [probeExpr, probeX]);

  const previewPlot = useMemo((): { data: Plotly.Data[]; layout: Partial<Plotly.Layout> } => {
    if (previewTab === 'sequence') {
      const ns = Array.from({ length: 24 }, (_, i) => i + 1);
      const terms = ns.map((n) => Math.pow(seqRatio, n));
      return {
        data: [
          {
            x: ns,
            y: terms,
            type: 'scatter',
            mode: 'lines+markers',
            name: `a_n = (${seqRatio.toFixed(2)})^n`,
            line: { color: '#06B6D4', width: 2 },
            marker: { size: 6, color: '#38BDF8' },
          },
          {
            x: [1, 24],
            y: [0, 0],
            type: 'scatter',
            mode: 'lines',
            name: 'Limit L = 0',
            line: { color: '#10B981', width: 1.5, dash: 'dot' },
          },
        ],
        layout: {
          title: {
            text: `Geometric Sequence Preview: a_n = r^n (r = ${seqRatio.toFixed(2)})`,
            font: { size: 13, color: '#E2E8F0' },
          },
          xaxis: { title: { text: 'Index n' } },
          yaxis: { title: { text: 'a_n' } },
        },
      };
    }

    if (previewTab === 'taylor') {
      const xs: number[] = [];
      const sinY: number[] = [];
      const t1: number[] = [];
      const t3: number[] = [];
      const t5: number[] = [];
      for (let i = 0; i <= 140; i++) {
        const x = -3.2 + (i / 140) * 6.4;
        xs.push(x);
        sinY.push(Math.sin(x));
        t1.push(x);
        t3.push(x - Math.pow(x, 3) / 6);
        t5.push(x - Math.pow(x, 3) / 6 + Math.pow(x, 5) / 120);
      }
      return {
        data: [
          {
            x: xs,
            y: sinY,
            type: 'scatter',
            mode: 'lines',
            name: 'sin(x)',
            line: { color: '#06B6D4', width: 2.5 },
          },
          {
            x: xs,
            y: t1,
            type: 'scatter',
            mode: 'lines',
            name: 'P_1(x) = x',
            line: { color: '#F59E0B', width: 1.5, dash: 'dot' },
          },
          {
            x: xs,
            y: t3,
            type: 'scatter',
            mode: 'lines',
            name: 'P_3(x)',
            line: { color: '#A78BFA', width: 1.8, dash: 'dash' },
          },
          {
            x: xs,
            y: t5,
            type: 'scatter',
            mode: 'lines',
            name: 'P_5(x)',
            line: { color: '#10B981', width: 2 },
          },
        ],
        layout: {
          title: {
            text: 'Taylor Polynomial Comparison for sin(x) around x = 0',
            font: { size: 13, color: '#E2E8F0' },
          },
          xaxis: { title: { text: 'x' } },
          yaxis: { title: { text: 'Value' }, range: [-2.2, 2.2] },
        },
      };
    }

    if (!analysis.data) return { data: [], layout: {} };
    const xs: number[] = [];
    const fy: number[] = [];
    const dfy: number[] = [];
    for (let i = 0; i <= 180; i++) {
      const x = -3.5 + (i / 180) * 7;
      const v = analysis.data.evalF(x);
      const dv = analysis.data.evalGrad(x)[0];
      xs.push(x);
      fy.push(Number.isFinite(v) && Math.abs(v) < 500 ? v : NaN);
      dfy.push(Number.isFinite(dv) && Math.abs(dv) < 500 ? dv : NaN);
    }

    const traces: Plotly.Data[] = [
      {
        x: xs,
        y: fy,
        type: 'scatter',
        mode: 'lines',
        name: 'f(x)',
        line: { color: '#06B6D4', width: 2.5 },
      },
      {
        x: xs,
        y: dfy,
        type: 'scatter',
        mode: 'lines',
        name: "f'(x)",
        line: { color: '#A78BFA', width: 1.8, dash: 'dash' },
      },
    ];

    if (Number.isFinite(analysis.fx0) && Number.isFinite(analysis.fp0)) {
      const tx = [probeX - 1.1, probeX + 1.1];
      const ty = tx.map((x) => analysis.fx0 + analysis.fp0 * (x - probeX));
      traces.push({
        x: tx,
        y: ty,
        type: 'scatter',
        mode: 'lines',
        name: `Tangent at x=${probeX.toFixed(2)}`,
        line: { color: '#F59E0B', width: 2 },
      });
      traces.push({
        x: [probeX],
        y: [analysis.fx0],
        type: 'scatter',
        mode: 'markers',
        name: 'Probe Point',
        marker: { size: 9, color: '#F59E0B' },
      });
    }

    if (analysis.stationary.length > 0) {
      traces.push({
        x: analysis.stationary.map((p) => p.x),
        y: analysis.stationary.map((p) => p.fx),
        type: 'scatter',
        mode: 'markers',
        name: 'Stationary Pts (Num.)',
        marker: { size: 9, color: '#10B981', symbol: 'diamond' },
      });
    }

    return {
      data: traces,
      layout: {
        title: {
          text: `Function, Derivative & Tangent Line: ${analysis.data.normalized}`,
          font: { size: 13, color: '#E2E8F0' },
        },
        xaxis: { title: { text: 'x' } },
        yaxis: { title: { text: 'Value' } },
      },
    };
  }, [analysis, previewTab, probeX, seqRatio]);

  return (
    <div className="space-y-6">
      {/* Header Banner */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 sm:p-6 dark:border-slate-800 dark:bg-[#0F141D]">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <div className="font-mono text-[11px] font-semibold tracking-wider text-cyan-700 dark:text-cyan-400">
              DASHBOARD 01 · REAL ANALYSIS WORKSPACE
            </div>
            <h2 className="mt-1 font-display text-xl font-bold tracking-tight text-slate-900 sm:text-2xl dark:text-slate-100">
              MATHEMATICAL ANALYSIS LAB
            </h2>
            <p className="mt-1 text-xs sm:text-sm text-slate-600 dark:text-slate-400">
              Explore mathematical functions, derivatives, limits, sequences and real analysis concepts.
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => onNavigate('explorer')}
              className="inline-flex min-h-[40px] items-center gap-1.5 rounded-lg bg-cyan-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-cyan-500 dark:bg-cyan-500 dark:text-slate-950"
            >
              Open Function Explorer
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => onNavigate('theory_proofs')}
              className="inline-flex min-h-[40px] items-center gap-1.5 rounded-lg border border-slate-300 bg-slate-50 px-3.5 py-2 text-xs font-medium text-slate-800 hover:border-cyan-500/60 dark:border-slate-700 dark:bg-[#0B0F17] dark:text-slate-200"
            >
              Proof Laboratory
            </button>
          </div>
        </div>
      </section>

      {/* Dashboard Overview Cards (4 Required Pillars) */}
      <section aria-label="Analysis Overview Pillars" className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
        {OVERVIEW_PILLARS.map((card) => {
          const Icon = card.icon;
          return (
            <button
              key={card.id}
              type="button"
              onClick={() => onNavigate(card.id)}
              className="group flex min-h-[108px] flex-col justify-between rounded-xl border border-slate-200 bg-white p-4 text-left transition-colors hover:border-cyan-500/60 dark:border-slate-800 dark:bg-[#0F141D]"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-medium text-slate-600 dark:text-slate-400">
                  {card.title}
                </span>
                <Icon className="h-4 w-4 text-cyan-600 dark:text-cyan-400" />
              </div>
              <div className="mt-1 font-mono text-lg font-semibold text-slate-900 dark:text-slate-100">
                {card.metric}
              </div>
              <div className="mt-1 flex items-center justify-between gap-2 text-[11px] text-slate-500 dark:text-slate-400">
                <span className="truncate">{card.detail}</span>
                <ArrowRight className="h-3.5 w-3.5 shrink-0 text-cyan-700 transition-transform group-hover:translate-x-0.5 dark:text-cyan-400" />
              </div>
            </button>
          );
        })}
      </section>

      {/* Live Symbolic Probe & Interactive Visualizations */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#0F141D]">
        <div className="flex flex-col gap-3 border-b border-slate-200 pb-4 sm:flex-row sm:items-center sm:justify-between dark:border-slate-800">
          <div>
            <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
              Live Symbolic &amp; Visualization Probe
            </h3>
            <p className="text-xs text-slate-600 dark:text-slate-400">
              Switch between live function + tangent plots, sequence convergence, and Taylor polynomial comparisons.
            </p>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {(
              [
                ['function_tangent', 'Function & Tangent'],
                ['sequence', 'Sequence Plot'],
                ['taylor', 'Taylor Comparison'],
              ] as const
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                onClick={() => setPreviewTab(id)}
                className={`min-h-[36px] rounded-md border px-3 py-1.5 text-xs font-medium transition-colors ${
                  previewTab === id
                    ? 'border-cyan-500 bg-cyan-50 text-cyan-800 dark:bg-cyan-500/15 dark:text-cyan-300'
                    : 'border-slate-200 bg-slate-50 text-slate-700 hover:border-slate-300 dark:border-slate-800 dark:bg-[#0B0F17] dark:text-slate-300'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="mt-5 grid grid-cols-1 gap-5 lg:grid-cols-12">
          <div className="space-y-4 lg:col-span-5">
            {previewTab === 'function_tangent' && (
              <>
                <div className="flex flex-wrap gap-1.5">
                  {QUICK_PROBES.map((expr) => (
                    <button
                      key={expr}
                      type="button"
                      onClick={() => setProbeExpr(expr)}
                      className={`min-h-[34px] rounded border px-2 py-1 font-mono text-xs transition-colors ${
                        probeExpr === expr
                          ? 'border-cyan-500 bg-cyan-50 text-cyan-800 dark:bg-cyan-500/15 dark:text-cyan-300'
                          : 'border-slate-200 bg-slate-50 text-slate-700 hover:border-slate-300 dark:border-slate-800 dark:bg-[#0B0F17] dark:text-slate-300'
                      }`}
                    >
                      {expr}
                    </button>
                  ))}
                </div>

                <div>
                  <label htmlFor="ah-expr" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                    Inspect 1D Function f(x)
                  </label>
                  <input
                    id="ah-expr"
                    type="text"
                    value={probeExpr}
                    onChange={(e) => setProbeExpr(e.target.value)}
                    className="mt-1.5 min-h-[44px] w-full rounded-lg border border-slate-300 bg-slate-50 px-3 py-2 font-mono text-sm text-slate-900 focus:border-cyan-500 focus:outline-none dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                  />
                </div>

                <div>
                  <div className="flex justify-between text-xs">
                    <label htmlFor="ah-probex" className="font-medium text-slate-700 dark:text-slate-300">
                      Tangent Probe x₀
                    </label>
                    <span className="font-mono text-amber-700 dark:text-amber-300 tabular-nums">
                      x₀ = {probeX.toFixed(2)}
                    </span>
                  </div>
                  <input
                    id="ah-probex"
                    type="range"
                    min={-3.5}
                    max={3.5}
                    step={0.05}
                    value={probeX}
                    onChange={(e) => setProbeX(Number(e.target.value))}
                    className="mt-1.5 w-full accent-amber-500"
                  />
                </div>

                {analysis.error ? (
                  <div className="rounded-lg border border-rose-500/40 bg-rose-50 p-3 text-xs text-rose-800 dark:bg-rose-950/30 dark:text-rose-200">
                    ✖ {analysis.error}
                  </div>
                ) : (
                  analysis.data && (
                    <div className="space-y-3">
                      <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-[#0B0F17]">
                        <div className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
                          Symbolic f(x) &amp; Analytical Derivatives
                        </div>
                        <MathTex block tex={`f(x) = ${analysis.data.latexF}`} />
                        <MathTex block tex={`f'(x) = ${analysis.data.dfDxLatex}`} />
                      </div>
                      <div className="grid grid-cols-2 gap-3">
                        <MetricCard
                          label={`f(${probeX.toFixed(1)}) / f'(${probeX.toFixed(1)})`}
                          value={Number.isFinite(analysis.fx0) ? analysis.fx0.toFixed(2) : 'Undef'}
                          detail={`Slope = ${Number.isFinite(analysis.fp0) ? analysis.fp0.toFixed(2) : 'Undef'}`}
                          tone="cyan"
                        />
                        <MetricCard
                          label="Stationary Pts in [-3.5, 3.5]"
                          value={String(analysis.stationary.length)}
                          detail={`f''(x₀) = ${Number.isFinite(analysis.fxx0) ? analysis.fxx0.toFixed(2) : 'Undef'}`}
                        />
                      </div>
                    </div>
                  )
                )}
              </>
            )}

            {previewTab === 'sequence' && (
              <div className="space-y-4">
                <div className="rounded-lg border border-slate-200 bg-slate-50 p-4 dark:border-slate-800 dark:bg-[#0B0F17]">
                  <MathTex block tex="a_n = r^n, \quad |r| < 1 \implies \lim_{n \to \infty} a_n = 0" />
                  <div className="mt-3">
                    <div className="flex justify-between text-xs">
                      <label htmlFor="ah-seqr" className="font-medium text-slate-700 dark:text-slate-300">
                        Ratio r
                      </label>
                      <span className="font-mono text-cyan-700 dark:text-cyan-300">
                        r = {seqRatio.toFixed(2)} ({Math.abs(seqRatio) < 1 ? 'Converges to 0' : 'Does not decay to 0'})
                      </span>
                    </div>
                    <input
                      id="ah-seqr"
                      type="range"
                      min={-1.15}
                      max={1.15}
                      step={0.05}
                      value={seqRatio}
                      onChange={(e) => setSeqRatio(Number(e.target.value))}
                      className="mt-2 w-full accent-cyan-500"
                    />
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => onNavigate('theory_sequences')}
                  className="inline-flex min-h-[40px] w-full items-center justify-center gap-1.5 rounded-lg border border-cyan-500/50 bg-cyan-50 px-3 py-2 text-xs font-semibold text-cyan-800 hover:bg-cyan-100 dark:bg-cyan-500/15 dark:text-cyan-300"
                >
                  Open Full Sequence &amp; ε–N Analyzer
                  <ArrowRight className="h-3.5 w-3.5" />
                </button>
              </div>
            )}

            {previewTab === 'taylor' && (
              <div className="space-y-4">
                <div className="rounded-lg border border-slate-200 bg-slate-50 p-4 dark:border-slate-800 dark:bg-[#0B0F17]">
                  <MathTex
                    block
                    tex="\sin(x) \approx P_5(x) = x - \frac{x^3}{3!} + \frac{x^5}{5!}"
                  />
                  <p className="mt-2 text-xs leading-relaxed text-slate-600 dark:text-slate-400">
                    Higher-degree Taylor polynomials expand the interval of accurate approximation around x = 0 while bounding remainder |R_k(x)| via Lagrange&apos;s theorem.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => onNavigate('theory_taylor')}
                  className="inline-flex min-h-[40px] w-full items-center justify-center gap-1.5 rounded-lg border border-cyan-500/50 bg-cyan-50 px-3 py-2 text-xs font-semibold text-cyan-800 hover:bg-cyan-100 dark:bg-cyan-500/15 dark:text-cyan-300"
                >
                  Open Interactive Taylor Lab (k = 1..5)
                  <ArrowRight className="h-3.5 w-3.5" />
                </button>
              </div>
            )}
          </div>

          <div className="lg:col-span-7">
            <PlotlyChart data={previewPlot.data} layout={previewPlot.layout} height={340} />
          </div>
        </div>
      </section>

      {/* Interactive Workspace Cards (All Real Modules) */}
      <section className="space-y-3">
        <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
          Interactive Real Analysis Workspaces
        </h3>
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {WORKSPACE_MODULES.map((tool) => {
            const Icon = tool.icon;
            return (
              <button
                key={tool.step + tool.title}
                type="button"
                onClick={() => onNavigate(tool.id)}
                className="group flex min-h-[124px] flex-col justify-between rounded-xl border border-slate-200 bg-white p-4 text-left transition-colors hover:border-cyan-500/60 dark:border-slate-800 dark:bg-[#0F141D]"
              >
                <div>
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-[11px] font-semibold text-cyan-700 dark:text-cyan-400">
                      Module {tool.step}
                    </span>
                    <Icon className="h-4 w-4 shrink-0 text-slate-400 group-hover:text-cyan-600 dark:group-hover:text-cyan-400" />
                  </div>
                  <div className="mt-1 font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                    {tool.title}
                  </div>
                  <p className="mt-1.5 text-xs leading-relaxed text-slate-600 dark:text-slate-400">
                    {tool.description}
                  </p>
                </div>
                <div className="mt-3 inline-flex items-center gap-1 text-xs font-medium text-cyan-700 dark:text-cyan-400">
                  Open tool
                  <ArrowRight className="h-3.5 w-3.5 transition-transform group-hover:translate-x-0.5" />
                </div>
              </button>
            );
          })}
        </div>
      </section>
    </div>
  );
}
