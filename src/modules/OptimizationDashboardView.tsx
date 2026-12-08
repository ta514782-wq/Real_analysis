import {
  Activity,
  ArrowRight,
  Box,
  GitCompare,
  Grid,
  Layers,
  Sliders,
} from 'lucide-react';
import { useMemo, useState } from 'react';
import { MetricCard } from '../components/MetricCard';
import { PlotlyChart } from '../components/PlotlyChart';
import type { SimulatorHandoffPayload } from '../core/appSettings';
import type { SavedExperiment } from '../core/experimentStorage';
import { analyzeExpression } from '../core/mathematics';
import type { ActiveWorkspaceId } from '../core/navigation';
import { OptimizerAlgorithm, runGradientDescent2D } from '../core/optimizers';
import { useTheme } from '../core/themeContext';

interface OptimizationDashboardViewProps {
  experiments: SavedExperiment[];
  onNavigate: (id: ActiveWorkspaceId) => void;
  onReopenExperiment: (payload: SimulatorHandoffPayload) => void;
}

const BENCH_PRESETS = [
  { label: 'Anisotropic Bowl · x² + 2y²', displayExpr: 'x² + 2y²', expr: 'x**2 + 2*y**2', x0: 4, y0: -3, alpha: 0.1, bound: 4.5 },
  { label: 'Ill-Conditioned · x² + 8y²', displayExpr: 'x² + 8y²', expr: 'x**2 + 8*y**2', x0: 3.5, y0: 1.5, alpha: 0.09, bound: 4.2 },
  { label: 'Non-Convex Double Well · x⁴ − 2x² + y²', displayExpr: 'x⁴ − 2x² + y²', expr: 'x**4 - 2*x**2 + y**2', x0: 1.8, y0: 1.4, alpha: 0.05, bound: 2.6 },
];

const ALGOS: { id: OptimizerAlgorithm; name: string; color: string }[] = [
  { id: 'gd', name: 'Batch GD', color: '#2563EB' },
  { id: 'momentum', name: 'Momentum', color: '#D97706' },
  { id: 'rmsprop', name: 'RMSProp', color: '#7C3AED' },
  { id: 'adam', name: 'Adam', color: '#0D9488' },
];

const OPTIMIZATION_TOOLS: {
  id: ActiveWorkspaceId;
  title: string;
  desc: string;
  icon: typeof Activity;
}[] = [
  {
    id: 'simulator',
    title: 'Gradient Descent Simulator',
    desc: 'Interactive step playback, Classical vs Subgradient mode & console log',
    icon: Activity,
  },
  {
    id: 'multivariable3d',
    title: 'Multivariable Optimization',
    desc: '3D surface bowls, contour descent fields & multi-start racing',
    icon: Box,
  },
  {
    id: 'hessian',
    title: 'Hessian Analyzer',
    desc: '2×2 Hessian eigenvalues, damped Newton roots & saddle diagnosis',
    icon: Grid,
  },
  {
    id: 'hessian',
    title: 'Convexity Analyzer',
    desc: 'Domain-coverage-aware grid convexity & definiteness verification',
    icon: Layers,
  },
  {
    id: 'convergence',
    title: 'Convergence Rate Analyzer',
    desc: 'Contraction regimes across α & empirical tail ratio analysis',
    icon: GitCompare,
  },
  {
    id: 'multivariable3d',
    title: 'Optimizer Comparison',
    desc: 'Side-by-side 3D trajectories & gradient norm benchmarking',
    icon: Sliders,
  },
];

export function OptimizationDashboardView({
  experiments,
  onNavigate,
  onReopenExperiment,
}: OptimizationDashboardViewProps) {
  const { theme } = useTheme();
  const isDark = theme === 'dark';

  const [presetIdx, setPresetIdx] = useState(0);
  const activePreset = BENCH_PRESETS[presetIdx] ?? BENCH_PRESETS[0];
  const [selectedOptimizer, setSelectedOptimizer] = useState<OptimizerAlgorithm>('adam');
  const [alpha, setAlpha] = useState(activePreset.alpha);
  const [maxIter, setMaxIter] = useState(120);

  const savedOptRuns = useMemo(
    () => experiments.filter((e) => (e.category ?? 'Optimization') === 'Optimization'),
    [experiments]
  );

  const bestSavedRun = useMemo(() => {
    const finiteRuns = savedOptRuns.filter((e) => Number.isFinite(e.finalLoss));
    if (finiteRuns.length === 0) return null;
    return finiteRuns.slice().sort((a, b) => a.finalLoss - b.finalLoss)[0];
  }, [savedOptRuns]);

  const benchmark = useMemo(() => {
    return ALGOS.map((a) => {
      const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
      try {
        const res = runGradientDescent2D(
          activePreset.expr,
          activePreset.x0,
          activePreset.y0,
          alpha,
          maxIter,
          1e-6,
          a.id
        );
        const elapsedMs = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
        return { ...a, res, elapsedMs, error: null as string | null };
      } catch (err) {
        const elapsedMs = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
        return {
          ...a,
          res: null,
          elapsedMs,
          error: err instanceof Error ? err.message : 'Run failed',
        };
      }
    });
  }, [activePreset, alpha, maxIter]);

  const validRuns = benchmark.filter((b) => b.res !== null);
  const selectedBenchRun =
    benchmark.find((b) => b.id === selectedOptimizer) ?? validRuns[0] ?? null;

  const lossChart = useMemo((): { data: Plotly.Data[]; layout: Partial<Plotly.Layout> } => {
    return {
      data: validRuns.map((item) => ({
        x: item.res!.history.map((h) => h.iteration),
        y: item.res!.history.map((h) => Math.max(Math.abs(h.fxy), 1e-16)),
        type: 'scatter',
        mode: 'lines',
        name: item.name,
        line: {
          color: item.color,
          width: item.id === selectedOptimizer ? 3 : 2,
        },
      })),
      layout: {
        title: {
          text: `1. Objective |f(Xₙ)| vs Iterations (${activePreset.displayExpr})`,
          font: { size: 13 },
        },
        xaxis: { title: { text: 'Iteration n' } },
        yaxis: { title: { text: '|f(Xₙ)| (log)' }, type: 'log' },
      },
    };
  }, [validRuns, activePreset.displayExpr, selectedOptimizer]);

  const gradChart = useMemo((): { data: Plotly.Data[]; layout: Partial<Plotly.Layout> } => {
    return {
      data: validRuns.map((item) => ({
        x: item.res!.history.map((h) => h.iteration),
        y: item.res!.history.map((h) => Math.max(h.gradNorm, 1e-16)),
        type: 'scatter',
        mode: 'lines',
        name: item.name,
        line: {
          color: item.color,
          width: item.id === selectedOptimizer ? 3 : 2,
        },
      })),
      layout: {
        title: {
          text: '2. Gradient Norm ‖∇f(Xₙ)‖ vs Iterations (Log)',
          font: { size: 13 },
        },
        xaxis: { title: { text: 'Iteration n' } },
        yaxis: { title: { text: '‖∇f(Xₙ)‖' }, type: 'log' },
      },
    };
  }, [validRuns, selectedOptimizer]);

  const pathChart = useMemo((): { data: Plotly.Data[]; layout: Partial<Plotly.Layout> } => {
    const bound = activePreset.bound;
    const gridN = 36;
    const gx: number[] = [];
    const gy: number[] = [];
    const gz: number[][] = [];
    const exprObj = analyzeExpression(activePreset.expr, { allowedDimensions: [2] });

    for (let i = 0; i < gridN; i++) {
      const v = -bound + (i / (gridN - 1)) * (2 * bound);
      gx.push(v);
      gy.push(v);
    }
    for (let j = 0; j < gridN; j++) {
      const row: number[] = [];
      for (let i = 0; i < gridN; i++) {
        const val = exprObj.evalF(gx[i], gy[j]);
        row.push(Number.isFinite(val) && Math.abs(val) < 1e4 ? val : NaN);
      }
      gz.push(row);
    }

    const traces: Plotly.Data[] = [
      {
        x: gx,
        y: gy,
        z: gz,
        type: 'contour',
        colorscale: isDark ? 'Cividis' : 'YlGnBu',
        showscale: false,
        opacity: 0.72,
        contours: { coloring: 'heatmap' },
        name: 'f(x, y)',
      },
      ...validRuns.map((item) => ({
        x: item.res!.history.map((h) => h.x),
        y: item.res!.history.map((h) => h.y),
        type: 'scatter' as const,
        mode: 'lines+markers' as const,
        name: item.name,
        line: { color: item.color, width: item.id === selectedOptimizer ? 3 : 2 },
        marker: { size: 4, color: item.color },
      })),
      {
        x: [activePreset.x0],
        y: [activePreset.y0],
        type: 'scatter',
        mode: 'markers',
        name: 'Start X₀',
        marker: {
          size: 10,
          color: isDark ? '#FFFFFF' : '#F43F5E',
          line: { color: '#0F172A', width: 1.5 },
        },
      },
    ];

    return {
      data: traces,
      layout: {
        title: {
          text: `3. 2D Optimization Path on Contour (${activePreset.displayExpr})`,
          font: { size: 13 },
        },
        xaxis: { title: { text: 'x' }, range: [-bound, bound] },
        yaxis: { title: { text: 'y' }, range: [-bound, bound] },
      },
    };
  }, [activePreset, validRuns, isDark, selectedOptimizer]);

  const perfChart = useMemo((): { data: Plotly.Data[]; layout: Partial<Plotly.Layout> } => {
    return {
      data: [
        {
          x: validRuns.map((r) => r.name),
          y: validRuns.map((r) => r.res!.totalIterations),
          type: 'bar',
          name: 'Iterations Executed',
          marker: { color: validRuns.map((r) => r.color) },
        },
      ],
      layout: {
        title: {
          text: '4. Optimizer Performance Comparison (Iterations to Stop)',
          font: { size: 13 },
        },
        xaxis: { title: { text: 'Optimizer' } },
        yaxis: { title: { text: 'Iterations' } },
      },
    };
  }, [validRuns]);

  return (
    <div className="space-y-6">
      {/* Header & Shared Benchmark Controls */}
      <section className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#151B26]">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <h2 className="font-display text-lg font-semibold tracking-tight text-slate-900 sm:text-xl dark:text-slate-100">
              Optimization Analytics
            </h2>
            <p className="mt-1 text-xs sm:text-sm text-slate-600 dark:text-slate-400">
              Compare gradient-based optimization trajectories, Hessian curvature, and empirical convergence rates.
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() =>
                onReopenExperiment({
                  expression: activePreset.expr,
                  x0: activePreset.x0,
                  y0: activePreset.y0,
                  alpha,
                  maxIterations: maxIter,
                  tolerance: 1e-6,
                  algorithm: selectedOptimizer,
                  label: `${selectedOptimizer.toUpperCase()} (${activePreset.expr})`,
                })
              }
              className="inline-flex min-h-[40px] items-center gap-1.5 rounded-md bg-blue-700 px-3.5 py-2 text-xs font-semibold text-white transition-colors hover:bg-blue-800 dark:bg-blue-600 dark:hover:bg-blue-500"
            >
              Open in Step Simulator
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => onNavigate('experiments')}
              className="inline-flex min-h-[40px] items-center gap-1.5 rounded-md border border-slate-300 bg-slate-50 px-3.5 py-2 text-xs font-medium text-slate-800 hover:border-blue-500/60 dark:border-slate-700 dark:bg-[#11161F] dark:text-slate-200"
            >
              Saved Runs ({savedOptRuns.length})
            </button>
          </div>
        </div>

        <div className="mt-5 grid grid-cols-1 gap-4 md:grid-cols-4">
          <div>
            <label htmlFor="od-preset" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
              Objective Surface f(x, y)
            </label>
            <select
              id="od-preset"
              value={presetIdx}
              onChange={(e) => {
                const idx = Number(e.target.value);
                setPresetIdx(idx);
                setAlpha(BENCH_PRESETS[idx].alpha);
              }}
              className="mt-1.5 min-h-[44px] w-full rounded-md border border-slate-300 bg-slate-50 px-3 py-2 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-[#0D1117] dark:text-slate-100"
            >
              {BENCH_PRESETS.map((p, i) => (
                <option key={p.expr} value={i}>
                  {p.label}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label htmlFor="od-opt" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
              Selected Focus Optimizer
            </label>
            <select
              id="od-opt"
              value={selectedOptimizer}
              onChange={(e) => setSelectedOptimizer(e.target.value as OptimizerAlgorithm)}
              className="mt-1.5 min-h-[44px] w-full rounded-md border border-slate-300 bg-slate-50 px-3 py-2 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-[#0D1117] dark:text-slate-100"
            >
              {ALGOS.map((a) => (
                <option key={a.id} value={a.id}>
                  {a.name}
                </option>
              ))}
            </select>
          </div>

          <div>
            <div className="flex justify-between text-xs">
              <label htmlFor="od-alpha" className="font-medium text-slate-700 dark:text-slate-300">
                Shared Learning Rate α
              </label>
              <span className="font-mono text-blue-700 dark:text-blue-300 tabular-nums">{alpha.toFixed(3)}</span>
            </div>
            <input
              id="od-alpha"
              type="range"
              min={0.01}
              max={0.25}
              step={0.01}
              value={alpha}
              onChange={(e) => setAlpha(Number(e.target.value))}
              className="mt-3 w-full accent-blue-700 dark:accent-blue-500"
            />
          </div>

          <div>
            <div className="flex justify-between text-xs">
              <label htmlFor="od-iter" className="font-medium text-slate-700 dark:text-slate-300">
                Max Iterations
              </label>
              <span className="font-mono text-blue-700 dark:text-blue-300 tabular-nums">{maxIter}</span>
            </div>
            <input
              id="od-iter"
              type="range"
              min={30}
              max={300}
              step={10}
              value={maxIter}
              onChange={(e) => setMaxIter(Number(e.target.value))}
              className="mt-3 w-full accent-blue-700 dark:accent-blue-500"
            />
          </div>
        </div>
      </section>

      {/* Dashboard Overview Cards */}
      <section className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <MetricCard
          label="Total Optimization Runs"
          value={String(savedOptRuns.length)}
          detail={
            savedOptRuns.length > 0
              ? 'Stored in local Experiment Workspace'
              : 'Empty · Save runs in Experiment Workspace'
          }
          tone="blue"
        />
        <MetricCard
          label="Best Objective Value"
          value={
            bestSavedRun
              ? bestSavedRun.finalLoss.toExponential(3)
              : selectedBenchRun?.res
              ? selectedBenchRun.res.finalFxy.toExponential(3)
              : 'No data'
          }
          detail={
            bestSavedRun
              ? `Saved: ${bestSavedRun.name}`
              : 'No saved runs yet · showing live probe f(X*)'
          }
          tone={bestSavedRun ? 'emerald' : 'default'}
        />
        <MetricCard
          label="Selected Optimizer"
          value={selectedBenchRun?.name ?? selectedOptimizer.toUpperCase()}
          detail={`X₀ = (${activePreset.x0}, ${activePreset.y0}), α = ${alpha.toFixed(3)}`}
        />
        <MetricCard
          label="Convergence Status"
          value={selectedBenchRun?.res?.statusLabel ?? 'Error'}
          detail={
            selectedBenchRun?.res
              ? `${selectedBenchRun.res.totalIterations} / ${maxIter} iters · ${selectedBenchRun.elapsedMs.toFixed(2)} ms`
              : selectedBenchRun?.error ?? undefined
          }
          tone={
            selectedBenchRun?.res?.status.startsWith('converged')
              ? 'emerald'
              : selectedBenchRun?.res?.status === 'diverged'
              ? 'rose'
              : 'amber'
          }
        />
      </section>

      {/* Main Visualizations */}
      <section className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <PlotlyChart data={lossChart.data} layout={lossChart.layout} height={350} />
        <PlotlyChart data={gradChart.data} layout={gradChart.layout} height={350} />
        <PlotlyChart data={pathChart.data} layout={pathChart.layout} height={360} />
        <PlotlyChart data={perfChart.data} layout={perfChart.layout} height={360} />
      </section>

      {/* Optimizer Performance Breakdown Table */}
      <section className="rounded-lg border border-slate-200 bg-white dark:border-slate-800 dark:bg-[#151B26]">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-4 py-3 dark:border-slate-800">
          <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
            Optimizer Comparison ({activePreset.displayExpr}, X₀ = ({activePreset.x0}, {activePreset.y0}))
          </h3>
          <span className="text-[11px] text-slate-500 dark:text-slate-400">
            2D continuous runs compare Batch GD, Momentum, RMSProp &amp; Adam; SGD &amp; Mini-Batch GD run on empirical-risk datasets in Machine Learning Laboratory.
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left font-mono text-xs tabular-nums">
            <thead className="bg-slate-50 text-slate-600 dark:bg-[#11161F] dark:text-slate-400">
              <tr>
                <th className="px-4 py-2.5 font-medium">Optimizer</th>
                <th className="px-4 py-2.5 font-medium">Final Loss</th>
                <th className="px-4 py-2.5 font-medium">Iterations</th>
                <th className="px-4 py-2.5 font-medium">Gradient Norm</th>
                <th className="px-4 py-2.5 font-medium">Exec Time</th>
                <th className="px-4 py-2.5 font-medium">Stopping Reason</th>
                <th className="px-4 py-2.5 font-medium">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 text-slate-800 dark:divide-slate-800/80 dark:text-slate-200">
              {benchmark.map((row) => (
                <tr key={row.id} className="hover:bg-slate-50 dark:hover:bg-slate-800/30">
                  <td className="px-4 py-2.5 font-sans font-semibold">
                    <span
                      className="mr-2 inline-block h-3 w-1 align-middle rounded-xs"
                      style={{ backgroundColor: row.color }}
                    />
                    {row.name}
                  </td>
                  <td className="px-4 py-2.5">
                    {row.res && Number.isFinite(row.res.finalFxy)
                      ? row.res.finalFxy.toExponential(3)
                      : 'Non-finite'}
                  </td>
                  <td className="px-4 py-2.5">{row.res ? row.res.totalIterations : '—'}</td>
                  <td className="px-4 py-2.5">
                    {row.res && Number.isFinite(row.res.finalGradNorm)
                      ? row.res.finalGradNorm.toExponential(3)
                      : 'NaN'}
                  </td>
                  <td className="px-4 py-2.5 text-slate-500 dark:text-slate-400">
                    {row.elapsedMs.toFixed(2)} ms
                  </td>
                  <td className="px-4 py-2.5 font-sans">{row.res?.statusLabel ?? row.error}</td>
                  <td className="px-4 py-2.5 font-sans">
                    <button
                      type="button"
                      onClick={() =>
                        onReopenExperiment({
                          expression: activePreset.expr,
                          x0: activePreset.x0,
                          y0: activePreset.y0,
                          alpha,
                          maxIterations: maxIter,
                          tolerance: 1e-6,
                          algorithm: row.id,
                          label: `${row.name} (${activePreset.expr})`,
                        })
                      }
                      className="text-blue-700 hover:underline dark:text-blue-400"
                    >
                      Inspect in Simulator
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Optimization Tools Directory */}
      <section className="space-y-3">
        <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
          Optimization Laboratories &amp; Simulators
        </h3>
        <div className="grid grid-cols-1 gap-px overflow-hidden rounded-lg border border-slate-200 bg-slate-200 sm:grid-cols-2 lg:grid-cols-3 dark:border-slate-800 dark:bg-slate-800">
          {OPTIMIZATION_TOOLS.map((tool) => {
            const Icon = tool.icon;
            return (
              <button
                key={tool.title}
                type="button"
                onClick={() => onNavigate(tool.id)}
                className="group flex flex-col justify-between bg-white p-4 text-left transition-colors hover:bg-slate-50 dark:bg-[#151B26] dark:hover:bg-[#19202D]"
              >
                <div>
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                      {tool.title}
                    </span>
                    <Icon className="h-4 w-4 shrink-0 text-slate-400 group-hover:text-blue-700 dark:group-hover:text-blue-400" />
                  </div>
                  <p className="mt-1 text-xs leading-relaxed text-slate-600 dark:text-slate-400">
                    {tool.desc}
                  </p>
                </div>
                <div className="mt-3 inline-flex items-center gap-1 text-xs font-medium text-blue-700 dark:text-blue-400">
                  Open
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
