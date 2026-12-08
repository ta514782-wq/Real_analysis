import {
  Activity,
  ArrowRight,
  BookOpen,
  Box,
  BrainCircuit,
  Briefcase,
  FileText,
  FlaskConical,
  FolderKanban,
  Gauge,
  LineChart,
  Pause,
  Play,
  Plus,
  RotateCcw,
  StepForward,
} from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import { MathTex } from '../components/MathTex';
import { PlotlyChart } from '../components/PlotlyChart';
import type { SimulatorHandoffPayload } from '../core/appSettings';
import type { SavedExperiment } from '../core/experimentStorage';
import { analyzeExpression } from '../core/mathematics';
import type { ActiveWorkspaceId } from '../core/navigation';
import { runGradientDescent1D } from '../core/optimizers';
import { useTheme } from '../core/themeContext';

interface OverviewDashboardViewProps {
  experiments: SavedExperiment[];
  onNavigate: (id: ActiveWorkspaceId) => void;
  onReopenExperiment: (payload: SimulatorHandoffPayload) => void;
}

type SandboxPreset = {
  id: string;
  label: string;
  expression: string;
  x0: number;
  alpha: number;
  steps: number;
};

const SANDBOX_PRESETS: SandboxPreset[] = [
  {
    id: 'quadratic',
    label: 'Quadratic Valley',
    expression: 'x^2 - 2*x + 2',
    x0: -2.6,
    alpha: 0.18,
    steps: 24,
  },
  {
    id: 'double_well',
    label: 'Non-Convex Well',
    expression: '0.25*x^4 - 1.5*x^2 + 0.4*x + 2',
    x0: -2.4,
    alpha: 0.12,
    steps: 30,
  },
  {
    id: 'trig_bowl',
    label: 'Sinusoidal Bowl',
    expression: '0.35*x^2 + sin(2*x)',
    x0: 2.8,
    alpha: 0.14,
    steps: 30,
  },
  {
    id: 'steep_quartic',
    label: 'Flat Quartic',
    expression: '0.2*x^4 + 1',
    x0: 2.2,
    alpha: 0.15,
    steps: 30,
  },
];

type ModuleFilter = 'All' | 'Mathematical Analysis' | 'Optimization' | 'Machine Learning' | 'Research & Workspace';

const MODULE_FILTERS: ModuleFilter[] = [
  'All',
  'Mathematical Analysis',
  'Optimization',
  'Machine Learning',
  'Research & Workspace',
];

const CORE_MODULES: {
  id: ActiveWorkspaceId;
  title: string;
  domain: string;
  filterGroup: Exclude<ModuleFilter, 'All'>;
  description: string;
  icon: typeof Activity;
}[] = [
  {
    id: 'explorer',
    title: 'Function Explorer',
    domain: 'Mathematical Analysis',
    filterGroup: 'Mathematical Analysis',
    description:
      'Plot 1D curves and 2D surfaces with symbolic derivatives, tangent probes, and stationary points.',
    icon: LineChart,
  },
  {
    id: 'theory_epsdelta',
    title: 'Epsilon–Delta Visualizer',
    domain: 'Mathematical Analysis',
    filterGroup: 'Mathematical Analysis',
    description:
      'Inspect ε target bands and δ neighborhoods around limit points, including jump counterexamples.',
    icon: BookOpen,
  },
  {
    id: 'simulator',
    title: 'Gradient Descent Simulator',
    domain: 'Optimization',
    filterGroup: 'Optimization',
    description:
      'Step through 1D and 2D trajectories with Classical vs Subgradient modes and live event traces.',
    icon: Activity,
  },
  {
    id: 'multivariable3d',
    title: 'Multivariable 3D Lab',
    domain: 'Optimization',
    filterGroup: 'Optimization',
    description:
      'Explore 3D loss surfaces, 2D gradient density heatmaps, and multi-optimizer paths.',
    icon: Box,
  },
  {
    id: 'ml',
    title: 'ML Studio',
    domain: 'Machine Learning',
    filterGroup: 'Machine Learning',
    description:
      'Import RFC-4180 CSV datasets, split train/validation sets, and train regression or logistic models.',
    icon: BrainCircuit,
  },
  {
    id: 'research',
    title: 'Documentation & Benchmarks',
    domain: 'Research',
    filterGroup: 'Research & Workspace',
    description:
      'KaTeX mathematical model reference, 4-dataset benchmark suite, and notebook notation glossary.',
    icon: FlaskConical,
  },
  {
    id: 'practical_apps',
    title: 'Applied Modeling Cases',
    domain: 'Applications',
    filterGroup: 'Research & Workspace',
    description:
      'Execute live optimization and regression models for batch sizing, valuation, calibration, and α stability.',
    icon: Briefcase,
  },
  {
    id: 'impact',
    title: 'Performance & Validation',
    domain: 'Validation',
    filterGroup: 'Research & Workspace',
    description:
      'Review live precision benchmarks, runtime metrics, and analytical contraction reproducibility.',
    icon: Gauge,
  },
  {
    id: 'reports',
    title: 'PDF & CSV Report Builder',
    domain: 'Workspace',
    filterGroup: 'Research & Workspace',
    description:
      'Generate multi-page laboratory PDF reports with charts and formula-safe CSV iteration logs.',
    icon: FileText,
  },
];

export function OverviewDashboardView({
  experiments,
  onNavigate,
  onReopenExperiment,
}: OverviewDashboardViewProps) {
  const { theme } = useTheme();
  const isDark = theme === 'dark';

  // Interactive Front-View Calculus & Descent Sandbox state
  const [expression, setExpression] = useState(SANDBOX_PRESETS[0].expression);
  const [x0, setX0] = useState(SANDBOX_PRESETS[0].x0);
  const [alpha, setAlpha] = useState(SANDBOX_PRESETS[0].alpha);
  const [maxSteps, setMaxSteps] = useState(SANDBOX_PRESETS[0].steps);
  const [activeStep, setActiveStep] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [chartTab, setChartTab] = useState<'curve' | 'convergence'>('curve');
  const [moduleFilter, setModuleFilter] = useState<ModuleFilter>('All');

  const recentExperiments = experiments.slice(0, 4);

  const sandboxCompute = useMemo(() => {
    try {
      const analysis = analyzeExpression(expression, { allowedDimensions: [1] });
      const sim = runGradientDescent1D(expression, x0, alpha, maxSteps, 1e-6, 'both', 'classical');
      return {
        error: null as string | null,
        analysis,
        sim,
      };
    } catch (err) {
      return {
        error: err instanceof Error ? err.message : 'Unable to parse 1D expression in x.',
        analysis: null,
        sim: null,
      };
    }
  }, [expression, x0, alpha, maxSteps]);

  const maxStepIdx = Math.max(0, (sandboxCompute.sim?.history.length ?? 1) - 1);
  const clampedStep = Math.min(activeStep, maxStepIdx);

  useEffect(() => {
    if (!isPlaying) return;
    if (clampedStep >= maxStepIdx) {
      setIsPlaying(false);
      return;
    }
    const timer = window.setInterval(() => {
      setActiveStep((prev) => {
        if (prev >= maxStepIdx) {
          setIsPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, 240);
    return () => window.clearInterval(timer);
  }, [isPlaying, clampedStep, maxStepIdx]);

  const currentRecord = sandboxCompute.sim?.history[clampedStep] ?? null;

  const curveChartSpec = useMemo(() => {
    if (!sandboxCompute.analysis || !sandboxCompute.sim || sandboxCompute.sim.history.length === 0) {
      return null;
    }
    const historySlice = sandboxCompute.sim.history.slice(0, clampedStep + 1);
    const finiteTrajX = historySlice
      .map((h) => h.x)
      .filter((v) => Number.isFinite(v) && Math.abs(v) <= 8);
    const minTraj = Math.min(...finiteTrajX, x0, -3.5);
    const maxTraj = Math.max(...finiteTrajX, x0, 3.5);
    const span = Math.min(16, Math.max(7, (maxTraj - minTraj) * 1.25));
    const center = 0.5 * (minTraj + maxTraj);
    const xStart = center - span * 0.5;
    const xEnd = center + span * 0.5;

    const curveX: number[] = [];
    const curveY: number[] = [];
    for (let i = 0; i <= 140; i++) {
      const xv = xStart + (i / 140) * (xEnd - xStart);
      const yv = sandboxCompute.analysis.evalF(xv);
      curveX.push(xv);
      curveY.push(Number.isFinite(yv) && Math.abs(yv) < 500 ? yv : Number.NaN);
    }

    const visibleHistory = historySlice.filter(
      (h) => Number.isFinite(h.x) && Number.isFinite(h.fx) && Math.abs(h.x) <= 10 && Math.abs(h.fx) < 500
    );

    const traces: Plotly.Data[] = [
      {
        x: curveX,
        y: curveY,
        type: 'scatter',
        mode: 'lines',
        name: 'f(x)',
        line: { color: '#2563EB', width: 2.4 },
      },
      {
        x: visibleHistory.map((h) => h.x),
        y: visibleHistory.map((h) => h.fx),
        type: 'scatter',
        mode: 'lines+markers',
        name: `Path (0..${clampedStep})`,
        line: { color: '#0D9488', width: 1.8, dash: 'dot' },
        marker: { size: 6, color: '#0D9488' },
      },
    ];

    if (
      currentRecord &&
      Number.isFinite(currentRecord.x) &&
      Number.isFinite(currentRecord.fx) &&
      Number.isFinite(currentRecord.grad) &&
      Math.abs(currentRecord.fx) < 500
    ) {
      const tanHalf = span * 0.16;
      traces.push({
        x: [currentRecord.x - tanHalf, currentRecord.x + tanHalf],
        y: [
          currentRecord.fx - currentRecord.grad * tanHalf,
          currentRecord.fx + currentRecord.grad * tanHalf,
        ],
        type: 'scatter',
        mode: 'lines',
        name: `Tangent f'=${currentRecord.grad.toFixed(2)}`,
        line: { color: '#D97706', width: 2, dash: 'dash' },
      });

      traces.push({
        x: [currentRecord.x],
        y: [currentRecord.fx],
        type: 'scatter',
        mode: 'markers',
        name: `Step ${clampedStep}`,
        marker: {
          size: 10,
          color: '#E11D48',
          line: { color: isDark ? '#0D1117' : '#FFFFFF', width: 1.8 },
        },
      });
    }

    return {
      data: traces,
      layout: {
        xaxis: { title: { text: 'x' }, range: [xStart, xEnd] },
        yaxis: { title: { text: 'f(x)' } },
      } as Partial<Plotly.Layout>,
    };
  }, [sandboxCompute, clampedStep, currentRecord, x0, isDark]);

  const convergenceChartSpec = useMemo(() => {
    if (!sandboxCompute.sim || sandboxCompute.sim.history.length === 0) return null;
    const hist = sandboxCompute.sim.history;
    return {
      data: [
        {
          x: hist.map((h) => h.iteration),
          y: hist.map((h) => h.fx),
          type: 'scatter',
          mode: 'lines+markers',
          name: 'Objective f(xₙ)',
          line: { color: '#2563EB', width: 2.2 },
          marker: { size: 5 },
        },
        {
          x: hist.map((h) => h.iteration),
          y: hist.map((h) => Math.max(h.absGrad, 1e-12)),
          type: 'scatter',
          mode: 'lines',
          name: "|f'(xₙ)|",
          yaxis: 'y2',
          line: { color: '#0D9488', width: 2, dash: 'dash' },
        },
      ] as Plotly.Data[],
      layout: {
        xaxis: { title: { text: 'Iteration n' } },
        yaxis: { title: { text: 'f(xₙ)' } },
        yaxis2: {
          title: { text: "|f'(xₙ)|" },
          overlaying: 'y',
          side: 'right',
          type: 'log',
        },
      } as Partial<Plotly.Layout>,
    };
  }, [sandboxCompute]);

  const filteredModules = useMemo(() => {
    if (moduleFilter === 'All') return CORE_MODULES;
    return CORE_MODULES.filter((m) => m.filterGroup === moduleFilter);
  }, [moduleFilter]);

  const applyPreset = (preset: SandboxPreset) => {
    setIsPlaying(false);
    setExpression(preset.expression);
    setX0(preset.x0);
    setAlpha(preset.alpha);
    setMaxSteps(preset.steps);
    setActiveStep(0);
  };

  return (
    <div className="space-y-6">
      {/* Compact Workspace Header */}
      <section className="flex flex-col gap-3 border-b border-slate-200 pb-4 lg:flex-row lg:items-center lg:justify-between dark:border-slate-800">
        <div className="max-w-2xl space-y-1">
          <h2 className="font-display text-xl font-bold tracking-tight text-slate-900 sm:text-2xl dark:text-slate-100">
            Real Analysis, Optimization &amp; Machine Learning Workbench
          </h2>
          <p className="text-xs sm:text-sm leading-relaxed text-slate-600 dark:text-slate-400">
            Explore symbolic derivatives, tangent geometry, and live gradient descent directly below, or jump into any specialized laboratory module.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() =>
              onReopenExperiment({
                expression,
                x0,
                y0: 0,
                alpha,
                maxIterations: maxSteps,
                tolerance: 1e-6,
                algorithm: 'gd',
                label: 'Overview Quick Sandbox',
              })
            }
            className="flex min-h-[40px] items-center gap-2 rounded-md bg-blue-700 px-4 py-2 text-xs font-semibold text-white transition-colors hover:bg-blue-800 dark:bg-blue-600 dark:hover:bg-blue-500 whitespace-nowrap"
          >
            <Play className="h-3.5 w-3.5" />
            Open in Full Simulator
          </button>
          <button
            type="button"
            onClick={() => onNavigate('analysis_hub')}
            className="flex min-h-[40px] items-center gap-2 rounded-md border border-slate-300 bg-white px-4 py-2 text-xs font-medium text-slate-800 transition-colors hover:border-slate-400 dark:border-slate-700 dark:bg-[#151B26] dark:text-slate-200 dark:hover:border-slate-600 whitespace-nowrap"
          >
            Analysis Workbench
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>
      </section>

      {/* Interactive Live Calculus & Descent Sandbox */}
      <section
        aria-label="Interactive Calculus and Descent Sandbox"
        className="grid grid-cols-1 gap-5 lg:grid-cols-12"
      >
        {/* Left Control & Symbolic Panel */}
        <div className="flex flex-col justify-between space-y-4 rounded-lg border border-slate-200 bg-white p-4 sm:p-5 lg:col-span-5 dark:border-slate-800 dark:bg-[#151B26]">
          <div className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                Interactive Function &amp; Descent Sandbox
              </h3>
              <button
                type="button"
                onClick={() => applyPreset(SANDBOX_PRESETS[0])}
                className="inline-flex min-h-[34px] items-center gap-1 rounded border border-slate-300 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-700 hover:border-slate-400 dark:border-slate-700 dark:bg-[#11161F] dark:text-slate-300"
              >
                <RotateCcw className="h-3 w-3" />
                Reset
              </button>
            </div>

            {/* Presets */}
            <div className="grid grid-cols-2 gap-1.5">
              {SANDBOX_PRESETS.map((preset) => (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => applyPreset(preset)}
                  className={`min-h-[36px] truncate rounded border px-2.5 py-1.5 text-left text-xs font-medium transition-colors ${
                    expression === preset.expression
                      ? 'border-blue-600 bg-blue-50 text-blue-800 dark:border-blue-500/60 dark:bg-blue-500/15 dark:text-blue-300'
                      : 'border-slate-200 bg-slate-50 text-slate-700 hover:border-slate-300 dark:border-slate-800 dark:bg-[#11161F] dark:text-slate-300'
                  }`}
                >
                  {preset.label}
                </button>
              ))}
            </div>

            {/* Live Expression Input */}
            <div>
              <label
                htmlFor="overview-expr"
                className="block text-xs font-medium text-slate-700 dark:text-slate-300"
              >
                Live Expression f(x)
              </label>
              <input
                id="overview-expr"
                type="text"
                value={expression}
                onChange={(e) => {
                  setIsPlaying(false);
                  setExpression(e.target.value);
                  setActiveStep(0);
                }}
                placeholder="e.g. x^2 - 2*x + 2"
                className="mt-1 w-full rounded-md border border-slate-300 bg-white px-3 py-2 font-mono text-sm text-slate-900 focus:border-blue-600 focus:outline-none dark:border-slate-700 dark:bg-[#0D1117] dark:text-slate-100"
              />
            </div>

            {/* Live KaTeX Symbolic Derivatives */}
            {sandboxCompute.error ? (
              <div className="rounded-md border border-rose-500/40 bg-rose-50 px-3 py-2 text-xs text-rose-800 dark:bg-rose-950/30 dark:text-rose-200">
                ✖ {sandboxCompute.error}
              </div>
            ) : (
              sandboxCompute.analysis && (
                <div className="space-y-1.5 rounded-md border border-slate-200 bg-slate-50 p-3 text-xs dark:border-slate-800 dark:bg-[#11161F]">
                  <div className="flex items-center justify-between gap-2 overflow-x-auto">
                    <span className="shrink-0 font-mono text-slate-500 dark:text-slate-400">
                      f&apos;(x) =
                    </span>
                    <div className="text-slate-900 dark:text-slate-100">
                      <MathTex tex={sandboxCompute.analysis.dfDxLatex} />
                    </div>
                  </div>
                  <div className="flex items-center justify-between gap-2 overflow-x-auto border-t border-slate-200 pt-1.5 dark:border-slate-800">
                    <span className="shrink-0 font-mono text-slate-500 dark:text-slate-400">
                      f&apos;&apos;(x) =
                    </span>
                    <div className="text-slate-700 dark:text-slate-300">
                      <MathTex tex={sandboxCompute.analysis.d2fDx2Latex} />
                    </div>
                  </div>
                </div>
              )
            )}

            {/* Parameter Sliders */}
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div>
                <div className="flex justify-between text-xs">
                  <label htmlFor="ov-x0" className="text-slate-700 dark:text-slate-300">
                    Start Point x₀
                  </label>
                  <span className="font-mono tabular-nums text-blue-700 dark:text-blue-300">
                    {x0.toFixed(2)}
                  </span>
                </div>
                <input
                  id="ov-x0"
                  type="range"
                  min={-4}
                  max={4}
                  step={0.1}
                  value={x0}
                  onChange={(e) => {
                    setIsPlaying(false);
                    setX0(Number(e.target.value));
                    setActiveStep(0);
                  }}
                  className="mt-1.5 w-full accent-blue-600"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs">
                  <label htmlFor="ov-alpha" className="text-slate-700 dark:text-slate-300">
                    Step Size α
                  </label>
                  <span className="font-mono tabular-nums text-blue-700 dark:text-blue-300">
                    {alpha.toFixed(2)}
                  </span>
                </div>
                <input
                  id="ov-alpha"
                  type="range"
                  min={0.01}
                  max={0.95}
                  step={0.01}
                  value={alpha}
                  onChange={(e) => {
                    setIsPlaying(false);
                    setAlpha(Number(e.target.value));
                    setActiveStep(0);
                  }}
                  className="mt-1.5 w-full accent-blue-600"
                />
              </div>
            </div>

            {/* Playback & Step Scrubber */}
            <div className="space-y-2 border-t border-slate-200 pt-3 dark:border-slate-800">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium text-slate-700 dark:text-slate-300">
                  Trajectory Playback
                </span>
                <span className="font-mono tabular-nums text-slate-500 dark:text-slate-400">
                  Step {clampedStep} / {maxStepIdx}
                </span>
              </div>
              <input
                type="range"
                aria-label="Scrub descent step"
                min={0}
                max={maxStepIdx}
                step={1}
                value={clampedStep}
                onChange={(e) => {
                  setIsPlaying(false);
                  setActiveStep(Number(e.target.value));
                }}
                className="w-full accent-teal-600"
              />
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={() => {
                    if (clampedStep >= maxStepIdx) {
                      setActiveStep(0);
                    }
                    setIsPlaying((p) => !p);
                  }}
                  className="inline-flex min-h-[38px] items-center gap-1.5 rounded-md bg-blue-700 px-3 py-1.5 text-xs font-semibold text-white hover:bg-blue-800 dark:bg-blue-600 dark:hover:bg-blue-500"
                >
                  {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                  {isPlaying ? 'Pause' : 'Animate Steps'}
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setIsPlaying(false);
                    setActiveStep((s) => Math.min(maxStepIdx, s + 1));
                  }}
                  disabled={clampedStep >= maxStepIdx}
                  className="inline-flex min-h-[38px] items-center gap-1 rounded-md border border-slate-300 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-700 hover:border-slate-400 disabled:opacity-40 dark:border-slate-700 dark:bg-[#11161F] dark:text-slate-200"
                >
                  <StepForward className="h-3.5 w-3.5" />
                  Step
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setIsPlaying(false);
                    setActiveStep(maxStepIdx);
                  }}
                  className="inline-flex min-h-[38px] items-center rounded-md border border-slate-300 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-700 hover:border-slate-400 dark:border-slate-700 dark:bg-[#11161F] dark:text-slate-200"
                >
                  Final ({maxStepIdx})
                </button>
              </div>
            </div>
          </div>

          {/* Live Numeric Telemetry Readout */}
          {currentRecord && sandboxCompute.sim && (
            <div className="grid grid-cols-3 gap-2 border-t border-slate-200 pt-3 font-mono text-xs tabular-nums dark:border-slate-800">
              <div>
                <div className="text-[11px] text-slate-500 dark:text-slate-400">x_{clampedStep}</div>
                <div className="font-semibold text-slate-900 dark:text-slate-100">
                  {Number.isFinite(currentRecord.x) ? currentRecord.x.toFixed(4) : 'NaN'}
                </div>
              </div>
              <div>
                <div className="text-[11px] text-slate-500 dark:text-slate-400">f(x_{clampedStep})</div>
                <div className="font-semibold text-blue-700 dark:text-blue-400">
                  {Number.isFinite(currentRecord.fx) ? currentRecord.fx.toFixed(4) : 'NaN'}
                </div>
              </div>
              <div>
                <div className="text-[11px] text-slate-500 dark:text-slate-400">|f&apos;(x_{clampedStep})|</div>
                <div
                  className={`font-semibold ${
                    currentRecord.absGrad < 1e-3
                      ? 'text-teal-700 dark:text-teal-400'
                      : 'text-amber-700 dark:text-amber-400'
                  }`}
                >
                  {Number.isFinite(currentRecord.absGrad)
                    ? currentRecord.absGrad.toExponential(2)
                    : 'NaN'}
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Right Interactive Visualization Stage */}
        <div className="space-y-3 rounded-lg border border-slate-200 bg-white p-4 sm:p-5 lg:col-span-7 dark:border-slate-800 dark:bg-[#151B26]">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="inline-flex rounded-md border border-slate-200 bg-slate-50 p-0.5 dark:border-slate-800 dark:bg-[#11161F]">
              <button
                type="button"
                onClick={() => setChartTab('curve')}
                className={`min-h-[34px] rounded px-3 py-1 text-xs font-medium transition-colors whitespace-nowrap ${
                  chartTab === 'curve'
                    ? 'bg-white text-slate-900 shadow-2xs dark:bg-[#1A2230] dark:text-slate-100'
                    : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                }`}
              >
                Curve &amp; Tangent Slope
              </button>
              <button
                type="button"
                onClick={() => setChartTab('convergence')}
                className={`min-h-[34px] rounded px-3 py-1 text-xs font-medium transition-colors whitespace-nowrap ${
                  chartTab === 'convergence'
                    ? 'bg-white text-slate-900 shadow-2xs dark:bg-[#1A2230] dark:text-slate-100'
                    : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                }`}
              >
                Convergence Trace
              </button>
            </div>

            {sandboxCompute.sim && (
              <span
                className={`font-mono text-xs font-medium ${
                  sandboxCompute.sim.status === 'diverged' ||
                  sandboxCompute.sim.status === 'numerical_error'
                    ? 'text-red-700 dark:text-red-400'
                    : sandboxCompute.sim.status.startsWith('converged')
                    ? 'text-teal-700 dark:text-teal-400'
                    : 'text-amber-700 dark:text-amber-400'
                }`}
              >
                ● {sandboxCompute.sim.statusLabel}
              </span>
            )}
          </div>

          <div className="flex items-center justify-between gap-2 text-xs text-slate-600 dark:text-slate-400">
            <span className="font-medium text-slate-800 dark:text-slate-200">
              {chartTab === 'curve'
                ? `Function & Descent Trajectory (Step ${clampedStep})`
                : 'Objective & Gradient Magnitude per Iteration'}
            </span>
            <span className="hidden sm:inline font-mono text-[11px] text-slate-500">
              Hover chart to zoom or pan
            </span>
          </div>

          {chartTab === 'curve' && curveChartSpec ? (
            <PlotlyChart
              data={curveChartSpec.data}
              layout={curveChartSpec.layout}
              height={370}
            />
          ) : chartTab === 'convergence' && convergenceChartSpec ? (
            <PlotlyChart
              data={convergenceChartSpec.data}
              layout={convergenceChartSpec.layout}
              height={370}
            />
          ) : (
            <div className="flex h-[370px] items-center justify-center rounded border border-dashed border-slate-300 text-xs text-slate-500 dark:border-slate-700">
              Enter a valid 1D expression in x to render live curves and descent steps.
            </div>
          )}
        </div>
      </section>

      {/* Filterable Laboratory Modules Directory */}
      <section className="space-y-3">
        <div className="flex flex-col gap-2.5 sm:flex-row sm:items-center sm:justify-between">
          <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
            Laboratory Modules
          </h3>
          <div className="flex flex-wrap gap-1">
            {MODULE_FILTERS.map((flt) => (
              <button
                key={flt}
                type="button"
                onClick={() => setModuleFilter(flt)}
                className={`min-h-[34px] rounded-md border px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap ${
                  moduleFilter === flt
                    ? 'border-blue-600 bg-blue-50 text-blue-800 dark:border-blue-500/60 dark:bg-blue-500/15 dark:text-blue-300'
                    : 'border-slate-200 bg-white text-slate-600 hover:border-slate-300 dark:border-slate-800 dark:bg-[#151B26] dark:text-slate-300'
                }`}
              >
                {flt}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 gap-px overflow-hidden rounded-lg border border-slate-200 bg-slate-200 sm:grid-cols-2 xl:grid-cols-3 dark:border-slate-800 dark:bg-slate-800">
          {filteredModules.map((mod) => {
            const Icon = mod.icon;
            return (
              <button
                key={mod.id}
                type="button"
                onClick={() => onNavigate(mod.id)}
                className="group flex flex-col justify-between bg-white p-4 text-left transition-colors hover:bg-slate-50 dark:bg-[#151B26] dark:hover:bg-[#19212E]"
              >
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
                      {mod.domain}
                    </span>
                    <Icon className="h-4 w-4 text-slate-400 transition-colors group-hover:text-blue-700 dark:group-hover:text-blue-400" />
                  </div>
                  <div className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                    {mod.title}
                  </div>
                  <p className="text-xs leading-relaxed text-slate-600 dark:text-slate-400">
                    {mod.description}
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

      {/* Split Row: Saved Experiments & Study Workflows */}
      <section className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <div className="rounded-lg border border-slate-200 bg-white p-5 lg:col-span-7 dark:border-slate-800 dark:bg-[#151B26]">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-3 dark:border-slate-800">
            <div className="flex items-center gap-2">
              <FolderKanban className="h-4 w-4 text-blue-700 dark:text-blue-400" />
              <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                Recent Saved Experiments
              </h3>
            </div>
            <button
              type="button"
              onClick={() => onNavigate('experiments')}
              className="text-xs font-medium text-blue-700 hover:underline dark:text-blue-400"
            >
              Manage all
            </button>
          </div>

          {recentExperiments.length === 0 ? (
            <div className="py-8 text-center space-y-3">
              <p className="mx-auto max-w-md text-xs leading-relaxed text-slate-600 dark:text-slate-400">
                No experiments are saved in local storage yet. Run and store an optimization or regression configuration to build your comparison history.
              </p>
              <button
                type="button"
                onClick={() => onNavigate('experiments')}
                className="inline-flex min-h-[40px] items-center gap-1.5 rounded-md bg-blue-700 px-4 py-2 text-xs font-semibold text-white transition-colors hover:bg-blue-800 dark:bg-blue-600 dark:hover:bg-blue-500"
              >
                <Plus className="h-4 w-4" />
                Create First Experiment
              </button>
            </div>
          ) : (
            <div className="mt-2 divide-y divide-slate-200 dark:divide-slate-800">
              {recentExperiments.map((exp) => (
                <div
                  key={exp.id}
                  className="flex flex-col gap-2 py-3 sm:flex-row sm:items-center sm:justify-between"
                >
                  <div className="min-w-0">
                    <div className="truncate text-sm font-medium text-slate-900 dark:text-slate-100">
                      {exp.name}
                    </div>
                    <div className="mt-0.5 truncate font-mono text-xs text-slate-500 dark:text-slate-400 tabular-nums">
                      {exp.expression} · {exp.algorithm.toUpperCase()} · α={exp.alpha} ·{' '}
                      {exp.totalIterations} iters · {exp.status}
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() =>
                      onReopenExperiment({
                        expression: exp.expression,
                        x0: exp.x0,
                        y0: exp.y0,
                        alpha: exp.alpha,
                        maxIterations: exp.maxIterations,
                        tolerance: exp.tolerance,
                        algorithm: exp.algorithm,
                        label: exp.name,
                      })
                    }
                    className="inline-flex min-h-[38px] shrink-0 items-center gap-1.5 self-start rounded-md border border-slate-300 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-800 transition-colors hover:border-slate-400 sm:self-center dark:border-slate-700 dark:bg-[#0D1117] dark:text-slate-200 dark:hover:border-slate-600"
                  >
                    Reopen
                    <ArrowRight className="h-3.5 w-3.5" />
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="rounded-lg border border-slate-200 bg-white p-5 lg:col-span-5 dark:border-slate-800 dark:bg-[#151B26]">
          <div className="flex items-center justify-between gap-2 border-b border-slate-200 pb-3 dark:border-slate-800">
            <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              Recommended Study Workflows
            </h3>
            <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
              3 Exercises
            </span>
          </div>
          <p className="mt-3 text-xs leading-relaxed text-slate-600 dark:text-slate-400">
            Structured sequence linking formal analysis definitions to numerical convergence behavior:
          </p>
          <div className="mt-3 divide-y divide-slate-200 rounded-md border border-slate-200 dark:divide-slate-800 dark:border-slate-800">
            <button
              type="button"
              onClick={() => onNavigate('theory_epsdelta')}
              className="flex min-h-[44px] w-full items-center justify-between gap-2 bg-slate-50/70 px-3.5 py-2.5 text-left text-xs transition-colors hover:bg-slate-100 dark:bg-[#0D1117]/60 dark:hover:bg-[#19212E]"
            >
              <div>
                <div className="font-semibold text-slate-900 dark:text-slate-100">
                  1. Inspect ε–δ Neighborhoods &amp; Counterexamples
                </div>
                <div className="mt-0.5 text-slate-500 dark:text-slate-400">
                  Examine why jump discontinuities admit no valid δ &gt; 0
                </div>
              </div>
              <ArrowRight className="h-4 w-4 shrink-0 text-slate-400" />
            </button>
            <button
              type="button"
              onClick={() => onNavigate('convergence')}
              className="flex min-h-[44px] w-full items-center justify-between gap-2 bg-slate-50/70 px-3.5 py-2.5 text-left text-xs transition-colors hover:bg-slate-100 dark:bg-[#0D1117]/60 dark:hover:bg-[#19212E]"
            >
              <div>
                <div className="font-semibold text-slate-900 dark:text-slate-100">
                  2. Compare α Contraction &amp; Divergence Regimes
                </div>
                <div className="mt-0.5 text-slate-500 dark:text-slate-400">
                  Test |1 − 2α| &lt; 1 across α ∈ &#123;0.01, 0.1, 0.9, 1.1&#125;
                </div>
              </div>
              <ArrowRight className="h-4 w-4 shrink-0 text-slate-400" />
            </button>
            <button
              type="button"
              onClick={() => onNavigate('hessian')}
              className="flex min-h-[44px] w-full items-center justify-between gap-2 bg-slate-50/70 px-3.5 py-2.5 text-left text-xs transition-colors hover:bg-slate-100 dark:bg-[#0D1117]/60 dark:hover:bg-[#19212E]"
            >
              <div>
                <div className="font-semibold text-slate-900 dark:text-slate-100">
                  3. Audit Degenerate Hessians &amp; Saddle Points
                </div>
                <div className="mt-0.5 text-slate-500 dark:text-slate-400">
                  Contrast x⁴ + y⁴ inconclusive Hessians against x² − y² saddles
                </div>
              </div>
              <ArrowRight className="h-4 w-4 shrink-0 text-slate-400" />
            </button>
          </div>
        </div>
      </section>
    </div>
  );
}
