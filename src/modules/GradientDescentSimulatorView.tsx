import {
  BookmarkPlus,
  Check,
  ChevronLeft,
  ChevronRight,
  Pause,
  Play,
  RotateCcw,
  SkipForward,
} from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { MathTex } from '../components/MathTex';
import {
  MathLogEntry,
  MathTraceConsole,
  buildSimulationTraceEvents,
  formatConsoleTimestamp,
  formatTraceScalar,
} from '../components/MathTraceConsole';
import { MetricCard } from '../components/MetricCard';
import { PlotlyChart } from '../components/PlotlyChart';
import type { GradAISettings, SimulatorHandoffPayload } from '../core/appSettings';
import { GRADAI_SOFTWARE_VERSION, SavedExperiment } from '../core/experimentStorage';
import { analyzeExpression } from '../core/mathematics';
import {
  DescentMode,
  OptimizerAlgorithm,
  StoppingCriterion,
  runGradientDescent1D,
  runGradientDescent2D,
} from '../core/optimizers';

const SIM_PRESETS = [
  { label: 'Test A · x^2 (α=0.1)', expr: 'x^2', x0: 10, y0: 0, alpha: 0.1, maxIter: 150 },
  { label: 'Test B · x^2 (α=0.01)', expr: 'x^2', x0: 10, y0: 0, alpha: 0.01, maxIter: 500 },
  { label: 'Test C · x^2 (α=1.1 Diverge)', expr: 'x^2', x0: 10, y0: 0, alpha: 1.1, maxIter: 40 },
  { label: 'Kink · abs(x) (α=0.5)', expr: 'abs(x)', x0: 0.5, y0: 0, alpha: 0.5, maxIter: 20 },
  { label: 'Elliptic 2D · x^2 + 2*y^2', expr: 'x^2 + 2*y^2', x0: 4, y0: -3, alpha: 0.12, maxIter: 150 },
  { label: 'Coupled 2D · x^2 + x*y + y^2', expr: 'x^2 + x*y + y^2', x0: 4, y0: 2.5, alpha: 0.15, maxIter: 150 },
];

interface GradientDescentSimulatorViewProps {
  defaultSettings?: GradAISettings;
  handoffPayload?: SimulatorHandoffPayload | null;
  onSaveExperiment?: (exp: SavedExperiment) => void;
}

export function GradientDescentSimulatorView({
  defaultSettings,
  handoffPayload,
  onSaveExperiment,
}: GradientDescentSimulatorViewProps = {}) {
  const [exprInput, setExprInput] = useState(handoffPayload?.expression ?? 'x^2');
  const [x0Input, setX0Input] = useState(String(handoffPayload?.x0 ?? 10));
  const [y0Input, setY0Input] = useState(String(handoffPayload?.y0 ?? 0));
  const [alphaInput, setAlphaInput] = useState(
    String(handoffPayload?.alpha ?? defaultSettings?.defaultAlpha ?? 0.1)
  );
  const [maxIterInput, setMaxIterInput] = useState(
    String(handoffPayload?.maxIterations ?? defaultSettings?.defaultMaxIterations ?? 150)
  );
  const [tolInput, setTolInput] = useState(
    String(handoffPayload?.tolerance ?? defaultSettings?.defaultTolerance ?? 1e-6)
  );
  const [stoppingCriterion, setStoppingCriterion] = useState<StoppingCriterion>('both');
  const [algorithm, setAlgorithm] = useState<OptimizerAlgorithm>(
    handoffPayload?.algorithm ?? defaultSettings?.defaultAlgorithm ?? 'gd'
  );
  const [descentMode, setDescentMode] = useState<DescentMode>('classical');

  const [runNonce, setRunNonce] = useState(0);
  const [stepIndex, setStepIndex] = useState<number>(Infinity);
  const [isPlaying, setIsPlaying] = useState(false);
  const [savedToast, setSavedToast] = useState(false);
  const [exprCompleted, setExprCompleted] = useState(false);
  const [evalCompleted, setEvalCompleted] = useState(false);
  const [stepCompleted, setStepCompleted] = useState(false);
  const exprMountedRef = useRef(false);
  const simMountedRef = useRef(false);
  const stepMountedRef = useRef(false);
  const logInitRef = useRef(false);
  const inspectMountedRef = useRef(false);
  const lastLoggedSimRef = useRef<unknown>(null);
  const [traceLogs, setTraceLogs] = useState<MathLogEntry[]>([]);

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

  const simulation = useMemo(() => {
    void runNonce;
    if (!parsedExpr.data) {
      return { error: parsedExpr.error, dim: 1 as const, res1D: null, res2D: null };
    }
    const x0 = Number(x0Input);
    const y0 = Number(y0Input);
    const alpha = Number(alphaInput);
    const maxIter = Number(maxIterInput);
    const tol = Number(tolInput);

    try {
      if (parsedExpr.data.dimension === 1) {
        const res1D = runGradientDescent1D(
          exprInput,
          x0,
          alpha,
          maxIter,
          tol,
          stoppingCriterion,
          descentMode
        );
        return { error: null, dim: 1 as const, res1D, res2D: null };
      }
      const res2D = runGradientDescent2D(
        exprInput,
        x0,
        y0,
        alpha,
        maxIter,
        tol,
        algorithm,
        {},
        stoppingCriterion
      );
      return { error: null, dim: 2 as const, res1D: null, res2D };
    } catch (err) {
      return {
        error: err instanceof Error ? err.message : 'Invalid optimizer configuration.',
        dim: parsedExpr.data.dimension,
        res1D: null,
        res2D: null,
      };
    }
  }, [
    parsedExpr,
    exprInput,
    x0Input,
    y0Input,
    alphaInput,
    maxIterInput,
    tolInput,
    stoppingCriterion,
    algorithm,
    descentMode,
    runNonce,
  ]);

  const totalRecorded =
    simulation.res1D?.history.length ?? simulation.res2D?.history.length ?? 0;
  const maxStep = Math.max(0, totalRecorded - 1);
  const activeStep = Math.min(stepIndex, maxStep);

  useEffect(() => {
    if (!handoffPayload) return;
    setIsPlaying(false);
    setExprInput(handoffPayload.expression);
    setX0Input(String(handoffPayload.x0));
    setY0Input(String(handoffPayload.y0));
    setAlphaInput(String(handoffPayload.alpha));
    setMaxIterInput(String(handoffPayload.maxIterations));
    setTolInput(String(handoffPayload.tolerance));
    setAlgorithm(handoffPayload.algorithm);
    setStepIndex(Infinity);
    setRunNonce((n) => n + 1);
  }, [handoffPayload]);

  useEffect(() => {
    if (!exprMountedRef.current) {
      exprMountedRef.current = true;
      return;
    }
    if (!parsedExpr.data) {
      setExprCompleted(false);
      return;
    }
    setExprCompleted(true);
    const id = window.setTimeout(() => setExprCompleted(false), 320);
    return () => window.clearTimeout(id);
  }, [parsedExpr.data]);

  useEffect(() => {
    if (!simMountedRef.current) {
      simMountedRef.current = true;
      return;
    }
    if (!simulation.res1D && !simulation.res2D) {
      setEvalCompleted(false);
      return;
    }
    setEvalCompleted(true);
    const id = window.setTimeout(() => setEvalCompleted(false), 340);
    return () => window.clearTimeout(id);
  }, [simulation]);

  useEffect(() => {
    if (!stepMountedRef.current) {
      stepMountedRef.current = true;
      return;
    }
    if (!simulation.res1D && !simulation.res2D) {
      setStepCompleted(false);
      return;
    }
    setStepCompleted(true);
    const id = window.setTimeout(() => setStepCompleted(false), 160);
    return () => window.clearTimeout(id);
  }, [activeStep, simulation]);

  useEffect(() => {
    const newEntries = buildSimulationTraceEvents(simulation);
    if (!logInitRef.current) {
      logInitRef.current = true;
      lastLoggedSimRef.current = simulation;
      setTraceLogs(newEntries.slice(-160));
      return;
    }
    lastLoggedSimRef.current = simulation;
    setTraceLogs((prev) => [...prev, ...newEntries].slice(-160));
  }, [simulation]);

  useEffect(() => {
    if (!inspectMountedRef.current) {
      inspectMountedRef.current = true;
      return;
    }
    if (lastLoggedSimRef.current !== simulation) return;
    if (simulation.dim === 1 && simulation.res1D) {
      const row = simulation.res1D.history[activeStep];
      if (!row) return;
      const ts = formatConsoleTimestamp();
      setTraceLogs((prev) =>
        [
          ...prev,
          {
            id: `${Date.now()}-inspect-1d-${row.iteration}-${Math.random().toString(36).slice(2, 6)}`,
            timestamp: ts,
            tone: 'info' as const,
            tag: 'STEP' as const,
            message: `Step ${row.iteration}: Gradient norm ${formatTraceScalar(row.absGrad)} · x=${row.x.toFixed(4)} · f(x)=${formatTraceScalar(row.fx)}`,
          },
        ].slice(-160)
      );
      return;
    }
    if (simulation.dim === 2 && simulation.res2D) {
      const row = simulation.res2D.history[activeStep];
      if (!row) return;
      const ts = formatConsoleTimestamp();
      setTraceLogs((prev) =>
        [
          ...prev,
          {
            id: `${Date.now()}-inspect-2d-${row.iteration}-${Math.random().toString(36).slice(2, 6)}`,
            timestamp: ts,
            tone: 'info' as const,
            tag: 'STEP' as const,
            message: `Step ${row.iteration}: Gradient norm ${formatTraceScalar(row.gradNorm)} · X=(${row.x.toFixed(4)}, ${row.y.toFixed(4)}) · f(X)=${formatTraceScalar(row.fxy)}`,
          },
        ].slice(-160)
      );
    }
  }, [activeStep]);

  useEffect(() => {
    if (!isPlaying) return;
    if (activeStep >= maxStep) {
      setIsPlaying(false);
      return;
    }
    const timer = window.setInterval(() => {
      setStepIndex((prev) => {
        const next = (Number.isFinite(prev) ? prev : 0) + 1;
        if (next >= maxStep) {
          setIsPlaying(false);
          return maxStep;
        }
        return next;
      });
    }, 180);
    return () => window.clearInterval(timer);
  }, [isPlaying, activeStep, maxStep]);

  const trajectoryPlot = useMemo((): { data: Plotly.Data[]; layout: Partial<Plotly.Layout> } => {
    if (!parsedExpr.data) return { data: [], layout: {} };

    if (simulation.dim === 1 && simulation.res1D) {
      const fullHist = simulation.res1D.history;
      const visibleHist = fullHist.slice(0, activeStep + 1);
      const xs = fullHist.map((h) => h.x);
      const maxAbs = Math.min(120, Math.max(4, ...xs.map(Math.abs)) * 1.15);

      const curveX: number[] = [];
      const curveY: number[] = [];
      const samples = 240;
      for (let i = 0; i <= samples; i++) {
        const xv = -maxAbs + (i / samples) * (2 * maxAbs);
        const yv = parsedExpr.data.evalF(xv);
        curveX.push(xv);
        curveY.push(Number.isFinite(yv) ? yv : NaN);
      }

      const currentPt = visibleHist[visibleHist.length - 1];

      return {
        data: [
          {
            x: curveX,
            y: curveY,
            type: 'scatter',
            mode: 'lines',
            name: 'f(x)',
            line: { color: '#38BDF8', width: 2.2 },
          },
          {
            x: visibleHist.map((h) => h.x),
            y: visibleHist.map((h) => h.fx),
            type: 'scatter',
            mode: 'lines+markers',
            name: `Trajectory (0..${activeStep})`,
            line: { color: '#F59E0B', width: 1.5, dash: 'dot' },
            marker: { size: 6, color: '#F59E0B' },
          },
          ...(currentPt
            ? [
                {
                  x: [currentPt.x],
                  y: [currentPt.fx],
                  type: 'scatter' as const,
                  mode: 'markers' as const,
                  name: `Current x_${activeStep}`,
                  marker: {
                    size: 11,
                    color: '#10B981',
                    line: { color: '#07090E', width: 2 },
                  },
                },
              ]
            : []),
        ],
        layout: {
          title: {
            text: `Optimization Trajectory (Step ${activeStep} of ${maxStep})`,
            font: { size: 13, color: '#E2E8F0' },
          },
          xaxis: { title: { text: 'x' } },
          yaxis: { title: { text: 'f(x)' } },
        },
      };
    }

    if (simulation.dim === 2 && simulation.res2D) {
      const fullHist = simulation.res2D.history;
      const visibleHist = fullHist.slice(0, activeStep + 1);
      const xs = fullHist.map((h) => h.x);
      const ys = fullHist.map((h) => h.y);
      const bound = Math.min(25, Math.max(4, ...xs.map(Math.abs), ...ys.map(Math.abs)) * 1.25);

      const gridN = 45;
      const gx: number[] = [];
      const gy: number[] = [];
      const gz: number[][] = [];
      for (let i = 0; i < gridN; i++) {
        const v = -bound + (i / (gridN - 1)) * (2 * bound);
        gx.push(v);
        gy.push(v);
      }
      for (let j = 0; j < gridN; j++) {
        const row: number[] = [];
        for (let i = 0; i < gridN; i++) {
          const val = parsedExpr.data.evalF(gx[i], gy[j]);
          row.push(Number.isFinite(val) ? val : NaN);
        }
        gz.push(row);
      }

      const currentPt = visibleHist[visibleHist.length - 1];

      return {
        data: [
          {
            x: gx,
            y: gy,
            z: gz,
            type: 'contour',
            colorscale: 'Cividis',
            contours: { coloring: 'heatmap' },
            name: 'f(x, y)',
          },
          {
            x: visibleHist.map((h) => h.x),
            y: visibleHist.map((h) => h.y),
            type: 'scatter',
            mode: 'lines+markers',
            name: `Path (0..${activeStep})`,
            line: { color: '#06B6D4', width: 2.2 },
            marker: { size: 6, color: '#F59E0B' },
          },
          ...(currentPt
            ? [
                {
                  x: [currentPt.x],
                  y: [currentPt.y],
                  type: 'scatter' as const,
                  mode: 'markers' as const,
                  name: `Current X_${activeStep}`,
                  marker: {
                    size: 11,
                    color: '#10B981',
                    line: { color: '#07090E', width: 2 },
                  },
                },
              ]
            : []),
        ],
        layout: {
          title: {
            text: `2D Contour Trajectory (${simulation.res2D.algorithm.toUpperCase()} · Step ${activeStep}/${maxStep})`,
            font: { size: 13, color: '#E2E8F0' },
          },
          xaxis: { title: { text: 'x' } },
          yaxis: { title: { text: 'y' } },
        },
      };
    }

    return { data: [], layout: {} };
  }, [parsedExpr.data, simulation, activeStep, maxStep]);

  const convergencePlot = useMemo((): { data: Plotly.Data[]; layout: Partial<Plotly.Layout> } => {
    const res1 = simulation.res1D;
    const res2 = simulation.res2D;
    if (!res1 && !res2) return { data: [], layout: {} };

    const iters = res1
      ? res1.history.slice(0, activeStep + 1).map((h) => h.iteration)
      : res2!.history.slice(0, activeStep + 1).map((h) => h.iteration);
    const lossVals = res1
      ? res1.history.slice(0, activeStep + 1).map((h) => h.fx)
      : res2!.history.slice(0, activeStep + 1).map((h) => h.fxy);
    const gradVals = res1
      ? res1.history.slice(0, activeStep + 1).map((h) =>
          Number.isFinite(h.absGrad) ? Math.max(h.absGrad, 1e-16) : NaN
        )
      : res2!.history.slice(0, activeStep + 1).map((h) => Math.max(h.gradNorm, 1e-16));

    return {
      data: [
        {
          x: iters,
          y: lossVals,
          type: 'scatter',
          mode: 'lines+markers',
          name: 'Objective f(Xₙ)',
          line: { color: '#06B6D4', width: 2 },
          marker: { size: 4 },
        },
        {
          x: iters,
          y: gradVals,
          type: 'scatter',
          mode: 'lines',
          name: '‖∇f(Xₙ)‖',
          yaxis: 'y2',
          line: { color: '#F59E0B', width: 1.8, dash: 'dot' },
        },
      ],
      layout: {
        title: {
          text: 'Convergence Curves: Objective Value & Gradient Norm',
          font: { size: 13, color: '#E2E8F0' },
        },
        xaxis: { title: { text: 'Iteration n' } },
        yaxis: { title: { text: 'f(Xₙ)' } },
        yaxis2: {
          title: { text: '‖∇f(Xₙ)‖' },
          overlaying: 'y',
          side: 'right',
          type: 'log',
          gridcolor: 'rgba(0,0,0,0)',
          tickfont: { family: 'JetBrains Mono, monospace', size: 10, color: '#F59E0B' },
        },
      },
    };
  }, [simulation, activeStep]);

  const activeResult = simulation.res1D ?? simulation.res2D;
  const statusTone =
    activeResult?.status === 'converged_grad' || activeResult?.status === 'converged_step'
      ? 'emerald'
      : activeResult?.status === 'diverged' || activeResult?.status === 'numerical_error'
      ? 'rose'
      : 'amber';
  const statusGlyph = statusTone === 'emerald' ? '●' : statusTone === 'rose' ? '✖' : '▲';

  const current1D = simulation.res1D?.history[activeStep];
  const next1D = simulation.res1D?.history[activeStep + 1];
  const current2D = simulation.res2D?.history[activeStep];
  const next2D = simulation.res2D?.history[activeStep + 1];

  return (
    <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
      {/* Left Configuration Column */}
      <div className="space-y-5 xl:col-span-4">
        <div className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#0F141D]">
          <h2 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
            Module 2 · Gradient Descent Simulator
          </h2>
          <p className="mt-1 text-xs text-slate-600 dark:text-slate-400">
            Execute genuine Gradient Descent from scratch and inspect each step of the iterate sequence.
          </p>

          <div
            className={`eval-surface-transition mt-3 rounded border border-slate-200 bg-slate-50 px-3 py-2 dark:border-slate-800 dark:bg-[#0B0F17] ${
              exprCompleted || evalCompleted ? 'eval-surface-active' : ''
            }`}
          >
            <MathTex
              block
              tex={
                parsedExpr.data?.dimension === 2
                  ? 'X_{n+1} = X_n - \\alpha \\nabla f(X_n)'
                  : descentMode === 'subgradient'
                  ? 'x_{n+1} = x_n - \\alpha g_n, \\quad g_n \\in \\partial f(x_n)'
                  : "x_{n+1} = x_n - \\alpha f'(x_n)"
              }
            />
          </div>

          <div className="mt-4">
            <label className="block text-xs font-medium text-slate-700 dark:text-slate-300">
              Scenarios &amp; Presets
            </label>
            <div className="mt-1.5 grid grid-cols-2 gap-1.5">
              {SIM_PRESETS.map((p) => (
                <button
                  key={p.label}
                  type="button"
                  onClick={() => {
                    setIsPlaying(false);
                    setExprInput(p.expr);
                    setX0Input(String(p.x0));
                    setY0Input(String(p.y0));
                    setAlphaInput(String(p.alpha));
                    setMaxIterInput(String(p.maxIter));
                    setStepIndex(Infinity);
                  }}
                  className="min-h-[36px] truncate rounded border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-left font-mono text-xs text-slate-700 transition-colors hover:border-cyan-500/50 hover:text-cyan-700 dark:border-slate-800 dark:bg-[#0B0F17] dark:text-slate-300 dark:hover:text-cyan-200"
                >
                  {p.label}
                </button>
              ))}
            </div>
          </div>

          <div className="mt-4 space-y-3">
            <div>
              <label htmlFor="m2-expr" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                Objective Function
              </label>
              <input
                id="m2-expr"
                type="text"
                value={exprInput}
                onChange={(e) => {
                  setIsPlaying(false);
                  setExprInput(e.target.value);
                  setStepIndex(Infinity);
                }}
                className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 font-mono text-sm text-slate-900 focus:border-cyan-500 focus:outline-none dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label htmlFor="m2-x0" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Initial x₀
                </label>
                <input
                  id="m2-x0"
                  type="number"
                  step="any"
                  value={x0Input}
                  onChange={(e) => setX0Input(e.target.value)}
                  className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 font-mono text-sm text-slate-900 focus:border-cyan-500 focus:outline-none dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                />
              </div>

              {parsedExpr.data?.dimension === 2 && (
                <div>
                  <label htmlFor="m2-y0" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                    Initial y₀
                  </label>
                  <input
                    id="m2-y0"
                    type="number"
                    step="any"
                    value={y0Input}
                    onChange={(e) => setY0Input(e.target.value)}
                    className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 font-mono text-sm text-slate-900 focus:border-cyan-500 focus:outline-none dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                  />
                </div>
              )}

              <div>
                <label htmlFor="m2-alpha" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Learning Rate α
                </label>
                <input
                  id="m2-alpha"
                  type="number"
                  step="0.01"
                  value={alphaInput}
                  onChange={(e) => setAlphaInput(e.target.value)}
                  className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 font-mono text-sm text-slate-900 focus:border-cyan-500 focus:outline-none dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                />
              </div>

              <div>
                <label htmlFor="m2-maxiter" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Max Iterations
                </label>
                <input
                  id="m2-maxiter"
                  type="number"
                  step="10"
                  value={maxIterInput}
                  onChange={(e) => setMaxIterInput(e.target.value)}
                  className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 font-mono text-sm text-slate-900 focus:border-cyan-500 focus:outline-none dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                />
              </div>

              <div>
                <label htmlFor="m2-tol" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Tolerance ε
                </label>
                <input
                  id="m2-tol"
                  type="text"
                  value={tolInput}
                  onChange={(e) => setTolInput(e.target.value)}
                  className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 font-mono text-sm text-slate-900 focus:border-cyan-500 focus:outline-none dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                />
              </div>

              <div>
                <label htmlFor="m2-stop" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Stopping Criterion
                </label>
                <select
                  id="m2-stop"
                  value={stoppingCriterion}
                  onChange={(e) => setStoppingCriterion(e.target.value as StoppingCriterion)}
                  className="mt-1 w-full rounded border border-slate-300 bg-white px-2.5 py-2 font-mono text-xs text-slate-900 focus:border-cyan-500 focus:outline-none dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                >
                  <option value="both">Gradient or Step</option>
                  <option value="gradient">Gradient Norm ≤ ε</option>
                  <option value="step">Step Size ≤ ε</option>
                  <option value="fixed">Fixed Max Iter</option>
                </select>
              </div>
            </div>

            {parsedExpr.data?.dimension === 1 && (
              <div>
                <label className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  1D Differentiation Mode
                </label>
                <div className="mt-1 flex items-center gap-1 rounded-md border border-slate-200 bg-slate-50 p-1 dark:border-slate-800 dark:bg-[#0B0F17]">
                  <button
                    type="button"
                    onClick={() => setDescentMode('classical')}
                    className={`min-h-[34px] flex-1 rounded py-1.5 text-xs font-medium transition-colors ${
                      descentMode === 'classical'
                        ? 'bg-cyan-500/15 text-cyan-700 dark:bg-cyan-500/20 dark:text-cyan-300'
                        : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                    }`}
                  >
                    Classical GD
                  </button>
                  <button
                    type="button"
                    onClick={() => setDescentMode('subgradient')}
                    className={`min-h-[34px] flex-1 rounded py-1.5 text-xs font-medium transition-colors ${
                      descentMode === 'subgradient'
                        ? 'bg-cyan-500/15 text-cyan-700 dark:bg-cyan-500/20 dark:text-cyan-300'
                        : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                    }`}
                  >
                    Subgradient Descent
                  </button>
                </div>
                <p className="mt-1.5 text-[11px] leading-relaxed text-slate-600 dark:text-slate-400">
                  {descentMode === 'classical'
                    ? "Classical GD halts with 'derivative_undefined' at non-differentiable kinks (e.g., f(x) = |x| at x = 0)."
                    : 'Subgradient Descent selects g ∈ ∂f(x) = [f′₋, f′₊]; at x = 0 for |x|, ∂f(0) = [−1, 1], so choosing g = 0 is a valid subgradient choice (not an ordinary derivative).'}
                </p>
              </div>
            )}

            {parsedExpr.data?.dimension === 2 && (
              <div>
                <label htmlFor="m2-algo" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Update Rule
                </label>
                <select
                  id="m2-algo"
                  value={algorithm}
                  onChange={(e) => setAlgorithm(e.target.value as OptimizerAlgorithm)}
                  className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 font-mono text-xs text-slate-900 focus:border-cyan-500 focus:outline-none dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                >
                  <option value="gd">Batch Gradient Descent</option>
                  <option value="momentum">Momentum</option>
                  <option value="rmsprop">RMSProp</option>
                  <option value="adam">Adam</option>
                </select>
              </div>
            )}

            {/* Playback & Rerun Controls */}
            <div className="space-y-2 pt-2">
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => {
                    setIsPlaying(false);
                    setRunNonce((n) => n + 1);
                    setStepIndex(0);
                    setIsPlaying(true);
                  }}
                  className="flex min-h-[40px] flex-1 items-center justify-center gap-1.5 rounded-md bg-cyan-600 px-3 py-2 text-xs font-semibold text-white transition-colors hover:bg-cyan-500 dark:bg-cyan-500 dark:text-slate-950 dark:hover:bg-cyan-400 whitespace-nowrap"
                >
                  <Play className="h-3.5 w-3.5" />
                  Start Animation
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setIsPlaying(false);
                    setRunNonce((n) => n + 1);
                    setStepIndex(Infinity);
                  }}
                  className="flex min-h-[40px] items-center gap-1.5 rounded-md border border-slate-300 bg-slate-50 px-3 py-2 text-xs font-medium text-slate-700 hover:border-slate-400 dark:border-slate-700 dark:bg-[#0B0F17] dark:text-slate-200 dark:hover:border-slate-600 whitespace-nowrap"
                >
                  <SkipForward className="h-3.5 w-3.5" />
                  Rerun All
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setIsPlaying(false);
                    setExprInput('x^2');
                    setX0Input('10');
                    setY0Input('0');
                    setAlphaInput(String(defaultSettings?.defaultAlpha ?? 0.1));
                    setMaxIterInput(String(defaultSettings?.defaultMaxIterations ?? 150));
                    setTolInput(String(defaultSettings?.defaultTolerance ?? 1e-6));
                    setStoppingCriterion('both');
                    setAlgorithm(defaultSettings?.defaultAlgorithm ?? 'gd');
                    setStepIndex(Infinity);
                  }}
                  className="flex min-h-[40px] items-center gap-1.5 rounded-md border border-slate-300 bg-slate-50 px-3 py-2 text-xs font-medium text-slate-700 hover:border-slate-400 dark:border-slate-700 dark:bg-[#0B0F17] dark:text-slate-300 dark:hover:border-slate-600 whitespace-nowrap"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  Reset
                </button>
                {onSaveExperiment && activeResult && (
                  <button
                    type="button"
                    onClick={() => {
                      const createdAt = new Date().toISOString().slice(11, 19);
                      const id = `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
                      if (simulation.dim === 1 && simulation.res1D) {
                        const r = simulation.res1D;
                        onSaveExperiment({
                          id,
                          name: `1D (${r.expression}, α=${r.alpha})`,
                          createdAt,
                          expression: r.expression,
                          dimension: 1,
                          algorithm: 'gd',
                          alpha: r.alpha,
                          x0: r.x0,
                          y0: 0,
                          maxIterations: r.maxIterations,
                          tolerance: r.tolerance,
                          seed: 42,
                          softwareVersion: GRADAI_SOFTWARE_VERSION,
                          totalIterations: r.totalIterations,
                          finalX: r.finalX,
                          finalLoss: r.finalFx,
                          finalGradNorm: Math.abs(r.finalGrad),
                          status: r.statusLabel,
                          lossCurve: r.history.map((h) => h.fx),
                          selectedForPlot: true,
                        });
                      } else if (simulation.dim === 2 && simulation.res2D) {
                        const r = simulation.res2D;
                        onSaveExperiment({
                          id,
                          name: `${r.algorithm.toUpperCase()} (${r.expression}, α=${r.alpha})`,
                          createdAt,
                          expression: r.expression,
                          dimension: 2,
                          algorithm: r.algorithm,
                          alpha: r.alpha,
                          x0: r.x0,
                          y0: r.y0,
                          maxIterations: r.maxIterations,
                          tolerance: r.tolerance,
                          seed: 42,
                          softwareVersion: GRADAI_SOFTWARE_VERSION,
                          totalIterations: r.totalIterations,
                          finalX: r.finalX,
                          finalY: r.finalY,
                          finalLoss: r.finalFxy,
                          finalGradNorm: r.finalGradNorm,
                          status: r.statusLabel,
                          lossCurve: r.history.map((h) => h.fxy),
                          selectedForPlot: true,
                        });
                      }
                      setSavedToast(true);
                      window.setTimeout(() => setSavedToast(false), 1600);
                    }}
                    className="flex min-h-[40px] items-center gap-1.5 rounded-md border border-cyan-500/50 bg-cyan-50 px-3 py-2 text-xs font-medium text-cyan-800 hover:bg-cyan-100 dark:bg-cyan-500/10 dark:text-cyan-300 dark:hover:bg-cyan-500/20 whitespace-nowrap"
                  >
                    {savedToast ? (
                      <>
                        <Check className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400" />
                        Saved Run
                      </>
                    ) : (
                      <>
                        <BookmarkPlus className="h-3.5 w-3.5" />
                        Save Run
                      </>
                    )}
                  </button>
                )}
              </div>

              {maxStep > 0 && (
                <div className="rounded border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-[#0B0F17]">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-slate-600 dark:text-slate-400">Step Playback</span>
                    <span className="font-mono text-cyan-700 dark:text-cyan-300 tabular-nums">
                      n = {activeStep} / {maxStep}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={maxStep}
                    value={activeStep}
                    onChange={(e) => {
                      setIsPlaying(false);
                      setStepIndex(Number(e.target.value));
                    }}
                    className="mt-2 w-full accent-cyan-500"
                  />
                  <div className="mt-2 flex items-center justify-between gap-2">
                    <button
                      type="button"
                      onClick={() => {
                        setIsPlaying(false);
                        setStepIndex(Math.max(0, activeStep - 1));
                      }}
                      className="flex min-h-[36px] items-center gap-1 rounded border border-slate-300 px-2.5 py-1 text-xs text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
                    >
                      <ChevronLeft className="h-3.5 w-3.5" />
                      Prev
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        if (activeStep >= maxStep) setStepIndex(0);
                        setIsPlaying((p) => !p);
                      }}
                      className="flex min-h-[36px] items-center gap-1 rounded border border-slate-300 px-3 py-1 text-xs text-cyan-700 hover:bg-slate-100 dark:border-slate-700 dark:text-cyan-300 dark:hover:bg-slate-800"
                    >
                      {isPlaying ? (
                        <>
                          <Pause className="h-3.5 w-3.5" /> Pause
                        </>
                      ) : (
                        <>
                          <Play className="h-3.5 w-3.5" /> Play
                        </>
                      )}
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setIsPlaying(false);
                        setStepIndex(Math.min(maxStep, activeStep + 1));
                      }}
                      className="flex min-h-[36px] items-center gap-1 rounded border border-slate-300 px-2.5 py-1 text-xs text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
                    >
                      Next
                      <ChevronRight className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Step-by-Step Numerical Explanation */}
        {activeResult && (current1D || current2D) && (
          <div
            className={`eval-surface-transition rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#0F141D] ${
              evalCompleted ? 'eval-surface-active' : ''
            }`}
          >
            <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              Step-by-Step Explanation (Iteration {activeStep})
            </h3>
            {current1D && (
              <div className="mt-3 space-y-2 text-xs text-slate-700 dark:text-slate-300">
                <div
                  className={`eval-surface-transition rounded border border-slate-200 bg-slate-50 p-3 font-mono tabular-nums dark:border-slate-800 dark:bg-[#0B0F17] ${
                    stepCompleted ? 'eval-readout-active' : ''
                  }`}
                >
                  <div>xₙ (n = {current1D.iteration}) = {current1D.x.toFixed(6)}</div>
                  <div>f(xₙ) = {current1D.fx.toExponential(4)}</div>
                  <div>
                    {current1D.isSubgradient ? 'g (subgradient)' : "f'"}(xₙ) ={' '}
                    {Number.isFinite(current1D.grad)
                      ? current1D.grad.toExponential(4)
                      : 'Undefined (non-differentiable corner)'}
                  </div>
                </div>
                {next1D && Number.isFinite(current1D.grad) ? (
                  <div
                    className={`eval-surface-transition rounded border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-[#0B0F17] ${
                      stepCompleted ? 'eval-readout-active' : ''
                    }`}
                  >
                    <div className="text-slate-600 dark:text-slate-400">Next Update Calculation:</div>
                    <div className="mt-1 font-mono text-cyan-700 dark:text-cyan-300 tabular-nums">
                      xₙ₊₁ (n = {next1D.iteration}) = {current1D.x.toFixed(4)} − ({activeResult.alpha}) · (
                      {current1D.grad.toFixed(4)}) = {next1D.x.toFixed(6)}
                    </div>
                  </div>
                ) : (
                  <div className="text-slate-600 dark:text-slate-400">{activeResult.explanation}</div>
                )}
              </div>
            )}
            {current2D && (
              <div className="mt-3 space-y-2 text-xs text-slate-700 dark:text-slate-300">
                <div
                  className={`eval-surface-transition rounded border border-slate-200 bg-slate-50 p-3 font-mono tabular-nums dark:border-slate-800 dark:bg-[#0B0F17] ${
                    stepCompleted ? 'eval-readout-active' : ''
                  }`}
                >
                  <div>
                    Xₙ (n = {current2D.iteration}) = ({current2D.x.toFixed(5)}, {current2D.y.toFixed(5)})
                  </div>
                  <div>f(Xₙ) = {current2D.fxy.toExponential(4)}</div>
                  <div>
                    ∇f = ({current2D.gradX.toExponential(3)}, {current2D.gradY.toExponential(3)})
                  </div>
                  <div>‖∇f‖ = {current2D.gradNorm.toExponential(4)}</div>
                </div>
                {next2D ? (
                  <div
                    className={`eval-surface-transition rounded border border-slate-200 bg-slate-50 p-3 font-mono text-cyan-700 dark:border-slate-800 dark:bg-[#0B0F17] dark:text-cyan-300 tabular-nums ${
                      stepCompleted ? 'eval-readout-active' : ''
                    }`}
                  >
                    Xₙ₊₁ (n = {next2D.iteration}) = ({next2D.x.toFixed(5)}, {next2D.y.toFixed(5)}) · Δ ={' '}
                    {next2D.stepDelta.toExponential(3)}
                  </div>
                ) : (
                  <div className="text-slate-600 dark:text-slate-400">{activeResult.explanation}</div>
                )}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Right Visualization & History */}
      <div className="space-y-5 xl:col-span-8">
        {simulation.error && (
          <div className="rounded-lg border border-rose-500/40 bg-rose-50 p-4 text-sm text-rose-800 dark:bg-rose-950/30 dark:text-rose-200">
            <span className="font-mono font-semibold">✖ Validation Error: </span>
            {simulation.error}
          </div>
        )}

        {activeResult && (
          <>
            <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
              <MetricCard
                label="Convergence Status"
                value={`${statusGlyph} ${
                  statusTone === 'emerald'
                    ? 'Converged'
                    : statusTone === 'rose'
                    ? 'Diverged'
                    : 'Stopped'
                }`}
                detail={activeResult.statusLabel}
                tone={statusTone}
                className={`eval-surface-transition ${evalCompleted ? 'eval-surface-active' : ''}`}
              />
              <MetricCard
                label="Total Iterations"
                value={String(activeResult.totalIterations)}
                unit={`/ ${activeResult.maxIterations}`}
                detail={`α = ${activeResult.alpha}`}
                tone="cyan"
                className={`eval-surface-transition ${evalCompleted ? 'eval-surface-active' : ''}`}
              />
              <MetricCard
                label="Final Estimated Minimum"
                value={
                  simulation.dim === 1 && simulation.res1D
                    ? simulation.res1D.finalX.toExponential(3)
                    : simulation.res2D
                    ? `(${simulation.res2D.finalX.toFixed(3)}, ${simulation.res2D.finalY.toFixed(3)})`
                    : '—'
                }
                detail={
                  simulation.dim === 1 && simulation.res1D
                    ? `f(x*) = ${simulation.res1D.finalFx.toExponential(3)}`
                    : simulation.res2D
                    ? `f(X*) = ${simulation.res2D.finalFxy.toExponential(3)}`
                    : undefined
                }
                className={`eval-surface-transition ${evalCompleted ? 'eval-surface-active' : ''}`}
              />
              <MetricCard
                label="Final Gradient"
                value={
                  simulation.dim === 1 && simulation.res1D
                    ? Number.isFinite(simulation.res1D.finalGrad)
                      ? Math.abs(simulation.res1D.finalGrad).toExponential(3)
                      : 'Undefined'
                    : simulation.res2D
                    ? Number.isFinite(simulation.res2D.finalGradNorm)
                      ? simulation.res2D.finalGradNorm.toExponential(3)
                      : 'Undefined'
                    : '—'
                }
                detail={`tol = ${activeResult.tolerance.toExponential(1)}`}
                className={`eval-surface-transition ${evalCompleted ? 'eval-surface-active' : ''}`}
              />
            </div>

            <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
              <PlotlyChart
                data={trajectoryPlot.data}
                layout={trajectoryPlot.layout}
                height={380}
                className={`eval-surface-transition ${evalCompleted ? 'eval-surface-active' : ''}`}
              />
              <PlotlyChart
                data={convergencePlot.data}
                layout={convergencePlot.layout}
                height={380}
                className={`eval-surface-transition ${evalCompleted ? 'eval-surface-active' : ''}`}
              />
            </div>

            {/* Iteration-History Table */}
            <div className="rounded-lg border border-slate-200 bg-white dark:border-slate-800 dark:bg-[#0F141D]">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-4 py-3 dark:border-slate-800">
                <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                  Iteration History (Click a row to inspect step)
                </h3>
                <span className="font-mono text-xs text-slate-600 dark:text-slate-400 tabular-nums">
                  Showing {Math.min(activeResult.history.length, 200)} of{' '}
                  {activeResult.history.length} states
                </span>
              </div>
              <div className="max-h-72 overflow-auto">
                <table className="w-full text-left font-mono text-xs tabular-nums">
                  <thead className="sticky top-0 bg-slate-50 text-slate-600 dark:bg-[#0B0F17] dark:text-slate-400">
                    <tr>
                      <th className="px-4 py-2.5 font-medium">n</th>
                      <th className="px-4 py-2.5 font-medium">xₙ</th>
                      {simulation.dim === 2 && <th className="px-4 py-2.5 font-medium">yₙ</th>}
                      <th className="px-4 py-2.5 font-medium">f(Xₙ)</th>
                      <th className="px-4 py-2.5 font-medium">
                        {simulation.dim === 1 ? "f'(xₙ)" : '‖∇f(Xₙ)‖'}
                      </th>
                      <th className="px-4 py-2.5 font-medium">Step Δ</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200/80 text-slate-800 dark:divide-slate-800/70 dark:text-slate-200">
                    {simulation.dim === 1 &&
                      simulation.res1D?.history.slice(0, 200).map((row) => (
                        <tr
                          key={row.iteration}
                          onClick={() => {
                            setIsPlaying(false);
                            setStepIndex(row.iteration);
                          }}
                          className={`cursor-pointer transition-colors ${
                            row.iteration === activeStep
                              ? 'bg-cyan-50 text-cyan-800 dark:bg-cyan-500/15 dark:text-cyan-200'
                              : 'hover:bg-slate-50 dark:hover:bg-slate-800/30'
                          }`}
                        >
                          <td className="px-4 py-2 text-slate-500 dark:text-slate-400">{row.iteration}</td>
                          <td className="px-4 py-2">{row.x.toFixed(6)}</td>
                          <td className="px-4 py-2">{row.fx.toExponential(4)}</td>
                          <td className="px-4 py-2">
                            {Number.isFinite(row.grad)
                              ? `${row.grad.toExponential(4)}${row.isSubgradient ? ' (subgrad)' : ''}`
                              : 'Undefined'}
                          </td>
                          <td className="px-4 py-2 text-slate-500 dark:text-slate-400">
                            {row.stepDelta.toExponential(3)}
                          </td>
                        </tr>
                      ))}
                    {simulation.dim === 2 &&
                      simulation.res2D?.history.slice(0, 200).map((row) => (
                        <tr
                          key={row.iteration}
                          onClick={() => {
                            setIsPlaying(false);
                            setStepIndex(row.iteration);
                          }}
                          className={`cursor-pointer transition-colors ${
                            row.iteration === activeStep
                              ? 'bg-cyan-50 text-cyan-800 dark:bg-cyan-500/15 dark:text-cyan-200'
                              : 'hover:bg-slate-50 dark:hover:bg-slate-800/30'
                          }`}
                        >
                          <td className="px-4 py-2 text-slate-500 dark:text-slate-400">{row.iteration}</td>
                          <td className="px-4 py-2">{row.x.toFixed(5)}</td>
                          <td className="px-4 py-2">{row.y.toFixed(5)}</td>
                          <td className="px-4 py-2">{row.fxy.toExponential(4)}</td>
                          <td className="px-4 py-2">{row.gradNorm.toExponential(4)}</td>
                          <td className="px-4 py-2 text-slate-500 dark:text-slate-400">
                            {row.stepDelta.toExponential(3)}
                          </td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              </div>
            </div>
          </>
        )}

        <MathTraceConsole
          entries={traceLogs}
          onClear={() => setTraceLogs([])}
          highlighted={evalCompleted}
        />
      </div>
    </div>
  );
}
