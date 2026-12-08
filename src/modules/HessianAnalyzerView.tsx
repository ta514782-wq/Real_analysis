import { RotateCcw } from 'lucide-react';
import { useMemo, useState } from 'react';
import { MathTex } from '../components/MathTex';
import { MetricCard } from '../components/MetricCard';
import { PlotlyChart } from '../components/PlotlyChart';
import {
  analyzeExpression,
  analyzeHessian2D,
  findCriticalPoints2DDetailed,
  scanGridConvexity2D,
} from '../core/mathematics';
import { useTheme } from '../core/themeContext';

const HESSIAN_PRESETS = [
  { label: 'x² + y² (Convex Bowl)', expr: 'x**2 + y**2', x: 0, y: 0 },
  { label: 'x² + 10y² (Ill-Conditioned)', expr: 'x**2 + 10*y**2', x: 0, y: 0 },
  { label: 'x² - y² (Saddle Point)', expr: 'x**2 - y**2', x: 0, y: 0 },
  { label: 'x⁴ + y⁴ (Degenerate H=0)', expr: 'x**4 + y**4', x: 0, y: 0 },
  { label: 'x⁴ - 2x² + y² (Non-Convex)', expr: 'x**4 - 2*x**2 + y**2', x: 0, y: 0 },
  { label: 'log(x) + y² (Partial Domain)', expr: 'log(x) + y**2', x: 1, y: 0 },
];

const fmtNum = (val: number, digits = 3) =>
  Number.isFinite(val) ? val.toFixed(digits) : 'Undefined';

export function HessianAnalyzerView() {
  const { theme } = useTheme();
  const isDark = theme === 'dark';
  const [exprInput, setExprInput] = useState('x**2 - y**2');
  const [evalX, setEvalX] = useState(0);
  const [evalY, setEvalY] = useState(0);
  const [scanBound, setScanBound] = useState(3);
  const [seedResolution, setSeedResolution] = useState(7);
  const [relTolExp, setRelTolExp] = useState(-9);
  const [showDiagnostics, setShowDiagnostics] = useState(false);

  const tolConfig = useMemo(
    () => ({ absTol: 1e-15, relTol: Math.pow(10, relTolExp) }),
    [relTolExp]
  );

  const analysisState = useMemo(() => {
    try {
      const data = analyzeExpression(exprInput, { allowedDimensions: [2] });
      return { data, error: null as string | null };
    } catch (err) {
      return {
        data: null,
        error: err instanceof Error ? err.message : 'Enter a valid function f(x, y).',
      };
    }
  }, [exprInput]);

  const hessianResult = useMemo(() => {
    if (!analysisState.data) return null;
    return analyzeHessian2D(analysisState.data, evalX, evalY, tolConfig);
  }, [analysisState.data, evalX, evalY, tolConfig]);

  const gridConvexity = useMemo(() => {
    if (!analysisState.data) return null;
    return scanGridConvexity2D(analysisState.data, scanBound, 25);
  }, [analysisState.data, scanBound]);

  const criticalSearch = useMemo(() => {
    if (!analysisState.data) return null;
    return findCriticalPoints2DDetailed(analysisState.data, scanBound, seedResolution, tolConfig);
  }, [analysisState.data, scanBound, seedResolution, tolConfig]);

  const criticalPoints = criticalSearch?.points ?? [];

  const candidateStats = useMemo(() => {
    if (!criticalSearch) return { converged: 0, regularized: 0, failed: 0, total: 0 };
    const total = criticalSearch.candidates.length;
    const converged = criticalSearch.candidates.filter((c) => c.converged).length;
    const regularized = criticalSearch.candidates.filter((c) => c.usedRegularization).length;
    const failed = total - converged;
    return { converged, regularized, failed, total };
  }, [criticalSearch]);

  const eigenHeatmapSpec = useMemo((): {
    data: Plotly.Data[];
    layout: Partial<Plotly.Layout>;
  } => {
    if (!gridConvexity) return { data: [], layout: {} };
    return {
      data: [
        {
          x: gridConvexity.xs,
          y: gridConvexity.ys,
          z: gridConvexity.minEigenGrid,
          type: 'heatmap',
          colorscale: 'RdBu',
          zmid: 0,
          name: 'λ_min(x, y)',
        },
        {
          x: [evalX],
          y: [evalY],
          type: 'scatter',
          mode: 'markers',
          name: `Eval (${evalX.toFixed(2)}, ${evalY.toFixed(2)})`,
          marker: { size: 10, color: '#D97706', line: { color: isDark ? '#0D1117' : '#FFFFFF', width: 2 } },
        },
      ],
      layout: {
        title: {
          text: 'Minimum Hessian Eigenvalue λ_min(x, y) Across Domain',
        },
        xaxis: { title: { text: 'x' } },
        yaxis: { title: { text: 'y' } },
      },
    };
  }, [gridConvexity, evalX, evalY, isDark]);

  const quadraticTaylorSpec = useMemo((): {
    data: Plotly.Data[];
    layout: Partial<Plotly.Layout>;
  } => {
    if (!analysisState.data || !hessianResult) return { data: [], layout: {} };
    const f0 = analysisState.data.evalF(evalX, evalY);
    const [gx, gy] = analysisState.data.evalGrad(evalX, evalY);
    const [[h11, h12], [, h22]] = hessianResult.matrix;

    if (!Number.isFinite(f0) || !Number.isFinite(gx) || !Number.isFinite(gy) || !Number.isFinite(h11)) {
      return {
        data: [],
        layout: {
          title: {
            text: `2nd-Order Taylor Model Undefined at (${evalX.toFixed(2)}, ${evalY.toFixed(2)})`,
            font: { size: 13, color: '#D97706' },
          },
        },
      };
    }

    const span = 1.5;
    const gridN = 30;
    const xs: number[] = [];
    const ys: number[] = [];
    const zs: number[][] = [];
    for (let i = 0; i < gridN; i++) {
      xs.push(evalX - span + (i / (gridN - 1)) * (2 * span));
      ys.push(evalY - span + (i / (gridN - 1)) * (2 * span));
    }
    for (let j = 0; j < gridN; j++) {
      const row: number[] = [];
      for (let i = 0; i < gridN; i++) {
        const dx = xs[i] - evalX;
        const dy = ys[j] - evalY;
        const q =
          f0 +
          gx * dx +
          gy * dy +
          0.5 * (h11 * dx * dx + 2 * h12 * dx * dy + h22 * dy * dy);
        row.push(Number.isFinite(q) ? q : NaN);
      }
      zs.push(row);
    }

    return {
      data: [
        {
          x: xs,
          y: ys,
          z: zs,
          type: 'surface',
          colorscale: 'Viridis',
          showscale: false,
          opacity: 0.9,
        } as Plotly.Data,
      ],
      layout: {
        title: {
          text: `Local 2nd-Order Taylor Quadratic Model at (${evalX.toFixed(2)}, ${evalY.toFixed(2)})`,
        },
        margin: { t: 40, r: 10, b: 10, l: 10 },
        scene: {
          xaxis: { title: { text: 'x' }, gridcolor: isDark ? '#1E293B' : '#E2E8F0', color: isDark ? '#94A3B8' : '#475569' },
          yaxis: { title: { text: 'y' }, gridcolor: isDark ? '#1E293B' : '#E2E8F0', color: isDark ? '#94A3B8' : '#475569' },
          zaxis: { title: { text: 'Q(x, y)' }, gridcolor: isDark ? '#1E293B' : '#E2E8F0', color: isDark ? '#94A3B8' : '#475569' },
          bgcolor: isDark ? '#11161F' : '#F8FAFC',
        },
      },
    };
  }, [analysisState.data, hessianResult, evalX, evalY, isDark]);

  const conditionNumber = useMemo(() => {
    if (!hessianResult) return null;
    if (!Number.isFinite(hessianResult.eigenvalues[0]) || !Number.isFinite(hessianResult.eigenvalues[1])) {
      return null;
    }
    const absEigs = hessianResult.eigenvalues.map(Math.abs);
    const maxA = Math.max(...absEigs);
    const minA = Math.min(...absEigs);
    if (minA < 1e-12 * Math.max(1, maxA)) return Infinity;
    return maxA / minA;
  }, [hessianResult]);

  const gridConvexityBadge = useMemo(() => {
    if (!gridConvexity) return { label: '—', tone: 'default' as const };
    const gc = gridConvexity.globalClassification;
    if (gc === 'Strictly Convex on Grid' || gc === 'Convex on Grid') {
      return { label: '● Convex on Grid', tone: 'teal' as const };
    }
    if (gc === 'Strictly Concave on Grid' || gc === 'Concave on Grid') {
      return { label: '▲ Concave on Grid', tone: 'amber' as const };
    }
    if (
      gc === 'Partially Undefined on Grid' ||
      gc === 'Insufficient Domain Coverage' ||
      gc === 'Undefined on Grid'
    ) {
      return { label: '▲ Partial / Undefined', tone: 'amber' as const };
    }
    return { label: '✖ Non-Convex', tone: 'rose' as const };
  }, [gridConvexity]);

  return (
    <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
      {/* Left Configuration */}
      <div className="space-y-5 xl:col-span-4">
        <div className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#151B26]">
          <div className="flex items-start justify-between gap-2">
            <div>
              <h2 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
                Hessian Matrix &amp; Convexity Analyzer
              </h2>
              <p className="mt-1 text-xs text-slate-600 dark:text-slate-400">
                Analyze second-order partial derivatives, eigenvalues, positive/negative definiteness, and domain convexity evidence.
              </p>
            </div>
            <button
              type="button"
              onClick={() => {
                setExprInput('x**2 - y**2');
                setEvalX(0);
                setEvalY(0);
                setScanBound(3);
                setSeedResolution(7);
                setRelTolExp(-9);
              }}
              className="inline-flex min-h-[36px] shrink-0 items-center gap-1 rounded border border-slate-300 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-700 hover:border-slate-400 dark:border-slate-700 dark:bg-[#11161F] dark:text-slate-300 dark:hover:border-slate-600"
            >
              <RotateCcw className="h-3 w-3" />
              Reset
            </button>
          </div>

          <div className="mt-4 grid grid-cols-2 gap-1.5">
            {HESSIAN_PRESETS.map((p) => (
              <button
                key={p.expr}
                type="button"
                onClick={() => {
                  setExprInput(p.expr);
                  setEvalX(p.x);
                  setEvalY(p.y);
                }}
                className={`min-h-[38px] truncate rounded border px-2.5 py-1.5 text-left font-mono text-xs transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 ${
                  exprInput === p.expr
                    ? 'border-blue-600 bg-blue-50 text-blue-800 dark:border-blue-500/60 dark:bg-blue-500/15 dark:text-blue-300'
                    : 'border-slate-200 bg-slate-50 text-slate-700 hover:border-slate-300 hover:text-slate-900 dark:border-slate-800 dark:bg-[#11161F] dark:text-slate-300 dark:hover:border-slate-700 dark:hover:text-slate-100'
                }`}
              >
                {p.label}
              </button>
            ))}
          </div>

          <div className="mt-4 space-y-3">
            <div>
              <label htmlFor="hess-expr" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                Function f(x, y)
              </label>
              <input
                id="hess-expr"
                type="text"
                value={exprInput}
                onChange={(e) => setExprInput(e.target.value)}
                className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 font-mono text-sm text-slate-900 focus:border-blue-600 focus:outline-none dark:border-slate-700 dark:bg-[#0D1117] dark:text-slate-100"
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label htmlFor="hess-x" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Evaluation x
                </label>
                <input
                  id="hess-x"
                  type="number"
                  step="0.25"
                  value={evalX}
                  onChange={(e) => setEvalX(Number(e.target.value))}
                  className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 font-mono text-sm text-slate-900 focus:border-blue-600 focus:outline-none dark:border-slate-700 dark:bg-[#0D1117] dark:text-slate-100"
                />
              </div>
              <div>
                <label htmlFor="hess-y" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Evaluation y
                </label>
                <input
                  id="hess-y"
                  type="number"
                  step="0.25"
                  value={evalY}
                  onChange={(e) => setEvalY(Number(e.target.value))}
                  className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 font-mono text-sm text-slate-900 focus:border-blue-600 focus:outline-none dark:border-slate-700 dark:bg-[#0D1117] dark:text-slate-100"
                />
              </div>
            </div>

            <div>
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="hess-bound" className="font-medium text-slate-700 dark:text-slate-300">
                  Grid Scan Radius [-R, R]²
                </label>
                <span className="font-mono text-blue-700 dark:text-blue-400 tabular-nums">R = {scanBound}</span>
              </div>
              <input
                id="hess-bound"
                type="range"
                min={1.5}
                max={6}
                step={0.5}
                value={scanBound}
                onChange={(e) => setScanBound(Number(e.target.value))}
                className="mt-1.5 w-full accent-blue-600 dark:accent-blue-500"
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <div className="flex items-center justify-between text-xs">
                  <label htmlFor="hess-seeds" className="font-medium text-slate-700 dark:text-slate-300">
                    Newton Seeds
                  </label>
                  <span className="font-mono text-blue-700 dark:text-blue-400 tabular-nums">
                    {seedResolution}×{seedResolution}
                  </span>
                </div>
                <input
                  id="hess-seeds"
                  type="range"
                  min={5}
                  max={13}
                  step={2}
                  value={seedResolution}
                  onChange={(e) => setSeedResolution(Number(e.target.value))}
                  className="mt-1.5 w-full accent-blue-600 dark:accent-blue-500"
                />
              </div>
              <div>
                <label htmlFor="hess-tol" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Relative Eigen Tol
                </label>
                <select
                  id="hess-tol"
                  value={relTolExp}
                  onChange={(e) => setRelTolExp(Number(e.target.value))}
                  className="mt-1 w-full rounded border border-slate-300 bg-white px-2 py-1.5 font-mono text-xs text-slate-900 focus:border-blue-600 focus:outline-none dark:border-slate-700 dark:bg-[#0D1117] dark:text-slate-100"
                >
                  <option value={-6}>10⁻⁶ (Coarse)</option>
                  <option value={-9}>10⁻⁹ (Standard)</option>
                  <option value={-12}>10⁻¹² (Tight)</option>
                </select>
              </div>
            </div>
          </div>
        </div>

        {/* Symbolic & Numeric Hessian Matrices */}
        {analysisState.data && hessianResult && (
          <div className="rounded-lg border border-slate-200 bg-white p-5 space-y-3 dark:border-slate-800 dark:bg-[#151B26]">
            <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              Symbolic &amp; Evaluated Hessian
            </h3>
            <div className="rounded border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-[#11161F]">
              <div className="text-xs text-slate-600 dark:text-slate-400">Symbolic H(x, y)</div>
              <MathTex
                block
                tex={`H(x, y) = \\begin{bmatrix} ${analysisState.data.d2fDx2Latex} & ${analysisState.data.d2fDxDyLatex} \\\\ ${analysisState.data.d2fDxDyLatex} & ${analysisState.data.d2fDy2Latex} \\end{bmatrix}`}
              />
            </div>
            <div className="rounded border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-[#11161F]">
              <div className="text-xs text-slate-600 dark:text-slate-400">
                Numeric H({evalX.toFixed(2)}, {evalY.toFixed(2)})
              </div>
              {Number.isFinite(hessianResult.matrix[0][0]) ? (
                <MathTex
                  block
                  tex={`H = \\begin{bmatrix} ${hessianResult.matrix[0][0].toFixed(3)} & ${hessianResult.matrix[0][1].toFixed(3)} \\\\ ${hessianResult.matrix[1][0].toFixed(3)} & ${hessianResult.matrix[1][1].toFixed(3)} \\end{bmatrix}`}
                />
              ) : (
                <div className="mt-2 font-mono text-xs text-amber-700 dark:text-amber-300">
                  Undefined / Out of real differentiable domain at ({evalX.toFixed(2)}, {evalY.toFixed(2)}).
                </div>
              )}
            </div>
            <div className="space-y-2 text-xs leading-relaxed text-slate-700 dark:text-slate-300">
              <div>
                <span className="font-semibold text-slate-900 dark:text-slate-100">Interpretation: </span>
                {hessianResult.convexityNote}
                {conditionNumber !== null &&
                  Number.isFinite(conditionNumber) &&
                  hessianResult.definiteness === 'Positive Definite' && (
                    <span>
                      {' '}
                      Condition number κ = {conditionNumber.toFixed(2)}; stable quadratic step bound is α &lt;{' '}
                      {(2 / Math.max(...hessianResult.eigenvalues)).toFixed(4)}.
                    </span>
                  )}
              </div>
              <div className="rounded border border-slate-200 bg-slate-50 p-2.5 text-[11px] text-slate-600 space-y-1 dark:border-slate-800 dark:bg-[#11161F] dark:text-slate-400">
                <div>
                  <span className="font-semibold text-amber-700 dark:text-amber-300">Higher-Order Caveat:</span> When{' '}
                  <span className="font-mono">det(H) = 0</span> or <span className="font-mono">H = 0</span> (e.g.{' '}
                  <span className="font-mono">x⁴ + y⁴</span> at (0,0)), eigenvalues alone are inconclusive—higher-order terms decide extremum vs saddle.
                </div>
                <div>
                  <span className="font-semibold text-blue-700 dark:text-blue-400">Evidence vs Proof:</span> A positive-semidefinite Hessian throughout a convex domain is sufficient for convexity under C² differentiability, whereas a finite grid sample only provides empirical evidence.
                </div>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Right Stage */}
      <div className="space-y-5 xl:col-span-8">
        {analysisState.error && (
          <div className="rounded-lg border border-rose-500/40 bg-rose-50 p-4 text-sm text-rose-800 dark:bg-rose-950/30 dark:text-rose-200">
            <span className="font-mono font-semibold">✖ Input Error: </span>
            {analysisState.error}
          </div>
        )}

        {hessianResult && gridConvexity && (
          <>
            <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
              <MetricCard
                label="Definiteness at Point"
                value={hessianResult.definiteness}
                detail={hessianResult.classification}
                tone={
                  hessianResult.definiteness === 'Positive Definite'
                    ? 'teal'
                    : hessianResult.definiteness === 'Indefinite (Saddle)'
                    ? 'amber'
                    : hessianResult.definiteness === 'Negative Definite' ||
                      hessianResult.definiteness === 'Undefined / Out of Domain'
                    ? 'rose'
                    : 'default'
                }
              />
              <MetricCard
                label="Eigenvalues (λ₁, λ₂)"
                value={
                  Number.isFinite(hessianResult.eigenvalues[0])
                    ? `${hessianResult.eigenvalues[0].toFixed(2)}, ${hessianResult.eigenvalues[1].toFixed(2)}`
                    : 'Undefined'
                }
                detail={`det = ${fmtNum(hessianResult.determinant)} · tr = ${fmtNum(hessianResult.trace)}`}
                tone="blue"
              />
              <MetricCard
                label="Grid Convexity (Empirical)"
                value={gridConvexityBadge.label}
                detail={`${gridConvexity.globalClassification} · ${gridConvexity.validCount}/${gridConvexity.totalCount} (${gridConvexity.coveragePct.toFixed(0)}%)`}
                tone={gridConvexityBadge.tone}
              />
              <MetricCard
                label="Condition Number κ"
                value={
                  conditionNumber === null
                    ? 'Undefined'
                    : Number.isFinite(conditionNumber)
                    ? conditionNumber.toFixed(2)
                    : '∞'
                }
                detail={
                  Number.isFinite(gridConvexity.minEigenvalue)
                    ? `min λ = ${gridConvexity.minEigenvalue.toFixed(2)} on ${gridConvexity.gridResolution}×${gridConvexity.gridResolution} grid`
                    : 'No valid eigenvalues on grid'
                }
              />
            </div>

            {/* Domain Coverage & Evidence Banner */}
            <div
              className={`rounded-lg border px-4 py-3 text-xs ${
                gridConvexity.invalidCount > 0
                  ? 'border-amber-500/40 bg-amber-50 text-amber-900 dark:bg-amber-950/20 dark:text-amber-200'
                  : 'border-slate-200 bg-white text-slate-700 dark:border-slate-800 dark:bg-[#151B26] dark:text-slate-300'
              }`}
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-mono font-semibold">
                  Region [-{gridConvexity.bound}, {gridConvexity.bound}]² ·{' '}
                  {gridConvexity.gridResolution}×{gridConvexity.gridResolution} Grid · Valid:{' '}
                  {gridConvexity.validCount}/{gridConvexity.totalCount} ({gridConvexity.coveragePct.toFixed(1)}%) · Invalid:{' '}
                  {gridConvexity.invalidCount}
                </span>
              </div>
              <p className="mt-1 leading-relaxed opacity-90">{gridConvexity.evidenceDisclaimer}</p>
            </div>

            <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
              <PlotlyChart
                data={eigenHeatmapSpec.data}
                layout={eigenHeatmapSpec.layout}
                height={400}
              />
              <PlotlyChart
                data={quadraticTaylorSpec.data}
                layout={quadraticTaylorSpec.layout}
                height={400}
              />
            </div>

            {/* Detected Critical Points Table */}
            <div className="rounded-lg border border-slate-200 bg-white dark:border-slate-800 dark:bg-[#151B26]">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-4 py-3 dark:border-slate-800">
                <div>
                  <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                    Approximate Critical Points (∇f ≈ 0, Backtracking Damped Newton in [-{scanBound}, {scanBound}]²)
                  </h3>
                  <p className="text-[11px] text-slate-600 dark:text-slate-400">
                    {criticalSearch?.disclaimer}
                  </p>
                </div>
                <div className="flex items-center gap-3 font-mono text-xs text-slate-600 dark:text-slate-400">
                  <span>
                    {criticalPoints.length} unique · {candidateStats.converged}/{candidateStats.total} seeds converged
                    {candidateStats.regularized > 0 ? ` (${candidateStats.regularized} regularized)` : ''}
                  </span>
                  <button
                    type="button"
                    onClick={() => setShowDiagnostics((v) => !v)}
                    className="rounded border border-slate-300 bg-slate-50 px-2.5 py-1 text-[11px] text-blue-700 hover:border-blue-500/60 dark:border-slate-700 dark:bg-[#11161F] dark:text-blue-400"
                  >
                    {showDiagnostics ? 'Hide Seed Log' : 'Seed Diagnostics'}
                  </button>
                </div>
              </div>
              {criticalPoints.length === 0 ? (
                <div className="px-4 py-4 text-xs text-slate-600 dark:text-slate-400">
                  No critical point estimates converged inside [-{scanBound}, {scanBound}]² from the {seedResolution}×{seedResolution} starting seeds ({candidateStats.failed} non-convergent/out-of-box seeds).
                </div>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-left font-mono text-xs tabular-nums">
                    <thead className="bg-slate-50 text-slate-600 dark:bg-[#11161F] dark:text-slate-400">
                      <tr>
                        <th className="px-4 py-2.5 font-medium">(x*, y*)</th>
                        <th className="px-4 py-2.5 font-medium">f(x*, y*)</th>
                        <th className="px-4 py-2.5 font-medium">λ₁, λ₂</th>
                        <th className="px-4 py-2.5 font-medium">Definiteness</th>
                        <th className="px-4 py-2.5 font-medium">Classification</th>
                        <th className="px-4 py-2.5 font-medium">Solver Notes</th>
                        <th className="px-4 py-2.5 font-medium">Action</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200 text-slate-800 dark:divide-slate-800/80 dark:text-slate-200">
                      {criticalPoints.map((pt, idx) => (
                        <tr key={idx} className="hover:bg-slate-50 dark:hover:bg-slate-800/30">
                          <td className="px-4 py-2.5">
                            ({pt.x.toFixed(4)}, {pt.y.toFixed(4)})
                          </td>
                          <td className="px-4 py-2.5">{pt.fxy.toFixed(4)}</td>
                          <td className="px-4 py-2.5">
                            {fmtNum(pt.hessian.eigenvalues[0], 2)}, {fmtNum(pt.hessian.eigenvalues[1], 2)}
                          </td>
                          <td className="px-4 py-2.5">{pt.hessian.definiteness}</td>
                          <td className="px-4 py-2.5 text-blue-700 dark:text-blue-400">
                            {pt.hessian.classification}
                          </td>
                          <td className="px-4 py-2.5 text-[11px] text-slate-600 dark:text-slate-400">
                            {pt.iterations} iters · {pt.usedRegularization ? 'LM regularized' : 'exact Newton'}
                          </td>
                          <td className="px-4 py-2.5">
                            <button
                              type="button"
                              onClick={() => {
                                setEvalX(Number(pt.x.toFixed(3)));
                                setEvalY(Number(pt.y.toFixed(3)));
                              }}
                              className="text-blue-700 hover:text-blue-600 underline dark:text-blue-400 dark:hover:text-blue-300"
                            >
                              Inspect Point
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              {showDiagnostics && criticalSearch && (
                <div className="border-t border-slate-200 bg-slate-50 p-4 dark:border-slate-800 dark:bg-[#11161F]">
                  <div className="mb-2 text-xs font-semibold text-slate-700 dark:text-slate-300">
                    Starting Seed Diagnostics (showing up to 25 seeds)
                  </div>
                  <div className="max-h-56 overflow-auto">
                    <table className="w-full text-left font-mono text-[11px] tabular-nums">
                      <thead className="text-slate-600 dark:text-slate-400">
                        <tr>
                          <th className="py-1.5 pr-3">Seed</th>
                          <th className="py-1.5 pr-3">Final (x, y)</th>
                          <th className="py-1.5 pr-3">Status</th>
                          <th className="py-1.5 pr-3">Iters</th>
                          <th className="py-1.5 pr-3">‖∇f‖</th>
                          <th className="py-1.5">Note</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-200 text-slate-700 dark:divide-slate-800/60 dark:text-slate-300">
                        {criticalSearch.candidates.slice(0, 25).map((c, idx) => (
                          <tr key={idx}>
                            <td className="py-1.5 pr-3">
                              ({c.seedX.toFixed(2)}, {c.seedY.toFixed(2)})
                            </td>
                            <td className="py-1.5 pr-3">
                              ({fmtNum(c.finalX, 2)}, {fmtNum(c.finalY, 2)})
                            </td>
                            <td
                              className={`py-1.5 pr-3 ${
                                c.converged ? 'text-teal-700 dark:text-teal-400' : 'text-amber-700 dark:text-amber-400'
                              }`}
                            >
                              {c.converged ? 'Converged' : 'Did not converge'}
                            </td>
                            <td className="py-1.5 pr-3">{c.iterations}</td>
                            <td className="py-1.5 pr-3">
                              {Number.isFinite(c.finalGradNorm)
                                ? c.finalGradNorm.toExponential(2)
                                : 'NaN'}
                            </td>
                            <td className="py-1.5 text-slate-600 dark:text-slate-400">
                              {c.failureReason ?? (c.usedRegularization ? 'Used Hessian regularization' : 'Standard damped Newton')}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          </>
        )}
      </div>
    </div>
  );
}

