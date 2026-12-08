import { RotateCcw } from 'lucide-react';
import { useMemo, useState } from 'react';
import { FunctionDerivativeRechartsCard } from '../components/FunctionDerivativeRechartsCard';
import { MathTex } from '../components/MathTex';
import { MetricCard } from '../components/MetricCard';
import { PlotlyChart } from '../components/PlotlyChart';
import {
  analyzeExpression,
  analyzeHessian2D,
  findStationaryPoints1D,
} from '../core/mathematics';
import { useTheme } from '../core/themeContext';

const FUNCTION_PRESETS = [
  { label: 'x**2', expr: 'x**2', desc: 'Convex parabola' },
  { label: 'x**3 - 4*x', expr: 'x**3 - 4*x', desc: 'Cubic with local min & max' },
  { label: 'sin(x)', expr: 'sin(x)', desc: 'Periodic trigonometric' },
  { label: 'exp(x)', expr: 'exp(x)', desc: 'Strictly increasing exponential' },
  { label: 'x**4 - 3*x**2 + x', expr: 'x**4 - 3*x**2 + x', desc: 'Double-well quartic' },
  { label: 'x**2 + y**2', expr: 'x**2 + y**2', desc: '2D isotropic paraboloid' },
  { label: 'x**2 - y**2', expr: 'x**2 - y**2', desc: '2D hyperbolic saddle' },
];

export function FunctionExplorerView() {
  const { theme } = useTheme();
  const isDark = theme === 'dark';
  const [exprInput, setExprInput] = useState('x**3 - 4*x');
  const [domainBound, setDomainBound] = useState(4);
  const [probeX, setProbeX] = useState(1.0);
  const [probeY, setProbeY] = useState(1.0);
  const [showDerivativeCurve, setShowDerivativeCurve] = useState(true);
  const [showTangentLine, setShowTangentLine] = useState(true);
  const [plotMode2D, setPlotMode2D] = useState<'contour' | 'surface'>('contour');

  const analysisState = useMemo(() => {
    try {
      const data = analyzeExpression(exprInput);
      return { data, error: null as string | null };
    } catch (err) {
      return {
        data: null,
        error: err instanceof Error ? err.message : 'Invalid expression.',
      };
    }
  }, [exprInput]);

  const stationary1D = useMemo(() => {
    if (!analysisState.data || analysisState.data.dimension !== 1) return [];
    return findStationaryPoints1D(analysisState.data, -domainBound, domainBound);
  }, [analysisState.data, domainBound]);

  const probeStats = useMemo(() => {
    const a = analysisState.data;
    if (!a) return null;
    if (a.dimension === 1) {
      const fx = a.evalF(probeX);
      const [fp] = a.evalGrad(probeX);
      const { fxx } = a.evalSecondPartials(probeX);
      return {
        dim: 1 as const,
        fx,
        fp,
        fxx,
      };
    }
    const fxy = a.evalF(probeX, probeY);
    const [gx, gy] = a.evalGrad(probeX, probeY);
    const hessian = analyzeHessian2D(a, probeX, probeY);
    return {
      dim: 2 as const,
      fxy,
      gx,
      gy,
      gradNorm: Math.hypot(gx, gy),
      hessian,
    };
  }, [analysisState.data, probeX, probeY]);

  const plotlySpec = useMemo((): { data: Plotly.Data[]; layout: Partial<Plotly.Layout> } => {
    const a = analysisState.data;
    if (!a) return { data: [], layout: {} };

    if (a.dimension === 1) {
      const xs: number[] = [];
      const fVals: number[] = [];
      const dfVals: number[] = [];
      const n = 300;
      for (let i = 0; i <= n; i++) {
        const xv = -domainBound + (i / n) * (2 * domainBound);
        const yv = a.evalF(xv);
        const dyv = a.evalGrad(xv)[0];
        xs.push(xv);
        fVals.push(Number.isFinite(yv) && Math.abs(yv) < 1e4 ? yv : NaN);
        dfVals.push(Number.isFinite(dyv) && Math.abs(dyv) < 1e4 ? dyv : NaN);
      }

      const traces: Plotly.Data[] = [
        {
          x: xs,
          y: fVals,
          type: 'scatter',
          mode: 'lines',
          name: 'f(x)',
          line: { color: '#2563EB', width: 2.5 },
        },
      ];

      if (showDerivativeCurve) {
        traces.push({
          x: xs,
          y: dfVals,
          type: 'scatter',
          mode: 'lines',
          name: "f'(x)",
          line: { color: '#7C3AED', width: 1.75, dash: 'dash' },
        });
      }

      if (showTangentLine && probeStats?.dim === 1 && Number.isFinite(probeStats.fx) && Number.isFinite(probeStats.fp)) {
        const span = Math.max(0.8, domainBound * 0.25);
        const tx = [probeX - span, probeX + span];
        const ty = tx.map((xv) => probeStats.fx + probeStats.fp * (xv - probeX));
        traces.push({
          x: tx,
          y: ty,
          type: 'scatter',
          mode: 'lines',
          name: `Tangent at x=${probeX.toFixed(2)}`,
          line: { color: '#D97706', width: 2 },
        });
        traces.push({
          x: [probeX],
          y: [probeStats.fx],
          type: 'scatter',
          mode: 'markers',
          name: 'Probe Point',
          marker: { color: '#D97706', size: 10, line: { color: isDark ? '#0D1117' : '#FFFFFF', width: 1.5 } },
        });
      }

      if (stationary1D.length > 0) {
        traces.push({
          x: stationary1D.map((s) => s.x),
          y: stationary1D.map((s) => s.fx),
          text: stationary1D.map((s) => `${s.classification} (${s.x.toFixed(3)}, ${s.fx.toFixed(3)})`),
          hoverinfo: 'text',
          type: 'scatter',
          mode: 'markers',
          name: 'Stationary Points',
          marker: {
            size: 10,
            symbol: 'diamond',
            color: stationary1D.map((s) =>
              s.classification.startsWith('Local Minimum')
                ? '#0D9488'
                : s.classification.startsWith('Local Maximum')
                ? '#E11D48'
                : '#D97706'
            ),
            line: { color: isDark ? '#0D1117' : '#FFFFFF', width: 1.5 },
          },
        });
      }

      return {
        data: traces,
        layout: {
          title: {
            text: `Function & Derivative Visualization on [${-domainBound}, ${domainBound}]`,
          },
          xaxis: { title: { text: 'x' } },
          yaxis: { title: { text: 'Value' } },
        },
      };
    }

    // 2D Visualization
    const gridN = 45;
    const gx: number[] = [];
    const gy: number[] = [];
    const gz: number[][] = [];
    for (let i = 0; i < gridN; i++) {
      const v = -domainBound + (i / (gridN - 1)) * (2 * domainBound);
      gx.push(v);
      gy.push(v);
    }
    for (let j = 0; j < gridN; j++) {
      const row: number[] = [];
      for (let i = 0; i < gridN; i++) {
        const val = a.evalF(gx[i], gy[j]);
        row.push(Number.isFinite(val) && Math.abs(val) < 1e4 ? val : NaN);
      }
      gz.push(row);
    }

    if (plotMode2D === 'surface') {
      const probeZ = a.evalF(probeX, probeY);
      return {
        data: [
          {
            x: gx,
            y: gy,
            z: gz,
            type: 'surface',
            colorscale: 'Cividis',
            opacity: 0.92,
            name: 'f(x, y)',
          } as Plotly.Data,
          {
            x: [probeX],
            y: [probeY],
            z: [Number.isFinite(probeZ) ? probeZ : 0],
            type: 'scatter3d',
            mode: 'markers',
            name: 'Probe (x, y)',
            marker: { size: 6, color: '#F59E0B' },
          } as Plotly.Data,
        ],
        layout: {
          title: {
            text: '3D Surface Preview f(x, y)',
          },
          margin: { t: 40, r: 10, b: 10, l: 10 },
          scene: {
            xaxis: { title: { text: 'x' }, gridcolor: isDark ? '#1E293B' : '#E2E8F0', color: isDark ? '#94A3B8' : '#475569' },
            yaxis: { title: { text: 'y' }, gridcolor: isDark ? '#1E293B' : '#E2E8F0', color: isDark ? '#94A3B8' : '#475569' },
            zaxis: { title: { text: 'f(x, y)' }, gridcolor: isDark ? '#1E293B' : '#E2E8F0', color: isDark ? '#94A3B8' : '#475569' },
            bgcolor: isDark ? '#11161F' : '#F8FAFC',
          },
        },
      };
    }

    const traces2D: Plotly.Data[] = [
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
        x: [probeX],
        y: [probeY],
        type: 'scatter',
        mode: 'markers',
        name: `Probe (${probeX.toFixed(2)}, ${probeY.toFixed(2)})`,
        marker: { size: 10, color: '#D97706', line: { color: isDark ? '#0D1117' : '#FFFFFF', width: 1.5 } },
      },
    ];

    if (probeStats?.dim === 2 && probeStats.gradNorm > 1e-8) {
      const scale = Math.min(domainBound * 0.35, 1.2) / Math.max(1, probeStats.gradNorm);
      traces2D.push({
        x: [probeX, probeX - probeStats.gx * scale],
        y: [probeY, probeY - probeStats.gy * scale],
        type: 'scatter',
        mode: 'lines+markers',
        name: 'Descent Direction (-∇f)',
        line: { color: '#2563EB', width: 2.5 },
        marker: { size: [4, 8], color: '#2563EB' },
      });
    }

    return {
      data: traces2D,
      layout: {
        title: {
          text: '2D Contour Map & Steepest Descent Vector',
        },
        xaxis: { title: { text: 'x' } },
        yaxis: { title: { text: 'y' } },
      },
    };
  }, [analysisState.data, domainBound, probeX, probeY, showDerivativeCurve, showTangentLine, plotMode2D, probeStats, stationary1D, isDark]);

  return (
    <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
      {/* Left Controls */}
      <div className="space-y-5 xl:col-span-4">
        <div className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#151B26]">
          <div className="flex items-start justify-between gap-2">
            <div>
              <h2 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
                Function Explorer
              </h2>
              <p className="mt-1 text-xs text-slate-600 dark:text-slate-400">
                Inspect symbolic derivatives, tangent slopes, stationary points, and local curvature safely via AST parsing.
              </p>
            </div>
            <button
              type="button"
              onClick={() => {
                setExprInput('x**3 - 4*x');
                setDomainBound(4);
                setProbeX(1.0);
                setProbeY(1.0);
                setShowDerivativeCurve(true);
                setShowTangentLine(true);
                setPlotMode2D('contour');
              }}
              className="inline-flex min-h-[36px] shrink-0 items-center gap-1 rounded border border-slate-300 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-700 hover:border-slate-400 dark:border-slate-700 dark:bg-[#11161F] dark:text-slate-300 dark:hover:border-slate-600"
            >
              <RotateCcw className="h-3 w-3" />
              Reset
            </button>
          </div>

          <div className="mt-4">
            <label className="block text-xs font-medium text-slate-700 dark:text-slate-300">
              Predefined Functions
            </label>
            <div className="mt-1.5 grid grid-cols-2 gap-1.5">
              {FUNCTION_PRESETS.map((p) => (
                <button
                  key={p.expr}
                  type="button"
                  onClick={() => setExprInput(p.expr)}
                  title={p.desc}
                  className={`min-h-[38px] truncate rounded border px-2.5 py-1.5 text-left font-mono text-xs transition-colors ${
                    exprInput === p.expr
                      ? 'border-blue-600 bg-blue-50 text-blue-800 dark:border-blue-500/60 dark:bg-blue-500/15 dark:text-blue-300'
                      : 'border-slate-200 bg-slate-50 text-slate-700 hover:border-slate-300 hover:text-slate-900 dark:border-slate-800 dark:bg-[#11161F] dark:text-slate-300 dark:hover:border-slate-700 dark:hover:text-slate-100'
                  }`}
                >
                  {p.label}
                </button>
              ))}
            </div>
          </div>

          <div className="mt-4 space-y-3">
            <div>
              <label htmlFor="m1-expr" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                Expression f(x) or f(x, y)
              </label>
              <input
                id="m1-expr"
                type="text"
                value={exprInput}
                onChange={(e) => setExprInput(e.target.value)}
                placeholder="e.g. x**3 - 4*x"
                className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 font-mono text-sm text-slate-900 focus:border-blue-600 focus:outline-none dark:border-slate-700 dark:bg-[#0D1117] dark:text-slate-100"
              />
            </div>

            <div>
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="m1-domain" className="font-medium text-slate-700 dark:text-slate-300">
                  Plot Domain [-R, R]
                </label>
                <span className="font-mono text-blue-700 dark:text-blue-400 tabular-nums">R = {domainBound}</span>
              </div>
              <input
                id="m1-domain"
                type="range"
                min={2}
                max={12}
                step={1}
                value={domainBound}
                onChange={(e) => {
                  const val = Number(e.target.value);
                  setDomainBound(val);
                  setProbeX((px) => Math.max(-val, Math.min(val, px)));
                  setProbeY((py) => Math.max(-val, Math.min(val, py)));
                }}
                className="mt-1.5 w-full accent-blue-600 dark:accent-blue-500"
              />
            </div>

            <div>
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="m1-probex" className="font-medium text-slate-700 dark:text-slate-300">
                  Probe Coordinate x
                </label>
                <span className="font-mono text-amber-700 dark:text-amber-300 tabular-nums">
                  x = {probeX.toFixed(2)}
                </span>
              </div>
              <input
                id="m1-probex"
                type="range"
                min={-domainBound}
                max={domainBound}
                step={0.05}
                value={probeX}
                onChange={(e) => setProbeX(Number(e.target.value))}
                className="mt-1.5 w-full accent-amber-600 dark:accent-amber-500"
              />
            </div>

            {analysisState.data?.dimension === 2 && (
              <div>
                <div className="flex items-center justify-between text-xs">
                  <label htmlFor="m1-probey" className="font-medium text-slate-700 dark:text-slate-300">
                    Probe Coordinate y
                  </label>
                  <span className="font-mono text-amber-700 dark:text-amber-300 tabular-nums">
                    y = {probeY.toFixed(2)}
                  </span>
                </div>
                <input
                  id="m1-probey"
                  type="range"
                  min={-domainBound}
                  max={domainBound}
                  step={0.05}
                  value={probeY}
                  onChange={(e) => setProbeY(Number(e.target.value))}
                  className="mt-1.5 w-full accent-amber-600 dark:accent-amber-500"
                />
              </div>
            )}

            {analysisState.data?.dimension === 1 ? (
              <div className="flex flex-wrap gap-4 pt-1 text-xs text-slate-700 dark:text-slate-300">
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={showDerivativeCurve}
                    onChange={(e) => setShowDerivativeCurve(e.target.checked)}
                    className="accent-blue-600"
                  />
                  Show f&apos;(x) curve
                </label>
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={showTangentLine}
                    onChange={(e) => setShowTangentLine(e.target.checked)}
                    className="accent-amber-600"
                  />
                  Show tangent line
                </label>
              </div>
            ) : (
              <div className="flex items-center gap-1 rounded-md border border-slate-200 bg-slate-50 p-1 dark:border-slate-800 dark:bg-[#11161F]">
                <button
                  type="button"
                  onClick={() => setPlotMode2D('contour')}
                  className={`flex-1 rounded py-1.5 text-xs font-medium transition-colors ${
                    plotMode2D === 'contour'
                      ? 'bg-blue-600/15 text-blue-800 dark:bg-blue-500/20 dark:text-blue-300'
                      : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                  }`}
                >
                  2D Contour
                </button>
                <button
                  type="button"
                  onClick={() => setPlotMode2D('surface')}
                  className={`flex-1 rounded py-1.5 text-xs font-medium transition-colors ${
                    plotMode2D === 'surface'
                      ? 'bg-blue-600/15 text-blue-800 dark:bg-blue-500/20 dark:text-blue-300'
                      : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                  }`}
                >
                  3D Surface
                </button>
              </div>
            )}
          </div>
        </div>

        {/* Symbolic Expressions */}
        {analysisState.data && (
          <div className="rounded-lg border border-slate-200 bg-white p-5 space-y-3 dark:border-slate-800 dark:bg-[#151B26]">
            <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              Symbolic Calculus
            </h3>
            <div className="rounded border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-[#11161F]">
              <div className="text-xs text-slate-600 dark:text-slate-400">Function</div>
              <MathTex
                block
                tex={
                  analysisState.data.dimension === 1
                    ? `f(x) = ${analysisState.data.latexF}`
                    : `f(x, y) = ${analysisState.data.latexF}`
                }
              />
            </div>

            {analysisState.data.dimension === 1 ? (
              <div className="rounded border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-[#11161F]">
                <div className="text-xs text-slate-600 dark:text-slate-400">Symbolic Derivatives</div>
                <MathTex block tex={`f'(x) = ${analysisState.data.dfDxLatex}`} />
                <MathTex block tex={`f''(x) = ${analysisState.data.d2fDx2Latex}`} />
              </div>
            ) : (
              <div className="rounded border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-[#11161F]">
                <div className="text-xs text-slate-600 dark:text-slate-400">Gradient & Hessian</div>
                <MathTex
                  block
                  tex={`\\nabla f = \\begin{bmatrix} ${analysisState.data.dfDxLatex} \\\\ ${analysisState.data.dfDyLatex} \\end{bmatrix}`}
                />
                <MathTex
                  block
                  tex={`H = \\begin{bmatrix} ${analysisState.data.d2fDx2Latex} & ${analysisState.data.d2fDxDyLatex} \\\\ ${analysisState.data.d2fDxDyLatex} & ${analysisState.data.d2fDy2Latex} \\end{bmatrix}`}
                />
              </div>
            )}
          </div>
        )}
      </div>

      {/* Right Stage */}
      <div className="space-y-5 xl:col-span-8">
        {analysisState.error && (
          <div className="rounded-lg border border-rose-500/40 bg-rose-50 p-4 text-sm text-rose-800 dark:bg-rose-950/30 dark:text-rose-200">
            <span className="font-mono font-semibold">✖ Validation Error: </span>
            {analysisState.error}
          </div>
        )}

        {probeStats && (
          <>
            {probeStats.dim === 1 ? (
              <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
                <MetricCard
                  label="Probe f(x)"
                  value={Number.isFinite(probeStats.fx) ? probeStats.fx.toFixed(4) : 'Undefined'}
                  detail={`at x = ${probeX.toFixed(2)}`}
                  tone="blue"
                />
                <MetricCard
                  label="Slope f'(x)"
                  value={Number.isFinite(probeStats.fp) ? probeStats.fp.toFixed(4) : 'Undefined'}
                  detail={
                    probeStats.fp > 1e-4
                      ? 'Increasing (descent goes left)'
                      : probeStats.fp < -1e-4
                      ? 'Decreasing (descent goes right)'
                      : 'Near stationary point'
                  }
                />
                <MetricCard
                  label="Curvature f''(x)"
                  value={Number.isFinite(probeStats.fxx) ? probeStats.fxx.toFixed(4) : 'Undefined'}
                  detail={
                    probeStats.fxx > 0
                      ? 'Locally convex (cup up)'
                      : probeStats.fxx < 0
                      ? 'Locally concave (cup down)'
                      : 'Zero curvature'
                  }
                />
                <MetricCard
                  label="Stationary Points"
                  value={String(stationary1D.length)}
                  unit={`in [-${domainBound}, ${domainBound}]`}
                  detail={
                    stationary1D.length > 0
                      ? `${stationary1D.filter((s) => s.classification.startsWith('Local Minimum')).length} min · ${stationary1D.filter((s) => s.classification.startsWith('Local Maximum')).length} max`
                      : 'None found in interval'
                  }
                  tone="teal"
                />
              </div>
            ) : (
              <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
                <MetricCard
                  label="Probe f(x, y)"
                  value={Number.isFinite(probeStats.fxy) ? probeStats.fxy.toFixed(4) : 'Undefined'}
                  detail={`at (${probeX.toFixed(2)}, ${probeY.toFixed(2)})`}
                  tone="blue"
                />
                <MetricCard
                  label="Gradient Vector"
                  value={
                    Number.isFinite(probeStats.gx) && Number.isFinite(probeStats.gy)
                      ? `(${probeStats.gx.toFixed(2)}, ${probeStats.gy.toFixed(2)})`
                      : 'Undefined'
                  }
                  detail={`‖∇f‖ = ${Number.isFinite(probeStats.gradNorm) ? probeStats.gradNorm.toFixed(4) : 'Undefined'}`}
                />
                <MetricCard
                  label="Hessian Eigenvalues"
                  value={
                    Number.isFinite(probeStats.hessian.eigenvalues[0])
                      ? `[${probeStats.hessian.eigenvalues[0].toFixed(2)}, ${probeStats.hessian.eigenvalues[1].toFixed(2)}]`
                      : 'Undefined'
                  }
                  detail={`det(H) = ${Number.isFinite(probeStats.hessian.determinant) ? probeStats.hessian.determinant.toFixed(2) : 'Undefined'}`}
                />
                <MetricCard
                  label="Local Curvature"
                  value={probeStats.hessian.definiteness}
                  detail={probeStats.hessian.classification}
                  tone={
                    probeStats.hessian.definiteness === 'Positive Definite'
                      ? 'teal'
                      : probeStats.hessian.definiteness === 'Indefinite (Saddle)'
                      ? 'amber'
                      : probeStats.hessian.definiteness === 'Undefined / Out of Domain'
                      ? 'rose'
                      : 'default'
                  }
                />
              </div>
            )}

            <PlotlyChart data={plotlySpec.data} layout={plotlySpec.layout} height={440} />

            {analysisState.data?.dimension === 1 && (
              <FunctionDerivativeRechartsCard
                analysis={analysisState.data}
                domainBound={domainBound}
                probeX={probeX}
                onSelectProbeX={(nextX) => setProbeX(nextX)}
              />
            )}

            {probeStats.dim === 1 && (
              <div className="rounded-lg border border-slate-200 bg-white dark:border-slate-800 dark:bg-[#151B26]">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-4 py-3 dark:border-slate-800">
                  <div>
                    <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                      Numerical Stationary Point Estimates (f&apos;(x) ≈ 0)
                    </h3>
                    <p className="text-[11px] text-slate-600 dark:text-slate-400">
                      Found via interval bisection &amp; golden-section search (numerical approximation, not symbolic proof).
                    </p>
                  </div>
                  <span className="font-mono text-xs text-slate-600 dark:text-slate-400">
                    Interval [-{domainBound}, {domainBound}]
                  </span>
                </div>
                {stationary1D.length === 0 ? (
                  <div className="px-4 py-5 text-xs text-slate-600 dark:text-slate-400">
                    No stationary points detected in [-{domainBound}, {domainBound}]. For example,
                    functions like exp(x) are strictly monotonic and have no critical points.
                  </div>
                ) : (
                  <div className="overflow-x-auto">
                    <table className="w-full text-left font-mono text-xs tabular-nums">
                      <thead className="bg-slate-50 text-slate-600 dark:bg-[#11161F] dark:text-slate-400">
                        <tr>
                          <th className="px-4 py-2.5 font-medium">x* (approx)</th>
                          <th className="px-4 py-2.5 font-medium">f(x*)</th>
                          <th className="px-4 py-2.5 font-medium">f&apos;&apos;(x*)</th>
                          <th className="px-4 py-2.5 font-medium">Numerical Classification</th>
                          <th className="px-4 py-2.5 font-medium">Inspect</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-200 text-slate-800 dark:divide-slate-800/80 dark:text-slate-200">
                        {stationary1D.map((pt, idx) => (
                          <tr key={idx} className="hover:bg-slate-50 dark:hover:bg-slate-800/30" title={pt.evidenceNote}>
                            <td className="px-4 py-2.5">{pt.x.toFixed(6)}</td>
                            <td className="px-4 py-2.5">{pt.fx.toFixed(6)}</td>
                            <td className="px-4 py-2.5">{pt.fSecond.toFixed(6)}</td>
                            <td className="px-4 py-2.5">
                              <span
                                className={
                                  pt.classification.startsWith('Local Minimum')
                                    ? 'text-teal-700 dark:text-teal-400'
                                    : pt.classification.startsWith('Local Maximum')
                                    ? 'text-rose-700 dark:text-rose-400'
                                    : 'text-amber-700 dark:text-amber-400'
                                }
                              >
                                {pt.classification}
                              </span>
                            </td>
                            <td className="px-4 py-2.5">
                              <button
                                type="button"
                                onClick={() => setProbeX(Number(pt.x.toFixed(2)))}
                                className="text-blue-700 hover:text-blue-600 underline dark:text-blue-400 dark:hover:text-blue-300"
                              >
                                Move Probe
                              </button>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}
