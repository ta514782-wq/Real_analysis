import { useMemo, useState } from 'react';
import {
  Area,
  AreaChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { MathTex } from '../components/MathTex';
import { MetricCard } from '../components/MetricCard';
import {
  analyzeMultivariableND,
  computeSymbolicAndDefiniteIntegral,
  evaluateArbitraryPrecision,
  evaluateSymbolicLimit,
  solveLinearSystemExact,
  solveOdeInitialValue,
} from '../core/casPrecisionEngine';
import { useTheme } from '../core/themeContext';
import { compile } from 'mathjs';

type CasTab = 'integrals' | 'limits' | 'ode' | 'precision_nd';

const INTEGRAL_PRESETS = [
  { label: 'x³ − 2x + 1', expr: 'x^3 - 2*x + 1', a: 0, b: 2 },
  { label: 'sin(2x) + cos(x)', expr: 'sin(2*x) + cos(x)', a: 0, b: 3.14159 },
  { label: '1 / (1 + x²)', expr: '1 / (1 + x^2)', a: 0, b: 1 },
  { label: 'exp(-x²) (Quadrature)', expr: 'exp(-x^2)', a: -2, b: 2 },
];

const LIMIT_PRESETS = [
  { label: 'sin(x) / x → 0', expr: 'sin(x) / x', target: '0' },
  { label: '(1 − cos(x)) / x² → 0', expr: '(1 - cos(x)) / x^2', target: '0' },
  { label: '(exp(2x) − 1) / x → 0', expr: '(exp(2*x) - 1) / x', target: '0' },
  { label: '(3x² + 1)/(x² − 4) → ∞', expr: '(3*x^2 + 1) / (x^2 - 4)', target: 'inf' },
];

const ODE_PRESETS = [
  { label: 'Logistic: y*(1 - y)', rhs: 'y * (1 - y)', x0: 0, y0: 0.1, xEnd: 6 },
  { label: 'Oscillator: -y + cos(x)', rhs: '-y + cos(x)', x0: 0, y0: 0.5, xEnd: 8 },
  { label: 'Growth: 0.5 * y + x', rhs: '0.5 * y + x', x0: 0, y0: 1, xEnd: 3 },
];

export function CasPrecisionLabView() {
  const { theme } = useTheme();
  const isDark = theme === 'dark';

  const [tab, setTab] = useState<CasTab>('integrals');

  // Tab 1: Integrals
  const [intExpr, setIntExpr] = useState('x^3 - 2*x + 1');
  const [intA, setIntA] = useState(0);
  const [intB, setIntB] = useState(2);

  // Tab 2: Limits
  const [limExpr, setLimExpr] = useState('sin(x) / x');
  const [limTarget, setLimTarget] = useState('0');

  // Tab 3: ODE
  const [odeRhs, setOdeRhs] = useState('y * (1 - y)');
  const [odeX0, setOdeX0] = useState(0);
  const [odeY0, setOdeY0] = useState(0.1);
  const [odeXEnd, setOdeXEnd] = useState(6);
  const [odeSteps, setOdeSteps] = useState(40);

  // Tab 4: Arbitrary Precision & n-D Algebra
  const [precExpr, setPrecExpr] = useState('1/3 + 1/6 - 1/7');
  const [precScopeText, setPrecScopeText] = useState('x=1/3, y=2');
  const [ndExpr, setNdExpr] = useState('x1^2 + 2*x2^2 + 3*x3^2 + x1*x2');
  const [ndPointText, setNdPointText] = useState('x1=1, x2=-1, x3=0.5');
  const [matrixText, setMatrixText] = useState('2, 1, -1\n-3, -1, 2\n-2, 1, 2');
  const [rhsText, setRhsText] = useState('8, -11, -3');

  const integralRes = useMemo(
    () => computeSymbolicAndDefiniteIntegral(intExpr, intA, intB),
    [intExpr, intA, intB]
  );

  const integralPlotData = useMemo(() => {
    const lo = Math.min(intA, intB);
    const hi = Math.max(intA, intB);
    const span = Math.max(hi - lo, 2);
    const start = lo - 0.15 * span;
    const end = hi + 0.15 * span;
    const pts: { x: number; fx: number | null; shaded: number | null }[] = [];
    try {
      const fn = compile(intExpr.trim());
      for (let i = 0; i <= 100; i++) {
        const x = start + (i / 100) * (end - start);
        const y = Number(fn.evaluate({ x }));
        const valid = Number.isFinite(y) && Math.abs(y) < 1e4;
        const inInterval = x >= lo && x <= hi;
        pts.push({
          x: Number(x.toFixed(3)),
          fx: valid ? Number(y.toFixed(4)) : null,
          shaded: valid && inInterval ? Number(y.toFixed(4)) : null,
        });
      }
    } catch {
      return [];
    }
    return pts;
  }, [intExpr, intA, intB]);

  const limitRes = useMemo(
    () => evaluateSymbolicLimit(limExpr, limTarget),
    [limExpr, limTarget]
  );

  const odeRes = useMemo(
    () => solveOdeInitialValue(odeRhs, odeX0, odeY0, odeXEnd, odeSteps),
    [odeRhs, odeX0, odeY0, odeXEnd, odeSteps]
  );

  const precRes = useMemo(() => {
    const scope: Record<string, string> = {};
    precScopeText.split(',').forEach((pair) => {
      const [k, v] = pair.split('=');
      if (k && v) scope[k.trim()] = v.trim();
    });
    return evaluateArbitraryPrecision(precExpr, scope);
  }, [precExpr, precScopeText]);

  const ndRes = useMemo(() => {
    const pt: Record<string, number> = {};
    ndPointText.split(',').forEach((pair) => {
      const [k, v] = pair.split('=');
      if (k && v && Number.isFinite(Number(v.trim()))) {
        pt[k.trim()] = Number(v.trim());
      }
    });
    return analyzeMultivariableND(ndExpr, pt);
  }, [ndExpr, ndPointText]);

  const linearRes = useMemo(() => {
    try {
      const A = matrixText
        .trim()
        .split('\n')
        .map((row) => row.split(',').map((v) => Number(v.trim())));
      const b = rhsText.split(',').map((v) => Number(v.trim()));
      if (A.some((r) => r.some((v) => !Number.isFinite(v))) || b.some((v) => !Number.isFinite(v))) {
        return {
          solutionFloat: [],
          solutionRational: null,
          maxResidual: NaN,
          singular: true,
          error: 'All matrix and RHS entries must be finite numbers.',
        };
      }
      return solveLinearSystemExact(A, b);
    } catch {
      return {
        solutionFloat: [],
        solutionRational: null,
        maxResidual: NaN,
        singular: true,
        error: 'Unable to parse A or b.',
      };
    }
  }, [matrixText, rhsText]);

  const gridStroke = isDark ? '#1E293B' : '#E2E8F0';
  const axisStroke = isDark ? '#475569' : '#94A3B8';
  const tickColor = isDark ? '#94A3B8' : '#475569';

  return (
    <div className="space-y-6">
      {/* Header Banner */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 sm:p-6 dark:border-slate-800 dark:bg-[#0F141D]">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <div className="font-mono text-[11px] font-semibold tracking-wider text-cyan-700 dark:text-cyan-400">
              SYMBOLIC CAS · ARBITRARY PRECISION · N-D ALGEBRA
            </div>
            <h2 className="mt-1 font-display text-xl font-bold tracking-tight text-slate-900 sm:text-2xl dark:text-slate-100">
              CAS, INTEGRALS, ODEs &amp; 64-DIGIT PRECISION LAB
            </h2>
            <p className="mt-1 text-xs sm:text-sm text-slate-600 dark:text-slate-400">
              Symbolic antiderivatives &amp; definite quadrature, L&apos;Hôpital limits, RK4 vs. Euler ODE solver, exact Fractions, 64-digit BigNumber arithmetic, and n-D linear algebra.
            </p>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {(
              [
                ['integrals', 'Integrals & Quadrature'],
                ['limits', "Limits & L'Hôpital"],
                ['ode', 'ODE Solver (RK4)'],
                ['precision_nd', '64-Digit & n-D Algebra'],
              ] as [CasTab, string][]
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                onClick={() => setTab(id)}
                className={`min-h-[38px] rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors ${
                  tab === id
                    ? 'border-cyan-500/60 bg-cyan-600 text-white dark:bg-cyan-500/20 dark:text-cyan-300'
                    : 'border-slate-200 bg-slate-50 text-slate-700 hover:border-slate-300 dark:border-slate-800 dark:bg-[#0B0F17] dark:text-slate-300'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
      </section>

      {/* TAB 1: INTEGRALS */}
      {tab === 'integrals' && (
        <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
          <div className="space-y-4 rounded-lg border border-slate-200 bg-white p-5 xl:col-span-4 dark:border-slate-800 dark:bg-[#0F141D]">
            <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              Symbolic &amp; Definite Integral Setup
            </h3>
            <div className="grid grid-cols-2 gap-1.5">
              {INTEGRAL_PRESETS.map((p) => (
                <button
                  key={p.expr}
                  type="button"
                  onClick={() => {
                    setIntExpr(p.expr);
                    setIntA(p.a);
                    setIntB(p.b);
                  }}
                  className={`min-h-[34px] truncate rounded border px-2 py-1 text-left font-mono text-[11px] ${
                    intExpr === p.expr
                      ? 'border-cyan-500/60 bg-cyan-50 text-cyan-800 dark:bg-cyan-500/15 dark:text-cyan-300'
                      : 'border-slate-200 bg-slate-50 text-slate-700 dark:border-slate-800 dark:bg-[#0B0F17] dark:text-slate-300'
                  }`}
                >
                  {p.label}
                </button>
              ))}
            </div>
            <div>
              <label htmlFor="cas-int-expr" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                Integrand f(x)
              </label>
              <input
                id="cas-int-expr"
                type="text"
                value={intExpr}
                onChange={(e) => setIntExpr(e.target.value)}
                className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 font-mono text-sm text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
              />
            </div>
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label htmlFor="cas-int-a" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Lower Limit a
                </label>
                <input
                  id="cas-int-a"
                  type="number"
                  step="0.25"
                  value={intA}
                  onChange={(e) => setIntA(Number(e.target.value))}
                  className="mt-1 w-full rounded border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                />
              </div>
              <div>
                <label htmlFor="cas-int-b" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Upper Limit b
                </label>
                <input
                  id="cas-int-b"
                  type="number"
                  step="0.25"
                  value={intB}
                  onChange={(e) => setIntB(Number(e.target.value))}
                  className="mt-1 w-full rounded border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                />
              </div>
            </div>
            <div className="rounded border border-slate-200 bg-slate-50 p-3 text-xs text-slate-600 dark:border-slate-800 dark:bg-[#0B0F17] dark:text-slate-400">
              <div className="font-semibold text-slate-800 dark:text-slate-200">Method:</div>
              <div className="mt-0.5">{integralRes.methodUsed}</div>
            </div>
          </div>

          <div className="space-y-4 xl:col-span-8">
            {integralRes.error && (
              <div className="rounded-lg border border-rose-500/40 bg-rose-50 p-3 text-xs text-rose-800 dark:bg-rose-950/30 dark:text-rose-200">
                ✖ {integralRes.error}
              </div>
            )}
            <div className="grid grid-cols-2 gap-3 lg:grid-cols-3">
              <MetricCard
                label="Symbolic Antiderivative"
                value={integralRes.hasClosedForm ? 'Elementary' : 'Non-Elementary'}
                detail={
                  integralRes.verifiedByDifferentiation
                    ? "Verified: d/dx[F(x)] = f(x)"
                    : 'Evaluated via quadrature'
                }
                tone={integralRes.hasClosedForm ? 'emerald' : 'amber'}
              />
              <MetricCard
                label="Exact FTC ∫ f(x) dx"
                value={
                  integralRes.definiteSymbolic !== null
                    ? integralRes.definiteSymbolic.toFixed(6)
                    : 'Quadrature'
                }
                detail={`Interval [${intA}, ${intB}]`}
                tone="cyan"
              />
              <MetricCard
                label="Composite Simpson (n=400)"
                value={
                  Number.isFinite(integralRes.definiteNumeric)
                    ? integralRes.definiteNumeric.toFixed(6)
                    : 'NaN'
                }
                detail="4th-order numerical integral"
              />
            </div>

            {integralRes.antiderivativeLatex && (
              <div className="rounded-lg border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-[#0F141D]">
                <div className="text-xs font-medium text-slate-600 dark:text-slate-400">
                  Symbolic Indefinite Integral
                </div>
                <div className="mt-1 overflow-x-auto">
                  <MathTex block tex={`\\int (${intExpr})\\,dx = ${integralRes.antiderivativeLatex}`} />
                </div>
              </div>
            )}

            <div className="h-[320px] w-full min-w-0 rounded-lg border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-[#0F141D]">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={integralPlotData} margin={{ top: 10, right: 16, left: 4, bottom: 8 }}>
                  <CartesianGrid stroke={gridStroke} strokeDasharray="3 3" />
                  <XAxis dataKey="x" type="number" domain={['auto', 'auto']} stroke={axisStroke} tick={{ fill: tickColor, fontSize: 11 }} />
                  <YAxis stroke={axisStroke} tick={{ fill: tickColor, fontSize: 11 }} width={46} />
                  <ReferenceLine y={0} stroke={axisStroke} />
                  <Tooltip />
                  <Legend />
                  <Area
                    type="monotone"
                    dataKey="shaded"
                    name={`Signed Area [${intA}, ${intB}]`}
                    stroke="#06B6D4"
                    fill="#06B6D4"
                    fillOpacity={0.28}
                    isAnimationActive={false}
                  />
                  <Line
                    type="monotone"
                    dataKey="fx"
                    name="f(x)"
                    stroke={isDark ? '#38BDF8' : '#0284C7'}
                    strokeWidth={2}
                    dot={false}
                    isAnimationActive={false}
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {/* TAB 2: LIMITS & L'HOPITAL */}
      {tab === 'limits' && (
        <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
          <div className="space-y-4 rounded-lg border border-slate-200 bg-white p-5 xl:col-span-4 dark:border-slate-800 dark:bg-[#0F141D]">
            <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              Algebraic &amp; L&apos;Hôpital Limit Solver
            </h3>
            <div className="grid grid-cols-1 gap-1.5">
              {LIMIT_PRESETS.map((p) => (
                <button
                  key={p.expr + p.target}
                  type="button"
                  onClick={() => {
                    setLimExpr(p.expr);
                    setLimTarget(p.target);
                  }}
                  className={`min-h-[34px] rounded border px-2.5 py-1 text-left font-mono text-xs ${
                    limExpr === p.expr && limTarget === p.target
                      ? 'border-cyan-500/60 bg-cyan-50 text-cyan-800 dark:bg-cyan-500/15 dark:text-cyan-300'
                      : 'border-slate-200 bg-slate-50 text-slate-700 dark:border-slate-800 dark:bg-[#0B0F17] dark:text-slate-300'
                  }`}
                >
                  {p.label}
                </button>
              ))}
            </div>
            <div>
              <label htmlFor="cas-lim-expr" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                Expression f(x)
              </label>
              <input
                id="cas-lim-expr"
                type="text"
                value={limExpr}
                onChange={(e) => setLimExpr(e.target.value)}
                className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 font-mono text-sm text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
              />
            </div>
            <div>
              <label htmlFor="cas-lim-target" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                Target Point c (number, &quot;inf&quot;, or &quot;-inf&quot;)
              </label>
              <input
                id="cas-lim-target"
                type="text"
                value={limTarget}
                onChange={(e) => setLimTarget(e.target.value)}
                className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 font-mono text-sm text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
              />
            </div>
          </div>

          <div className="space-y-4 xl:col-span-8">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <MetricCard label="Limit Value" value={limitRes.limitValue} tone="cyan" />
              <MetricCard
                label="Limit Status"
                value={limitRes.status}
                tone={limitRes.status === 'Exists (Finite)' ? 'emerald' : 'amber'}
              />
              <MetricCard
                label="Target x →"
                value={limitRes.targetLabel}
                detail={limitRes.explanation}
              />
            </div>

            {limitRes.lhopitalSteps.length > 0 && (
              <div className="rounded-lg border border-slate-200 bg-white p-4 space-y-2 dark:border-slate-800 dark:bg-[#0F141D]">
                <h4 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                  Symbolic L&apos;Hôpital Derivation Trace
                </h4>
                <ul className="space-y-1 font-mono text-xs text-slate-700 dark:text-slate-300">
                  {limitRes.lhopitalSteps.map((step, i) => (
                    <li key={i} className="rounded bg-slate-50 px-2.5 py-1.5 dark:bg-[#0B0F17]">
                      {step}
                    </li>
                  ))}
                </ul>
              </div>
            )}

            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              {limitRes.leftProbes.length > 0 && (
                <div className="rounded-lg border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-[#0F141D]">
                  <div className="mb-2 font-display text-xs font-semibold text-slate-800 dark:text-slate-200">
                    Left Approach (x → {limitRes.targetLabel}⁻)
                  </div>
                  <div className="space-y-1 font-mono text-xs tabular-nums">
                    {limitRes.leftProbes.map((p, idx) => (
                      <div key={idx} className="flex justify-between border-b border-slate-100 py-1 dark:border-slate-800/70">
                        <span className="text-slate-500">x = {p.x.toPrecision(7)}</span>
                        <span className="text-cyan-700 dark:text-cyan-300">
                          {p.fx !== null ? p.fx.toFixed(6) : 'Undef'}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
              {limitRes.rightProbes.length > 0 && (
                <div className="rounded-lg border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-[#0F141D]">
                  <div className="mb-2 font-display text-xs font-semibold text-slate-800 dark:text-slate-200">
                    Right Approach (x → {limitRes.targetLabel}⁺)
                  </div>
                  <div className="space-y-1 font-mono text-xs tabular-nums">
                    {limitRes.rightProbes.map((p, idx) => (
                      <div key={idx} className="flex justify-between border-b border-slate-100 py-1 dark:border-slate-800/70">
                        <span className="text-slate-500">x = {p.x.toPrecision(7)}</span>
                        <span className="text-emerald-700 dark:text-emerald-300">
                          {p.fx !== null ? p.fx.toFixed(6) : 'Undef'}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* TAB 3: ODE SOLVER */}
      {tab === 'ode' && (
        <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
          <div className="space-y-4 rounded-lg border border-slate-200 bg-white p-5 xl:col-span-4 dark:border-slate-800 dark:bg-[#0F141D]">
            <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              First-Order ODE IVP: dy/dx = f(x, y)
            </h3>
            <div className="grid grid-cols-1 gap-1.5">
              {ODE_PRESETS.map((p) => (
                <button
                  key={p.rhs}
                  type="button"
                  onClick={() => {
                    setOdeRhs(p.rhs);
                    setOdeX0(p.x0);
                    setOdeY0(p.y0);
                    setOdeXEnd(p.xEnd);
                  }}
                  className={`min-h-[34px] rounded border px-2.5 py-1 text-left font-mono text-xs ${
                    odeRhs === p.rhs
                      ? 'border-cyan-500/60 bg-cyan-50 text-cyan-800 dark:bg-cyan-500/15 dark:text-cyan-300'
                      : 'border-slate-200 bg-slate-50 text-slate-700 dark:border-slate-800 dark:bg-[#0B0F17] dark:text-slate-300'
                  }`}
                >
                  {p.label}
                </button>
              ))}
            </div>
            <div>
              <label htmlFor="ode-rhs" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                Slope Function f(x, y)
              </label>
              <input
                id="ode-rhs"
                type="text"
                value={odeRhs}
                onChange={(e) => setOdeRhs(e.target.value)}
                className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 font-mono text-sm text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
              />
            </div>
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label htmlFor="ode-x0" className="block text-xs text-slate-600 dark:text-slate-400">x₀</label>
                <input id="ode-x0" type="number" step="0.1" value={odeX0} onChange={(e) => setOdeX0(Number(e.target.value))} className="mt-1 w-full rounded border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100" />
              </div>
              <div>
                <label htmlFor="ode-y0" className="block text-xs text-slate-600 dark:text-slate-400">y(x₀)</label>
                <input id="ode-y0" type="number" step="0.1" value={odeY0} onChange={(e) => setOdeY0(Number(e.target.value))} className="mt-1 w-full rounded border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100" />
              </div>
              <div>
                <label htmlFor="ode-xend" className="block text-xs text-slate-600 dark:text-slate-400">x_end</label>
                <input id="ode-xend" type="number" step="0.5" value={odeXEnd} onChange={(e) => setOdeXEnd(Number(e.target.value))} className="mt-1 w-full rounded border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100" />
              </div>
              <div>
                <label htmlFor="ode-steps" className="block text-xs text-slate-600 dark:text-slate-400">Steps N</label>
                <input id="ode-steps" type="number" min={10} max={300} value={odeSteps} onChange={(e) => setOdeSteps(Number(e.target.value))} className="mt-1 w-full rounded border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100" />
              </div>
            </div>
          </div>

          <div className="space-y-4 xl:col-span-8">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <MetricCard
                label="RK4 y(x_end)"
                value={Number.isFinite(odeRes.finalY_RK4) ? odeRes.finalY_RK4.toFixed(6) : 'Error'}
                detail="4th-order Runge-Kutta"
                tone="emerald"
              />
              <MetricCard
                label="Euler y(x_end)"
                value={Number.isFinite(odeRes.finalY_Euler) ? odeRes.finalY_Euler.toFixed(6) : 'Error'}
                detail="1st-order Forward Euler"
                tone="amber"
              />
              <MetricCard
                label="Step Size h"
                value={Number.isFinite(odeRes.stepSizeH) ? odeRes.stepSizeH.toFixed(4) : '—'}
                detail={`|RK4 − Euler| = ${
                  Number.isFinite(odeRes.finalY_RK4) && Number.isFinite(odeRes.finalY_Euler)
                    ? Math.abs(odeRes.finalY_RK4 - odeRes.finalY_Euler).toExponential(2)
                    : '—'
                }`}
              />
            </div>

            {odeRes.error ? (
              <div className="rounded-lg border border-rose-500/40 bg-rose-50 p-4 text-xs text-rose-800 dark:bg-rose-950/30 dark:text-rose-200">
                ✖ {odeRes.error}
              </div>
            ) : (
              <div className="h-[340px] w-full min-w-0 rounded-lg border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-[#0F141D]">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={odeRes.points} margin={{ top: 10, right: 16, left: 4, bottom: 8 }}>
                    <CartesianGrid stroke={gridStroke} strokeDasharray="3 3" />
                    <XAxis dataKey="x" stroke={axisStroke} tickFormatter={(v: number) => Number(v).toFixed(1)} tick={{ fill: tickColor, fontSize: 11 }} />
                    <YAxis stroke={axisStroke} tick={{ fill: tickColor, fontSize: 11 }} width={48} />
                    <Tooltip />
                    <Legend />
                    <Line type="monotone" dataKey="yRk4" name="RK4 (O(h⁴))" stroke="#10B981" strokeWidth={2.5} dot={false} isAnimationActive={false} />
                    <Line type="monotone" dataKey="yEuler" name="Euler (O(h))" stroke="#F59E0B" strokeWidth={2} strokeDasharray="5 4" dot={false} isAnimationActive={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>
        </div>
      )}

      {/* TAB 4: ARBITRARY PRECISION & N-D ALGEBRA */}
      {tab === 'precision_nd' && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          {/* 64-Digit BigNumber & Fraction Evaluator */}
          <div className="space-y-4 rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#0F141D]">
            <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              64-Digit BigNumber &amp; Exact Rational Engine
            </h3>
            <div>
              <label htmlFor="prec-expr" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                Exact Expression (e.g. 1/3 + 1/6, sqrt(2), pi^2/6)
              </label>
              <input
                id="prec-expr"
                type="text"
                value={precExpr}
                onChange={(e) => setPrecExpr(e.target.value)}
                className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 font-mono text-sm text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
              />
            </div>
            <div>
              <label htmlFor="prec-scope" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                Variables (comma-separated)
              </label>
              <input
                id="prec-scope"
                type="text"
                value={precScopeText}
                onChange={(e) => setPrecScopeText(e.target.value)}
                className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
              />
            </div>
            <div className="space-y-2 rounded-lg border border-slate-200 bg-slate-50 p-3 font-mono text-xs dark:border-slate-800 dark:bg-[#0B0F17]">
              <div>
                <span className="text-slate-500">Exact Fraction p/q: </span>
                <span className="font-semibold text-emerald-700 dark:text-emerald-400">
                  {precRes.exactFractionStr ?? 'Irrational / Non-rational expression'}
                </span>
              </div>
              <div className="break-all">
                <span className="text-slate-500">BigNumber (40+ digits): </span>
                <span className="font-semibold text-cyan-700 dark:text-cyan-300">{precRes.bigNumberStr}</span>
              </div>
              <div>
                <span className="text-slate-500">IEEE-754 float64: </span>
                <span>{precRes.float64Str}</span>
              </div>
              {precRes.absDiffFloatVsBig && (
                <div>
                  <span className="text-slate-500">|float64 − BigNumber|: </span>
                  <span className="text-amber-700 dark:text-amber-300">{precRes.absDiffFloatVsBig}</span>
                </div>
              )}
              {precRes.error && <div className="text-rose-600">{precRes.error}</div>}
            </div>

            <div className="border-t border-slate-200 pt-4 dark:border-slate-800 space-y-3">
              <h4 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                Exact Rational &amp; Float64 Linear Solver (Ax = b)
              </h4>
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div>
                  <label className="block text-xs text-slate-600 dark:text-slate-400">Matrix A (rows by newline)</label>
                  <textarea rows={3} value={matrixText} onChange={(e) => setMatrixText(e.target.value)} className="mt-1 w-full rounded border border-slate-300 bg-white p-2 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100" />
                </div>
                <div>
                  <label className="block text-xs text-slate-600 dark:text-slate-400">Vector b (comma-separated)</label>
                  <input type="text" value={rhsText} onChange={(e) => setRhsText(e.target.value)} className="mt-1 w-full rounded border border-slate-300 bg-white px-2.5 py-2 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100" />
                </div>
              </div>
              {linearRes.error ? (
                <div className="text-xs text-rose-600">{linearRes.error}</div>
              ) : (
                <div className="rounded border border-slate-200 bg-slate-50 p-3 font-mono text-xs dark:border-slate-800 dark:bg-[#0B0F17]">
                  <div>Exact Rational x: [{linearRes.solutionRational?.join(', ') ?? 'N/A'}]</div>
                  <div className="mt-1">Float64 x: [{linearRes.solutionFloat.map((v) => v.toFixed(6)).join(', ')}]</div>
                  <div className="mt-1 text-emerald-700 dark:text-emerald-400">||Ax − b||∞ = {linearRes.maxResidual.toExponential(2)}</div>
                </div>
              )}
            </div>
          </div>

          {/* n-Dimensional Gradient & Hessian Eigenvalues */}
          <div className="space-y-4 rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#0F141D]">
            <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              n-Dimensional Gradient, Hessian &amp; Jacobi Eigenvalues
            </h3>
            <div>
              <label htmlFor="nd-expr-input" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                Multivariable Function f(x₁, x₂, …, xₙ)
              </label>
              <input
                id="nd-expr-input"
                type="text"
                value={ndExpr}
                onChange={(e) => setNdExpr(e.target.value)}
                className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 font-mono text-sm text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
              />
            </div>
            <div>
              <label htmlFor="nd-pt-input" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                Evaluation Point (e.g. x1=1, x2=-1, x3=0.5)
              </label>
              <input
                id="nd-pt-input"
                type="text"
                value={ndPointText}
                onChange={(e) => setNdPointText(e.target.value)}
                className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
              />
            </div>
            {ndRes.error ? (
              <div className="text-xs text-rose-600">{ndRes.error}</div>
            ) : (
              <div className="space-y-3 rounded-lg border border-slate-200 bg-slate-50 p-3 font-mono text-xs dark:border-slate-800 dark:bg-[#0B0F17]">
                <div>f(x) = <span className="font-semibold text-cyan-700 dark:text-cyan-300">{ndRes.value.toFixed(6)}</span></div>
                <div>∇f(x) = [{ndRes.gradient.map((g) => g.toFixed(5)).join(', ')}] (‖∇f‖ = {ndRes.gradNorm.toExponential(3)})</div>
                <div>Jacobi Eigenvalues(H) = [{ndRes.eigenvalues.map((e) => e.toFixed(5)).join(', ')}]</div>
                <div className="font-sans font-semibold text-emerald-700 dark:text-emerald-400">
                  {ndRes.definiteness}
                </div>
                <div className="overflow-x-auto pt-1">
                  <div className="mb-1 text-[11px] text-slate-500">Hessian Matrix H(x) ({ndRes.variables.length}×{ndRes.variables.length}):</div>
                  <table className="w-full text-right tabular-nums">
                    <tbody>
                      {ndRes.hessian.map((row, rIdx) => (
                        <tr key={rIdx}>
                          {row.map((val, cIdx) => (
                            <td key={cIdx} className="border border-slate-200 px-2 py-1 dark:border-slate-800">
                              {val.toFixed(3)}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
