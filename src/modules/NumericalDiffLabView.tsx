import { RotateCcw } from 'lucide-react';
import { useMemo, useState } from 'react';
import { MathTex } from '../components/MathTex';
import { MetricCard } from '../components/MetricCard';
import { PlotlyChart } from '../components/PlotlyChart';
import { computeHighPrecisionFiniteDifferences1D } from '../core/casPrecisionEngine';
import { analyzeExpression, computeFiniteDifferences1D } from '../core/mathematics';

const DIFF_PRESETS = [
  { label: 'sin(x) + x³', expr: 'sin(x) + x**3', x: 1.2 },
  { label: 'exp(x) * cos(x)', expr: 'exp(x) * cos(x)', x: 0.7 },
  { label: 'log(x² + 1)', expr: 'log(x**2 + 1)', x: 1.5 },
  { label: 'log(x) (Boundary x>0)', expr: 'log(x)', x: 0.05 },
];

const fmtFixed = (val: number, digits: number) =>
  Number.isFinite(val) ? val.toFixed(digits) : 'Undefined';
const fmtExp = (val: number, digits: number) =>
  Number.isFinite(val) ? val.toExponential(digits) : 'Undefined';

export function NumericalDiffLabView() {
  const [exprInput, setExprInput] = useState('sin(x) + x**3');
  const [probeX, setProbeX] = useState(1.2);
  const [stepHExp, setStepHExp] = useState(-3); // h = 10^stepHExp
  const [showBigNumber, setShowBigNumber] = useState(true);

  const analysisState = useMemo(() => {
    try {
      const data = analyzeExpression(exprInput, { allowedDimensions: [1] });
      return { data, error: null as string | null };
    } catch (err) {
      return {
        data: null,
        error: err instanceof Error ? err.message : 'Enter a valid 1D expression f(x).',
      };
    }
  }, [exprInput]);

  const currentH = Math.pow(10, stepHExp);

  const singleComparison = useMemo(() => {
    if (!analysisState.data) return null;
    return computeFiniteDifferences1D(analysisState.data, probeX, currentH);
  }, [analysisState.data, probeX, currentH]);

  const sweepData = useMemo(() => {
    if (!analysisState.data) return [];
    const exps = [-1, -2, -3, -4, -5, -6, -7, -8, -9, -10, -11, -12];
    return exps.map((e) => {
      const h = Math.pow(10, e);
      return computeFiniteDifferences1D(analysisState.data!, probeX, h);
    });
  }, [analysisState.data, probeX]);

  const bigNumberSweep = useMemo(() => {
    if (!analysisState.data || !showBigNumber) return [];
    return computeHighPrecisionFiniteDifferences1D(
      exprInput,
      probeX,
      [-1, -2, -3, -4, -5, -6, -7, -8, -9, -10, -11, -12, -16, -20]
    );
  }, [analysisState.data, showBigNumber, exprInput, probeX]);

  const errorChartSpec = useMemo((): {
    data: Plotly.Data[];
    layout: Partial<Plotly.Layout>;
  } => {
    if (sweepData.length === 0) return { data: [], layout: {} };
    const hs = sweepData.map((d) => d.h);
    const traces: Plotly.Data[] = [
      {
        x: hs,
        y: sweepData.map((d) =>
          Number.isFinite(d.forwardError) ? Math.max(d.forwardError, 1e-16) : NaN
        ),
        type: 'scatter',
        mode: 'lines+markers',
        name: 'Float64 Forward O(h)',
        line: { color: '#F59E0B', width: 2 },
      },
      {
        x: hs,
        y: sweepData.map((d) =>
          Number.isFinite(d.backwardError) ? Math.max(d.backwardError, 1e-16) : NaN
        ),
        type: 'scatter',
        mode: 'lines+markers',
        name: 'Float64 Backward O(h)',
        line: { color: '#A78BFA', width: 2, dash: 'dot' },
      },
      {
        x: hs,
        y: sweepData.map((d) =>
          Number.isFinite(d.centralError) ? Math.max(d.centralError, 1e-16) : NaN
        ),
        type: 'scatter',
        mode: 'lines+markers',
        name: 'Float64 Central O(h²)',
        line: { color: '#06B6D4', width: 2.5 },
      },
    ];

    if (showBigNumber && bigNumberSweep.length > 0) {
      traces.push({
        x: bigNumberSweep.map((b) => b.h),
        y: bigNumberSweep.map((b) =>
          Number.isFinite(b.bigCentralErr) ? Math.max(b.bigCentralErr, 1e-35) : NaN
        ),
        type: 'scatter',
        mode: 'lines+markers',
        name: '64-Digit BigNumber Central',
        line: { color: '#10B981', width: 2.5, dash: 'dashdot' },
      });
    }

    return {
      data: traces,
      layout: {
        title: {
          text: showBigNumber
            ? 'IEEE-754 Float64 Cancellation vs 64-Digit BigNumber Precision'
            : 'Truncation vs IEEE-754 Round-Off Error Across Step Size h',
          font: { size: 13, color: '#E2E8F0' },
        },
        xaxis: {
          title: { text: 'Step Size h (log scale)' },
          type: 'log',
          autorange: 'reversed',
        },
        yaxis: {
          title: { text: 'Absolute Error |D_h f(x) - f\'(x)|' },
          type: 'log',
        },
      },
    };
  }, [sweepData, showBigNumber, bigNumberSweep]);

  return (
    <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
      {/* Left Configuration */}
      <div className="space-y-5 xl:col-span-4">
        <div className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#0F141D]">
          <div className="flex items-start justify-between gap-2">
            <div>
              <h2 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
                Numerical Differentiation Laboratory
              </h2>
              <p className="mt-1 text-xs text-slate-600 dark:text-slate-400">
                Compare exact symbolic differentiation against forward, backward, and central finite-difference approximations.
              </p>
            </div>
            <button
              type="button"
              onClick={() => {
                setExprInput('sin(x) + x**3');
                setProbeX(1.2);
                setStepHExp(-3);
              }}
              className="inline-flex min-h-[36px] shrink-0 items-center gap-1 rounded border border-slate-300 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-700 hover:border-slate-400 dark:border-slate-700 dark:bg-[#0B0F17] dark:text-slate-300 dark:hover:border-slate-600"
            >
              <RotateCcw className="h-3 w-3" />
              Reset
            </button>
          </div>

          <div className="mt-4 grid grid-cols-2 gap-1.5">
            {DIFF_PRESETS.map((p) => (
              <button
                key={p.expr}
                type="button"
                onClick={() => {
                  setExprInput(p.expr);
                  setProbeX(p.x);
                }}
                className={`min-h-[38px] truncate rounded border px-2.5 py-1.5 text-left font-mono text-xs transition-colors ${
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
              <label htmlFor="nd-expr" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                Single-Variable Function f(x)
              </label>
              <input
                id="nd-expr"
                type="text"
                value={exprInput}
                onChange={(e) => setExprInput(e.target.value)}
                className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 font-mono text-sm text-slate-900 focus:border-cyan-500 focus:outline-none dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
              />
            </div>

            <div>
              <label htmlFor="nd-x" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                Evaluation Point x
              </label>
              <input
                id="nd-x"
                type="number"
                step="0.1"
                value={probeX}
                onChange={(e) => setProbeX(Number(e.target.value))}
                className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 font-mono text-sm text-slate-900 focus:border-cyan-500 focus:outline-none dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
              />
            </div>

            <div>
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="nd-h" className="font-medium text-slate-700 dark:text-slate-300">
                  Step Size h = 10^{stepHExp}
                </label>
                <span className="font-mono text-cyan-700 dark:text-cyan-300 tabular-nums">
                  {currentH.toExponential(0)}
                </span>
              </div>
              <input
                id="nd-h"
                type="range"
                min={-12}
                max={-1}
                step={1}
                value={stepHExp}
                onChange={(e) => setStepHExp(Number(e.target.value))}
                className="mt-1.5 w-full accent-cyan-600 dark:accent-cyan-500"
              />
            </div>
            <label className="flex cursor-pointer items-center gap-2 pt-1 text-xs text-slate-700 dark:text-slate-300">
              <input
                type="checkbox"
                checked={showBigNumber}
                onChange={(e) => setShowBigNumber(e.target.checked)}
                className="accent-emerald-500"
              />
              Overlay 64-digit BigNumber arithmetic (eliminates float64 cancellation)
            </label>
          </div>
        </div>

        {/* Formulas & Precision Explanation */}
        <div className="rounded-lg border border-slate-200 bg-white p-5 space-y-3 dark:border-slate-800 dark:bg-[#0F141D]">
          <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
            Finite-Difference Formulas
          </h3>
          {analysisState.data && (
            <div className="rounded border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-[#0B0F17]">
              <MathTex block tex={`f'(x) = ${analysisState.data.dfDxLatex}`} />
            </div>
          )}
          <div className="space-y-1.5 rounded border border-slate-200 bg-slate-50 p-3 text-xs dark:border-slate-800 dark:bg-[#0B0F17]">
            <MathTex block tex="D^+_h f(x) = \frac{f(x+h)-f(x)}{h} = f'(x) + \mathcal{O}(h)" />
            <MathTex block tex="D^-_h f(x) = \frac{f(x)-f(x-h)}{h} = f'(x) + \mathcal{O}(h)" />
            <MathTex block tex="D^c_h f(x) = \frac{f(x+h)-f(x-h)}{2h} = f'(x) + \mathcal{O}(h^2)" />
          </div>
          <p className="text-xs leading-relaxed text-slate-600 dark:text-slate-400">
            As h decreases initially, Taylor truncation error shrinks (quadratically for central differences). Below h ≈ 10⁻⁶, subtracting nearly equal floating-point numbers causes catastrophic cancellation and round-off error grows as O(ε_mach / h). Near domain boundaries (e.g. log(x) at x ≤ h), x − h exits the real domain.
          </p>
        </div>
      </div>

      {/* Right Stage */}
      <div className="space-y-5 xl:col-span-8">
        {analysisState.error && (
          <div className="rounded-lg border border-rose-500/40 bg-rose-50 p-4 text-sm text-rose-800 dark:bg-rose-950/30 dark:text-rose-200">
            <span className="font-mono font-semibold">✖ Input Error: </span>
            {analysisState.error}
          </div>
        )}

        {singleComparison && (
          <>
            {!singleComparison.domainValid && singleComparison.domainWarning && (
              <div className="rounded-lg border border-amber-500/40 bg-amber-50 p-4 text-xs text-amber-900 dark:bg-amber-950/25 dark:text-amber-200">
                <span className="font-mono font-semibold">▲ Domain Guard: </span>
                {singleComparison.domainWarning}
              </div>
            )}

            <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
              <MetricCard
                label="Symbolic Exact f'(x)"
                value={fmtFixed(singleComparison.exactSymbolic, 8)}
                detail={`at x = ${probeX}`}
                tone={Number.isFinite(singleComparison.exactSymbolic) ? 'emerald' : 'rose'}
              />
              <MetricCard
                label="Central Difference"
                value={fmtFixed(singleComparison.central, 8)}
                detail={`Err = ${fmtExp(singleComparison.centralError, 2)}`}
                tone={Number.isFinite(singleComparison.central) ? 'cyan' : 'amber'}
              />
              <MetricCard
                label="Forward Difference"
                value={fmtFixed(singleComparison.forward, 8)}
                detail={`Err = ${fmtExp(singleComparison.forwardError, 2)}`}
                tone="amber"
              />
              <MetricCard
                label="Backward Difference"
                value={fmtFixed(singleComparison.backward, 8)}
                detail={`Err = ${fmtExp(singleComparison.backwardError, 2)}`}
              />
            </div>

            <PlotlyChart
              data={errorChartSpec.data}
              layout={errorChartSpec.layout}
              height={390}
            />

            <div className="rounded-lg border border-slate-200 bg-white dark:border-slate-800 dark:bg-[#0F141D]">
              <div className="border-b border-slate-200 px-4 py-3 dark:border-slate-800">
                <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                  Step-Size Error Comparison Table
                </h3>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left font-mono text-xs tabular-nums">
                  <thead className="bg-slate-50 text-slate-600 dark:bg-[#0B0F17] dark:text-slate-400">
                    <tr>
                      <th className="px-4 py-2.5 font-medium">h</th>
                      <th className="px-4 py-2.5 font-medium">Float64 Forward Err</th>
                      <th className="px-4 py-2.5 font-medium">Float64 Central Err</th>
                      {showBigNumber && (
                        <th className="px-4 py-2.5 font-medium text-emerald-700 dark:text-emerald-400">
                          64-Digit Central Err
                        </th>
                      )}
                      <th className="px-4 py-2.5 font-medium">Central Value</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200 text-slate-800 dark:divide-slate-800/80 dark:text-slate-200">
                    {sweepData.map((row) => {
                      const bigRow = bigNumberSweep.find((b) => Math.abs(b.h - row.h) < row.h * 0.05);
                      return (
                        <tr
                          key={row.h}
                          className={
                            Math.abs(row.h - currentH) < currentH * 0.1
                              ? 'bg-cyan-50 text-cyan-900 dark:bg-cyan-500/15 dark:text-cyan-200'
                              : 'hover:bg-slate-50 dark:hover:bg-slate-800/30'
                          }
                        >
                          <td className="px-4 py-2">{row.h.toExponential(0)}</td>
                          <td className="px-4 py-2">{fmtExp(row.forwardError, 3)}</td>
                          <td className="px-4 py-2 text-cyan-700 dark:text-cyan-300">
                            {fmtExp(row.centralError, 3)}
                          </td>
                          {showBigNumber && (
                            <td className="px-4 py-2 text-emerald-700 dark:text-emerald-400">
                              {bigRow ? fmtExp(bigRow.bigCentralErr, 3) : '—'}
                            </td>
                          )}
                          <td className="px-4 py-2">{fmtFixed(row.central, 10)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
