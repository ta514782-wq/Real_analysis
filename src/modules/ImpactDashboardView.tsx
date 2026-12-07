import { ArrowRight, RefreshCw } from 'lucide-react';
import { useMemo, useState } from 'react';
import { MathTex } from '../components/MathTex';
import { MetricCard } from '../components/MetricCard';
import {
  buildLiveImpactMetrics,
  compareManualVsComputedContraction,
} from '../core/cdaoResearchEngine';
import type { ActiveWorkspaceId } from '../core/navigation';

interface ImpactDashboardViewProps {
  coreTestsSummary: { passed: number; total: number };
  savedExperimentsCount: number;
  onNavigate: (id: ActiveWorkspaceId) => void;
}

export function ImpactDashboardView({
  coreTestsSummary,
  savedExperimentsCount,
  onNavigate,
}: ImpactDashboardViewProps) {
  const [refreshTick, setRefreshTick] = useState(1);

  // Manual analytical formula vs GradAI engine reproducibility sliders
  const [x0, setX0] = useState(10);
  const [alpha, setAlpha] = useState(0.1);
  const [stepN, setStepN] = useState(15);

  const liveImpact = useMemo(() => {
    void refreshTick;
    return buildLiveImpactMetrics(
      coreTestsSummary.passed,
      coreTestsSummary.total,
      savedExperimentsCount
    );
  }, [coreTestsSummary.passed, coreTestsSummary.total, savedExperimentsCount, refreshTick]);

  const contractionCheck = useMemo(
    () => compareManualVsComputedContraction(x0, alpha, stepN),
    [x0, alpha, stepN]
  );

  return (
    <div className="space-y-6">
      {/* Header */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 sm:p-6 dark:border-slate-800 dark:bg-[#0F141D]">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          <div className="max-w-3xl space-y-1.5">
            <div className="font-mono text-xs text-cyan-700 dark:text-cyan-400">
              CDAO 2027 · Measurable Value, Validation &amp; Reproducibility
            </div>
            <h2 className="font-display text-xl font-bold tracking-tight text-slate-900 sm:text-2xl dark:text-slate-100">
              Impact &amp; Performance Dashboard
            </h2>
            <p className="text-xs sm:text-sm leading-relaxed text-slate-600 dark:text-slate-400">
              Every quantitative result in the Measured/Simulated column below is computed live from GradAI&apos;s deterministic engines on this run. Projected classroom outcomes are separated transparently so unverified claims are never confused with empirical measurements.
            </p>
          </div>
          <div className="flex flex-wrap gap-2 shrink-0">
            <button
              type="button"
              onClick={() => setRefreshTick((t) => t + 1)}
              className="inline-flex min-h-[40px] items-center gap-2 rounded-lg bg-cyan-600 px-4 py-2 text-xs font-semibold text-white hover:bg-cyan-500 dark:bg-cyan-500 dark:text-slate-950 whitespace-nowrap"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Re-Measure Live Indicators
            </button>
            <button
              type="button"
              onClick={() => onNavigate('readiness')}
              className="inline-flex min-h-[40px] items-center gap-1.5 rounded-lg border border-slate-300 bg-slate-50 px-3.5 py-2 text-xs font-medium text-slate-800 hover:border-cyan-500/60 dark:border-slate-700 dark:bg-[#0B0F17] dark:text-slate-200 whitespace-nowrap"
            >
              CDAO Readiness Audit
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </section>

      {/* Top Live Summary Cards */}
      <section className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <MetricCard
          label="Live Verification Pass Rate"
          value={`${coreTestsSummary.passed}/${coreTestsSummary.total}`}
          detail="Measured on current browser build"
          tone={coreTestsSummary.passed === coreTestsSummary.total ? 'emerald' : 'rose'}
        />
        <MetricCard
          label="64-Digit BigNumber Advantage"
          value={liveImpact.bigNumberGainRatioLabel}
          detail="Measured at h = 10⁻¹⁶ on f(x)=x³"
          tone="cyan"
        />
        <MetricCard
          label="Analytical Match |Δxₙ|"
          value={contractionCheck.absError.toExponential(2)}
          detail={`Measured at n = ${contractionCheck.n}, α = ${contractionCheck.alpha.toFixed(2)}`}
          tone="emerald"
        />
        <MetricCard
          label="Live Probe Runtime"
          value={liveImpact.liveComputationMs.toFixed(2)}
          unit="ms"
          detail={`Client CPU · Check #${refreshTick}`}
        />
      </section>

      {/* Indicators Matrix Table */}
      <section className="overflow-hidden rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-[#0F141D]">
        <div className="border-b border-slate-200 px-5 py-3.5 dark:border-slate-800">
          <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
            Structured Evaluation Indicators (Measured &amp; Simulated vs. Projected Targets)
          </h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs tabular-nums">
            <thead className="bg-slate-50 text-slate-600 dark:bg-[#0B0F17] dark:text-slate-400">
              <tr>
                <th className="px-4 py-3 font-medium">Indicator &amp; Unit</th>
                <th className="px-4 py-3 font-medium">Baseline</th>
                <th className="px-4 py-3 font-medium">Target</th>
                <th className="px-4 py-3 font-medium">Measurement Method</th>
                <th className="px-4 py-3 font-medium">Actual Computed Result</th>
                <th className="px-4 py-3 font-medium">Projected Future Value</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 dark:divide-slate-800/80">
              {liveImpact.indicators.map((row) => (
                <tr key={row.id} className="hover:bg-slate-50 dark:hover:bg-slate-800/30">
                  <td className="px-4 py-3">
                    <div className="font-medium text-slate-900 dark:text-slate-100">{row.name}</div>
                    <div className="mt-0.5 font-mono text-[11px] text-slate-500">{row.unit}</div>
                  </td>
                  <td className="px-4 py-3 text-slate-600 dark:text-slate-400">{row.baseline}</td>
                  <td className="px-4 py-3 text-slate-700 dark:text-slate-300">{row.target}</td>
                  <td className="px-4 py-3 text-slate-600 dark:text-slate-400">{row.measurementMethod}</td>
                  <td className="px-4 py-3">
                    <div className="font-mono font-semibold text-emerald-700 dark:text-emerald-400">
                      [{row.actualTag}] {row.actualMeasuredResult}
                    </div>
                    <div className="mt-0.5 text-[11px] text-slate-500">{row.notes}</div>
                  </td>
                  <td className="px-4 py-3 text-amber-800 dark:text-amber-300">
                    {row.projectedResult}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Interactive Reproducibility Comparator: Manual Calculation vs Engine Trajectory */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 space-y-4 dark:border-slate-800 dark:bg-[#0F141D]">
        <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
              Reproducibility Audit: Manual Analytical Formula vs. GradAI Engine
            </h3>
            <p className="text-xs text-slate-600 dark:text-slate-400">
              Verify that GradAI&apos;s AST-differentiated Gradient Descent on f(x) = x² reproduces the exact textbook geometric contraction formula to machine precision.
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('theory_sequences')}
            className="inline-flex min-h-[36px] items-center gap-1 text-xs font-medium text-cyan-700 hover:underline dark:text-cyan-400 whitespace-nowrap"
          >
            Inspect Cauchy Proof
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>

        <div className="overflow-x-auto rounded-lg border border-slate-200 bg-slate-50 px-4 py-2.5 dark:border-slate-800 dark:bg-[#0B0F17]">
          <MathTex block tex="x_n^{\text{analytic}} = (1 - 2\alpha)^n x_0, \qquad f(x_n) = (x_n)^2" />
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
          <div>
            <div className="flex justify-between text-xs">
              <span className="text-slate-700 dark:text-slate-300">Initial x₀</span>
              <span className="font-mono text-cyan-700 dark:text-cyan-300 tabular-nums">{x0}</span>
            </div>
            <input
              type="range"
              min={-20}
              max={20}
              step={1}
              value={x0}
              onChange={(e) => setX0(Number(e.target.value))}
              className="mt-2 w-full accent-cyan-600 dark:accent-cyan-500"
            />
          </div>
          <div>
            <div className="flex justify-between text-xs">
              <span className="text-slate-700 dark:text-slate-300">Learning Rate α</span>
              <span className="font-mono text-cyan-700 dark:text-cyan-300 tabular-nums">{alpha.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0.02}
              max={0.9}
              step={0.02}
              value={alpha}
              onChange={(e) => setAlpha(Number(e.target.value))}
              className="mt-2 w-full accent-cyan-600 dark:accent-cyan-500"
            />
          </div>
          <div>
            <div className="flex justify-between text-xs">
              <span className="text-slate-700 dark:text-slate-300">Iteration Index n</span>
              <span className="font-mono text-cyan-700 dark:text-cyan-300 tabular-nums">{stepN}</span>
            </div>
            <input
              type="range"
              min={1}
              max={40}
              step={1}
              value={stepN}
              onChange={(e) => setStepN(Number(e.target.value))}
              className="mt-2 w-full accent-cyan-600 dark:accent-cyan-500"
            />
          </div>
        </div>

        <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
          <MetricCard
            label={`Manual xₙ (n = ${contractionCheck.n})`}
            value={contractionCheck.analyticalXn.toExponential(6)}
            detail={`r = ${contractionCheck.contractionFactor.toFixed(2)}`}
          />
          <MetricCard
            label={`Engine xₙ (n = ${contractionCheck.n})`}
            value={contractionCheck.computedXn.toExponential(6)}
            detail="From runGradientDescent1D()"
            tone="cyan"
          />
          <MetricCard
            label="Absolute Discrepancy"
            value={contractionCheck.absError.toExponential(2)}
            detail="IEEE-754 Float64 match"
            tone={contractionCheck.absError < 1e-12 ? 'emerald' : 'amber'}
          />
          <MetricCard
            label={`f(xₙ) Match (n = ${contractionCheck.n})`}
            value={Math.abs(contractionCheck.analyticalFxn - contractionCheck.computedFxn).toExponential(2)}
            detail="Objective consistency error"
          />
        </div>
      </section>
    </div>
  );
}
