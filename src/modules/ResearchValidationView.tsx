import {
  ArrowRight,
  BookOpen,
  Briefcase,
  Compass,
  Download,
  FlaskConical,
  Play,
  Sigma,
} from 'lucide-react';
import { useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { MathTex } from '../components/MathTex';
import { MetricCard } from '../components/MetricCard';
import {
  MATH_MODEL_DOCS,
  NOTEBOOK_NOTATION_GLOSSARY,
  NotationDomain,
  PRACTICAL_APP_SPECS,
  PracticalAppExecutionResult,
  PracticalAppSpec,
  ResearchBenchmarkSuiteResult,
  executePracticalApplication,
  runResearchBenchmarkSuite,
} from '../core/cdaoResearchEngine';
import { sanitizeCsvTextCell } from '../core/experimentStorage';
import type { ActiveWorkspaceId } from '../core/navigation';

export type ResearchSubTab = 'problem' | 'models' | 'experiments' | 'applications' | 'notation';

interface ResearchValidationViewProps {
  initialTab?: ResearchSubTab;
  onNavigate: (id: ActiveWorkspaceId) => void;
}

export function ResearchValidationView({
  initialTab = 'problem',
  onNavigate,
}: ResearchValidationViewProps) {
  const [activeTab, setActiveTab] = useState<ResearchSubTab>(initialTab);
  const [modelFilter, setModelFilter] = useState<
    'All' | 'Real Analysis' | 'Numerical Optimization' | 'Machine Learning'
  >('All');
  const [notationFilter, setNotationFilter] = useState<'All' | NotationDomain>('All');
  const [notationSearch, setNotationSearch] = useState('');

  // Reproducible Benchmark State
  const [benchmarkRun, setBenchmarkRun] = useState<ResearchBenchmarkSuiteResult>(() =>
    runResearchBenchmarkSuite()
  );

  // Practical Applications State
  const [appParams, setAppParams] = useState<Record<PracticalAppSpec['id'], number>>({
    production_cost: 9.0,
    housing_pricing: 0.05,
    valley_optimizer: 0.09,
    stability_tuning: 0.15,
  });

  const [appResults, setAppResults] = useState<
    Partial<Record<PracticalAppSpec['id'], PracticalAppExecutionResult>>
  >(() => ({
    production_cost: executePracticalApplication('production_cost', 9.0),
    valley_optimizer: executePracticalApplication('valley_optimizer', 0.09),
  }));

  const filteredModels = useMemo(
    () =>
      modelFilter === 'All'
        ? MATH_MODEL_DOCS
        : MATH_MODEL_DOCS.filter((m) => m.domain === modelFilter),
    [modelFilter]
  );

  const filteredNotations = useMemo(() => {
    const q = notationSearch.trim().toLowerCase();
    return NOTEBOOK_NOTATION_GLOSSARY.filter((entry) => {
      if (notationFilter !== 'All' && entry.domain !== notationFilter) return false;
      if (!q) return true;
      return (
        entry.symbolNotebook.toLowerCase().includes(q) ||
        entry.meaning.toLowerCase().includes(q) ||
        entry.notebookExample.toLowerCase().includes(q) ||
        entry.whereUsed.toLowerCase().includes(q)
      );
    });
  }, [notationFilter, notationSearch]);

  const valleyChartData = useMemo(() => {
    return benchmarkRun.rows
      .filter((r) => r.datasetId === 'ds-2d-valley')
      .map((r) => ({
        optimizer: r.optimizerLabel.replace(' (α = 0.09)', ''),
        iterations: r.iterationsExecuted,
        execMs: Number(r.executionMs.toFixed(2)),
      }));
  }, [benchmarkRun]);

  function handleExportBenchmarksCsv() {
    const header = [
      'Dataset_ID',
      'Dataset_Name',
      'Kind',
      'Optimizer',
      'Initial_Objective',
      'Final_Objective',
      'Iterations',
      'Final_Grad_Norm',
      'Execution_ms',
      'Convergence_Status',
      'Stopping_Reason',
      'Reference_Note',
    ].join(',');
    const rows = benchmarkRun.rows.map((r) =>
      [
        sanitizeCsvTextCell(r.datasetId),
        sanitizeCsvTextCell(r.datasetName),
        sanitizeCsvTextCell(r.datasetKind),
        sanitizeCsvTextCell(r.optimizerLabel),
        r.initialObjective.toExponential(6),
        r.finalObjective.toExponential(6),
        r.iterationsExecuted,
        r.finalGradNorm.toExponential(6),
        r.executionMs.toFixed(3),
        sanitizeCsvTextCell(r.convergenceStatus),
        sanitizeCsvTextCell(r.stoppingReason),
        sanitizeCsvTextCell(r.referenceMetricNote),
      ].join(',')
    );
    const blob = new Blob([[header, ...rows].join('\n')], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'gradai_research_benchmarks.csv';
    a.click();
    URL.revokeObjectURL(url);
  }

  return (
    <div className="space-y-6">
      {/* Header & Section Tabs */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 sm:p-6 dark:border-slate-800 dark:bg-[#0F141D]">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          <div className="max-w-3xl space-y-1.5">
            <div className="font-mono text-xs text-cyan-700 dark:text-cyan-400">
              CDAO 2027 Research · Documentation, Methodology &amp; Experimental Suite
            </div>
            <h2 className="font-display text-xl font-bold tracking-tight text-slate-900 sm:text-2xl dark:text-slate-100">
              Mathematical Research &amp; Experimental Validation Center
            </h2>
            <p className="text-xs sm:text-sm leading-relaxed text-slate-600 dark:text-slate-400">
              Bridges formal Real Analysis definitions with executable numerical benchmarks, transparent model assumptions, and applied optimization scenarios.
            </p>
          </div>
          <div className="flex flex-wrap gap-2 shrink-0">
            <button
              type="button"
              onClick={() => onNavigate('verification')}
              className="inline-flex min-h-[40px] items-center gap-1.5 rounded-lg border border-slate-300 bg-slate-50 px-3.5 py-2 text-xs font-medium text-slate-800 hover:border-cyan-500/60 dark:border-slate-700 dark:bg-[#0B0F17] dark:text-slate-200 whitespace-nowrap"
            >
              Verification Suite
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => onNavigate('impact')}
              className="inline-flex min-h-[40px] items-center gap-1.5 rounded-lg bg-cyan-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-cyan-500 dark:bg-cyan-500 dark:text-slate-950 whitespace-nowrap"
            >
              Impact Dashboard
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        {/* Interactive Tab Selector */}
        <div className="mt-5 flex flex-wrap gap-1.5 rounded-lg border border-slate-200 bg-slate-50 p-1.5 dark:border-slate-800 dark:bg-[#0B0F17]">
          {[
            { id: 'problem' as const, label: '01. Problem & Motivation', icon: Compass },
            { id: 'models' as const, label: '02. Mathematical Models', icon: BookOpen },
            { id: 'experiments' as const, label: '03. 4-Dataset Benchmarks', icon: FlaskConical },
            { id: 'applications' as const, label: '04. Practical Applications', icon: Briefcase },
            { id: 'notation' as const, label: '05. Notebook Notation', icon: Sigma },
          ].map((tab) => {
            const Icon = tab.icon;
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id)}
                className={`flex min-h-[40px] flex-1 items-center justify-center gap-2 rounded-md px-3 py-2 text-xs font-medium transition-colors whitespace-nowrap ${
                  active
                    ? 'bg-cyan-600 text-white dark:bg-cyan-500/20 dark:text-cyan-300'
                    : 'text-slate-600 hover:bg-white hover:text-slate-900 dark:text-slate-400 dark:hover:bg-[#0F141D] dark:hover:text-slate-100'
                }`}
              >
                <Icon className="h-3.5 w-3.5 shrink-0" />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </div>
      </section>

      {/* TAB 1: Problem Statement & Research Motivation */}
      {activeTab === 'problem' && (
        <section className="space-y-5">
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
            <article className="rounded-xl border border-slate-200 bg-white p-5 space-y-3 dark:border-slate-800 dark:bg-[#0F141D]">
              <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
                1. Problem Statement
              </h3>
              <p className="text-xs sm:text-sm leading-relaxed text-slate-700 dark:text-slate-300">
                Undergraduate Real Analysis courses (such as MATH 303) teach formal definitions—ε–δ limits, Cauchy sequences, Taylor remainders, differentiability, and Hessian convexity—mostly as static chalkboard symbolism, whereas optimization and Machine Learning tools often present gradient algorithms as opaque black-box API calls without analytical convergence guarantees or finite-precision diagnostics.
              </p>
              <p className="text-xs sm:text-sm leading-relaxed text-slate-600 dark:text-slate-400">
                Because students rarely observe how abstract hypotheses (e.g., L-smoothness, 0 &lt; α &lt; 2/L, kinks at |x|, or IEEE-754 subtractive cancellation) translate into concrete numerical trajectories, conceptual misconceptions persist between mathematical proof and computational execution.
              </p>
            </article>

            <article className="rounded-xl border border-slate-200 bg-white p-5 space-y-3 dark:border-slate-800 dark:bg-[#0F141D]">
              <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
                2. Research Motivation &amp; Proposed Solution
              </h3>
              <p className="text-xs sm:text-sm leading-relaxed text-slate-700 dark:text-slate-300">
                GradAI unifies formal Real Analysis, symbolic/64-digit BigNumber differentiation, interactive 1D/2D/3D optimization simulators, and from-scratch Machine Learning inside one client-side laboratory where every plotted curve is derived directly from inspectable TypeScript engines (`src/core/*`).
              </p>
              <p className="text-xs sm:text-sm leading-relaxed text-slate-600 dark:text-slate-400">
                Unlike opaque solver wrappers, GradAI explicitly separates deductive proofs from finite numerical evidence, diagnoses non-differentiable kinks (`abs(x)`), detects degenerate Hessians (`x⁴ + y⁴`), and benchmarks 6 first-order optimizers transparently.
              </p>
            </article>
          </div>

          <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
            <article className="rounded-xl border border-slate-200 bg-white p-5 space-y-2.5 dark:border-slate-800 dark:bg-[#0F141D]">
              <h4 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                Intended Users
              </h4>
              <ul className="list-disc space-y-1.5 pl-4 text-xs leading-relaxed text-slate-700 dark:text-slate-300">
                <li>Undergraduate Mathematics &amp; Computer Science students studying Real Analysis and Numerical Methods.</li>
                <li>University instructors demonstrating ε–δ counterexamples, Taylor remainders, and saddle points live in lectures.</li>
                <li>Independent ML learners inspecting Batch GD, SGD, Mini-Batch, Momentum, RMSProp, and Adam math from scratch.</li>
              </ul>
            </article>

            <article className="rounded-xl border border-slate-200 bg-white p-5 space-y-2.5 dark:border-slate-800 dark:bg-[#0F141D]">
              <h4 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                Existing Challenges Addressed
              </h4>
              <ul className="list-disc space-y-1.5 pl-4 text-xs leading-relaxed text-slate-700 dark:text-slate-300">
                <li>Misinterpreting h = 10⁻¹⁶ IEEE-754 roundoff spikes as mathematical failure of limits.</li>
                <li>Conflating stationary points (∇f = 0) with global minima on non-convex or degenerate surfaces.</li>
                <li>Assuming small ML training MSE generalizes without train/validation splitting or Ridge regularization.</li>
              </ul>
            </article>

            <article className="rounded-xl border border-slate-200 bg-white p-5 space-y-2.5 dark:border-slate-800 dark:bg-[#0F141D]">
              <h4 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                Explicit Scope &amp; Limitations
              </h4>
              <ul className="list-disc space-y-1.5 pl-4 text-xs leading-relaxed text-slate-700 dark:text-slate-300">
                <li>Runs 100% client-side in browser memory and storage (no cloud GPU clusters for deep neural networks).</li>
                <li>3D plotting supports 2-variable expressions f(x, y); higher dimensions run in n-D CAS / ML regression modules.</li>
                <li>External classroom learning-outcome surveys remain future empirical validation (not fabricated in-app).</li>
              </ul>
            </article>
          </div>
        </section>
      )}

      {/* TAB 2: Mathematical Model Documentation */}
      {activeTab === 'models' && (
        <section className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-[#0F141D]">
            <div className="text-xs text-slate-600 dark:text-slate-400">
              Showing {filteredModels.length} documented mathematical models linked to live simulators &amp; pure TypeScript engines.
            </div>
            <div className="flex flex-wrap gap-1.5">
              {(['All', 'Real Analysis', 'Numerical Optimization', 'Machine Learning'] as const).map(
                (domain) => (
                  <button
                    key={domain}
                    type="button"
                    onClick={() => setModelFilter(domain)}
                    className={`min-h-[34px] rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                      modelFilter === domain
                        ? 'bg-cyan-600 text-white dark:bg-cyan-500/20 dark:text-cyan-300'
                        : 'border border-slate-200 bg-slate-50 text-slate-700 hover:border-slate-300 dark:border-slate-800 dark:bg-[#0B0F17] dark:text-slate-300'
                    }`}
                  >
                    {domain}
                  </button>
                )
              )}
            </div>
          </div>

          <div className="grid grid-cols-1 gap-5">
            {filteredModels.map((model) => (
              <article
                key={model.id}
                className="rounded-xl border border-slate-200 bg-white p-5 space-y-4 dark:border-slate-800 dark:bg-[#0F141D]"
              >
                <div className="flex flex-col gap-3 border-b border-slate-200 pb-3 sm:flex-row sm:items-center sm:justify-between dark:border-slate-800">
                  <div>
                    <div className="font-mono text-xs text-cyan-700 dark:text-cyan-400">
                      {model.domain} · {model.sourceModule}
                    </div>
                    <h3 className="mt-1 font-display text-base font-semibold text-slate-900 dark:text-slate-100">
                      {model.title}
                    </h3>
                  </div>
                  <button
                    type="button"
                    onClick={() => onNavigate(model.workspaceId)}
                    className="inline-flex min-h-[38px] shrink-0 items-center gap-1.5 self-start rounded-md border border-slate-300 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-800 hover:border-cyan-500/60 hover:text-cyan-700 dark:border-slate-700 dark:bg-[#0B0F17] dark:text-slate-200 dark:hover:text-cyan-300 whitespace-nowrap"
                  >
                    Open Interactive Module
                    <ArrowRight className="h-3.5 w-3.5" />
                  </button>
                </div>

                <p className="text-xs sm:text-sm leading-relaxed text-slate-700 dark:text-slate-300">
                  {model.definition}
                </p>

                <div className="overflow-x-auto rounded-lg border border-slate-200 bg-slate-50 px-4 py-3 dark:border-slate-800 dark:bg-[#0B0F17]">
                  <MathTex block tex={model.equationTex} />
                </div>

                <div className="grid grid-cols-1 gap-3 text-xs leading-relaxed md:grid-cols-2 lg:grid-cols-3">
                  <div>
                    <span className="font-semibold text-slate-900 dark:text-slate-100">Variables: </span>
                    <span className="text-slate-600 dark:text-slate-400">{model.variables}</span>
                  </div>
                  <div>
                    <span className="font-semibold text-slate-900 dark:text-slate-100">Parameters: </span>
                    <span className="text-slate-600 dark:text-slate-400">{model.parameters}</span>
                  </div>
                  <div>
                    <span className="font-semibold text-slate-900 dark:text-slate-100">Assumptions: </span>
                    <span className="text-slate-600 dark:text-slate-400">{model.assumptions}</span>
                  </div>
                  <div>
                    <span className="font-semibold text-slate-900 dark:text-slate-100">Numerical Method: </span>
                    <span className="text-slate-600 dark:text-slate-400">{model.numericalMethod}</span>
                  </div>
                  <div>
                    <span className="font-semibold text-slate-900 dark:text-slate-100">Expected Output: </span>
                    <span className="text-slate-600 dark:text-slate-400">{model.expectedOutput}</span>
                  </div>
                  <div>
                    <span className="font-semibold text-slate-900 dark:text-slate-100">Limitations: </span>
                    <span className="text-slate-600 dark:text-slate-400">{model.limitations}</span>
                  </div>
                </div>

                <div className="border-t border-slate-200 pt-2.5 text-xs text-amber-800 dark:border-slate-800 dark:text-amber-300">
                  <span className="font-semibold">Proof vs. Numerical Evidence: </span>
                  {model.proofVsNumericNote}
                </div>
              </article>
            ))}
          </div>
        </section>
      )}

      {/* TAB 3: Research Experiments & 4-Dataset Benchmark Runner */}
      {activeTab === 'experiments' && (
        <section className="space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#0F141D]">
            <div>
              <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
                Reproducible 4-Dataset Experimental Benchmark Suite
              </h3>
              <p className="mt-1 text-xs text-slate-600 dark:text-slate-400">
                Executes live deterministic experiments across 1D analytical quadratics, 2D ill-conditioned &amp; non-convex surfaces, and built-in tabular ML regression using identical browser math engines.
              </p>
            </div>
            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                onClick={handleExportBenchmarksCsv}
                className="flex min-h-[40px] items-center gap-2 rounded-lg border border-slate-300 bg-slate-50 px-3.5 py-2 text-xs font-medium text-slate-800 hover:border-cyan-500/60 dark:border-slate-700 dark:bg-[#0B0F17] dark:text-slate-200 whitespace-nowrap"
              >
                <Download className="h-3.5 w-3.5" />
                Export Benchmark CSV
              </button>
              <button
                type="button"
                onClick={() => setBenchmarkRun(runResearchBenchmarkSuite())}
                className="flex min-h-[40px] items-center gap-2 rounded-lg bg-cyan-600 px-4 py-2 text-xs font-semibold text-white hover:bg-cyan-500 dark:bg-cyan-500 dark:text-slate-950 whitespace-nowrap"
              >
                <Play className="h-3.5 w-3.5" />
                Re-Execute All 4 Datasets
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            <MetricCard
              label="Total Experimental Runs"
              value={String(benchmarkRun.totalRuns)}
              detail="4 datasets · 1D, 2D & 6 ML optimizers"
              tone="cyan"
            />
            <MetricCard
              label="Converged / High-Fit Runs"
              value={`${benchmarkRun.convergedRuns}/${benchmarkRun.totalRuns}`}
              detail="Evaluated deterministically in browser"
              tone="emerald"
            />
            <MetricCard
              label="Suite Wall-Clock Time"
              value={benchmarkRun.totalDurationMs.toFixed(1)}
              unit="ms"
              detail={`Executed ${benchmarkRun.executedAtIso.slice(11, 19)} UTC`}
            />
          </div>

          {/* Chart: 2D Valley Iterations Comparison */}
          <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#0F141D]">
            <h4 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              Measured Iterations on Ill-Conditioned Valley f(x, y) = x² + 8y² (Lower is Faster)
            </h4>
            <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
              Identical start X₀ = (3.5, 1.5), α = 0.09, ε = 10⁻⁵, maxIter = 250.
            </p>
            <div className="mt-4 h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={valleyChartData} margin={{ top: 10, right: 20, left: 0, bottom: 5 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                  <XAxis dataKey="optimizer" tick={{ fontSize: 12 }} />
                  <YAxis tick={{ fontSize: 12 }} />
                  <Tooltip />
                  <Bar dataKey="iterations" name="Iterations Executed" fill="#06B6D4" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Full Experimental Results Table */}
          <div className="overflow-hidden rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-[#0F141D]">
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs tabular-nums">
                <thead className="bg-slate-50 text-slate-600 dark:bg-[#0B0F17] dark:text-slate-400">
                  <tr>
                    <th className="px-4 py-3 font-medium">Dataset &amp; Origin</th>
                    <th className="px-4 py-3 font-medium">Optimizer</th>
                    <th className="px-4 py-3 font-medium">Initial Obj</th>
                    <th className="px-4 py-3 font-medium">Final Obj</th>
                    <th className="px-4 py-3 font-medium">Iters</th>
                    <th className="px-4 py-3 font-medium">‖∇f‖</th>
                    <th className="px-4 py-3 font-medium">Time</th>
                    <th className="px-4 py-3 font-medium">Status / Reference</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200 dark:divide-slate-800/80">
                  {benchmarkRun.rows.map((r, idx) => (
                    <tr key={`${r.datasetId}-${idx}`} className="hover:bg-slate-50 dark:hover:bg-slate-800/30">
                      <td className="px-4 py-3">
                        <div className="font-medium text-slate-900 dark:text-slate-100">{r.datasetName}</div>
                        <div className="mt-0.5 text-[11px] text-slate-500">{r.datasetKind}</div>
                      </td>
                      <td className="px-4 py-3 font-mono text-slate-800 dark:text-slate-200">
                        {r.optimizerLabel}
                      </td>
                      <td className="px-4 py-3 font-mono">{r.initialObjective.toExponential(2)}</td>
                      <td className="px-4 py-3 font-mono text-cyan-700 dark:text-cyan-300">
                        {r.finalObjective.toExponential(2)}
                      </td>
                      <td className="px-4 py-3 font-mono">{r.iterationsExecuted}</td>
                      <td className="px-4 py-3 font-mono">{r.finalGradNorm.toExponential(2)}</td>
                      <td className="px-4 py-3 font-mono text-slate-500">{r.executionMs.toFixed(2)} ms</td>
                      <td className="px-4 py-3">
                        <div className="font-medium text-emerald-700 dark:text-emerald-400">
                          {r.convergenceStatus}
                        </div>
                        <div className="mt-0.5 text-[11px] text-slate-500">{r.referenceMetricNote}</div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      )}

      {/* TAB 4: Practical Application Laboratory */}
      {activeTab === 'applications' && (
        <section className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          {PRACTICAL_APP_SPECS.map((spec) => {
            const res = appResults[spec.id];
            const paramVal = appParams[spec.id];
            const paramConfig =
              spec.id === 'production_cost'
                ? { label: 'Initial Batch Size x₀ (×100 units)', min: 0.5, max: 12, step: 0.5 }
                : spec.id === 'housing_pricing'
                ? { label: 'Ridge Penalty λ', min: 0, max: 1.0, step: 0.05 }
                : spec.id === 'valley_optimizer'
                ? { label: 'Shared Learning Rate α', min: 0.02, max: 0.14, step: 0.01 }
                : { label: 'Step Size α (Stability Threshold = 1.00)', min: 0.05, max: 1.15, step: 0.05 };

            return (
              <article
                key={spec.id}
                className="flex flex-col justify-between rounded-xl border border-slate-200 bg-white p-5 space-y-4 dark:border-slate-800 dark:bg-[#0F141D]"
              >
                <div className="space-y-3">
                  <div className="font-mono text-xs text-cyan-700 dark:text-cyan-400">
                    {spec.domainLabel} · {spec.dataOriginLabel}
                  </div>
                  <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
                    {spec.title}
                  </h3>
                  <p className="text-xs leading-relaxed text-slate-700 dark:text-slate-300">
                    <span className="font-semibold text-slate-900 dark:text-slate-100">Practical Problem: </span>
                    {spec.practicalProblem}
                  </p>
                  <p className="text-xs leading-relaxed text-slate-600 dark:text-slate-400">
                    <span className="font-semibold text-slate-900 dark:text-slate-100">Formulation &amp; Assumptions: </span>
                    {spec.formulation} {spec.assumptions}
                  </p>

                  <div className="overflow-x-auto rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 dark:border-slate-800 dark:bg-[#0B0F17]">
                    <MathTex block tex={spec.objectiveTex} />
                  </div>

                  {/* Live Parameter Slider + Solver Trigger */}
                  <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5 space-y-3 dark:border-slate-800 dark:bg-[#0B0F17]">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-medium text-slate-700 dark:text-slate-300">
                        {paramConfig.label}
                      </span>
                      <span className="font-mono font-semibold text-cyan-700 dark:text-cyan-300 tabular-nums">
                        {paramVal.toFixed(2)}
                      </span>
                    </div>
                    <input
                      type="range"
                      min={paramConfig.min}
                      max={paramConfig.max}
                      step={paramConfig.step}
                      value={paramVal}
                      onChange={(e) => {
                        const nextVal = Number(e.target.value);
                        setAppParams((prev) => ({ ...prev, [spec.id]: nextVal }));
                        setAppResults((prev) => ({
                          ...prev,
                          [spec.id]: executePracticalApplication(spec.id, nextVal),
                        }));
                      }}
                      className="w-full accent-cyan-600 dark:accent-cyan-500"
                    />
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <button
                        type="button"
                        onClick={() =>
                          setAppResults((prev) => ({
                            ...prev,
                            [spec.id]: executePracticalApplication(spec.id, paramVal),
                          }))
                        }
                        className="inline-flex min-h-[38px] items-center gap-1.5 rounded-md bg-cyan-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-cyan-500 dark:bg-cyan-500 dark:text-slate-950"
                      >
                        <Play className="h-3.5 w-3.5" />
                        Run Mathematical Solver
                      </button>
                      <button
                        type="button"
                        onClick={() => onNavigate(spec.workspaceId)}
                        className="inline-flex min-h-[38px] items-center gap-1 text-xs font-medium text-cyan-700 hover:underline dark:text-cyan-400"
                      >
                        Open Full Lab
                        <ArrowRight className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                </div>

                {res && (
                  <div className="space-y-3 border-t border-slate-200 pt-3 dark:border-slate-800">
                    <div className="flex items-center justify-between text-[11px] font-mono text-slate-500 tabular-nums">
                      <span>Computed via {spec.methodUsed}</span>
                      <span>{res.executionMs.toFixed(2)} ms</span>
                    </div>
                    <div className="grid grid-cols-2 gap-2.5">
                      {res.summaryMetrics.map((m) => (
                        <div
                          key={m.label}
                          className="rounded-md border border-slate-200 bg-slate-50 px-3 py-2 dark:border-slate-800 dark:bg-[#0B0F17]"
                        >
                          <div className="text-[11px] text-slate-500 dark:text-slate-400">{m.label}</div>
                          <div className="mt-0.5 font-mono text-xs font-semibold text-slate-900 dark:text-slate-100 tabular-nums">
                            {m.value}
                          </div>
                        </div>
                      ))}
                    </div>
                    <p className="text-xs leading-relaxed text-slate-700 dark:text-slate-300">
                      {res.interpretation}
                    </p>
                  </div>
                )}
              </article>
            );
          })}
        </section>
      )}

      {/* TAB 5: Notebook Mathematical Notation Glossary */}
      {activeTab === 'notation' && (
        <section className="space-y-4">
          <div className="rounded-xl border border-slate-200 bg-white p-5 space-y-4 dark:border-slate-800 dark:bg-[#0F141D]">
            <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
              <div>
                <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
                  Notebook Mathematical Notation &amp; Symbol Reference
                </h3>
                <p className="mt-0.5 text-xs text-slate-600 dark:text-slate-400">
                  All mathematical notation across GradAI written in textbook/notebook form (superscripts, subscripts, Greek letters, norms, and operators). You can also type notebook symbols like <span className="font-mono text-cyan-700 dark:text-cyan-300">x² + 2·y²</span> or <span className="font-mono text-cyan-700 dark:text-cyan-300">x⁴ − 3x²</span> directly into function inputs.
                </p>
              </div>
              <input
                type="text"
                value={notationSearch}
                onChange={(e) => setNotationSearch(e.target.value)}
                placeholder="Search symbol, meaning, or lab..."
                aria-label="Search notebook mathematical notation"
                className="min-h-[38px] w-full rounded-lg border border-slate-300 bg-slate-50 px-3 py-1.5 text-xs text-slate-900 focus:border-cyan-500 focus:outline-none lg:w-64 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
              />
            </div>

            <div className="flex flex-wrap gap-1.5">
              {(
                [
                  'All',
                  'Real Analysis & Limits',
                  'Derivatives, Taylor & Calculus',
                  'Multivariable & Hessian',
                  'Numerical Optimization',
                  'Machine Learning & Neural Nets',
                ] as const
              ).map((domain) => (
                <button
                  key={domain}
                  type="button"
                  onClick={() => setNotationFilter(domain)}
                  className={`min-h-[34px] rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                    notationFilter === domain
                      ? 'bg-cyan-600 text-white dark:bg-cyan-500/20 dark:text-cyan-300'
                      : 'border border-slate-200 bg-slate-50 text-slate-700 hover:border-slate-300 dark:border-slate-800 dark:bg-[#0B0F17] dark:text-slate-300'
                  }`}
                >
                  {domain}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            {filteredNotations.map((entry) => (
              <article
                key={entry.id}
                className="rounded-xl border border-slate-200 bg-white p-5 space-y-3 dark:border-slate-800 dark:bg-[#0F141D]"
              >
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-2.5 dark:border-slate-800">
                  <span className="font-mono text-[11px] font-semibold text-cyan-700 dark:text-cyan-400">
                    {entry.domain}
                  </span>
                  <span className="text-[11px] text-slate-500 dark:text-slate-400">
                    {entry.whereUsed}
                  </span>
                </div>

                <div className="font-mono text-sm font-semibold text-slate-900 dark:text-slate-100">
                  {entry.symbolNotebook}
                </div>

                <div className="overflow-x-auto rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 dark:border-slate-800 dark:bg-[#0B0F17]">
                  <MathTex block tex={entry.latex} />
                </div>

                <p className="text-xs leading-relaxed text-slate-700 dark:text-slate-300">
                  {entry.meaning}
                </p>
                <div className="rounded-md border border-slate-200 bg-slate-50 px-3 py-2 font-mono text-[11px] text-cyan-800 dark:border-slate-800 dark:bg-[#0B0F17] dark:text-cyan-300">
                  Notebook example: {entry.notebookExample}
                </div>
              </article>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
