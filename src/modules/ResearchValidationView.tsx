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
import { sanitizeCsvTextCell } from '../core/experimentStorage';
import type { ActiveWorkspaceId } from '../core/navigation';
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
} from '../core/researchEngine';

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

  const [benchmarkRun, setBenchmarkRun] = useState<ResearchBenchmarkSuiteResult>(() =>
    runResearchBenchmarkSuite()
  );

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
      {/* Header & Navigation Tabs */}
      <section className="space-y-4 border-b border-slate-200 pb-5 dark:border-slate-800">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          <div className="max-w-3xl space-y-1">
            <h2 className="font-display text-xl font-bold tracking-tight text-slate-900 sm:text-2xl dark:text-slate-100">
              Documentation, Benchmarks &amp; Applied Workflows
            </h2>
            <p className="text-xs sm:text-sm leading-relaxed text-slate-600 dark:text-slate-400">
              Formal mathematical definitions, documented assumptions, reproducible 4-dataset benchmarks, interactive applied solvers, and notebook notation reference.
            </p>
          </div>
          <div className="flex flex-wrap gap-2 shrink-0">
            <button
              type="button"
              onClick={() => onNavigate('verification')}
              className="inline-flex min-h-[38px] items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3.5 py-2 text-xs font-medium text-slate-800 hover:border-slate-400 dark:border-slate-700 dark:bg-[#151B26] dark:text-slate-200 whitespace-nowrap"
            >
              Verification Center
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => onNavigate('impact')}
              className="inline-flex min-h-[38px] items-center gap-1.5 rounded-md bg-blue-700 px-3.5 py-2 text-xs font-semibold text-white hover:bg-blue-800 dark:bg-blue-600 dark:hover:bg-blue-500 whitespace-nowrap"
            >
              Performance &amp; Validation
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        <div className="flex flex-wrap gap-1.5 rounded-lg border border-slate-200 bg-slate-100/70 p-1 dark:border-slate-800 dark:bg-[#11161F]">
          {[
            { id: 'problem' as const, label: 'Methodology & Scope', icon: Compass },
            { id: 'models' as const, label: 'Mathematical Models', icon: BookOpen },
            { id: 'experiments' as const, label: 'Dataset Benchmarks', icon: FlaskConical },
            { id: 'applications' as const, label: 'Applied Workflows', icon: Briefcase },
            { id: 'notation' as const, label: 'Notebook Notation', icon: Sigma },
          ].map((tab) => {
            const Icon = tab.icon;
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id)}
                className={`flex min-h-[38px] flex-1 items-center justify-center gap-2 rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                  active
                    ? 'bg-white text-blue-700 shadow-2xs ring-1 ring-slate-200 dark:bg-[#1A2230] dark:text-blue-400 dark:ring-slate-700'
                    : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100'
                }`}
              >
                <Icon className="h-3.5 w-3.5 shrink-0" />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </div>
      </section>

      {/* TAB 1: Methodology & Scope */}
      {activeTab === 'problem' && (
        <section className="space-y-5">
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
            <article className="rounded-lg border border-slate-200 bg-white p-5 space-y-3 dark:border-slate-800 dark:bg-[#151B26]">
              <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
                Analytical Motivation
              </h3>
              <p className="text-xs sm:text-sm leading-relaxed text-slate-700 dark:text-slate-300">
                Real Analysis courses present formal definitions—ε–δ limits, Cauchy sequences, Taylor remainders, differentiability, and Hessian convexity—as symbolic proofs, whereas optimization libraries frequently wrap solvers as opaque black-box routines without convergence hypotheses or finite-precision diagnostics.
              </p>
              <p className="text-xs sm:text-sm leading-relaxed text-slate-600 dark:text-slate-400">
                By connecting abstract hypotheses (L-smoothness, 0 &lt; α &lt; 2/L, non-smooth kinks at |x|, and IEEE-754 subtractive cancellation) directly to inspectable trajectories, GradAI bridges analytical theory and numerical behavior.
              </p>
            </article>

            <article className="rounded-lg border border-slate-200 bg-white p-5 space-y-3 dark:border-slate-800 dark:bg-[#151B26]">
              <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
                Engineering Architecture
              </h3>
              <p className="text-xs sm:text-sm leading-relaxed text-slate-700 dark:text-slate-300">
                Every chart, derivative, limit witness, and training epoch in GradAI runs locally in deterministic TypeScript modules (<span className="font-mono">src/core/*</span>) without server dependency or synthetic outputs.
              </p>
              <p className="text-xs sm:text-sm leading-relaxed text-slate-600 dark:text-slate-400">
                Formal deductive proofs remain explicitly distinguished from finite grid sampling, degenerate Hessians (<span className="font-mono">x⁴ + y⁴</span>) are flagged conservatively as inconclusive, and 64-digit <span className="font-mono">BigNumber</span> arithmetic isolates IEEE-754 cancellation error.
              </p>
            </article>
          </div>

          <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
            <article className="rounded-lg border border-slate-200 bg-white p-5 space-y-2.5 dark:border-slate-800 dark:bg-[#151B26]">
              <h4 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                Intended Users
              </h4>
              <ul className="list-disc space-y-1.5 pl-4 text-xs leading-relaxed text-slate-700 dark:text-slate-300">
                <li>Mathematics &amp; Computer Science students studying Real Analysis and Numerical Methods.</li>
                <li>Instructors demonstrating ε–δ counterexamples, Taylor remainders, and saddle points live.</li>
                <li>Practitioners inspecting Batch GD, SGD, Mini-Batch, Momentum, RMSProp, and Adam from scratch.</li>
              </ul>
            </article>

            <article className="rounded-lg border border-slate-200 bg-white p-5 space-y-2.5 dark:border-slate-800 dark:bg-[#151B26]">
              <h4 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                Diagnostic Safeguards
              </h4>
              <ul className="list-disc space-y-1.5 pl-4 text-xs leading-relaxed text-slate-700 dark:text-slate-300">
                <li>Distinguishes h = 10⁻¹⁶ IEEE-754 roundoff spikes from analytic limit failure.</li>
                <li>Separates stationary points (∇f = 0) from strict minima via spectral Hessian checks.</li>
                <li>Enforces leakage-free train/validation Z-score splits across all ML regression/classification runs.</li>
              </ul>
            </article>

            <article className="rounded-lg border border-slate-200 bg-white p-5 space-y-2.5 dark:border-slate-800 dark:bg-[#151B26]">
              <h4 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                Explicit Scope &amp; Boundaries
              </h4>
              <ul className="list-disc space-y-1.5 pl-4 text-xs leading-relaxed text-slate-700 dark:text-slate-300">
                <li>Executes 100% client-side in browser memory and storage (lightweight tabular &amp; low-dim neural models).</li>
                <li>3D plotting supports 2-variable expressions f(x, y); higher dimensions run in n-D CAS &amp; ML modules.</li>
                <li>Grid checks provide counterexamples and numerical evidence, not universal symbolic proofs.</li>
              </ul>
            </article>
          </div>
        </section>
      )}

      {/* TAB 2: Mathematical Model Documentation */}
      {activeTab === 'models' && (
        <section className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-[#151B26]">
            <div className="text-xs text-slate-600 dark:text-slate-400">
              Showing {filteredModels.length} documented mathematical models linked to live engines.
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
                        ? 'bg-blue-700 text-white dark:bg-blue-600'
                        : 'border border-slate-200 bg-slate-50 text-slate-700 hover:border-slate-300 dark:border-slate-700 dark:bg-[#0D1117] dark:text-slate-300'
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
                className="rounded-lg border border-slate-200 bg-white p-5 space-y-4 dark:border-slate-800 dark:bg-[#151B26]"
              >
                <div className="flex flex-col gap-3 border-b border-slate-200 pb-3 sm:flex-row sm:items-center sm:justify-between dark:border-slate-800">
                  <div>
                    <div className="font-mono text-xs text-blue-700 dark:text-blue-400">
                      {model.domain} · {model.sourceModule}
                    </div>
                    <h3 className="mt-1 font-display text-base font-semibold text-slate-900 dark:text-slate-100">
                      {model.title}
                    </h3>
                  </div>
                  <button
                    type="button"
                    onClick={() => onNavigate(model.workspaceId)}
                    className="inline-flex min-h-[36px] shrink-0 items-center gap-1.5 self-start rounded-md border border-slate-300 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-800 hover:border-slate-400 dark:border-slate-700 dark:bg-[#0D1117] dark:text-slate-200 whitespace-nowrap"
                  >
                    Open Module
                    <ArrowRight className="h-3.5 w-3.5" />
                  </button>
                </div>

                <p className="text-xs sm:text-sm leading-relaxed text-slate-700 dark:text-slate-300">
                  {model.definition}
                </p>

                <div className="overflow-x-auto rounded-md border border-slate-200 bg-slate-50 px-4 py-3 dark:border-slate-800 dark:bg-[#0D1117]">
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

      {/* TAB 3: Reproducible 4-Dataset Benchmarks */}
      {activeTab === 'experiments' && (
        <section className="space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#151B26]">
            <div>
              <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
                4-Dataset Experimental Benchmark Suite
              </h3>
              <p className="mt-1 text-xs text-slate-600 dark:text-slate-400">
                Executes live deterministic runs across 1D analytical quadratics, 2D ill-conditioned &amp; non-convex surfaces, and built-in tabular ML regression.
              </p>
            </div>
            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                onClick={handleExportBenchmarksCsv}
                className="flex min-h-[38px] items-center gap-2 rounded-md border border-slate-300 bg-slate-50 px-3.5 py-2 text-xs font-medium text-slate-800 hover:border-slate-400 dark:border-slate-700 dark:bg-[#0D1117] dark:text-slate-200 whitespace-nowrap"
              >
                <Download className="h-3.5 w-3.5" />
                Export CSV
              </button>
              <button
                type="button"
                onClick={() => setBenchmarkRun(runResearchBenchmarkSuite())}
                className="flex min-h-[38px] items-center gap-2 rounded-md bg-blue-700 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-800 dark:bg-blue-600 dark:hover:bg-blue-500 whitespace-nowrap"
              >
                <Play className="h-3.5 w-3.5" />
                Re-Run Benchmarks
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            <MetricCard
              label="Total Experimental Runs"
              value={String(benchmarkRun.totalRuns)}
              detail="4 datasets · 1D, 2D & 6 ML optimizers"
              tone="blue"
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

          <div className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#151B26]">
            <h4 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              Iterations on Ill-Conditioned Valley f(x, y) = x² + 8y²
            </h4>
            <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
              Identical start X₀ = (3.5, 1.5), α = 0.09, ε = 10⁻⁵, maxIter = 250.
            </p>
            <div className="mt-4 h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={valleyChartData} margin={{ top: 10, right: 20, left: 0, bottom: 5 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#64748B" opacity={0.22} />
                  <XAxis dataKey="optimizer" tick={{ fontSize: 12 }} />
                  <YAxis tick={{ fontSize: 12 }} />
                  <Tooltip />
                  <Bar dataKey="iterations" name="Iterations Executed" fill="#2563EB" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="overflow-hidden rounded-lg border border-slate-200 bg-white dark:border-slate-800 dark:bg-[#151B26]">
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs tabular-nums">
                <thead className="border-b border-slate-200 bg-slate-50 text-slate-600 dark:border-slate-800 dark:bg-[#11161F] dark:text-slate-400">
                  <tr>
                    <th className="px-4 py-3 font-medium">Dataset</th>
                    <th className="px-4 py-3 font-medium">Optimizer</th>
                    <th className="px-4 py-3 font-medium">Initial Obj</th>
                    <th className="px-4 py-3 font-medium">Final Obj</th>
                    <th className="px-4 py-3 font-medium">Iters</th>
                    <th className="px-4 py-3 font-medium">‖∇f‖</th>
                    <th className="px-4 py-3 font-medium">Time</th>
                    <th className="px-4 py-3 font-medium">Status / Reference</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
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
                      <td className="px-4 py-3 font-mono text-blue-700 dark:text-blue-400">
                        {r.finalObjective.toExponential(2)}
                      </td>
                      <td className="px-4 py-3 font-mono">{r.iterationsExecuted}</td>
                      <td className="px-4 py-3 font-mono">{r.finalGradNorm.toExponential(2)}</td>
                      <td className="px-4 py-3 font-mono text-slate-500">{r.executionMs.toFixed(2)} ms</td>
                      <td className="px-4 py-3">
                        <div className="font-medium text-teal-700 dark:text-teal-400">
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

      {/* TAB 4: Applied Workflows */}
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
                className="flex flex-col justify-between rounded-lg border border-slate-200 bg-white p-5 space-y-4 dark:border-slate-800 dark:bg-[#151B26]"
              >
                <div className="space-y-3">
                  <div className="font-mono text-xs text-blue-700 dark:text-blue-400">
                    {spec.domainLabel} · {spec.dataOriginLabel}
                  </div>
                  <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
                    {spec.title}
                  </h3>
                  <p className="text-xs leading-relaxed text-slate-700 dark:text-slate-300">
                    <span className="font-semibold text-slate-900 dark:text-slate-100">Problem: </span>
                    {spec.practicalProblem}
                  </p>
                  <p className="text-xs leading-relaxed text-slate-600 dark:text-slate-400">
                    <span className="font-semibold text-slate-900 dark:text-slate-100">Formulation &amp; Assumptions: </span>
                    {spec.formulation} {spec.assumptions}
                  </p>

                  <div className="overflow-x-auto rounded-md border border-slate-200 bg-slate-50 px-3 py-2 dark:border-slate-800 dark:bg-[#0D1117]">
                    <MathTex block tex={spec.objectiveTex} />
                  </div>

                  <div className="rounded-md border border-slate-200 bg-slate-50 p-3.5 space-y-3 dark:border-slate-800 dark:bg-[#0D1117]">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-medium text-slate-700 dark:text-slate-300">
                        {paramConfig.label}
                      </span>
                      <span className="font-mono font-semibold text-blue-700 dark:text-blue-400 tabular-nums">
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
                      className="w-full accent-blue-700 dark:accent-blue-500"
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
                        className="inline-flex min-h-[36px] items-center gap-1.5 rounded-md bg-blue-700 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-blue-800 dark:bg-blue-600 dark:hover:bg-blue-500"
                      >
                        <Play className="h-3.5 w-3.5" />
                        Run Solver
                      </button>
                      <button
                        type="button"
                        onClick={() => onNavigate(spec.workspaceId)}
                        className="inline-flex min-h-[36px] items-center gap-1 text-xs font-medium text-blue-700 hover:underline dark:text-blue-400"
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
                          className="rounded-md border border-slate-200 bg-slate-50 px-3 py-2 dark:border-slate-800 dark:bg-[#0D1117]"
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
          <div className="rounded-lg border border-slate-200 bg-white p-5 space-y-4 dark:border-slate-800 dark:bg-[#151B26]">
            <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
              <div>
                <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
                  Notebook Mathematical Notation &amp; Symbol Reference
                </h3>
                <p className="mt-0.5 text-xs text-slate-600 dark:text-slate-400">
                  Mathematical notation rendered across GradAI in textbook form. Expression inputs also accept notebook Unicode symbols such as <span className="font-mono text-blue-700 dark:text-blue-400">x² + 2·y²</span> or <span className="font-mono text-blue-700 dark:text-blue-400">x⁴ − 3x²</span>.
                </p>
              </div>
              <input
                type="text"
                value={notationSearch}
                onChange={(e) => setNotationSearch(e.target.value)}
                placeholder="Search symbol, meaning, or lab..."
                aria-label="Search notebook mathematical notation"
                className="min-h-[38px] w-full rounded-md border border-slate-300 bg-slate-50 px-3 py-1.5 text-xs text-slate-900 focus:border-blue-600 focus:outline-none lg:w-64 dark:border-slate-700 dark:bg-[#0D1117] dark:text-slate-100"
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
                      ? 'bg-blue-700 text-white dark:bg-blue-600'
                      : 'border border-slate-200 bg-slate-50 text-slate-700 hover:border-slate-300 dark:border-slate-700 dark:bg-[#0D1117] dark:text-slate-300'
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
                className="rounded-lg border border-slate-200 bg-white p-5 space-y-3 dark:border-slate-800 dark:bg-[#151B26]"
              >
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-2.5 dark:border-slate-800">
                  <span className="font-mono text-[11px] font-semibold text-blue-700 dark:text-blue-400">
                    {entry.domain}
                  </span>
                  <span className="text-[11px] text-slate-500 dark:text-slate-400">
                    {entry.whereUsed}
                  </span>
                </div>

                <div className="font-mono text-sm font-semibold text-slate-900 dark:text-slate-100">
                  {entry.symbolNotebook}
                </div>

                <div className="overflow-x-auto rounded-md border border-slate-200 bg-slate-50 px-3 py-2 dark:border-slate-800 dark:bg-[#0D1117]">
                  <MathTex block tex={entry.latex} />
                </div>

                <p className="text-xs leading-relaxed text-slate-700 dark:text-slate-300">
                  {entry.meaning}
                </p>
                <div className="rounded-md border border-slate-200 bg-slate-50 px-3 py-2 font-mono text-[11px] text-slate-800 dark:border-slate-800 dark:bg-[#0D1117] dark:text-slate-300">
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
