import {
  ArrowLeft,
  ArrowRight,
  Maximize2,
  Minimize2,
  Play,
} from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { MathTex } from '../components/MathTex';
import { MetricCard } from '../components/MetricCard';
import {
  MATH_MODEL_DOCS,
  VERIFIED_LIBRARY_ATTRIBUTIONS,
  buildLiveImpactMetrics,
} from '../core/cdaoResearchEngine';
import type { ActiveWorkspaceId } from '../core/navigation';
import { runGradientDescent2D } from '../core/optimizers';

interface CdaoPresentationViewProps {
  coreTestsSummary: { passed: number; total: number };
  savedExperimentsCount: number;
  onNavigate: (id: ActiveWorkspaceId) => void;
}

interface PresentationSlideSpec {
  step: number;
  title: string;
  sectionTag: string;
  headline: string;
  keyPoints: string[];
  tex?: string;
  targetWorkspace?: ActiveWorkspaceId;
  targetLabel?: string;
}

const PRESENTATION_STEPS: PresentationSlideSpec[] = [
  {
    step: 1,
    title: 'Title & Artifact Introduction',
    sectionTag: 'CASPAM Digital Artifact Olympiad 2027',
    headline: 'GradAI — Bridging Formal Real Analysis, Numerical Optimization & Machine Learning',
    keyPoints: [
      'Built from scratch in React 19, TypeScript, Vite, Math.js, Plotly, Recharts, and KaTeX.',
      'Transforms abstract MATH 303 theorems into live deterministic trajectories, Hessian eigenvalues, and empirical risk minimization.',
      '100% client-side execution: zero external telemetry, zero fabricated outputs, reproducible PDF/CSV export.',
    ],
    targetWorkspace: 'overview',
    targetLabel: 'Open Workspace Overview',
  },
  {
    step: 2,
    title: 'Problem Statement',
    sectionTag: 'Educational & Computational Gap',
    headline: 'Chalkboard Real Analysis vs. Opaque Black-Box Solvers',
    keyPoints: [
      'Students learn ε–δ limits, Cauchy sequences, and Taylor remainders purely symbolically without inspecting numerical failure modes.',
      'Conversely, ML toolkits hide step sizes α, ill-conditioning κ(H), saddle traps, and IEEE-754 cancellation behind single-line calls.',
      'Without an integrated laboratory connecting theorems to computation, learners miss why α ≥ 2/L diverges or det(H)=0 is inconclusive.',
    ],
    targetWorkspace: 'research',
    targetLabel: 'Inspect Problem Analysis',
  },
  {
    step: 3,
    title: 'Academic & Practical Importance',
    sectionTag: 'Significance',
    headline: 'Turning Abstract Calculus Conditions into Inspectable Numerical Consequences',
    keyPoints: [
      'Demonstrates exact safety boundaries: 0 < α < 2/L for L-smooth Gradient Descent on convex bowls vs divergence beyond 2/L.',
      'Exposes finite-precision pitfalls live: Float64 central FD roundoff spike at h = 10⁻¹⁶ resolved via 64-digit BigNumber arithmetic.',
      'Connects optimization curvature directly to applied modeling: regression error minimization, production batch cost, and regularization.',
    ],
    targetWorkspace: 'numdiff',
    targetLabel: 'Open Derivative Precision Lab',
  },
  {
    step: 4,
    title: 'Intended Users & Beneficiaries',
    sectionTag: 'Target Audience',
    headline: 'Designed for Undergraduate Mathematics, Data Science & Engineering Cohorts',
    keyPoints: [
      'Students: Interactive self-paced labs (ε–δ witnesses, Step-by-Step Proof Lab, 12-question diagnostic quiz).',
      'Instructors: Live lecture demonstrations with shareable preset parameters and multi-page PDF/CSV lab sheets.',
      'Applied Learners: Zero-setup browser ML training from CSV upload through residual plots and K-fold cross-validation.',
    ],
    targetWorkspace: 'theory_epsdelta',
    targetLabel: 'Launch ε–δ Visualizer',
  },
  {
    step: 5,
    title: 'Mathematical Foundations',
    sectionTag: 'Core Theory & Equations',
    headline: 'Grounded in Formal Definitions, Descent Lemma & Second-Order Spectral Tests',
    keyPoints: [
      'Real Analysis: ε–N sequence cutoffs, Cauchy contractive tails, Lagrange MVT & Taylor remainder envelopes.',
      'Optimization: Symbolic AST gradients, Clarke subgradient mode on non-smooth |x|, and 2×2 Hessian definiteness eigenvalues.',
      'Explicitly separates formal algebraic proof from finite grid sampling numerical evidence.',
    ],
    tex: 'f(X - \\alpha\\nabla f(X)) \\le f(X) - \\alpha\\!\\left(1 - \\frac{L\\alpha}{2}\\right)\\|\\nabla f(X)\\|^2',
    targetWorkspace: 'theory_proofs',
    targetLabel: 'Open Step-by-Step Proof Lab',
  },
  {
    step: 6,
    title: 'Software Architecture',
    sectionTag: 'Clean Layered Design',
    headline: 'Pure TypeScript Mathematical Core Separated from React Visualization Layer',
    keyPoints: [
      'Core Engines (src/core/*): mathematics.ts, casPrecisionEngine.ts, optimizers.ts, mlEngine.ts, neuralNetDemo.ts, experimentStorage.ts.',
      'Strict Security & Validation: Math.js AST expression sandbox (no eval), finite-value IEEE-754 guards, formula-safe CSV quoting.',
      'UI Layer (src/modules/*): Plotly 3D/contour surfaces, Recharts synchronized dual plots, KaTeX typesetting, dual Light/Dark mode.',
    ],
    targetWorkspace: 'roadmap',
    targetLabel: 'View Architecture Roadmap',
  },
  {
    step: 7,
    title: 'Four Core Integrated Dashboards',
    sectionTag: 'Modular Workspace',
    headline: 'Overview · Mathematical Analysis · Optimization Analytics · Machine Learning · Experiment Workspace',
    keyPoints: [
      'Mathematical Analysis Lab: Function Explorer (dual f/f\' grid), Finite Diff Lab, CAS Integrals/ODEs, ε–δ, Sequence, Taylor, Proof Labs.',
      'Optimization Analytics Center: Multi-optimizer convergence comparison, GD step playback, 3D surface & 2D gradient density heatmap, Hessian.',
      'Machine Learning Studio & Experiment Workspace: RFC-4180 CSV parser, 6 optimizers from scratch, residuals, persistent experiment log.',
    ],
    targetWorkspace: 'analysis_hub',
    targetLabel: 'Open Mathematical Analysis Hub',
  },
  {
    step: 8,
    title: 'Live Interactive Simulation Demo',
    sectionTag: 'Real-Time Engine Execution',
    headline: 'Compare Batch GD vs. Adaptive Optimizers Live Below (Computed in Real Time)',
    keyPoints: [
      'Adjust surface curvature, learning rate α, and iteration budget below to inspect real trajectories computed by runGradientDescent2D().',
      'Observe Batch GD zig-zagging vs Adam & Momentum preconditioning across ill-conditioned valleys (x² + 8y²).',
    ],
    targetWorkspace: 'multivariable3d',
    targetLabel: 'Open Full 3D Surface & Heatmap Lab',
  },
  {
    step: 9,
    title: 'Research Experiments & Applied Cases',
    sectionTag: 'Empirical Benchmarks',
    headline: '4 Reproducible Dataset Suites & 4 Interactive Practical Applications',
    keyPoints: [
      'Benchmarked across 1D analytical quadratic, 2D ill-conditioned valley (κ=8), non-convex double well, and tabular regression.',
      'Applied labs solve Production Cost Minimization, Housing Valuation MSE + Ridge, Parameter Calibration, and Stability Thresholds live.',
      'Full tabular exports (CSV) record initial/final objective, iterations, gradient norm, wall-clock ms, and stopping reason.',
    ],
    targetWorkspace: 'practical_apps',
    targetLabel: 'Open Practical Applications Lab',
  },
  {
    step: 10,
    title: 'Mathematical Verification & Software Testing',
    sectionTag: 'Quality Assurance',
    headline: 'Deterministic Automated Verification Across Analysis, Optimization & ML',
    keyPoints: [
      'Live browser suite executes known-answer checks: Test A/B/C, L\'Hôpital sin(x)/x→1, Cauchy tail N(ε)=24, Taylor remainder, RK4 ODE.',
      'Vitest regression suite additionally audits CSV formula-injection guards, Ridge overfitting control, backprop finite-diff checks (<10⁻⁸), and PDF binaries.',
      'Every pass/fail badge comes strictly from live assertions—never cached or simulated flags.',
    ],
    targetWorkspace: 'verification',
    targetLabel: 'Run Live Verification Suite',
  },
  {
    step: 11,
    title: 'Measurable Value & Impact Indicators',
    sectionTag: 'Quantitative Evidence',
    headline: 'Transparent Separation of Measured Engine Metrics vs. Projected Educational Goals',
    keyPoints: [
      'Measured: 64-digit BigNumber resolves float64 differentiation error at h=10⁻¹⁶; contraction engine matches manual (1−2α)^n x₀ to ~10⁻¹⁵.',
      'Simulated: Adaptive preconditioning cuts valley convergence iterations compared to isotropic Batch GD at fixed α.',
      'Honest Distinction: Classroom pilot retention gains remain clearly tagged as Projected Future Outcomes pending field deployment.',
    ],
    targetWorkspace: 'impact',
    targetLabel: 'Open Impact Dashboard',
  },
  {
    step: 12,
    title: 'Known Limitations & Engineering Tradeoffs',
    sectionTag: 'Academic Honesty',
    headline: 'Clear Mathematical Boundaries & Browser Compute Scope',
    keyPoints: [
      'Finite grid scans (ε–δ box, 2D convexity) sample bounded domains and detect witnesses—they do not replace universal proofs.',
      'Single-precision float64 iteration steps saturate near IEEE-754 machine epsilon (~10⁻¹⁶) outside the dedicated BigNumber lab.',
      'No external classroom survey or real-world clinical/enterprise telemetry is claimed without external pilot execution.',
    ],
  },
  {
    step: 13,
    title: 'Future Work & Classroom Validation Roadmap',
    sectionTag: 'Next Milestones',
    headline: 'From Verified Digital Artifact to Classroom Study & Extended Solvers',
    keyPoints: [
      'Conduct structured MATH 303 peer/faculty classroom usability trials at BZU Multan to convert projected impact into external evidence.',
      'Add L-BFGS / Conjugate Gradient quasi-Newton solvers and multi-class softmax interactive visualizations.',
      'Expand offline PWA service-worker caching for seamless low-connectivity mobile lab usage.',
    ],
  },
  {
    step: 14,
    title: 'Conclusion & Judge Q&A Readiness',
    sectionTag: 'Summary',
    headline: 'GradAI: Verified Theory, Interactive Intuition & Reproducible Numerical Engineering',
    keyPoints: [
      'Delivers mathematical rigor (KaTeX proofs, conservative degenerate Hessian/domain guards, 64-digit CAS) in an accessible interface.',
      'Supports full PDF/CSV academic reporting, Android responsive navigation, and zero-backend Vercel deployment.',
      'Ready for interactive judge walk-through across any live mathematical, optimization, or ML module.',
    ],
    targetWorkspace: 'readiness',
    targetLabel: 'Open CDAO Readiness Audit',
  },
];

export function CdaoPresentationView({
  coreTestsSummary,
  savedExperimentsCount,
  onNavigate,
}: CdaoPresentationViewProps) {
  const [stepIdx, setStepIdx] = useState(0);
  const [focusMode, setFocusMode] = useState(false);

  // Live Interactive Step 8 Demo State
  const [demoSurface, setDemoSurface] = useState<'x**2 + 8*y**2' | 'x**4 - 2*x**2 + y**2'>('x**2 + 8*y**2');
  const [demoAlpha, setDemoAlpha] = useState(0.08);
  const [demoMaxIter, setDemoMaxIter] = useState(80);

  const currentSlide = PRESENTATION_STEPS[stepIdx] ?? PRESENTATION_STEPS[0];

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement || e.target instanceof HTMLSelectElement) {
        return;
      }
      if (e.key === 'ArrowRight') {
        setStepIdx((i) => Math.min(PRESENTATION_STEPS.length - 1, i + 1));
      } else if (e.key === 'ArrowLeft') {
        setStepIdx((i) => Math.max(0, i - 1));
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  const liveStep8Comparison = useMemo(() => {
    const algos = ['gd', 'momentum', 'adam'] as const;
    const startX = demoSurface === 'x**2 + 8*y**2' ? 3.5 : 1.8;
    const startY = demoSurface === 'x**2 + 8*y**2' ? 1.5 : 1.4;
    const runs = algos.map((alg) => ({
      alg,
      res: runGradientDescent2D(demoSurface, startX, startY, demoAlpha, demoMaxIter, 1e-5, alg),
    }));

    const maxLen = Math.max(...runs.map((r) => r.res.history.length));
    const chartData: { iter: number; gd?: number; momentum?: number; adam?: number }[] = [];
    for (let i = 0; i < maxLen; i++) {
      const point: { iter: number; gd?: number; momentum?: number; adam?: number } = { iter: i };
      for (const r of runs) {
        const pt = r.res.history[i];
        if (pt && Number.isFinite(pt.fxy)) {
          point[r.alg] = Number(pt.fxy.toFixed(5));
        }
      }
      chartData.push(point);
    }

    return { runs, chartData };
  }, [demoSurface, demoAlpha, demoMaxIter]);

  const impactSnapshot = useMemo(
    () => buildLiveImpactMetrics(coreTestsSummary.passed, coreTestsSummary.total, savedExperimentsCount),
    [coreTestsSummary.passed, coreTestsSummary.total, savedExperimentsCount]
  );

  return (
    <div className={focusMode ? 'mx-auto max-w-5xl space-y-5' : 'space-y-5'}>
      {/* Top Deck Bar */}
      <section className="flex flex-col gap-3 rounded-xl border border-slate-200 bg-white p-4 sm:flex-row sm:items-center sm:justify-between dark:border-slate-800 dark:bg-[#0F141D]">
        <div>
          <div className="font-mono text-xs text-cyan-700 dark:text-cyan-400">
            CDAO 2027 Guided Presentation · Step {currentSlide.step} / {PRESENTATION_STEPS.length}
          </div>
          <h2 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
            {currentSlide.title}
          </h2>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label="Jump to presentation step"
            value={stepIdx}
            onChange={(e) => setStepIdx(Number(e.target.value))}
            className="min-h-[40px] rounded-lg border border-slate-300 bg-slate-50 px-3 py-1.5 text-xs text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
          >
            {PRESENTATION_STEPS.map((s, idx) => (
              <option key={s.step} value={idx}>
                {String(s.step).padStart(2, '0')}. {s.title}
              </option>
            ))}
          </select>

          <button
            type="button"
            onClick={() => setFocusMode((f) => !f)}
            className="inline-flex min-h-[40px] items-center gap-1.5 rounded-lg border border-slate-300 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-700 hover:border-cyan-500/60 dark:border-slate-700 dark:bg-[#0B0F17] dark:text-slate-200 whitespace-nowrap"
          >
            {focusMode ? <Minimize2 className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
            {focusMode ? 'Standard Width' : 'Focus Deck'}
          </button>
        </div>
      </section>

      {/* Progress Strip */}
      <div className="grid grid-cols-7 gap-1 sm:grid-cols-14">
        {PRESENTATION_STEPS.map((s, idx) => (
          <button
            key={s.step}
            type="button"
            onClick={() => setStepIdx(idx)}
            title={`${s.step}. ${s.title}`}
            className={`h-2.5 rounded-xs transition-colors ${
              idx === stepIdx
                ? 'bg-cyan-600 dark:bg-cyan-400'
                : idx < stepIdx
                ? 'bg-cyan-200 dark:bg-cyan-900'
                : 'bg-slate-200 dark:bg-slate-800'
            }`}
          />
        ))}
      </div>

      {/* Main Slide Canvas */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 sm:p-8 space-y-6 dark:border-slate-800 dark:bg-[#0F141D]">
        <div className="space-y-2 border-b border-slate-200 pb-5 dark:border-slate-800">
          <div className="font-mono text-xs text-cyan-700 dark:text-cyan-400">
            Step {String(currentSlide.step).padStart(2, '0')} · {currentSlide.sectionTag}
          </div>
          <h3 className="font-display text-xl font-bold tracking-tight text-slate-900 sm:text-2xl dark:text-slate-100">
            {currentSlide.headline}
          </h3>
        </div>

        {currentSlide.tex && (
          <div className="overflow-x-auto rounded-lg border border-slate-200 bg-slate-50 px-4 py-3 dark:border-slate-800 dark:bg-[#0B0F17]">
            <MathTex block tex={currentSlide.tex} />
          </div>
        )}

        <ul className="space-y-3 text-sm leading-relaxed text-slate-700 dark:text-slate-300">
          {currentSlide.keyPoints.map((pt, i) => (
            <li key={i} className="flex items-start gap-3">
              <span className="mt-1 font-mono text-xs font-semibold text-cyan-700 dark:text-cyan-400">
                0{i + 1}.
              </span>
              <span>{pt}</span>
            </li>
          ))}
        </ul>

        {/* Live Context Snapshots on Key Competition Steps */}
        {currentSlide.step === 5 && (
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            <MetricCard label="Documented Math Models" value={String(MATH_MODEL_DOCS.length)} detail="With KaTeX & assumptions" tone="cyan" />
            <MetricCard label="Verified Core Tests" value={`${coreTestsSummary.passed}/${coreTestsSummary.total}`} detail="Live passing right now" tone="emerald" />
            <MetricCard label="BigNumber Precision" value="64 digits" detail="Eliminates h = 10⁻¹⁶ roundoff" />
          </div>
        )}

        {currentSlide.step === 8 && (
          <div className="space-y-4 rounded-xl border border-slate-200 bg-slate-50 p-4 sm:p-5 dark:border-slate-800 dark:bg-[#0B0F17]">
            <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
              <div className="text-xs font-semibold text-slate-900 dark:text-slate-100">
                Live Engine Comparison (Calculated in Browser Right Now)
              </div>
              <div className="flex flex-wrap gap-3 text-xs">
                <select
                  aria-label="Select demo objective surface"
                  value={demoSurface}
                  onChange={(e) => setDemoSurface(e.target.value as 'x**2 + 8*y**2' | 'x**4 - 2*x**2 + y**2')}
                  className="min-h-[36px] rounded border border-slate-300 bg-white px-2.5 py-1 font-mono text-xs dark:border-slate-700 dark:bg-[#07090E]"
                >
                  <option value="x**2 + 8*y**2">Valley: x² + 8y²</option>
                  <option value="x**4 - 2*x**2 + y**2">Double Well: x⁴ − 2x² + y²</option>
                </select>
                <label className="flex items-center gap-2 font-mono">
                  <span>α={demoAlpha.toFixed(2)}</span>
                  <input
                    type="range"
                    min={0.02}
                    max={0.14}
                    step={0.01}
                    value={demoAlpha}
                    onChange={(e) => setDemoAlpha(Number(e.target.value))}
                    className="w-24 accent-cyan-600"
                  />
                </label>
                <label className="flex items-center gap-2 font-mono">
                  <span>Iter={demoMaxIter}</span>
                  <input
                    type="range"
                    min={20}
                    max={150}
                    step={10}
                    value={demoMaxIter}
                    onChange={(e) => setDemoMaxIter(Number(e.target.value))}
                    className="w-24 accent-cyan-600"
                  />
                </label>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              {liveStep8Comparison.runs.map((r) => (
                <MetricCard
                  key={r.alg}
                  label={`${r.alg.toUpperCase()} Final f(X)`}
                  value={r.res.finalFxy.toExponential(3)}
                  detail={`${r.res.totalIterations} iters · ${r.res.statusLabel}`}
                  tone={r.alg === 'adam' ? 'emerald' : 'cyan'}
                />
              ))}
            </div>

            <div className="h-60 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={liveStep8Comparison.chartData} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                  <XAxis dataKey="iter" tick={{ fontSize: 11 }} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <Line type="monotone" dataKey="gd" name="Batch GD" stroke="#06B6D4" dot={false} strokeWidth={2} />
                  <Line type="monotone" dataKey="momentum" name="Momentum" stroke="#F59E0B" dot={false} strokeWidth={2} />
                  <Line type="monotone" dataKey="adam" name="Adam" stroke="#10B981" dot={false} strokeWidth={2} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}

        {currentSlide.step === 11 && (
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            <MetricCard
              label="Verification Pass Rate"
              value={`${coreTestsSummary.passed}/${coreTestsSummary.total}`}
              detail="Measured live"
              tone="emerald"
            />
            <MetricCard
              label="BigNumber Advantage"
              value={impactSnapshot.bigNumberGainRatioLabel}
              detail="Measured at h = 10⁻¹⁶"
              tone="cyan"
            />
            <MetricCard
              label="Local Runs Stored"
              value={String(savedExperimentsCount)}
              detail="Reproducible browser archive"
            />
          </div>
        )}

        {currentSlide.step === 14 && (
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-4 text-xs text-slate-600 dark:border-slate-800 dark:bg-[#0B0F17] dark:text-slate-400">
            Open-source scientific stack: {VERIFIED_LIBRARY_ATTRIBUTIONS.map((l) => `${l.package} (${l.license})`).join(' · ')}
          </div>
        )}

        {/* Footer Controls */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-200 pt-5 dark:border-slate-800">
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={stepIdx === 0}
              onClick={() => setStepIdx((i) => Math.max(0, i - 1))}
              className="inline-flex min-h-[42px] items-center gap-1.5 rounded-lg border border-slate-300 bg-slate-50 px-4 py-2 text-xs font-medium text-slate-800 hover:border-cyan-500/60 disabled:opacity-40 dark:border-slate-700 dark:bg-[#0B0F17] dark:text-slate-200"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              Previous
            </button>
            <button
              type="button"
              disabled={stepIdx === PRESENTATION_STEPS.length - 1}
              onClick={() => setStepIdx((i) => Math.min(PRESENTATION_STEPS.length - 1, i + 1))}
              className="inline-flex min-h-[42px] items-center gap-1.5 rounded-lg bg-cyan-600 px-4 py-2 text-xs font-semibold text-white hover:bg-cyan-500 disabled:opacity-40 dark:bg-cyan-500 dark:text-slate-950"
            >
              Next Step
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>

          {currentSlide.targetWorkspace && (
            <button
              type="button"
              onClick={() => onNavigate(currentSlide.targetWorkspace!)}
              className="inline-flex min-h-[42px] items-center gap-1.5 rounded-lg border border-cyan-600/40 bg-cyan-50 px-4 py-2 text-xs font-semibold text-cyan-800 hover:bg-cyan-100 dark:border-cyan-500/40 dark:bg-cyan-500/10 dark:text-cyan-300 dark:hover:bg-cyan-500/20"
            >
              <Play className="h-3.5 w-3.5" />
              {currentSlide.targetLabel ?? 'Open Live Module'}
            </button>
          )}
        </div>
      </section>
    </div>
  );
}
