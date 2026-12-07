import {
  Activity,
  ArrowRight,
  BookOpen,
  Box,
  BrainCircuit,
  Briefcase,
  CheckSquare,
  ClipboardCheck,
  FileText,
  FlaskConical,
  FolderKanban,
  Gauge,
  LineChart,
  Play,
  Plus,
  Presentation,
} from 'lucide-react';
import { MetricCard } from '../components/MetricCard';
import type { SimulatorHandoffPayload } from '../core/appSettings';
import type { SavedExperiment } from '../core/experimentStorage';
import type { ActiveWorkspaceId } from '../core/navigation';
import { useTheme } from '../core/themeContext';

interface OverviewDashboardViewProps {
  experiments: SavedExperiment[];
  coreTestsSummary: { passed: number; total: number };
  onNavigate: (id: ActiveWorkspaceId) => void;
  onReopenExperiment: (payload: SimulatorHandoffPayload) => void;
}

const QUICK_LAUNCH_CARDS: {
  id: ActiveWorkspaceId;
  title: string;
  category: string;
  description: string;
  icon: typeof Activity;
}[] = [
  {
    id: 'simulator',
    title: 'Gradient Descent Simulator',
    category: 'Optimization',
    description:
      'Step through 1D & 2D trajectories with Classical vs Subgradient modes and live event tracing.',
    icon: Activity,
  },
  {
    id: 'explorer',
    title: 'Function Explorer',
    category: 'Mathematical Analysis',
    description:
      'Plot curves and surfaces with symbolic derivatives, tangent probes, and stationary classification.',
    icon: LineChart,
  },
  {
    id: 'multivariable3d',
    title: 'Multivariable 3D Surface Lab',
    category: 'Optimization',
    description:
      'Inspect 3D loss bowls, contour fields, and side-by-side GD, Momentum, RMSProp, and Adam paths.',
    icon: Box,
  },
  {
    id: 'ml',
    title: 'Machine Learning Studio',
    category: 'Machine Learning',
    description:
      'Import RFC-4180 CSV datasets, split leak-free train/val sets, and train 6 regression optimizers.',
    icon: BrainCircuit,
  },
  {
    id: 'theory_epsdelta',
    title: 'Epsilon–Delta Visualizer',
    category: 'Mathematical Analysis',
    description:
      'Adjust ε bands and δ neighborhoods interactively, including removable holes and jump counterexamples.',
    icon: BookOpen,
  },
  {
    id: 'reports',
    title: 'PDF & CSV Report Builder',
    category: 'Workspace',
    description:
      'Export academic PDF reports with embedded charts, formulas, and formula-safe iteration CSV logs.',
    icon: FileText,
  },
  {
    id: 'research',
    title: 'Research & Mathematical Models',
    category: 'CDAO 2027',
    description:
      'Problem motivation, documented KaTeX models, and 4-dataset reproducible experimental benchmarks.',
    icon: FlaskConical,
  },
  {
    id: 'practical_apps',
    title: 'Practical Application Lab',
    category: 'CDAO 2027',
    description:
      'Execute live optimization and regression models for batch cost, valuation, calibration, and α stability.',
    icon: Briefcase,
  },
  {
    id: 'impact',
    title: 'Impact & Performance Dashboard',
    category: 'CDAO 2027',
    description:
      'Inspect live measured metrics separated from projected goals, plus analytical formula verification.',
    icon: Gauge,
  },
  {
    id: 'presentation',
    title: 'CDAO Presentation Mode',
    category: 'CDAO 2027',
    description:
      'Walk through the 14-step competition showcase with an embedded real-time optimization race.',
    icon: Presentation,
  },
  {
    id: 'readiness',
    title: 'CDAO Readiness Self-Audit',
    category: 'CDAO 2027',
    description:
      'Review all 6 published rubric categories, checklist milestones, architecture, and library attributions.',
    icon: ClipboardCheck,
  },
];

export function OverviewDashboardView({
  experiments,
  coreTestsSummary,
  onNavigate,
  onReopenExperiment,
}: OverviewDashboardViewProps) {
  const { theme } = useTheme();
  const recentExperiments = experiments.slice(0, 4);
  const convergedCount = experiments.filter((e) =>
    e.status.toLowerCase().includes('converged')
  ).length;

  return (
    <div className="space-y-6">
      {/* Hero / Workspace Welcome */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 sm:p-7 dark:border-slate-800 dark:bg-[#0F141D]">
        <div className="flex flex-col gap-5 lg:flex-row lg:items-center lg:justify-between">
          <div className="max-w-2xl space-y-2">
            <div className="font-mono text-xs text-cyan-700 dark:text-cyan-400">
              MATH 303 · Real Analysis &amp; Numerical Optimization Laboratory
            </div>
            <h2 className="font-display text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl dark:text-slate-100">
              Interactive Calculus, Convergence &amp; Optimization Studio
            </h2>
            <p className="text-sm leading-relaxed text-slate-600 dark:text-slate-400">
              GradAI connects formal Real Analysis definitions—sequences, ε–δ limits, Taylor remainders, and Hessian definiteness—directly to step-by-step optimization trajectories and from-scratch machine learning.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3 shrink-0">
            <button
              type="button"
              onClick={() => onNavigate('simulator')}
              className="flex min-h-[44px] items-center gap-2 rounded-lg bg-cyan-600 px-4 py-2.5 text-xs font-semibold text-white transition-colors hover:bg-cyan-500 dark:bg-cyan-500 dark:text-slate-950 dark:hover:bg-cyan-400 whitespace-nowrap"
            >
              <Play className="h-4 w-4" />
              Launch GD Simulator
            </button>
            <button
              type="button"
              onClick={() => onNavigate('analysis_hub')}
              className="flex min-h-[44px] items-center gap-2 rounded-lg border border-slate-300 bg-slate-50 px-4 py-2.5 text-xs font-semibold text-slate-800 transition-colors hover:border-cyan-500/60 hover:text-cyan-700 dark:border-slate-700 dark:bg-[#0B0F17] dark:text-slate-200 dark:hover:text-cyan-300 whitespace-nowrap"
            >
              Analysis Dashboard
              <ArrowRight className="h-4 w-4" />
            </button>
          </div>
        </div>
      </section>

      {/* Genuine Application KPIs */}
      <section aria-label="Live Workspace Telemetry" className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <MetricCard
          label="Saved Experiments"
          value={String(experiments.length)}
          detail={
            experiments.length > 0
              ? `${convergedCount} converged in browser storage`
              : 'No saved runs yet'
          }
          tone="cyan"
        />
        <MetricCard
          label="Core Verification Suite"
          value={`${coreTestsSummary.passed}/${coreTestsSummary.total}`}
          detail={
            coreTestsSummary.passed === coreTestsSummary.total
              ? 'All computed checks passing'
              : 'Attention needed in Verification'
          }
          tone={coreTestsSummary.passed === coreTestsSummary.total ? 'emerald' : 'rose'}
        />
        <MetricCard
          label="Optimization Hub"
          value={experiments.length > 0 ? String(experiments.length) : 'Ready'}
          detail="Live comparison & convergence curves"
        />
        <MetricCard
          label="Display Mode"
          value={theme === 'dark' ? 'Dark' : 'Light'}
          detail="Switch anytime in top bar or Settings"
        />
      </section>

      {/* Quick Launch Simulators & Dashboards */}
      <section className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
            Quick-Launch Workspaces
          </h3>
          <button
            type="button"
            onClick={() => onNavigate('verification')}
            className="inline-flex min-h-[36px] items-center gap-1.5 text-xs font-medium text-cyan-700 hover:underline dark:text-cyan-400"
          >
            <CheckSquare className="h-3.5 w-3.5" />
            Run Live Verification Suite
          </button>
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-3">
          {QUICK_LAUNCH_CARDS.map((card) => {
            const Icon = card.icon;
            return (
              <button
                key={card.id}
                type="button"
                onClick={() => onNavigate(card.id)}
                className="group flex min-h-[120px] flex-col justify-between rounded-xl border border-slate-200 bg-white p-5 text-left transition-all hover:border-cyan-500/60 dark:border-slate-800 dark:bg-[#0F141D] dark:hover:border-cyan-500/50"
              >
                <div className="space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-[11px] text-cyan-700 dark:text-cyan-400">
                      {card.category}
                    </span>
                    <Icon className="h-4 w-4 text-slate-400 transition-colors group-hover:text-cyan-600 dark:group-hover:text-cyan-400" />
                  </div>
                  <div className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                    {card.title}
                  </div>
                  <p className="text-xs leading-relaxed text-slate-600 dark:text-slate-400">
                    {card.description}
                  </p>
                </div>
                <div className="mt-4 inline-flex items-center gap-1 text-xs font-medium text-cyan-700 dark:text-cyan-400">
                  Open workspace
                  <ArrowRight className="h-3.5 w-3.5 transition-transform group-hover:translate-x-0.5" />
                </div>
              </button>
            );
          })}
        </div>
      </section>

      {/* Split Row: Actual Saved Experiments vs Guided Demo Activity */}
      <section className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Recent User Experiments (Real Stored Data Only) */}
        <div className="rounded-xl border border-slate-200 bg-white p-5 lg:col-span-7 dark:border-slate-800 dark:bg-[#0F141D]">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-3 dark:border-slate-800">
            <div className="flex items-center gap-2">
              <FolderKanban className="h-4 w-4 text-cyan-600 dark:text-cyan-400" />
              <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                Your Recent Saved Experiments
              </h3>
            </div>
            <button
              type="button"
              onClick={() => onNavigate('experiments')}
              className="text-xs font-medium text-cyan-700 hover:underline dark:text-cyan-400"
            >
              Manage all
            </button>
          </div>

          {recentExperiments.length === 0 ? (
            <div className="py-8 text-center space-y-3">
              <p className="mx-auto max-w-md text-xs leading-relaxed text-slate-600 dark:text-slate-400">
                No experiments are stored in your browser yet. Run and save an optimization configuration to build your own reproducible experiment log and comparison curves.
              </p>
              <button
                type="button"
                onClick={() => onNavigate('experiments')}
                className="inline-flex min-h-[44px] items-center gap-1.5 rounded-lg bg-cyan-600 px-4 py-2 text-xs font-semibold text-white transition-colors hover:bg-cyan-500 dark:bg-cyan-500 dark:text-slate-950 dark:hover:bg-cyan-400"
              >
                <Plus className="h-4 w-4" />
                Create First Experiment
              </button>
            </div>
          ) : (
            <div className="mt-3 divide-y divide-slate-200 dark:divide-slate-800/80">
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
                    className="inline-flex min-h-[40px] shrink-0 items-center gap-1.5 self-start rounded-md border border-slate-300 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-800 transition-colors hover:border-cyan-500/60 hover:text-cyan-700 sm:self-center dark:border-slate-700 dark:bg-[#0B0F17] dark:text-slate-200 dark:hover:text-cyan-300"
                  >
                    Reopen in Simulator
                    <ArrowRight className="h-3.5 w-3.5" />
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Guided Learning Activity (Explicitly Labeled Demo Curriculum) */}
        <div className="rounded-xl border border-slate-200 bg-white p-5 lg:col-span-5 dark:border-slate-800 dark:bg-[#0F141D]">
          <div className="flex items-center justify-between gap-2 border-b border-slate-200 pb-3 dark:border-slate-800">
            <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              Suggested Learning Sequence
            </h3>
            <span className="font-mono text-[11px] text-amber-700 dark:text-amber-300">
              Guided Demo
            </span>
          </div>
          <p className="mt-3 text-xs leading-relaxed text-slate-600 dark:text-slate-400">
            Recommended 3-step exploration connecting formal Real Analysis definitions to numerical optimization behavior (demo curriculum—separate from your saved runs):
          </p>
          <div className="mt-3 space-y-2.5">
            <button
              type="button"
              onClick={() => onNavigate('theory_epsdelta')}
              className="flex min-h-[44px] w-full items-center justify-between gap-2 rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-left text-xs transition-colors hover:border-cyan-500/50 dark:border-slate-800 dark:bg-[#0B0F17]"
            >
              <div>
                <div className="font-semibold text-slate-900 dark:text-slate-100">
                  1. Inspect ε–δ Neighborhoods &amp; Counterexamples
                </div>
                <div className="mt-0.5 text-slate-500 dark:text-slate-400">
                  Test why jump discontinuities admit no valid δ &gt; 0
                </div>
              </div>
              <ArrowRight className="h-4 w-4 shrink-0 text-slate-400" />
            </button>
            <button
              type="button"
              onClick={() => onNavigate('convergence')}
              className="flex min-h-[44px] w-full items-center justify-between gap-2 rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-left text-xs transition-colors hover:border-cyan-500/50 dark:border-slate-800 dark:bg-[#0B0F17]"
            >
              <div>
                <div className="font-semibold text-slate-900 dark:text-slate-100">
                  2. Compare α Contraction &amp; Divergence Regimes
                </div>
                <div className="mt-0.5 text-slate-500 dark:text-slate-400">
                  Verify |1 − 2α| &lt; 1 across α ∈ &#123;0.01, 0.1, 0.9, 1.1&#125;
                </div>
              </div>
              <ArrowRight className="h-4 w-4 shrink-0 text-slate-400" />
            </button>
            <button
              type="button"
              onClick={() => onNavigate('hessian')}
              className="flex min-h-[44px] w-full items-center justify-between gap-2 rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-left text-xs transition-colors hover:border-cyan-500/50 dark:border-slate-800 dark:bg-[#0B0F17]"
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
