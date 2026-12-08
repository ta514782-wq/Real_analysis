import {
  Activity,
  ArrowRight,
  BookOpen,
  Box,
  BrainCircuit,
  Briefcase,
  CheckSquare,
  FileText,
  FlaskConical,
  FolderKanban,
  Gauge,
  LineChart,
  Play,
  Plus,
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

const CORE_MODULES: {
  id: ActiveWorkspaceId;
  title: string;
  domain: string;
  description: string;
  icon: typeof Activity;
}[] = [
  {
    id: 'explorer',
    title: 'Function Explorer',
    domain: 'Mathematical Analysis',
    description:
      'Plot 1D curves and 2D surfaces with symbolic derivatives, tangent probes, and stationary points.',
    icon: LineChart,
  },
  {
    id: 'theory_epsdelta',
    title: 'Epsilon–Delta Visualizer',
    domain: 'Mathematical Analysis',
    description:
      'Inspect ε target bands and δ neighborhoods around limit points, including jump counterexamples.',
    icon: BookOpen,
  },
  {
    id: 'simulator',
    title: 'Gradient Descent Simulator',
    domain: 'Optimization',
    description:
      'Step through 1D and 2D trajectories with Classical vs Subgradient modes and live event traces.',
    icon: Activity,
  },
  {
    id: 'multivariable3d',
    title: 'Multivariable 3D Lab',
    domain: 'Optimization',
    description:
      'Explore 3D loss surfaces, 2D gradient density heatmaps, and multi-optimizer paths.',
    icon: Box,
  },
  {
    id: 'ml',
    title: 'ML Studio',
    domain: 'Machine Learning',
    description:
      'Import RFC-4180 CSV datasets, split train/validation sets, and train regression or logistic models.',
    icon: BrainCircuit,
  },
  {
    id: 'research',
    title: 'Documentation & Benchmarks',
    domain: 'Research',
    description:
      'KaTeX mathematical model reference, 4-dataset benchmark suite, and notebook notation glossary.',
    icon: FlaskConical,
  },
  {
    id: 'practical_apps',
    title: 'Applied Modeling Cases',
    domain: 'Applications',
    description:
      'Execute live optimization and regression models for batch sizing, valuation, calibration, and α stability.',
    icon: Briefcase,
  },
  {
    id: 'impact',
    title: 'Performance & Validation',
    domain: 'Validation',
    description:
      'Review live precision benchmarks, runtime metrics, and analytical contraction reproducibility.',
    icon: Gauge,
  },
  {
    id: 'reports',
    title: 'PDF & CSV Report Builder',
    domain: 'Workspace',
    description:
      'Generate multi-page laboratory PDF reports with charts and formula-safe CSV iteration logs.',
    icon: FileText,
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
      {/* Workspace Header */}
      <section className="flex flex-col gap-4 border-b border-slate-200 pb-5 lg:flex-row lg:items-center lg:justify-between dark:border-slate-800">
        <div className="max-w-2xl space-y-1.5">
          <h2 className="font-display text-xl font-bold tracking-tight text-slate-900 sm:text-2xl dark:text-slate-100">
            Real Analysis, Optimization &amp; Machine Learning Workbench
          </h2>
          <p className="text-xs sm:text-sm leading-relaxed text-slate-600 dark:text-slate-400">
            GradAI links symbolic differentiation, limits, Taylor approximations, and Hessian definiteness directly to iterative optimization simulators and from-scratch machine learning.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 shrink-0">
          <button
            type="button"
            onClick={() => onNavigate('simulator')}
            className="flex min-h-[40px] items-center gap-2 rounded-md bg-blue-700 px-4 py-2 text-xs font-semibold text-white transition-colors hover:bg-blue-800 dark:bg-blue-600 dark:hover:bg-blue-500 whitespace-nowrap"
          >
            <Play className="h-3.5 w-3.5" />
            Launch GD Simulator
          </button>
          <button
            type="button"
            onClick={() => onNavigate('analysis_hub')}
            className="flex min-h-[40px] items-center gap-2 rounded-md border border-slate-300 bg-white px-4 py-2 text-xs font-medium text-slate-800 transition-colors hover:border-slate-400 dark:border-slate-700 dark:bg-[#151B26] dark:text-slate-200 dark:hover:border-slate-600 whitespace-nowrap"
          >
            Analysis Workbench
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>
      </section>

      {/* Summary Metrics Strip */}
      <section aria-label="Workspace Summary" className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <MetricCard
          label="Saved Experiments"
          value={String(experiments.length)}
          detail={
            experiments.length > 0
              ? `${convergedCount} converged in browser storage`
              : 'No saved runs yet'
          }
          tone="blue"
        />
        <MetricCard
          label="Verification Suite"
          value={`${coreTestsSummary.passed}/${coreTestsSummary.total}`}
          detail={
            coreTestsSummary.passed === coreTestsSummary.total
              ? 'All mathematical checks passing'
              : 'Review checks in Verification Center'
          }
          tone={coreTestsSummary.passed === coreTestsSummary.total ? 'emerald' : 'rose'}
        />
        <MetricCard
          label="Optimization Analytics"
          value={experiments.length > 0 ? String(experiments.length) : 'Ready'}
          detail="Trajectory & convergence benchmarking"
        />
        <MetricCard
          label="Appearance"
          value={theme === 'dark' ? 'Dark Slate' : 'Light Paper'}
          detail="Adjustable from header or Settings"
        />
      </section>

      {/* Module Directory */}
      <section className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
            Laboratory Modules
          </h3>
          <button
            type="button"
            onClick={() => onNavigate('verification')}
            className="inline-flex min-h-[34px] items-center gap-1.5 text-xs font-medium text-blue-700 hover:underline dark:text-blue-400"
          >
            <CheckSquare className="h-3.5 w-3.5" />
            Open Verification Center
          </button>
        </div>

        <div className="grid grid-cols-1 gap-px overflow-hidden rounded-lg border border-slate-200 bg-slate-200 sm:grid-cols-2 xl:grid-cols-3 dark:border-slate-800 dark:bg-slate-800">
          {CORE_MODULES.map((mod) => {
            const Icon = mod.icon;
            return (
              <button
                key={mod.id}
                type="button"
                onClick={() => onNavigate(mod.id)}
                className="group flex flex-col justify-between bg-white p-4 text-left transition-colors hover:bg-slate-50 dark:bg-[#151B26] dark:hover:bg-[#19212E]"
              >
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
                      {mod.domain}
                    </span>
                    <Icon className="h-4 w-4 text-slate-400 transition-colors group-hover:text-blue-700 dark:group-hover:text-blue-400" />
                  </div>
                  <div className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                    {mod.title}
                  </div>
                  <p className="text-xs leading-relaxed text-slate-600 dark:text-slate-400">
                    {mod.description}
                  </p>
                </div>
                <div className="mt-3 inline-flex items-center gap-1 text-xs font-medium text-blue-700 dark:text-blue-400">
                  Open
                  <ArrowRight className="h-3.5 w-3.5 transition-transform group-hover:translate-x-0.5" />
                </div>
              </button>
            );
          })}
        </div>
      </section>

      {/* Split Row: Saved Experiments & Study Workflows */}
      <section className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <div className="rounded-lg border border-slate-200 bg-white p-5 lg:col-span-7 dark:border-slate-800 dark:bg-[#151B26]">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-3 dark:border-slate-800">
            <div className="flex items-center gap-2">
              <FolderKanban className="h-4 w-4 text-blue-700 dark:text-blue-400" />
              <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                Recent Saved Experiments
              </h3>
            </div>
            <button
              type="button"
              onClick={() => onNavigate('experiments')}
              className="text-xs font-medium text-blue-700 hover:underline dark:text-blue-400"
            >
              Manage all
            </button>
          </div>

          {recentExperiments.length === 0 ? (
            <div className="py-8 text-center space-y-3">
              <p className="mx-auto max-w-md text-xs leading-relaxed text-slate-600 dark:text-slate-400">
                No experiments are saved in local storage yet. Run and store an optimization or regression configuration to build your comparison history.
              </p>
              <button
                type="button"
                onClick={() => onNavigate('experiments')}
                className="inline-flex min-h-[40px] items-center gap-1.5 rounded-md bg-blue-700 px-4 py-2 text-xs font-semibold text-white transition-colors hover:bg-blue-800 dark:bg-blue-600 dark:hover:bg-blue-500"
              >
                <Plus className="h-4 w-4" />
                Create First Experiment
              </button>
            </div>
          ) : (
            <div className="mt-2 divide-y divide-slate-200 dark:divide-slate-800">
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
                    className="inline-flex min-h-[38px] shrink-0 items-center gap-1.5 self-start rounded-md border border-slate-300 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-800 transition-colors hover:border-slate-400 sm:self-center dark:border-slate-700 dark:bg-[#0D1117] dark:text-slate-200 dark:hover:border-slate-600"
                  >
                    Reopen
                    <ArrowRight className="h-3.5 w-3.5" />
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="rounded-lg border border-slate-200 bg-white p-5 lg:col-span-5 dark:border-slate-800 dark:bg-[#151B26]">
          <div className="flex items-center justify-between gap-2 border-b border-slate-200 pb-3 dark:border-slate-800">
            <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              Recommended Study Workflows
            </h3>
            <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
              3 Exercises
            </span>
          </div>
          <p className="mt-3 text-xs leading-relaxed text-slate-600 dark:text-slate-400">
            Structured sequence linking formal analysis definitions to numerical convergence behavior:
          </p>
          <div className="mt-3 divide-y divide-slate-200 rounded-md border border-slate-200 dark:divide-slate-800 dark:border-slate-800">
            <button
              type="button"
              onClick={() => onNavigate('theory_epsdelta')}
              className="flex min-h-[44px] w-full items-center justify-between gap-2 bg-slate-50/70 px-3.5 py-2.5 text-left text-xs transition-colors hover:bg-slate-100 dark:bg-[#0D1117]/60 dark:hover:bg-[#19212E]"
            >
              <div>
                <div className="font-semibold text-slate-900 dark:text-slate-100">
                  1. Inspect ε–δ Neighborhoods &amp; Counterexamples
                </div>
                <div className="mt-0.5 text-slate-500 dark:text-slate-400">
                  Examine why jump discontinuities admit no valid δ &gt; 0
                </div>
              </div>
              <ArrowRight className="h-4 w-4 shrink-0 text-slate-400" />
            </button>
            <button
              type="button"
              onClick={() => onNavigate('convergence')}
              className="flex min-h-[44px] w-full items-center justify-between gap-2 bg-slate-50/70 px-3.5 py-2.5 text-left text-xs transition-colors hover:bg-slate-100 dark:bg-[#0D1117]/60 dark:hover:bg-[#19212E]"
            >
              <div>
                <div className="font-semibold text-slate-900 dark:text-slate-100">
                  2. Compare α Contraction &amp; Divergence Regimes
                </div>
                <div className="mt-0.5 text-slate-500 dark:text-slate-400">
                  Test |1 − 2α| &lt; 1 across α ∈ &#123;0.01, 0.1, 0.9, 1.1&#125;
                </div>
              </div>
              <ArrowRight className="h-4 w-4 shrink-0 text-slate-400" />
            </button>
            <button
              type="button"
              onClick={() => onNavigate('hessian')}
              className="flex min-h-[44px] w-full items-center justify-between gap-2 bg-slate-50/70 px-3.5 py-2.5 text-left text-xs transition-colors hover:bg-slate-100 dark:bg-[#0D1117]/60 dark:hover:bg-[#19212E]"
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
