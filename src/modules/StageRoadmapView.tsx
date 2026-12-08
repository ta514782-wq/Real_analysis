interface StageItem {
  stage: string;
  title: string;
  status: 'Completed' | 'Queued';
  modules: string[];
  deliverables: string;
}

const STAGES: StageItem[] = [
  {
    stage: 'Layer 1',
    title: 'Core Mathematical Engine, Optimizers & Unit Tests',
    status: 'Completed',
    modules: ['core/validation.ts', 'core/mathematics.ts', 'core/optimizers.ts', 'tests/test_optimizers.ts'],
    deliverables:
      'Safe AST expression parser (no eval), symbolic derivatives & Hessian eigenvalues, finite differences, 1D/2D Gradient Descent, Momentum, RMSProp, Adam, and core verification suite.',
  },
  {
    stage: 'Layer 2',
    title: 'Function Explorer & Step-by-Step Gradient Descent Simulator',
    status: 'Completed',
    modules: ['FunctionExplorerView.tsx', 'GradientDescentSimulatorView.tsx'],
    deliverables:
      'Interactive 2D Plotly derivative/tangent exploration, stationary point classification, step-by-step playback controls (start/play/step/reset/rerun), convergence curves, and iterate trajectories.',
  },
  {
    stage: 'Layer 3',
    title: 'Multivariable 3D Surface Lab & Hessian / Convexity Analyzer',
    status: 'Completed',
    modules: ['Multivariable3DLabView.tsx', 'HessianAnalyzerView.tsx'],
    deliverables:
      'Interactive 3D surface + 2D contour & gradient density heatmap plots, vector fields, multi-path optimizer comparison (GD vs Momentum vs RMSProp vs Adam), and Hessian eigenvalue convexity classification.',
  },
  {
    stage: 'Layer 4',
    title: 'Convergence Rate Analyzer, Finite-Difference Lab & Experiment Workspace',
    status: 'Completed',
    modules: ['ConvergenceAnalyzerView.tsx', 'NumericalDiffLabView.tsx', 'ExperimentManagerView.tsx'],
    deliverables:
      'Side-by-side α regimes (convergence, slow convergence, oscillation, divergence), finite-difference h-step error plots, and local experiment storage with CSV and portable JSON backup.',
  },
  {
    stage: 'Layer 5',
    title: 'Machine Learning Studio & Backpropagation Neural Net Lab',
    status: 'Completed',
    modules: ['core/mlEngine.ts', 'core/neuralNetDemo.ts', 'MachineLearningLabView.tsx', 'NeuralNetDemoView.tsx'],
    deliverables:
      'Linear & Polynomial Regression from scratch (Batch GD, SGD, Mini-Batch, Momentum, RMSProp, Adam), RFC-4180 CSV dataset upload, leakage-free training-split Z-score standardization, MAE/MSE/RMSE/R², Ridge benchmark, Logistic Regression, 5-Fold CV, and 1-hidden-layer MLP backpropagation.',
  },
  {
    stage: 'Layer 6',
    title: 'Real Analysis Theory Lab, Diagnostic Quiz, PDF/CSV Reports & Verification',
    status: 'Completed',
    modules: ['TheoryLaboratoryView.tsx', 'InteractiveAssessmentView.tsx', 'core/reportBuilder.ts', 'ReportGeneratorView.tsx', 'tests/gradai.test.ts'],
    deliverables:
      'Formal Real Analysis proofs vs numerical evidence (ε–N, interactive ε–δ visualizer, Step-by-Step Proof Lab, MVT, Taylor k=1..5 with Lagrange remainder), 12-question assessment, multi-page PDF/CSV reports, and 28 live verification checks.',
  },
  {
    stage: 'Layer 7',
    title: 'Model Documentation, Dataset Benchmarks, Applied Workflows & Notation Glossary',
    status: 'Completed',
    modules: ['core/researchEngine.ts', 'ResearchValidationView.tsx', 'ImpactDashboardView.tsx', 'vercel.json'],
    deliverables:
      'KaTeX mathematical model documentation linked to core TypeScript engines, 4-dataset reproducible benchmark runner, 4 live applied solver workflows, reproducibility audit comparator, and searchable notebook mathematical notation glossary.',
  },
];

export function StageRoadmapView() {
  return (
    <div className="space-y-6">
      <div className="border-b border-slate-200 pb-4 dark:border-slate-800">
        <h2 className="font-display text-lg font-semibold text-slate-900 dark:text-slate-100">
          Architecture Overview &amp; Module Inventory
        </h2>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
          Layered summary of pure TypeScript computational engines, interactive simulators, and verification suites in GradAI.
        </p>
      </div>

      <div className="divide-y divide-slate-200 rounded-lg border border-slate-200 bg-white dark:divide-slate-800 dark:border-slate-800 dark:bg-[#151B26]">
        {STAGES.map((item) => {
          const done = item.status === 'Completed';
          return (
            <div key={item.stage} className="p-5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2.5">
                  <span className="font-mono text-xs font-semibold text-blue-700 dark:text-blue-400">
                    {item.stage}
                  </span>
                  <span className="text-slate-400 dark:text-slate-600" aria-hidden="true">
                    /
                  </span>
                  <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                    {item.title}
                  </h3>
                </div>
                <span
                  className={`font-mono text-xs ${
                    done ? 'text-teal-700 dark:text-teal-400' : 'text-slate-600 dark:text-slate-400'
                  }`}
                >
                  {done ? 'Verified' : 'Queued'}
                </span>
              </div>
              <p className="mt-2 text-xs leading-relaxed text-slate-700 dark:text-slate-300">
                {item.deliverables}
              </p>
              <div className="mt-2 font-mono text-xs text-slate-500 dark:text-slate-400">
                {item.modules.join(' · ')}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
