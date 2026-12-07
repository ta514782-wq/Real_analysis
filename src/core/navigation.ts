export type WorkspaceGroup =
  | 'Overview'
  | 'Mathematical Analysis'
  | 'Optimization'
  | 'Machine Learning'
  | 'Workspace'
  | 'CDAO 2027';

export type ActiveWorkspaceId =
  | 'overview'
  | 'analysis_hub'
  | 'explorer'
  | 'numdiff'
  | 'cas_lab'
  | 'theory_sequences'
  | 'theory_epsdelta'
  | 'theory_continuity'
  | 'theory_taylor'
  | 'theory_proofs'
  | 'assessment'
  | 'optimization_hub'
  | 'simulator'
  | 'multivariable3d'
  | 'hessian'
  | 'convergence'
  | 'ml'
  | 'neuralnet'
  | 'experiments'
  | 'reports'
  | 'verification'
  | 'settings'
  | 'roadmap'
  | 'research'
  | 'practical_apps'
  | 'impact'
  | 'presentation'
  | 'readiness';

export interface WorkspaceMeta {
  id: ActiveWorkspaceId;
  label: string;
  shortLabel: string;
  group: WorkspaceGroup;
  description: string;
  keywords: string[];
}

export const WORKSPACE_CATALOG: WorkspaceMeta[] = [
  {
    id: 'overview',
    label: 'Overview',
    shortLabel: 'Overview',
    group: 'Overview',
    description: 'Central GradAI overview, saved experiments summary, and quick launches.',
    keywords: ['home', 'dashboard', 'summary', 'start', 'overview'],
  },
  {
    id: 'analysis_hub',
    label: 'Mathematical Analysis',
    shortLabel: 'Analysis',
    group: 'Mathematical Analysis',
    description: 'MATHEMATICAL ANALYSIS LAB — Explore functions, derivatives, limits, sequences, and proofs.',
    keywords: ['analysis', 'calculus', 'overview', 'real analysis'],
  },
  {
    id: 'explorer',
    label: 'Function Explorer',
    shortLabel: 'Functions',
    group: 'Mathematical Analysis',
    description: 'Plot 1D/2D expressions, symbolic derivatives, tangent lines, and stationary points.',
    keywords: ['function', 'plot', 'tangent', 'stationary', 'derivative'],
  },
  {
    id: 'numdiff',
    label: 'Derivative Laboratory',
    shortLabel: 'Derivatives',
    group: 'Mathematical Analysis',
    description: 'Compare symbolic differentiation against forward, backward, and central finite differences.',
    keywords: ['derivative', 'finite difference', 'cancellation', 'roundoff', 'h'],
  },
  {
    id: 'cas_lab',
    label: 'CAS, Integrals & ODEs',
    shortLabel: 'CAS & ODEs',
    group: 'Mathematical Analysis',
    description: 'Symbolic antiderivatives, Simpson quadrature, L’Hôpital limits, RK4 ODEs, 64-digit BigNumber & n-D linear algebra.',
    keywords: ['integral', 'antiderivative', 'simpson', 'limit', 'lhopital', 'ode', 'rk4', 'bignumber', 'fraction', 'nd', 'linear system'],
  },
  {
    id: 'theory_sequences',
    label: 'Limit & Sequence Lab',
    shortLabel: 'Sequences',
    group: 'Mathematical Analysis',
    description: 'Explore ε–N sequence convergence, Cauchy criteria, boundedness, and monotonicity.',
    keywords: ['limit', 'sequence', 'cauchy', 'monotone', 'epsilon'],
  },
  {
    id: 'theory_epsdelta',
    label: 'Epsilon–Delta Visualizer',
    shortLabel: 'ε–δ Limits',
    group: 'Mathematical Analysis',
    description: 'Interactive ε band and admissible δ neighborhood visualizer with counterexample witness.',
    keywords: ['epsilon', 'delta', 'limit', 'proof', 'discontinuity'],
  },
  {
    id: 'theory_continuity',
    label: 'Continuity & MVT Lab',
    shortLabel: 'Continuity',
    group: 'Mathematical Analysis',
    description: 'Inspect kinks, non-differentiability, and the Lagrange Mean Value Theorem.',
    keywords: ['continuity', 'mvt', 'mean value theorem', 'differentiability', 'abs'],
  },
  {
    id: 'theory_taylor',
    label: 'Taylor Approximation Lab',
    shortLabel: 'Taylor Lab',
    group: 'Mathematical Analysis',
    description: 'Taylor polynomials (k = 1..5) and Lagrange remainder error bounds.',
    keywords: ['taylor', 'polynomial', 'remainder', 'series', 'approximation'],
  },
  {
    id: 'theory_proofs',
    label: 'Proof Laboratory',
    shortLabel: 'Proofs',
    group: 'Mathematical Analysis',
    description: 'Step-by-step MATH 303 proof walkthroughs and reasoning checks.',
    keywords: ['proof', 'theorem', 'cauchy', 'rolle', 'monotone'],
  },
  {
    id: 'assessment',
    label: 'Interactive Assessment',
    shortLabel: 'Quiz',
    group: 'Mathematical Analysis',
    description: '12-question Real Analysis & Optimization diagnostic quiz with hints.',
    keywords: ['quiz', 'assessment', 'test', 'questions'],
  },
  {
    id: 'optimization_hub',
    label: 'Optimization Analytics',
    shortLabel: 'Opt Analytics',
    group: 'Optimization',
    description: 'OPTIMIZATION ANALYTICS CENTER — Compare GD, Momentum, RMSProp, and Adam convergence.',
    keywords: ['optimization', 'dashboard', 'benchmark', 'curves', 'analytics'],
  },
  {
    id: 'simulator',
    label: 'Gradient Descent Simulator',
    shortLabel: 'GD Sim',
    group: 'Optimization',
    description: 'Interactive step-by-step 1D/2D Gradient Descent, Subgradient mode, and event console.',
    keywords: ['gradient descent', 'simulator', 'playback', 'subgradient', 'step'],
  },
  {
    id: 'multivariable3d',
    label: 'Multivariable 3D Lab',
    shortLabel: '3D Lab',
    group: 'Optimization',
    description: '3D surfaces, contour paths, vector fields, and multi-optimizer race.',
    keywords: ['3d', 'surface', 'contour', 'multivariable', 'vector field'],
  },
  {
    id: 'hessian',
    label: 'Hessian & Convexity',
    shortLabel: 'Hessian',
    group: 'Optimization',
    description: 'Hessian eigenvalues, damped Newton root finding, and grid convexity coverage.',
    keywords: ['hessian', 'eigenvalue', 'convexity', 'saddle', 'newton'],
  },
  {
    id: 'convergence',
    label: 'Convergence Analyzer',
    shortLabel: 'Convergence',
    group: 'Optimization',
    description: 'Learning rate stability regimes and empirical tail contraction rates.',
    keywords: ['convergence', 'learning rate', 'alpha', 'oscillation', 'divergence'],
  },
  {
    id: 'ml',
    label: 'Machine Learning',
    shortLabel: 'ML Studio',
    group: 'Machine Learning',
    description: 'MACHINE LEARNING STUDIO — CSV import, regression training from scratch, and evaluation metrics.',
    keywords: ['machine learning', 'regression', 'csv', 'mse', 'r2', 'ridge'],
  },
  {
    id: 'neuralnet',
    label: 'Backprop Neural Net',
    shortLabel: 'Backprop',
    group: 'Machine Learning',
    description: 'Inspect 1→3(tanh)→1 chain-rule gradients, finite-difference check, and optimizer fits.',
    keywords: ['neural network', 'backpropagation', 'tanh', 'chain rule'],
  },
  {
    id: 'experiments',
    label: 'Experiment Workspace',
    shortLabel: 'Experiments',
    group: 'Workspace',
    description: 'EXPERIMENT WORKSPACE — Save, manage, compare, and export mathematical and ML experiments.',
    keywords: ['experiments', 'save', 'compare', 'csv', 'history', 'workspace'],
  },
  {
    id: 'reports',
    label: 'PDF & CSV Reports',
    shortLabel: 'Reports',
    group: 'Workspace',
    description: 'Generate multi-page academic PDF reports and formula-safe CSV logs.',
    keywords: ['pdf', 'report', 'export', 'csv'],
  },
  {
    id: 'verification',
    label: 'Mathematical Verification',
    shortLabel: 'Verify',
    group: 'Workspace',
    description: 'Live 28-test automated verification runner for Real Analysis, CAS, optimization, and ML.',
    keywords: ['tests', 'verification', 'qa', 'audit'],
  },
  {
    id: 'settings',
    label: 'Settings & Preferences',
    shortLabel: 'Settings',
    group: 'Workspace',
    description: 'Theme selector, default solver parameters, and local storage management.',
    keywords: ['settings', 'theme', 'dark', 'light', 'preferences'],
  },
  {
    id: 'roadmap',
    label: 'Architecture Roadmap',
    shortLabel: 'Roadmap',
    group: 'Workspace',
    description: 'Complete 7-stage architecture breakdown and module inventory.',
    keywords: ['roadmap', 'stages', 'architecture'],
  },
  {
    id: 'research',
    label: 'Research & Model Docs',
    shortLabel: 'Research',
    group: 'CDAO 2027',
    description: 'Problem statement, KaTeX model documentation, and 4-dataset reproducible benchmarks.',
    keywords: ['research', 'models', 'benchmarks', 'problem', 'methodology', 'cdao'],
  },
  {
    id: 'practical_apps',
    label: 'Practical Applications',
    shortLabel: 'Applied Lab',
    group: 'CDAO 2027',
    description: 'Interactive applied case studies executing optimization and regression solvers live.',
    keywords: ['practical', 'applications', 'cost', 'housing', 'calibration', 'stability'],
  },
  {
    id: 'impact',
    label: 'Impact & Performance',
    shortLabel: 'Impact',
    group: 'CDAO 2027',
    description: 'Measured vs projected indicators, baselines, targets, and analytical reproducibility check.',
    keywords: ['impact', 'performance', 'baseline', 'target', 'metrics', 'reproducibility'],
  },
  {
    id: 'presentation',
    label: 'CDAO Presentation',
    shortLabel: 'Present',
    group: 'CDAO 2027',
    description: '14-step interactive CDAO 2027 competition walkthrough with live inline simulator.',
    keywords: ['presentation', 'demo', 'pitch', 'slides', 'cdao', 'olympiad'],
  },
  {
    id: 'readiness',
    label: 'Readiness Self-Audit',
    shortLabel: 'Readiness',
    group: 'CDAO 2027',
    description: 'CDAO 2027 6-category rubric self-assessment, checklist, and library attributions.',
    keywords: ['readiness', 'rubric', 'checklist', 'attribution', 'license', 'audit'],
  },
];

export const WORKSPACE_GROUPS: WorkspaceGroup[] = [
  'Overview',
  'Mathematical Analysis',
  'Optimization',
  'Machine Learning',
  'Workspace',
  'CDAO 2027',
];

export const PRIMARY_DASHBOARD_IDS: ActiveWorkspaceId[] = [
  'overview',
  'analysis_hub',
  'optimization_hub',
  'ml',
  'experiments',
];

export function getWorkspaceMeta(id: ActiveWorkspaceId): WorkspaceMeta {
  return WORKSPACE_CATALOG.find((w) => w.id === id) ?? WORKSPACE_CATALOG[0];
}
