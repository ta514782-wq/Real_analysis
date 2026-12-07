# GradAI — Interactive Real Analysis, Numerical Optimization & Machine Learning Laboratory

**Competition & Academic Context:** CASPAM Digital Artifact Olympiad (CDAO) 2027 · Bahauddin Zakariya University, Multan · MATH 303 – Real Analysis I (BS Mathematics)

---

## Project Abstract

GradAI is a pure client-side mathematical research, numerical optimization, and machine-learning laboratory built with React 19, TypeScript, Vite, Tailwind CSS, Math.js, Plotly.js, Recharts, KaTeX, and jsPDF. It bridges formal Real Analysis definitions—$\varepsilon$–$N$ sequences, Cauchy completeness, interactive $\varepsilon$–$\delta$ limit witnesses, continuity, Mean Value Theorem, Taylor remainders, and Hessian definiteness—directly with first-order optimization algorithms (Batch GD, Subgradient, Momentum, RMSProp, Adam), 64-digit `BigNumber` computer algebra, and from-scratch regression/backpropagation models. Every graph, table, and verification metric in GradAI is computed live from deterministic TypeScript engines (`src/core/*`) with zero fabricated outputs and explicit separation between formal proof, numerical evidence, and projected educational goals.

---

## Problem Statement & Research Motivation

1. **The Pedagogical Gap:** Undergraduate Real Analysis courses teach formal limit, sequence, derivative, and Taylor remainder proofs symbolically, while computational and ML libraries expose solvers as black-box API calls without analytical convergence hypotheses or finite-precision diagnostics.
2. **Concrete Conceptual Failure Modes:** Learners routinely mistake $h = 10^{-16}$ IEEE-754 subtractive cancellation errors for limit failure, conflate zero gradient ($\nabla f = 0$) or inconclusive zero Hessians ($\det H = 0$ on $x^4+y^4$) with global minima, or misdiagnose step-size divergence ($\alpha \ge 2/L$).
3. **GradAI's Solution:** Pair live symbolic & arbitrary-precision engines with interactive proof walkthroughs, non-smooth subgradient trajectories, 3D surface + 2D gradient-norm density heatmaps, 4-dataset reproducible research benchmarks, and from-scratch ML training—accessible offline/client-side across desktop and Android browsers.

---

## System Architecture

```text
+-----------------------------------------------------------------------------+
|                        UI & Dashboard Layer (React 19)                      |
|  Overview · Analysis · Optimization · Machine Learning · Workspace · CDAO   |
|  Plotly 3D/Contour/Heatmaps · Recharts Dual/Residual Plots · KaTeX · PDF    |
+--------------------------------------+--------------------------------------+
                                       | calls pure deterministic APIs
                                       v
+-----------------------------------------------------------------------------+
|                   Pure TypeScript Mathematical Core (src/core/)             |
|  validation.ts      AST sandbox whitelist (no eval) & parameter clamping    |
|  mathematics.ts     Symbolic derivatives, damped Newton/LM, Hessian 2x2     |
|  casPrecisionEngine Integrals, Simpson, L'Hopital limits, RK4, 64-digit CAS |
|  optimizers.ts      1D/2D Batch GD, Subgradient, Momentum, RMSProp, Adam    |
|  mlEngine.ts        RFC-4180 CSV parser, Ridge/OLS, Logistic & 5-Fold CV    |
|  neuralNetDemo.ts   1->H->1 MLP backprop & finite-difference verifier       |
|  cdaoResearchEngine Model docs, 4-dataset benchmarks, impact & audit rubric |
+--------------------------------------+--------------------------------------+
                                       | persisted & verified via
                                       v
+-----------------------------------------------------------------------------+
|  experimentStorage.ts (localStorage + IndexedDB + .gradai.json)             |
|  reportBuilder.ts (jsPDF + formula-safe CSV) · tests/ (28 live + Vitest)    |
+-----------------------------------------------------------------------------+
```

---

## Laboratory Dashboards & Workspaces (28 Views across 6 Groups)

- **Shell, Navigation & UX (`src/App.tsx`, `src/core/navigation.ts`, `src/core/themeContext.tsx`):**
  - Responsive collapsible desktop sidebar (`lg:`) + mobile slide-over drawer (`< 1024px`) with compact sticky top bar, Light/Dark theme toggle, `Ctrl+K`/`Cmd+K` Command Palette, and Help & Syntax Modal.
- **Core Dashboards (`PRIMARY_DASHBOARD_IDS`):**
  1. **Overview (`OverviewDashboardView.tsx`):** Central telemetry from saved experiments and live verification suite plus quick launches.
  2. **Mathematical Analysis Lab (`AnalysisDashboardView.tsx` + 9 specialized labs):** Function Explorer (with synchronized Recharts $f(x)$ & analytical $f'(x)$ grid), Derivative Precision Lab (with 64-digit `BigNumber`), CAS/Integrals/ODEs, $\varepsilon$–$N$ Sequence Lab, $\varepsilon$–$\delta$ Limit Visualizer, Continuity & MVT, Taylor Polynomials ($k=1..5$), Step-by-Step Proof Lab, and 12-question Assessment.
  3. **Optimization Analytics Center (`OptimizationDashboardView.tsx` + 4 labs):** Multi-optimizer convergence comparison, step-by-step Gradient Descent Simulator (Classical vs Subgradient), 3D Surface + 2D Gradient Magnitude Density Heatmap (`Multivariable3DLabView.tsx`), Hessian & Domain-Coverage Convexity Analyzer, and Convergence Rate Analyzer.
  4. **Machine Learning Studio (`MachineLearningLabView.tsx` + `NeuralNetDemoView.tsx`):** RFC-4180 CSV parser, leakage-free train/validation Z-score standardization, Linear/Polynomial Regression across 6 optimizers (`Batch GD`, `SGD`, `Mini-Batch GD`, `Momentum`, `RMSProp`, `Adam`), Recharts Residual & Predicted-vs-Actual scatter charts, Ridge/OLS benchmark, Binary Logistic Regression, 5-Fold CV, and 1-hidden-layer MLP backpropagation with finite-difference checks.
  5. **Experiment Workspace (`ExperimentManagerView.tsx`, `ReportGeneratorView.tsx`, `VerificationCenterView.tsx`, `SettingsView.tsx`, `StageRoadmapView.tsx`):** `localStorage` + `IndexedDB` persistence, multi-run comparisons, multi-page PDF/CSV reports, `.gradai.json` backups, and live Verification Center.
- **CDAO 2027 Competition Suite (`src/core/cdaoResearchEngine.ts` + 4 new modules):**
  - **Research & Model Docs (`ResearchValidationView.tsx`):** Structured Problem Statement, Motivation, Intended Users, Limitations; interactive Mathematical Model Documentation linking KaTeX equations, assumptions, and proof-vs-numeric distinctions to exact `src/core/*` files; and 4-Dataset Reproducible Benchmark Runner with CSV export.
  - **Practical Applications (`ResearchValidationView.tsx`):** 4 live interactive solver cases (Production Cost Minimization, Housing Valuation MSE & Ridge, Ill-Conditioned Parameter Calibration, Step-Size $\alpha$ Safety Threshold).
  - **Impact & Performance (`ImpactDashboardView.tsx`):** Live Measured & Simulated indicators (verification accuracy, BigNumber cancellation gain, valley iteration reduction, ML RMSE/$R^2$, client runtime) cleanly separated from Projected classroom goals, plus a Manual Formula vs Engine Contraction comparator.
  - **CDAO Presentation Mode (`CdaoPresentationView.tsx`):** 14-step guided demonstration deck with keyboard controls, Focus Deck mode, and an embedded real-time optimization race in Step 8.
  - **Readiness Self-Audit (`CdaoReadinessView.tsx`):** 6-category CDAO 2027 self-assessment rubric (honestly highlighting missing external classroom trials), interactive checklist, architecture summary, and verified library attributions.

---

## Testing & Experimental Reports Summary

- **Browser Live Verification Suite (`VerificationCenterView.tsx`, `src/tests/test_optimizers.ts`):** Executes **28 deterministic mathematical checks** live on demand covering Test A/B/C ($x^2$ contraction & divergence), Multivariable valleys, Adam vs GD, Rosenbrock curved valley, non-differentiable $|x|$ kink vs subgradient, cubic $x^3$ vs quartic $x^4$ classification, degenerate Hessian $(x^4+y^4)$ conservative labeling, partial domain convexity guards, ML optimizer variants & Ridge regularization, symbolic L'Hôpital limits, geometric sequence cutoffs $N(\varepsilon)=24$ & Cauchy tails, Taylor remainder bounds, FTC definite integration & RK4 ODE accuracy, and 64-digit BigNumber cancellation elimination.
- **Automated Regression Suite (`src/tests/gradai.test.ts`):** Runs under `vitest run` verifying mathematical edge cases, notebook Unicode expression normalization (`x² + 2·y²`, `x⁴ − 3x²`), RFC-4180 CSV security & formula sanitization, ML metrics, neural net finite-difference gradients ($<10^{-8}$), PDF binary generation, workspace navigation/settings, CDAO benchmark/practical/impact/readiness engines, and live verification pass rates.

---

## Notebook Mathematical Notation Summary

GradAI renders textbook/notebook notation across dashboards (`f'(x)`, `∇f`, `‖∇f(Xₙ)‖`, `H(x, y)`, `α`, `ε`, `δ`, `λ`, `R²`, `10⁻⁶`, `10⁻¹⁶`) and accepts notebook Unicode syntax (`x²`, `x⁴ − 3·x² + y²`) directly in expression inputs (documented interactively in **Research & Model Docs → 05. Notebook Notation**):

| Domain | Notebook Notation | Meaning |
| :--- | :--- | :--- |
| **Real Analysis & Limits** | $\lim_{x\to a} f(x) = L$, $\forall \varepsilon > 0\,\exists\delta > 0$, $(x_n)$, $N(\varepsilon)$, $\|x_m - x_n\| < \varepsilon$ | Functional limits, $\varepsilon$–$\delta$ neighborhoods, sequences, Cauchy tails, MVT |
| **Derivatives & Calculus** | $f'(x), f^{(m)}(x_0), T_k(x), R_k(x), D_h^+f, D_h^cf, \varepsilon_{\text{mach}} \approx 10^{-16}, \int_a^b f(x)\,dx$ | Higher derivatives, Taylor remainders, finite differences, FTC & RK4 ODEs |
| **Multivariable & Hessian** | $\nabla f(X), \|\nabla f\|_2, H(x, y), \lambda_{1,2}, \det(H), \operatorname{tr}(H), \kappa(H), \partial f(x)$ | Gradients, 2×2 spectral eigenvalues, condition number, subdifferentials |
| **Numerical Optimization** | $X_{n+1} = X_n - \alpha\nabla f(X_n), 0 < \alpha < 2/L, m_t, v_t, \beta_1, \beta_2$ | Gradient Descent, Descent Lemma stability, Momentum, RMSProp & Adam |
| **Machine Learning & MLP** | $\hat{y} = w^T z + b, J(w,b), \lambda\|w\|_2^2, \text{MAE}, \text{MSE}, \text{RMSE}, R^2, \sigma(z), \mathcal{L}_{\text{BCE}}$ | Regularized ERM regression, training Z-scores, logistic loss & backprop |

---

## Verified Library Attributions & Licenses (from `package.json`)

| Library | Version | License | Purpose |
| :--- | :--- | :--- | :--- |
| `react` / `react-dom` | `^19.0.1` | MIT | Component UI & reactive client state |
| `typescript` | `^7.0.2` | Apache-2.0 | Strict static typing across engines & views |
| `vite` | `^8.3.0` | MIT | Static production bundler (`dist/`) |
| `tailwindcss` / `@tailwindcss/vite` | `^4.3.3` | MIT | Responsive dual Light/Dark utility styling |
| `mathjs` | `^15.3.0` | Apache-2.0 | Safe AST parsing, symbolic differentiation, 64-digit `BigNumber`, `Fraction` |
| `plotly.js-dist-min` | `^4.3.0` | MIT | Interactive 3D surfaces, contour paths & 2D gradient density heatmaps |
| `recharts` | `^3.11.1` | MIT | Synchronized $f(x)/f'(x)$ charts, residual scatter plots & benchmark bars |
| `katex` | `^0.19.1` | MIT | Client-side mathematical formula rendering |
| `jspdf` / `jspdf-autotable` | `^4.2.1` / `^5.0.9` | MIT | Multi-page academic PDF report generation |
| `lucide-react` | `^0.546.0` | ISC | Clean vector UI icons |
| `vitest` | `^5.1.2` | MIT | Automated test suite runner |

---

## Installation, Verification & Static Deployment (Vercel)

```bash
npm install
npm run dev         # Local server at http://localhost:3000
npm run typecheck   # tsc --noEmit
npm test            # vitest run
npm run build       # Static bundle in dist/
```

Vercel compatibility is provided out of the box via Vite root config and `vercel.json` SPA rewrites (`"/(.*)" -> "/index.html"`), requiring zero backend server or environment secrets.

---

## Known Limitations & Future Work

- **Limitations:** Finite grid checks ($\varepsilon$–$\delta$, 2D convexity) produce numerical evidence and counterexamples rather than universal analytic theorem proofs; standard trajectories use IEEE-754 `number` precision (64-digit `BigNumber` is available in the Derivative & CAS laboratories); external classroom adoption studies are not fabricated and remain pending real student pilot trials.
- **Future Work:** Conduct structured classroom usability trials with BZU MATH 303 cohorts, add quasi-Newton L-BFGS / Conjugate Gradient solvers, extend multi-class softmax classification visualizations, and bundle offline PWA service-worker support.

## References & Acknowledgements

- Course curriculum & theoretical scope inspired by **MATH 303 — Real Analysis I**, Department of Mathematics / CASPAM, Bahauddin Zakariya University (BZU), Multan, Pakistan.
- Standard optimization formulations from Nocedal & Wright (*Numerical Optimization*), Bartle & Sherbert (*Introduction to Real Analysis*), and Boyd & Vandenberghe (*Convex Optimization*).
