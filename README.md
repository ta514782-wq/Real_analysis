# GradAI — Interactive Real Analysis, Numerical Optimization & Machine Learning Laboratory

**Overview:** An independent client-side mathematical research, numerical optimization, and machine learning software workbench built with React 19, TypeScript, Vite, Tailwind CSS, Math.js, Plotly.js, Recharts, KaTeX, and jsPDF.

---

## Scientific Scope

GradAI connects formal Real Analysis concepts—$\varepsilon$–$N$ sequences, Cauchy completeness, $\varepsilon$–$\delta$ limit witnesses, continuity, the Mean Value Theorem, Taylor remainders, and Hessian definiteness—directly with iterative first-order optimization algorithms (Batch GD, Subgradient, Momentum, RMSProp, Adam), 64-digit `BigNumber` computer algebra, and from-scratch regression/backpropagation models. Every chart, table, and verification check in GradAI is computed deterministically in the browser from modular TypeScript engines (`src/core/*`).

---

## System Architecture

```text
+-----------------------------------------------------------------------------+
|                        UI & Workspace Layer (React 19)                      |
|  Overview · Mathematical Analysis · Optimization · ML Studio · Research     |
|  Plotly 3D/Contour/Heatmaps · Recharts Dual/Residual Plots · KaTeX · PDF    |
+--------------------------------------+--------------------------------------+
                                       | calls pure deterministic APIs
                                       v
+-----------------------------------------------------------------------------+
|                   Pure TypeScript Mathematical Core (src/core/)             |
|  validation.ts       AST sandbox whitelist (no eval) & parameter clamping   |
|  mathematics.ts      Symbolic derivatives, damped Newton/LM, Hessian 2x2    |
|  casPrecisionEngine  Integrals, Simpson, L'Hopital limits, RK4, 64-digit    |
|  optimizers.ts       1D/2D Batch GD, Subgradient, Momentum, RMSProp, Adam   |
|  mlEngine.ts         RFC-4180 CSV parser, Ridge/OLS, Logistic & 5-Fold CV   |
|  neuralNetDemo.ts    1->H->1 MLP backprop & finite-difference verifier      |
|  researchEngine.ts   Model docs, 4-dataset benchmarks & notation glossary   |
+--------------------------------------+--------------------------------------+
                                       | persisted & verified via
                                       v
+-----------------------------------------------------------------------------+
|  experimentStorage.ts (localStorage + IndexedDB + .gradai.json)             |
|  reportBuilder.ts (jsPDF + formula-safe CSV) · tests/ (28 live + Vitest)    |
+-----------------------------------------------------------------------------+
```

---

## Workspaces & Capabilities (26 Views across 6 Groups)

1. **Overview (`OverviewDashboardView.tsx`):** Central summary of saved browser experiments, live verification status, and direct module navigation.
2. **Mathematical Analysis (`AnalysisDashboardView.tsx` + 9 specialized labs):** Function Explorer (with synchronized Recharts $f(x)$ & analytical $f'(x)$ charts), Derivative Precision Lab (with 64-digit `BigNumber`), CAS/Integrals/ODEs, $\varepsilon$–$N$ Sequence Lab, $\varepsilon$–$\delta$ Limit Visualizer, Continuity & Mean Value Theorem Explorer, Taylor Polynomials ($k=1..5$), Step-by-Step Proof Lab, and 12-question Assessment.
3. **Optimization Analytics (`OptimizationDashboardView.tsx` + 4 labs):** Multi-optimizer convergence comparison, step-by-step Gradient Descent Simulator (Classical vs Subgradient), 3D Surface + 2D Gradient Magnitude Density Heatmap (`Multivariable3DLabView.tsx`), Hessian & Domain-Coverage Convexity Analyzer, and Convergence Rate Analyzer.
4. **Machine Learning (`MachineLearningLabView.tsx` + `NeuralNetDemoView.tsx`):** RFC-4180 CSV parser, leakage-free train/validation Z-score standardization, Linear/Polynomial Regression across 6 optimizers (`Batch GD`, `SGD`, `Mini-Batch GD`, `Momentum`, `RMSProp`, `Adam`), Recharts Residual & Predicted-vs-Actual scatter charts, Ridge/OLS benchmark, Binary Logistic Regression, 5-Fold CV, and 1-hidden-layer MLP backpropagation with finite-difference checks.
5. **Research & Applications (`ResearchValidationView.tsx`, `ImpactDashboardView.tsx`):** KaTeX mathematical model documentation linked to core TypeScript files, 4-dataset reproducible experimental benchmarks, 4 interactive applied solver workflows, performance & analytical reproducibility comparator, and searchable Notebook Mathematical Notation Glossary.
6. **Workspace (`ExperimentManagerView.tsx`, `ReportGeneratorView.tsx`, `VerificationCenterView.tsx`, `StageRoadmapView.tsx`, `SettingsView.tsx`):** `localStorage` + `IndexedDB` experiment persistence, multi-run trajectory overlay, multi-page academic PDF & formula-safe CSV reports, `.gradai.json` workspace backup/restore, and live 28-check Mathematical Verification Center.

---

## Verification & Testing

- **Browser Live Verification Suite (`VerificationCenterView.tsx`, `src/tests/test_optimizers.ts`):** Executes **28 deterministic mathematical checks** live on demand covering quadratic contraction & divergence, multivariable valleys, Adam vs GD, Rosenbrock curved valleys, non-differentiable $|x|$ kink vs subgradient, cubic/quartic classification, degenerate Hessian $(x^4+y^4)$ conservative guards, partial-domain convexity bounds, ML optimizer variants & Ridge regularization, symbolic L'Hôpital limits, Cauchy tails, Taylor remainder bounds, FTC definite integration & RK4 ODE accuracy, and 64-digit BigNumber cancellation elimination.
- **Automated Regression Suite (`src/tests/gradai.test.ts`):** Runs under `vitest run` verifying mathematical edge cases, notebook Unicode expression normalization (`x² + 2·y²`, `x⁴ − 3x²`), RFC-4180 CSV parsing & formula sanitization, ML metrics, neural net finite-difference gradients ($<10^{-8}$), PDF binary generation, workspace navigation/settings, research benchmarks, and live verification pass rates.

---

## Notebook Mathematical Notation Support

GradAI renders textbook/notebook notation (`f'(x)`, `∇f`, `‖∇f(Xₙ)‖`, `H(x, y)`, `α`, `ε`, `δ`, `λ`, `R²`, `10⁻⁶`, `10⁻¹⁶`) and accepts notebook Unicode syntax (`x²`, `x⁴ − 3·x² + y²`) directly in expression inputs.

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

## Installation & Static Deployment (Vercel)

```bash
npm install
npm run dev         # Local server at http://localhost:3000
npm run typecheck   # tsc --noEmit
npm test            # vitest run
npm run build       # Static bundle in dist/
```

Vercel SPA routing is configured via `vercel.json` (`"/(.*)" -> "/index.html"`), requiring zero backend server or environment secrets.
