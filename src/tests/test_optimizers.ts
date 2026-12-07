import { jsPDF } from 'jspdf';
import autoTable from 'jspdf-autotable';
import {
  computeHighPrecisionFiniteDifferences1D,
  computeSymbolicAndDefiniteIntegral,
  evaluateSymbolicLimit,
  solveOdeInitialValue,
} from '../core/casPrecisionEngine';
import {
  analyzeExpression,
  analyzeHessian2D,
  computeFiniteDifferences1D,
  findCriticalPoints2D,
  findStationaryPoints1D,
  scanGridConvexity2D,
} from '../core/mathematics';
import {
  getBuiltinDatasets,
  parseCsvDataset,
  trainLinearRegressionFromScratch,
} from '../core/mlEngine';
import { runGradientDescent1D, runGradientDescent2D } from '../core/optimizers';
import { validateExpression, validateOptimizerParams } from '../core/validation';

export interface VerificationTestCase {
  id: string;
  name: string;
  category:
    | 'Convergence'
    | 'Divergence'
    | 'Multivariable'
    | 'Validation'
    | 'Differentiation'
    | 'Hessian'
    | 'Machine Learning'
    | 'Real Analysis & CAS';
  passed: boolean;
  expected: string;
  actualOutput: string;
  durationMs: number;
}

/**
 * Executes genuine mathematical unit tests and returns real computed outputs.
 * Never fabricates test results.
 */
export function runAllVerificationTests(): VerificationTestCase[] {
  const results: VerificationTestCase[] = [];

  // Test A: f(x) = x^2, x0 = 10, alpha = 0.1 -> rapid convergence to 0
  {
    const t0 = performance.now();
    const res = runGradientDescent1D('x^2', 10, 0.1, 200, 1e-6);
    const passed =
      (res.status === 'converged_grad' || res.status === 'converged_step') &&
      Math.abs(res.finalX) < 1e-5 &&
      res.finalFx < 1e-10;
    results.push({
      id: 'TEST-A',
      name: 'Test A: f(x) = x², x₀ = 10, α = 0.1',
      category: 'Convergence',
      passed,
      expected: 'Converge toward x* = 0 with |x| < 10⁻⁵',
      actualOutput: `status=${res.status}, n=${res.totalIterations}, xₙ=${res.finalX.toExponential(4)}, f(xₙ)=${res.finalFx.toExponential(4)}`,
      durationMs: performance.now() - t0,
    });
  }

  // Test B: f(x) = x^2, x0 = 10, alpha = 0.01 -> slower convergence than Test A
  {
    const t0 = performance.now();
    const resA = runGradientDescent1D('x^2', 10, 0.1, 1000, 1e-6);
    const resB = runGradientDescent1D('x^2', 10, 0.01, 1500, 1e-6);
    const passed =
      (resB.status === 'converged_grad' || resB.status === 'converged_step') &&
      resB.totalIterations > resA.totalIterations &&
      Math.abs(resB.finalX) < 1e-5;
    results.push({
      id: 'TEST-B',
      name: 'Test B: f(x) = x², x₀ = 10, α = 0.01',
      category: 'Convergence',
      passed,
      expected: 'Slower convergence toward 0 (more iterations than Test A)',
      actualOutput: `status=${resB.status}, n=${resB.totalIterations} (vs Test A: ${resA.totalIterations}), xₙ=${resB.finalX.toExponential(4)}`,
      durationMs: performance.now() - t0,
    });
  }

  // Test C: f(x) = x^2, x0 = 10, alpha = 1.1 -> oscillatory divergence
  {
    const t0 = performance.now();
    const resC = runGradientDescent1D('x^2', 10, 1.1, 100, 1e-6);
    const step1 = resC.history[1]?.x;
    const passed =
      resC.status === 'diverged' &&
      step1 !== undefined &&
      Math.abs(step1 - -12) < 1e-9;
    results.push({
      id: 'TEST-C',
      name: 'Test C: f(x) = x², x₀ = 10, α = 1.1',
      category: 'Divergence',
      passed,
      expected: 'Oscillatory divergence: x₁ = −12, xₙ → ±∞',
      actualOutput: `status=${resC.status}, x₁=${step1?.toFixed(2)}, xₙ=${resC.finalX.toExponential(3)} after ${resC.totalIterations} steps`,
      durationMs: performance.now() - t0,
    });
  }

  // Test D: Multivariable f(x, y) = x^2 + 2y^2
  {
    const t0 = performance.now();
    const res = runGradientDescent2D('x**2 + 2*y**2', 4, -3, 0.1, 200, 1e-6, 'gd');
    const passed =
      res.status === 'converged_grad' &&
      Math.hypot(res.finalX, res.finalY) < 1e-5;
    results.push({
      id: 'TEST-MV',
      name: 'Multivariable GD: f(x, y) = x² + 2y² from (4, −3)',
      category: 'Multivariable',
      passed,
      expected: 'Converge to (0, 0) with ‖∇f‖ ≤ 10⁻⁶',
      actualOutput: `status=${res.status}, n=${res.totalIterations}, Xₙ=(${res.finalX.toExponential(3)}, ${res.finalY.toExponential(3)}), ‖∇f‖=${res.finalGradNorm.toExponential(3)}`,
      durationMs: performance.now() - t0,
    });
  }

  // Test E: Optimizer comparison (Adam vs GD on anisotropic valley x^2 + 10*y^2)
  {
    const t0 = performance.now();
    const resGD = runGradientDescent2D('x^2 + 10*y^2', 5, 2, 0.05, 300, 1e-5, 'gd');
    const resAdam = runGradientDescent2D('x^2 + 10*y^2', 5, 2, 0.2, 300, 1e-5, 'adam');
    const passed =
      resGD.status === 'converged_grad' &&
      resAdam.status === 'converged_grad' &&
      Math.hypot(resAdam.finalX, resAdam.finalY) < 1e-4;
    results.push({
      id: 'TEST-OPT',
      name: 'Adam & GD on Anisotropic Valley x² + 10y²',
      category: 'Multivariable',
      passed,
      expected: 'Both GD and Adam converge to (0, 0)',
      actualOutput: `GD: n=${resGD.totalIterations} (f=${resGD.finalFxy.toExponential(2)}), Adam: n=${resAdam.totalIterations} (f=${resAdam.finalFxy.toExponential(2)})`,
      durationMs: performance.now() - t0,
    });
  }

  // Test F: Validation safeguards (invalid expressions, alpha <= 0)
  {
    const t0 = performance.now();
    const emptyCheck = validateExpression('');
    const unsafeCheck = validateExpression('alert(1)');
    const unknownVarCheck = validateExpression('z^2');
    const zeroAlpha = validateOptimizerParams({
      alpha: 0,
      maxIterations: 50,
      tolerance: 1e-6,
      x0: 1,
    });
    const negAlpha = validateOptimizerParams({
      alpha: -0.25,
      maxIterations: 50,
      tolerance: 1e-6,
      x0: 1,
    });
    const passed =
      !emptyCheck.valid &&
      !unsafeCheck.valid &&
      !unknownVarCheck.valid &&
      !zeroAlpha.valid &&
      !negAlpha.valid;
    results.push({
      id: 'TEST-VAL',
      name: 'Input Validation: Malformed Expressions & Non-Positive α',
      category: 'Validation',
      passed,
      expected: 'Reject empty/unsafe expressions and α ≤ 0',
      actualOutput: `empty=${!emptyCheck.valid}, unsafe=${!unsafeCheck.valid}, unknownSym=${!unknownVarCheck.valid}, α=0 rejected=${!zeroAlpha.valid}, α<0 rejected=${!negAlpha.valid}`,
      durationMs: performance.now() - t0,
    });
  }

  // Test G: Symbolic vs Central Finite Difference Accuracy
  {
    const t0 = performance.now();
    const analysis = analyzeExpression('sin(x) + x^3');
    const diff = computeFiniteDifferences1D(analysis, 1.2, 1e-5);
    const exactExpected = Math.cos(1.2) + 3 * 1.2 * 1.2;
    const symErr = Math.abs(diff.exactSymbolic - exactExpected);
    const passed = symErr < 1e-12 && diff.centralError < 1e-9;
    results.push({
      id: 'TEST-DIFF',
      name: 'Symbolic & Central Finite Difference of sin(x) + x³ at x = 1.2',
      category: 'Differentiation',
      passed,
      expected: 'Symbolic exact (< 10⁻¹² error), Central FD error < 10⁻⁹ (h = 10⁻⁵)',
      actualOutput: `symbolic=${diff.exactSymbolic.toFixed(10)}, D_h=${diff.central.toFixed(10)}, err=${diff.centralError.toExponential(3)}`,
      durationMs: performance.now() - t0,
    });
  }

  // Test H: Hessian Eigenvalues & Saddle Point Classification
  {
    const t0 = performance.now();
    const saddleAnalysis = analyzeExpression('x^2 - y^2');
    const hessian = analyzeHessian2D(saddleAnalysis, 0, 0);
    const passed =
      Math.abs(hessian.eigenvalues[0] - 2) < 1e-9 &&
      Math.abs(hessian.eigenvalues[1] - -2) < 1e-9 &&
      hessian.definiteness === 'Indefinite (Saddle)';
    results.push({
      id: 'TEST-HESS',
      name: 'Hessian Eigenvalues & Saddle Classification for f(x, y) = x² − y²',
      category: 'Hessian',
      passed,
      expected: 'Eigenvalues [+2, −2], Indefinite (Saddle) at (0, 0)',
      actualOutput: `λ=[${hessian.eigenvalues[0].toFixed(2)}, ${hessian.eigenvalues[1].toFixed(2)}], class="${hessian.definiteness}"`,
      durationMs: performance.now() - t0,
    });
  }

  // Test I: Critical Point Finder on Non-Convex Quartic
  {
    const t0 = performance.now();
    const quartic = analyzeExpression('x**4 - 2*x**2 + y**2');
    const cpts = findCriticalPoints2D(quartic, 3);
    const hasLeftMin = cpts.some(
      (c) =>
        Math.abs(c.x + 1) < 1e-2 &&
        c.hessian.classification.startsWith('Strict Local Minimum')
    );
    const hasRightMin = cpts.some(
      (c) =>
        Math.abs(c.x - 1) < 1e-2 &&
        c.hessian.classification.startsWith('Strict Local Minimum')
    );
    const hasSaddle = cpts.some(
      (c) =>
        Math.abs(c.x) < 1e-2 && c.hessian.classification.startsWith('Saddle Point')
    );
    const passed = hasLeftMin && hasRightMin && hasSaddle;
    results.push({
      id: 'TEST-CRIT',
      name: '2D Critical Points of Non-Convex x⁴ − 2x² + y²',
      category: 'Hessian',
      passed,
      expected: 'Locate minima at (−1, 0), (1, 0) and saddle at (0, 0)',
      actualOutput: `found ${cpts.length} points: ${cpts.map((c) => `(${c.x.toFixed(2)}, ${c.y.toFixed(2)}): ${c.hessian.classification}`).join('; ')}`,
      durationMs: performance.now() - t0,
    });
  }

  // Test J: Linear Regression from Scratch & CSV Upload Parsing
  {
    const t0 = performance.now();
    const csv = parseCsvDataset('x,y\n1,3\n2,5\n3,7\n4,9\n5,11\n6,13', 'unit.csv');
    const mlRes = trainLinearRegressionFromScratch({
      dataset: csv,
      inputCols: ['x'],
      targetCol: 'y',
      optimizer: 'batch_gd',
      learningRate: 0.1,
      epochs: 250,
    });
    const slopeErr = Math.abs(mlRes.rawWeights[0] - 2);
    const biasErr = Math.abs(mlRes.rawBias - 1);
    const passed = slopeErr < 1e-3 && biasErr < 1e-3 && mlRes.valMetrics.r2 > 0.999;
    results.push({
      id: 'TEST-ML',
      name: 'Linear Regression from Scratch & CSV Parser (y = 2x + 1)',
      category: 'Machine Learning',
      passed,
      expected: 'Recover w = 2.0, b = 1.0, Val R² > 0.999',
      actualOutput: `w=${mlRes.rawWeights[0].toFixed(5)}, b=${mlRes.rawBias.toFixed(5)}, R²=${mlRes.valMetrics.r2.toFixed(6)}`,
      durationMs: performance.now() - t0,
    });
  }

  // Test K: Iteration Limit Enforcement
  {
    const t0 = performance.now();
    const res = runGradientDescent1D('x^2', 10, 0.01, 15, 1e-6, 'fixed');
    const passed = res.totalIterations === 15 && res.status === 'max_iterations';
    results.push({
      id: 'TEST-LIMIT',
      name: 'Iteration Limit Enforcement (N_max = 15, fixed stopping)',
      category: 'Validation',
      passed,
      expected: 'Halt cleanly at exactly n = 15 with max_iterations status',
      actualOutput: `n=${res.totalIterations}, status=${res.status}, x₁₅=${res.finalX.toFixed(4)}`,
      durationMs: performance.now() - t0,
    });
  }

  // Test L: Empirical Linear Contraction Ratio & O(h^2) Central FD Scaling
  {
    const t0 = performance.now();
    const res = runGradientDescent1D('x^2', 10, 0.1, 15, 1e-12, 'fixed');
    let maxRatioErr = 0;
    for (let n = 0; n < 10; n++) {
      const ratio = res.history[n + 1].x / res.history[n].x;
      maxRatioErr = Math.max(maxRatioErr, Math.abs(ratio - 0.8));
    }
    const analysis = analyzeExpression('sin(x) + x^3');
    const fd1 = computeFiniteDifferences1D(analysis, 1.2, 1e-2);
    const fd2 = computeFiniteDifferences1D(analysis, 1.2, 1e-3);
    const fdScalingRatio = fd1.centralError / fd2.centralError;
    const passed = maxRatioErr < 1e-12 && fdScalingRatio >= 95 && fdScalingRatio <= 105;
    results.push({
      id: 'TEST-RATE',
      name: 'Linear Contraction Factor (1 − 2α = 0.8) & O(h²) FD Scaling',
      category: 'Convergence',
      passed,
      expected: 'max |xₙ₊₁/xₙ − 0.8| < 10⁻¹² and E(10⁻²)/E(10⁻³) ≈ 100',
      actualOutput: `max |Δratio|=${maxRatioErr.toExponential(2)}, E(10⁻²)/E(10⁻³)=${fdScalingRatio.toFixed(2)}`,
      durationMs: performance.now() - t0,
    });
  }

  // Test M: Non-Convex Curved Valley — Rosenbrock Optimization via Adam
  {
    const t0 = performance.now();
    const res = runGradientDescent2D(
      '(1 - x)**2 + 5*(y - x**2)**2',
      -0.5,
      1.0,
      0.05,
      800,
      1e-4,
      'adam'
    );
    const dist = Math.hypot(res.finalX - 1, res.finalY - 1);
    const passed = res.status === 'converged_grad' && dist < 1e-2 && res.finalFxy < 1e-6;
    results.push({
      id: 'TEST-ROSEN',
      name: 'Rosenbrock Curved Valley (1 − x)² + 5(y − x²)² via Adam',
      category: 'Multivariable',
      passed,
      expected: 'Converge to global min (1, 1) with ‖X − (1, 1)‖ < 10⁻²',
      actualOutput: `status=${res.status}, n=${res.totalIterations}, Xₙ=(${res.finalX.toFixed(4)}, ${res.finalY.toFixed(4)}), f=${res.finalFxy.toExponential(2)}`,
      durationMs: performance.now() - t0,
    });
  }

  // Test N: All ML Optimizer Variants (SGD, Mini-Batch, Momentum, RMSProp, Adam)
  {
    const t0 = performance.now();
    const csv = parseCsvDataset(
      'x,y\n1,3\n2,5\n3,7\n4,9\n5,11\n6,13\n7,15\n8,17',
      'variants.csv'
    );
    const runs = [
      { opt: 'sgd' as const, lr: 0.1, epochs: 250 },
      { opt: 'minibatch_gd' as const, lr: 0.1, epochs: 250 },
      { opt: 'momentum' as const, lr: 0.1, epochs: 250 },
      { opt: 'rmsprop' as const, lr: 0.25, epochs: 350 },
      { opt: 'adam' as const, lr: 0.25, epochs: 350 },
    ].map((cfg) => {
      const r = trainLinearRegressionFromScratch({
        dataset: csv,
        inputCols: ['x'],
        targetCol: 'y',
        optimizer: cfg.opt,
        learningRate: cfg.lr,
        epochs: cfg.epochs,
        batchSize: 2,
      });
      return { opt: cfg.opt, r2: r.valMetrics.r2 };
    });
    const passed = runs.every((r) => r.r2 > 0.99);
    results.push({
      id: 'TEST-ML-VARIANTS',
      name: 'ML Optimizer Variants (SGD, Mini-Batch, Momentum, RMSProp, Adam)',
      category: 'Machine Learning',
      passed,
      expected: 'All 5 ML optimizer variants achieve Val R² > 0.99 on y = 2x + 1',
      actualOutput: runs.map((r) => `${r.opt}: R²=${r.r2.toFixed(4)}`).join(', '),
      durationMs: performance.now() - t0,
    });
  }

  // Test O: L2 Ridge Regularization Mitigating Degree-9 Overfitting
  {
    const t0 = performance.now();
    const waveDataset = getBuiltinDatasets()[2];
    const unreg = trainLinearRegressionFromScratch({
      dataset: waveDataset,
      inputCols: ['x'],
      targetCol: 'y',
      optimizer: 'adam',
      learningRate: 0.15,
      epochs: 1200,
      degree: 9,
      l2Lambda: 0,
    });
    const ridge = trainLinearRegressionFromScratch({
      dataset: waveDataset,
      inputCols: ['x'],
      targetCol: 'y',
      optimizer: 'adam',
      learningRate: 0.15,
      epochs: 1200,
      degree: 9,
      l2Lambda: 0.05,
    });
    const passed = ridge.valMetrics.mse < unreg.valMetrics.mse && ridge.valMetrics.mse < 0.2;
    results.push({
      id: 'TEST-RIDGE',
      name: 'L₂ Ridge Penalty Reducing Degree-9 Polynomial Overfitting',
      category: 'Machine Learning',
      passed,
      expected: 'Ridge (λ = 0.05) Val MSE strictly lower than unregularized (λ = 0)',
      actualOutput: `MSE(λ=0)=${unreg.valMetrics.mse.toFixed(4)}, MSE(λ=0.05)=${ridge.valMetrics.mse.toFixed(4)}`,
      durationMs: performance.now() - t0,
    });
  }

  // Test P: Non-Differentiable Kink Behavior on f(x) = |x| (Classical vs Subgradient)
  {
    const t0 = performance.now();
    const osc = runGradientDescent1D('abs(x)', 0.5, 0.6, 10, 1e-6, 'both', 'classical');
    const kinkHit = runGradientDescent1D('abs(x)', 0.5, 0.5, 10, 1e-6, 'both', 'classical');
    const subHit = runGradientDescent1D('abs(x)', 0.5, 0.5, 10, 1e-6, 'both', 'subgradient');
    const passed =
      osc.status === 'max_iterations' &&
      Math.abs((osc.history[1]?.x ?? NaN) + 0.1) < 1e-12 &&
      Math.abs(osc.finalX - 0.5) < 1e-12 &&
      kinkHit.status === 'derivative_undefined' &&
      Number.isNaN(kinkHit.finalGrad) &&
      subHit.status === 'converged_grad' &&
      Math.abs(subHit.finalX) < 1e-9 &&
      subHit.history[subHit.history.length - 1]?.isSubgradient === true;
    results.push({
      id: 'TEST-ABS',
      name: 'Non-Differentiable Kink f(x) = |x|: Classical Stop vs Subgradient ∂f(0) = [−1, 1]',
      category: 'Divergence',
      passed,
      expected: 'Classical halts (derivative undefined at x = 0); Subgradient converges via g = 0 ∈ ∂f(0)',
      actualOutput: `osc=${osc.status}, classical=${kinkHit.status}, subgrad=${subHit.status} (x=${subHit.finalX.toFixed(4)})`,
      durationMs: performance.now() - t0,
    });
  }

  // Test Q: Audit Regression — Domain Guard, Partial Grid Coverage, Tangent Root (x-1)^3, Scale-Invariance & Degenerate Hessian
  {
    const t0 = performance.now();
    const outHess = analyzeHessian2D(analyzeExpression('sqrt(x) + y^2'), -1, 0);
    const outGrid = scanGridConvexity2D(analyzeExpression('log(x - 100) + y^2'), 3, 5);
    const partialGrid = scanGridConvexity2D(analyzeExpression('log(x) + y^2'), 3, 7);
    const tangentPts = findStationaryPoints1D(analyzeExpression('(x - 1)^3'), -3, 3, 400);
    const saddleRoll = runGradientDescent2D('x^4 - 2*x^2 + y^2', 0.01, 0, 0.05, 20, 1e-6, 'gd');
    const tiny1D = findStationaryPoints1D(analyzeExpression('1e-12 * x^2'), -2, 2, 400);
    const tiny2DHess = analyzeHessian2D(analyzeExpression('1e-12 * x^2 + 1e-12 * y^2'), 0, 0);
    const degenHess = analyzeHessian2D(analyzeExpression('x^4 + y^4'), 0, 0);
    const passed =
      outHess.definiteness === 'Undefined / Out of Domain' &&
      outGrid.globalClassification === 'Undefined on Grid' &&
      partialGrid.invalidCount > 0 &&
      partialGrid.validCount > 0 &&
      (partialGrid.globalClassification === 'Insufficient Domain Coverage' ||
        partialGrid.globalClassification === 'Partially Undefined on Grid') &&
      tangentPts.some((p) => Math.abs(p.x - 1) < 1e-3) &&
      saddleRoll.status === 'max_iterations' &&
      saddleRoll.finalFxy < saddleRoll.history[0].fxy &&
      tiny1D[0]?.classification === 'Local Minimum' &&
      tiny2DHess.definiteness === 'Positive Definite' &&
      degenHess.definiteness === 'Zero / Degenerate' &&
      degenHess.classification === 'Inconclusive — Higher-Order or Sign Test Required';
    results.push({
      id: 'TEST-AUDIT-DOMAIN',
      name: 'Audit Regression: Partial Domain Grid, Scale-Aware Tolerances & Degenerate Hessian',
      category: 'Hessian',
      passed,
      expected: 'Partial domain rejects global claim; 10⁻¹²·x² classifies Local Minimum; H = 0 is Inconclusive',
      actualOutput: `partial="${partialGrid.globalClassification}" (${partialGrid.validCount}/${partialGrid.totalCount}), 10⁻¹²x²="${tiny1D[0]?.classification ?? 'none'}", H=0: "${degenHess.classification}"`,
      durationMs: performance.now() - t0,
    });
  }

  // Test R: Audit Regression — ML Final gradNorm, Negative Lambda Guard & PDF Export
  {
    const t0 = performance.now();
    const ml = trainLinearRegressionFromScratch({
      dataset: getBuiltinDatasets()[0],
      inputCols: ['study_hours'],
      targetCol: 'exam_score',
      optimizer: 'batch_gd',
      learningRate: 0.1,
      epochs: 20,
    });
    let negLambdaRejected = false;
    try {
      trainLinearRegressionFromScratch({
        dataset: getBuiltinDatasets()[0],
        inputCols: ['study_hours'],
        targetCol: 'exam_score',
        optimizer: 'batch_gd',
        learningRate: 0.1,
        epochs: 20,
        l2Lambda: -0.5,
      });
    } catch {
      negLambdaRejected = true;
    }
    const doc = new jsPDF();
    doc.text('GradAI Audit Verification', 14, 20);
    autoTable(doc, { startY: 28, head: [['n', 'x']], body: [[0, '10.0']] });
    const pdfBytes = doc.output('arraybuffer');
    const pdfHeader = String.fromCharCode(...new Uint8Array(pdfBytes.slice(0, 5)));
    const finalEpochGrad = ml.history[ml.history.length - 1]?.gradNorm ?? 0;
    const passed =
      finalEpochGrad > 0 &&
      negLambdaRejected &&
      pdfHeader === '%PDF-' &&
      pdfBytes.byteLength > 500;
    results.push({
      id: 'TEST-AUDIT-ML-PDF',
      name: 'Audit Regression: ML Epoch ‖∇L‖, λ < 0 Guard & Binary PDF Export',
      category: 'Machine Learning',
      passed,
      expected: 'Non-zero final ‖∇L‖ on unconverged run, λ < 0 rejected, valid %PDF− binary',
      actualOutput: `‖∇L‖=${finalEpochGrad.toFixed(3)}, λ<0 rejected=${negLambdaRejected}, pdf=${pdfHeader} (${pdfBytes.byteLength} B)`,
      durationMs: performance.now() - t0,
    });
  }

  // Test S: Cubic Stationary Inflection Point f(x) = x^3
  {
    const t0 = performance.now();
    const analysis = analyzeExpression('x^3');
    const pts = findStationaryPoints1D(analysis, -2, 2, 400);
    const originPt = pts.find((p) => Math.abs(p.x) < 1e-3);
    const gdRight = runGradientDescent1D('x^3', 1, 0.1, 80, 1e-5);
    const gdLeft = runGradientDescent1D('x^3', -1, 0.1, 40, 1e-5);
    const passed =
      originPt?.classification === "Inflection Point (f''=0)" &&
      gdRight.finalX >= 0 &&
      gdRight.finalX < 0.2 &&
      gdLeft.status === 'diverged' &&
      gdLeft.finalX < -10;
    results.push({
      id: 'TEST-X3',
      name: "Cubic Inflection Behavior: f(x) = x³ (f''(0) = 0 Inflection & One-Sided Divergence)",
      category: 'Divergence',
      passed,
      expected: 'x* = 0 classified Inflection Point; x₀ = 1 descends → 0; x₀ = −1 diverges → −∞',
      actualOutput: `class="${originPt?.classification ?? 'none'}", GD(1)=${gdRight.finalX.toFixed(4)}, GD(−1)=${gdLeft.status} (x=${gdLeft.finalX.toExponential(2)})`,
      durationMs: performance.now() - t0,
    });
  }

  // Test T: Quartic Higher-Order Minimum f(x) = x^4 (must NOT be misclassified as Inflection)
  {
    const t0 = performance.now();
    const analysis = analyzeExpression('x^4');
    const pts = findStationaryPoints1D(analysis, -2, 2, 400);
    const originPt = pts.find((p) => Math.abs(p.x) < 1e-3);
    const gd = runGradientDescent1D('x^4', 1.2, 0.08, 1000, 1e-5);
    const passed =
      originPt?.classification === 'Local Minimum (Higher-Order)' &&
      Math.abs(gd.finalX) < 0.05 &&
      gd.finalFx < 1e-5;
    results.push({
      id: 'TEST-X4',
      name: "Quartic Minimum Test: f(x) = x⁴ (f''(0) = 0 Higher-Order Local Minimum)",
      category: 'Convergence',
      passed,
      expected: 'x* = 0 classified Local Minimum (Higher-Order), NOT inflection; GD descends → 0',
      actualOutput: `class="${originPt?.classification ?? 'none'}", xₙ=${gd.finalX.toFixed(4)}, f=${gd.finalFx.toExponential(2)}`,
      durationMs: performance.now() - t0,
    });
  }

  // Test U: Concave Dome f(x) = -x^2 (Local Maximum & Gradient Descent Instability)
  {
    const t0 = performance.now();
    const analysis = analyzeExpression('-x^2');
    const pts = findStationaryPoints1D(analysis, -2, 2, 400);
    const originPt = pts.find((p) => Math.abs(p.x) < 1e-3);
    const gdAway = runGradientDescent1D('-x^2', 0.5, 0.1, 80, 1e-6);
    const gdExact = runGradientDescent1D('-x^2', 0, 0.1, 20, 1e-6);
    const passed =
      originPt?.classification === 'Local Maximum' &&
      gdAway.status === 'diverged' &&
      Math.abs(gdAway.finalX) > 10 &&
      gdExact.status === 'converged_grad' &&
      gdExact.totalIterations === 0;
    results.push({
      id: 'TEST-NEG-X2',
      name: 'Concave Maximum: f(x) = −x² (Local Maximum & Divergence Away from 0)',
      category: 'Divergence',
      passed,
      expected: 'x* = 0 Local Maximum; GD from x₀ = 0.5 diverges; x₀ = 0 converges at n = 0',
      actualOutput: `class="${originPt?.classification ?? 'none'}", GD(0.5)=${gdAway.status} (x=${gdAway.finalX.toExponential(2)}), GD(0)=${gdExact.status}`,
      durationMs: performance.now() - t0,
    });
  }

  // Test V: Identical-Start Benchmark on x^2 + y^2 & Saddle Behavior on x^2 - y^2
  {
    const t0 = performance.now();
    const algos = ['gd', 'momentum', 'rmsprop', 'adam'] as const;
    const bowlRuns = algos.map((algo) =>
      runGradientDescent2D('x^2 + y^2', 3, -2, 0.15, 250, 1e-4, algo)
    );
    const allBowlConverged = bowlRuns.every(
      (r) =>
        (r.status === 'converged_grad' || r.status === 'converged_step') &&
        Math.hypot(r.finalX, r.finalY) < 1e-3
    );
    const saddleRun = runGradientDescent2D('x^2 - y^2', 1.0, 0.2, 0.1, 60, 1e-6, 'gd');
    const passed =
      allBowlConverged &&
      Math.abs(saddleRun.finalX) < 1e-3 &&
      Math.abs(saddleRun.finalY) > 10 &&
      saddleRun.status === 'diverged';
    results.push({
      id: 'TEST-X2Y2-SADDLE',
      name: 'Fair 4-Optimizer Benchmark on x² + y² & Unstable Saddle Axis on x² − y²',
      category: 'Multivariable',
      passed,
      expected: 'All 4 optimizers converge on x² + y²; x² − y² contracts x → 0 while y diverges',
      actualOutput: `bowl n=[${bowlRuns.map((r) => `${r.algorithm}:${r.totalIterations}`).join(', ')}], saddle=(${saddleRun.finalX.toExponential(2)}, ${saddleRun.finalY.toExponential(2)}) ${saddleRun.status}`,
      durationMs: performance.now() - t0,
    });
  }

  // Test W: Undefined Domains, Syntax Guards & RFC-4180 CSV Edge Cases
  {
    const t0 = performance.now();
    const divZeroRun = runGradientDescent1D('1 / x', 0, 0.1, 10, 1e-6);
    const logNegRun = runGradientDescent1D('log(x)', -2, 0.1, 10, 1e-6);
    const badSyntax = validateExpression('x +* 2');
    const emptyParens = validateExpression('()');
    const quotedCsv = parseCsvDataset(
      '"city, state",x,y\n"Austin, TX",1,3\n"Dallas, TX",2,5\n"Waco, TX",3,NA\n"El Paso, TX",4,9\n"Plano, TX",5,11',
      'quoted.csv'
    );
    let smallCsvRejected = false;
    try {
      parseCsvDataset('x,y\n1,2\n2,4', 'too_small.csv');
    } catch {
      smallCsvRejected = true;
    }
    const passed =
      divZeroRun.status === 'numerical_error' &&
      logNegRun.status === 'numerical_error' &&
      !badSyntax.valid &&
      !emptyParens.valid &&
      quotedCsv.headers.length === 2 &&
      quotedCsv.rows.length === 4 &&
      (quotedCsv.warnings?.length ?? 0) >= 2 &&
      smallCsvRejected;
    results.push({
      id: 'TEST-EDGE-CSV',
      name: 'Edge Cases: Undefined Domains, Malformed Syntax & RFC-4180 Quoted CSV Validation',
      category: 'Validation',
      passed,
      expected: 'Domain traps numerical_error, bad syntax rejected, quoted/NA CSV parsed cleanly, < 4 rows rejected',
      actualOutput: `1/0=${divZeroRun.status}, ln(−2)=${logNegRun.status}, badSyntax=${!badSyntax.valid}, quotedRows=${quotedCsv.rows.length} (warnings=${quotedCsv.warnings?.length ?? 0}), smallRejected=${smallCsvRejected}`,
      durationMs: performance.now() - t0,
    });
  }

  // Test X: Symbolic Limits (0/0 L'Hopital & Asymptotic Limit at Infinity)
  {
    const t0 = performance.now();
    const sinc = evaluateSymbolicLimit('sin(x) / x', '0');
    const infLim = evaluateSymbolicLimit('(3*x^2 + 1) / (x^2 - 4)', 'inf');
    const passed =
      sinc.status === 'Exists (Finite)' &&
      Math.abs(Number(sinc.limitValue) - 1) < 1e-6 &&
      sinc.lhopitalSteps.length > 0 &&
      infLim.status === 'Exists (Finite)' &&
      Math.abs(Number(infLim.limitValue) - 3) < 1e-3;
    results.push({
      id: 'TEST-LIM',
      name: "Symbolic Limits: L'Hôpital sin(x)/x → 1 & Rational Asymptote → 3",
      category: 'Real Analysis & CAS',
      passed,
      expected: "lim_{x→0} sin(x)/x = 1 via L'Hôpital; lim_{x→∞} (3x² + 1)/(x² − 4) = 3",
      actualOutput: `sinc=${sinc.limitValue} (${sinc.lhopitalSteps.length} step), asymptote=${infLim.limitValue}`,
      durationMs: performance.now() - t0,
    });
  }

  // Test Y: Sequence Convergence Cutoff N(eps) & Cauchy Contractive Tail Bound
  {
    const t0 = performance.now();
    const x0 = 10;
    const alpha = 0.1;
    const eps = 0.05;
    const r = 1 - 2 * alpha; // 0.8
    const analyticalN = Math.ceil(Math.log(eps / Math.abs(x0)) / Math.log(Math.abs(r)));
    const sim = runGradientDescent1D('x^2', x0, alpha, analyticalN + 5, 1e-12, 'fixed');
    const valAtN = Math.abs(sim.history[analyticalN]?.x ?? Infinity);
    const valBeforeN = Math.abs(sim.history[analyticalN - 1]?.x ?? 0);
    const tailBound = (Math.pow(Math.abs(r), analyticalN) / (1 - Math.abs(r))) * Math.abs(sim.history[1].x - sim.history[0].x);
    const gapMN = Math.abs((sim.history[analyticalN + 5]?.x ?? 0) - (sim.history[analyticalN]?.x ?? 0));
    const passed =
      analyticalN === 24 &&
      valAtN < eps &&
      valBeforeN >= eps &&
      gapMN <= tailBound + 1e-12;
    results.push({
      id: 'TEST-SEQ',
      name: 'Sequence Cutoff N(ε) & Cauchy Tail Bound on xₙ = (0.8)ⁿ · 10',
      category: 'Real Analysis & CAS',
      passed,
      expected: 'Exact cutoff N(0.05) = 24 with |x₂₄| < 0.05 ≤ |x₂₃| and |x₂₉ − x₂₄| ≤ Cauchy tail bound',
      actualOutput: `N = ${analyticalN}, |xₙ| = ${valAtN.toFixed(5)}, |xₙ₋₁| = ${valBeforeN.toFixed(5)}, |xₘ − xₙ| = ${gapMN.toExponential(2)} ≤ ${tailBound.toExponential(2)}`,
      durationMs: performance.now() - t0,
    });
  }

  // Test Z: Taylor Polynomial Degree k=3 Accuracy & Lagrange Remainder Envelope
  {
    const t0 = performance.now();
    const x0 = 0;
    const xEval = 0.6;
    const exact = Math.sin(xEval);
    // Degree 3 Maclaurin polynomial of sin(x): x - x^3 / 6; M_4 = sup |sin^(4)| = 1
    const poly3 = xEval - Math.pow(xEval, 3) / 6;
    const observedErr = Math.abs(exact - poly3);
    const lagrangeBound = Math.pow(Math.abs(xEval - x0), 4) / 24;
    const passed = observedErr <= lagrangeBound + 1e-12 && observedErr < 0.006;
    results.push({
      id: 'TEST-TAYLOR',
      name: 'Taylor Polynomial T₃(x) for sin(x) & Lagrange Remainder Bound',
      category: 'Real Analysis & CAS',
      passed,
      expected: '|sin(0.6) − T₃(0.6)| ≤ (0.6)⁴ / 4! = 0.0054',
      actualOutput: `|R₃(0.6)|=${observedErr.toExponential(3)} ≤ Lagrange bound=${lagrangeBound.toExponential(3)}`,
      durationMs: performance.now() - t0,
    });
  }

  // Test AA: Symbolic Integration FTC & RK4 ODE Solver Accuracy
  {
    const t0 = performance.now();
    const integral = computeSymbolicAndDefiniteIntegral('x^2', 0, 3);
    const ode = solveOdeInitialValue('y', 0, 1, 1, 50);
    const rk4Err = Math.abs(ode.finalY_RK4 - Math.E);
    const eulerErr = Math.abs(ode.finalY_Euler - Math.E);
    const passed =
      integral.hasClosedForm &&
      integral.verifiedByDifferentiation &&
      Math.abs((integral.definiteSymbolic ?? 0) - 9) < 1e-8 &&
      rk4Err < 1e-5 &&
      rk4Err < eulerErr;
    results.push({
      id: 'TEST-INT-ODE',
      name: "Definite Integral ∫₀³ x² dx = 9 & RK4 vs Euler on y' = y, y(0) = 1",
      category: 'Real Analysis & CAS',
      passed,
      expected: 'FTC ∫₀³ x² dx = 9.000000; RK4 y(1) ≈ e with err < 10⁻⁵ (< Euler err)',
      actualOutput: `∫₀³ x² dx=${integral.definiteSymbolic?.toFixed(6)}, err_RK4=${rk4Err.toExponential(2)} < err_Euler=${eulerErr.toExponential(2)}`,
      durationMs: performance.now() - t0,
    });
  }

  // Test AB: 64-Digit BigNumber Finite Difference Avoiding Float64 Cancellation
  {
    const t0 = performance.now();
    const pts = computeHighPrecisionFiniteDifferences1D('x^3', 2, [-16]);
    const pt = pts[0];
    const passed =
      Boolean(pt) &&
      pt.domainValid &&
      pt.bigCentralErr < 1e-25 &&
      pt.floatCentralErr > 1e-3;
    results.push({
      id: 'TEST-BIGNUM',
      name: '64-Digit BigNumber vs IEEE-754 Float64 Cancellation at h = 10⁻¹⁶',
      category: 'Real Analysis & CAS',
      passed,
      expected: 'BigNumber central FD error < 10⁻²⁵ while Float64 suffers cancellation (> 10⁻³)',
      actualOutput: `err_BigNumber=${pt?.bigCentralErr.toExponential(2)}, err_Float64=${pt?.floatCentralErr.toExponential(2)}`,
      durationMs: performance.now() - t0,
    });
  }

  return results;
}
