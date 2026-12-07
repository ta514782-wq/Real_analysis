import { describe, expect, it } from 'vitest';
import {
  analyzeExpression,
  analyzeHessian2D,
  buildMultivariableSurfaceAndGradGrid,
  computeFiniteDifferences1D,
  findCriticalPoints2DDetailed,
  findStationaryPoints1D,
  scanGridConvexity2D,
} from '../core/mathematics';
import {
  getBuiltinDatasets,
  parseCsvDataset,
  parseCsvDatasetDetailed,
  runKFoldCrossValidation,
  trainLinearRegressionFromScratch,
  trainLogisticRegressionFromScratch,
} from '../core/mlEngine';
import { runGradientDescent1D, runGradientDescent2D } from '../core/optimizers';
import {
  SavedExperiment,
  buildExperimentsCsv,
  parseStoredExperiments,
  parseWorkspaceBackup,
  sanitizeCsvTextCell,
  serializeWorkspaceBackup,
} from '../core/experimentStorage';
import {
  NEURAL_DATASET_PRESETS,
  TINY_NONLINEAR_DATASET,
  createDeterministicInitialParams,
  trainNeuralNetDemo,
  verifyBackpropWithFiniteDifference,
} from '../core/neuralNetDemo';
import {
  analyzeMultivariableND,
  computeHighPrecisionFiniteDifferences1D,
  computeSymbolicAndDefiniteIntegral,
  evaluateArbitraryPrecision,
  evaluateSymbolicLimit,
  solveLinearSystemExact,
  solveOdeInitialValue,
} from '../core/casPrecisionEngine';
import { buildSimulationTraceEvents, formatTraceScalar } from '../components/MathTraceConsole';
import { buildRechartsDerivativeSeries } from '../components/FunctionDerivativeRechartsCard';
import { buildResidualRechartsData } from '../components/ResidualRechartsCard';
import { buildIterationHistoryCsv, buildOptimizationReportPdf } from '../core/reportBuilder';
import {
  PRIMARY_DASHBOARD_IDS,
  WORKSPACE_CATALOG,
  WORKSPACE_GROUPS,
  getWorkspaceMeta,
  type ActiveWorkspaceId,
} from '../core/navigation';
import {
  DEFAULT_GRADAI_SETTINGS,
  SETTINGS_STORAGE_KEY,
  loadGradAISettings,
  saveGradAISettings,
} from '../core/appSettings';
import {
  MATH_MODEL_DOCS,
  NOTEBOOK_NOTATION_GLOSSARY,
  PRACTICAL_APP_SPECS,
  VERIFIED_LIBRARY_ATTRIBUTIONS,
  buildCdaoReadinessAssessment,
  buildLiveImpactMetrics,
  compareManualVsComputedContraction,
  executePracticalApplication,
  runResearchBenchmarkSuite,
} from '../core/cdaoResearchEngine';
import { runAllVerificationTests } from '../tests/test_optimizers';

describe('GradAI Verification Suite (Core 28 Tests)', () => {
  const results = runAllVerificationTests();

  it('has 28 core verification cases and all pass', () => {
    expect(results.length).toBe(28);
    for (const item of results) {
      expect(item.passed, `${item.id} (${item.name}): ${item.actualOutput}`).toBe(true);
    }
  });
});

describe('Mathematical Analysis & Numerical Precision Edge Cases', () => {
  it('classifies degenerate Hessians conservatively as Inconclusive', () => {
    const hZero = analyzeHessian2D(analyzeExpression('x**4 + y**4'), 0, 0);
    expect(hZero.classification).toContain('Inconclusive');
    expect(hZero.eigenvalues[0]).toBe(0);
    expect(hZero.eigenvalues[1]).toBe(0);

    const hSemi = analyzeHessian2D(analyzeExpression('(x + y)**2'), 0, 0);
    expect(hSemi.classification).toContain('Inconclusive');
    expect(hSemi.eigenvalues[0]).toBeGreaterThan(0);
    expect(Math.abs(hSemi.eigenvalues[1])).toBeLessThan(1e-9);
  });

  it('maintains scale invariance between 1e-12*x^2 and 1e10*x^2', () => {
    const tinyPts = findStationaryPoints1D(analyzeExpression('1e-12 * x**2'), -2, 2);
    const hugePts = findStationaryPoints1D(analyzeExpression('1e10 * x**2'), -2, 2);
    expect(tinyPts.length).toBe(1);
    expect(hugePts.length).toBe(1);
    expect(tinyPts[0].classification).toBe('Local Minimum');
    expect(hugePts[0].classification).toBe('Local Minimum');
  });

  it('handles partial-domain expressions without false global claims', () => {
    const halfDomain = scanGridConvexity2D(analyzeExpression('log(x) + y**2'), 4, 9);
    expect(halfDomain.validCount).toBeGreaterThan(0);
    expect(halfDomain.invalidCount).toBeGreaterThan(0);
    expect(halfDomain.coveragePct).toBeLessThan(50);
    expect(halfDomain.globalClassification).toBe('Insufficient Domain Coverage');
    expect(halfDomain.evidenceDisclaimer).toContain('no global convexity claim');

    const mostlyValid = scanGridConvexity2D(analyzeExpression('log(x + 1) + y**2'), 4, 9);
    expect(mostlyValid.coveragePct).toBeGreaterThan(50);
    expect(mostlyValid.coveragePct).toBeLessThan(100);
    expect(mostlyValid.globalClassification).toBe('Partially Undefined on Grid');
  });

  it('flags invalid domain stencil evaluations in finite differences near boundary', () => {
    const fd = computeFiniteDifferences1D(analyzeExpression('log(x)'), 0.05, 0.1);
    expect(fd.domainValid).toBe(false);
    expect(fd.domainWarning).toBeTruthy();
    expect(Number.isNaN(fd.central)).toBe(true);
  });

  it('returns seed diagnostics from damped Newton / Levenberg-Marquardt critical point finder', () => {
    const detail = findCriticalPoints2DDetailed(analyzeExpression('x**2 - y**2'), 3, 5, {
      absTol: 1e-9,
    });
    expect(detail.points.length).toBe(1);
    expect(detail.points[0].hessian.classification).toBe('Saddle Point (Numerical)');
    expect(detail.candidates.length).toBe(25);
    expect(detail.disclaimer).toContain('Approximate numerical roots');
  });

  it('supports classical vs subgradient descent on f(x) = |x|', () => {
    const classical = runGradientDescent1D('abs(x)', 0.5, 0.5, 20, 1e-6, 'both', 'classical');
    expect(classical.status).toBe('derivative_undefined');
    expect(classical.finalX).toBe(0);

    const subgrad = runGradientDescent1D('abs(x)', 0.5, 0.5, 20, 1e-6, 'both', 'subgradient');
    expect(subgrad.status).toBe('converged_grad');
    expect(subgrad.finalX).toBe(0);
  });

  it('builds synchronized Recharts f(x) and analytical f\'(x) series with safe domain clipping', () => {
    const cubic = analyzeExpression('x**3 - 4*x');
    const cubicSeries = buildRechartsDerivativeSeries(cubic, 4, 80);
    expect(cubicSeries.points.length).toBe(81);
    expect(cubicSeries.undefinedCount).toBe(0);
    const ptAtOne = cubicSeries.points.find((p) => Math.abs(p.x - 1) < 1e-6);
    expect(ptAtOne?.fx).toBeCloseTo(-3, 4);
    expect(ptAtOne?.dfx).toBeCloseTo(-1, 4);

    const logExpr = analyzeExpression('log(x)');
    const logSeries = buildRechartsDerivativeSeries(logExpr, 2, 40);
    expect(logSeries.undefinedCount).toBeGreaterThan(15);
    const negPt = logSeries.points.find((p) => p.x < -0.5);
    expect(negPt?.fx).toBeNull();
  });
});

describe('RFC-4180 CSV Parsing & From-Scratch ML Pipeline', () => {
  it('parses quoted commas, escaped quotes, CRLF line endings, and quoted multiline cells', () => {
    const csv = [
      '"City, State","Note, ""Quoted""",x,y',
      '"Boston, MA","Line 1\nLine 2",1,3.2',
      '"Austin, TX","Clean ""note""",2,5.1',
      '"Denver, CO","OK",3,7.0',
      '"Miami, FL","OK",4,8.9',
      '"Seattle, WA","Skip me",5,NA',
      '"Portland, OR","OK",6,12.8',
    ].join('\r\n');

    const report = parseCsvDatasetDetailed(csv);
    expect(report.dataset.rows.length).toBe(5);
    expect(report.dataset.headers).toEqual(['x', 'y']);
    expect(report.ignoredNonNumericColumns).toEqual(['City, State', 'Note, "Quoted"']);
    expect(report.skippedRows.length).toBe(1);
    expect(report.skippedRows[0].reason).toContain('Missing value');
  });

  it('rejects duplicate headers and insufficient valid observations cleanly', () => {
    expect(() => parseCsvDataset('x,x\n1,2\n3,4\n5,6\n7,8')).toThrow(/Duplicate/);
    expect(() => parseCsvDataset('x,y\n1,2\n3,NA\n5,6')).toThrow(/at least 4/);
  });

  it('computes identical full-train gradient norm across all 6 ML optimizers and exact RMSE', () => {
    const csv = [
      'x,y',
      '1,3',
      '2,5',
      '3,7',
      '4,9',
      '5,11',
      '6,13',
      '7,15',
      '8,17',
    ].join('\n');
    const dataset = parseCsvDataset(csv);

    const lrByOpt = {
      batch_gd: 0.1,
      sgd: 0.05,
      minibatch_gd: 0.1,
      momentum: 0.05,
      rmsprop: 0.02,
      adam: 0.1,
    } as const;

    for (const opt of ['batch_gd', 'sgd', 'minibatch_gd', 'momentum', 'rmsprop', 'adam'] as const) {
      const res = trainLinearRegressionFromScratch({
        dataset,
        inputCols: ['x'],
        targetCol: 'y',
        optimizer: opt,
        learningRate: lrByOpt[opt],
        epochs: 600,
        degree: 1,
        trainRatio: 0.75,
        l2Lambda: 0,
        batchSize: 4,
        seed: 42,
      });
      const last = res.history[res.history.length - 1];
      expect(res.history.length).toBeLessThanOrEqual(601);
      expect(res.valMetrics.rmse).toBeCloseTo(Math.sqrt(res.valMetrics.mse), 10);
      expect(res.trainMetrics.r2).toBeGreaterThan(0.999);
      expect(res.valMetrics.mse).toBeLessThan(0.01);
      expect(last.gradNorm).toBeLessThan(0.05);
      expect(last.updatesCompleted).toBeGreaterThanOrEqual(res.epochs);
      if (opt === 'sgd' || opt === 'minibatch_gd') {
        expect(last.batchGradNorm).toBeDefined();
      } else {
        expect(last.batchGradNorm).toBeUndefined();
      }
    }
  });

  it('detects constant/zero-variance feature columns with warning notice', () => {
    const csv = 'c,x,y\n5,1,2\n5,2,4\n5,3,6\n5,4,8\n5,5,10\n5,6,12';
    const parsed = parseCsvDatasetDetailed(csv);
    expect(parsed.dataset.warnings?.some((w) => w.includes('Zero-variance'))).toBe(true);

    const res = trainLinearRegressionFromScratch({
      dataset: parsed.dataset,
      inputCols: ['c', 'x'],
      targetCol: 'y',
      optimizer: 'batch_gd',
      learningRate: 0.1,
      epochs: 60,
      degree: 1,
      trainRatio: 0.7,
      l2Lambda: 0,
      batchSize: 2,
      seed: 1,
    });
    expect(res.preprocessingWarnings?.length).toBeGreaterThan(0);
    expect(res.valMetrics.mse).toBeLessThan(1e-2);
  });

  it('trains accurately across 3 realistic dataset scenarios (noisy linear, quadratic nonlinear, multi-feature messy CSV with Ridge)', () => {
    // Scenario 1: Realistic noisy linear dataset (Study Hours -> Exam Score)
    const studyCsv = [
      'hours,score',
      '1.0,45.2',
      '1.5,48.8',
      '2.0,52.5',
      '2.5,56.1',
      '3.0,60.4',
      '3.5,63.9',
      '4.0,68.2',
      '4.5,71.7',
      '5.0,75.5',
      '5.5,79.2',
      '6.0,83.4',
      '6.5,87.0',
    ].join('\n');
    const studyData = parseCsvDataset(studyCsv);
    const linearRes = trainLinearRegressionFromScratch({
      dataset: studyData,
      inputCols: ['hours'],
      targetCol: 'score',
      optimizer: 'adam',
      learningRate: 0.5,
      epochs: 800,
      degree: 1,
      trainRatio: 0.75,
      l2Lambda: 0,
      batchSize: 4,
      seed: 11,
    });
    expect(linearRes.valMetrics.r2).toBeGreaterThan(0.98);
    expect(linearRes.valMetrics.mae).toBeLessThan(1.5);

    // Scenario 2: Quadratic trajectory (degree=2 beats degree=1)
    const quadRows = ['t,height'];
    for (let t = -4; t <= 4; t += 0.5) {
      const h = 2 * t * t - 3 * t + 5;
      quadRows.push(`${t},${h.toFixed(4)}`);
    }
    const quadData = parseCsvDataset(quadRows.join('\n'));
    const deg1 = trainLinearRegressionFromScratch({
      dataset: quadData,
      inputCols: ['t'],
      targetCol: 'height',
      optimizer: 'adam',
      learningRate: 0.2,
      epochs: 500,
      degree: 1,
      trainRatio: 0.75,
      l2Lambda: 0,
      batchSize: 4,
      seed: 7,
    });
    const deg2 = trainLinearRegressionFromScratch({
      dataset: quadData,
      inputCols: ['t'],
      targetCol: 'height',
      optimizer: 'adam',
      learningRate: 0.2,
      epochs: 700,
      degree: 2,
      trainRatio: 0.75,
      l2Lambda: 0,
      batchSize: 4,
      seed: 7,
    });
    expect(deg2.valMetrics.mse).toBeLessThan(deg1.valMetrics.mse * 0.05);
    expect(deg2.valMetrics.r2).toBeGreaterThan(0.99);

    // Scenario 3: Multi-feature messy housing CSV with quoted text, missing rows, and Ridge
    const housingCsv = [
      '"Neighborhood, Note",sqft_k,rooms,price_k',
      '"North, ""Prime""",1.1,2,220',
      '"South, Valley",1.4,3,278',
      '"East, Park",1.7,3,322',
      '"West, Ridge",2.0,4,385',
      '"Central, Missing",2.1,NA,400',
      '"Harbor, Bay",2.3,4,432',
      '"Oak, Hill",2.6,5,490',
      '"Pine, View",2.9,5,538',
      '"Cedar, Grove",3.2,6,595',
    ].join('\n');
    const housingReport = parseCsvDatasetDetailed(housingCsv);
    expect(housingReport.skippedRows.length).toBe(1);
    const ridgeRes = trainLinearRegressionFromScratch({
      dataset: housingReport.dataset,
      inputCols: ['sqft_k', 'rooms'],
      targetCol: 'price_k',
      optimizer: 'batch_gd',
      learningRate: 0.15,
      epochs: 400,
      degree: 1,
      trainRatio: 0.75,
      l2Lambda: 0.01,
      batchSize: 4,
      seed: 42,
    });
    expect(ridgeRes.valMetrics.r2).toBeGreaterThan(0.95);
    expect(ridgeRes.olsBenchmark?.weights.length).toBe(2);
  });
});

describe('PDF & CSV Export Builders', () => {
  it('generates valid multi-page PDF binary output and formula-safe CSV history for 1D and 2D workflows', () => {
    // 1D workflow verification
    const analysis1D = analyzeExpression('x**2 - 4*x + 5');
    const res1D = runGradientDescent1D('x**2 - 4*x + 5', 8, 0.1, 100, 1e-6);
    const csv1D = buildIterationHistoryCsv(1, res1D, null);
    expect(csv1D.split('\n')[0]).toBe(
      'iteration_n,x,f_of_x,derivative_df_dx,abs_derivative,step_delta_x,is_subgradient'
    );
    expect(csv1D.split('\n').length).toBe(res1D.history.length + 1);

    const doc1D = buildOptimizationReportPdf({
      projectName: 'GradAI 1D Report Test',
      authorName: 'Vitest Runner',
      analysis: analysis1D,
      dim: 1,
      res1D,
      res2D: null,
      x0Input: '8',
      y0Input: '0',
      alphaInput: '0.1',
      maxIterInput: '100',
      tolInput: '1e-6',
      algorithm: 'gd',
      observations: '1D quadratic converges to x=2.',
      limitations: 'Finite precision.',
      chartImageDataUrl: null,
    });
    expect(doc1D.output().startsWith('%PDF-')).toBe(true);

    // 2D workflow verification
    const analysis = analyzeExpression('x**2 + 2*y**2');
    const res2D = runGradientDescent2D('x**2 + 2*y**2', 4, -3, 0.1, 150, 1e-6, 'adam');

    const csv = buildIterationHistoryCsv(2, null, res2D);
    expect(csv.split('\n')[0]).toBe(
      'iteration_n,x,y,f_of_xy,partial_df_dx,partial_df_dy,grad_norm_l2,step_delta_l2'
    );
    expect(csv.split('\n').length).toBe(res2D.history.length + 1);

    const doc = buildOptimizationReportPdf({
      projectName: 'GradAI Automated Report Test',
      authorName: 'Vitest Runner',
      analysis,
      dim: 2,
      res1D: null,
      res2D,
      x0Input: '4',
      y0Input: '-3',
      alphaInput: '0.1',
      maxIterInput: '150',
      tolInput: '1e-6',
      algorithm: 'adam',
      observations: 'Adam converges smoothly on anisotropic quadratic.',
      limitations: 'Finite-precision arithmetic.',
      chartImageDataUrl: null,
      savedExperiments: [
        {
          name: 'Ref Run',
          expression: 'x**2 + 2*y**2',
          algorithm: 'adam',
          alpha: 0.1,
          totalIterations: res2D.totalIterations,
          finalLoss: res2D.finalFxy,
          finalGradNorm: res2D.finalGradNorm,
          status: res2D.statusLabel,
        },
      ],
    });

    const pdfStr = doc.output('datauristring');
    expect(pdfStr.startsWith('data:application/pdf')).toBe(true);
    const rawPdf = doc.output();
    expect(rawPdf.startsWith('%PDF-')).toBe(true);
    expect(doc.getNumberOfPages()).toBeGreaterThanOrEqual(2);
  });
});

describe('Neural Net Backpropagation Demo', () => {
  it('matches central finite differences to < 1e-8 and decreases loss across GD/Momentum/Adam', () => {
    const init = createDeterministicInitialParams(17, 3);
    const check = verifyBackpropWithFiniteDifference(init, TINY_NONLINEAR_DATASET, 1e-6);
    expect(check.maxAbsError).toBeLessThan(1e-8);
    expect(check.analyticGradNorm).toBeGreaterThan(0);

    const gd = trainNeuralNetDemo('gd', 0.08, 120, 17);
    const mom = trainNeuralNetDemo('momentum', 0.08, 120, 17);
    const adam = trainNeuralNetDemo('adam', 0.08, 120, 17);

    expect(gd.finalMse).toBeLessThan(gd.history[0].mse);
    expect(mom.finalMse).toBeLessThan(mom.history[0].mse);
    expect(adam.finalMse).toBeLessThan(adam.history[0].mse);
  });
});

describe('Part 4 Canonical Functions, Convergence Regimes & Non-Convex 2D Optimizers', () => {
  it('classifies and analyzes all 7 canonical functions: x^2, x^4, x^3, -x^2, x^2+y^2, x^2-y^2, log(x)+y^2', () => {
    const ptsX2 = findStationaryPoints1D(analyzeExpression('x**2'), -2, 2);
    expect(ptsX2[0]?.classification).toBe('Local Minimum');

    const ptsX4 = findStationaryPoints1D(analyzeExpression('x**4'), -2, 2);
    expect(ptsX4[0]?.classification).toBe('Local Minimum (Higher-Order)');

    const ptsX3 = findStationaryPoints1D(analyzeExpression('x**3'), -2, 2);
    expect(ptsX3[0]?.classification).toContain('Inflection');

    const ptsNegX2 = findStationaryPoints1D(analyzeExpression('-x**2'), -2, 2);
    expect(ptsNegX2[0]?.classification).toBe('Local Maximum');

    const hParaboloid = analyzeHessian2D(analyzeExpression('x**2 + y**2'), 0, 0);
    expect(hParaboloid.classification).toBe('Strict Local Minimum (Numerical)');
    expect(hParaboloid.eigenvalues[0]).toBeCloseTo(2, 6);
    expect(hParaboloid.eigenvalues[1]).toBeCloseTo(2, 6);

    const hSaddle = analyzeHessian2D(analyzeExpression('x**2 - y**2'), 0, 0);
    expect(hSaddle.classification).toBe('Saddle Point (Numerical)');
    expect(hSaddle.eigenvalues[0] * hSaddle.eigenvalues[1]).toBeLessThan(0);

    const outOfDomain = runGradientDescent2D('log(x) + y**2', -1, 1, 0.1, 20, 1e-6, 'gd');
    expect(outOfDomain.status).toBe('numerical_error');
  });

  it('reduces loss across gd, momentum, rmsprop, and adam on non-convex x^4 - 2*x^2 + y^2', () => {
    const expr = 'x**4 - 2*x**2 + y**2';
    for (const alg of ['gd', 'momentum', 'rmsprop', 'adam'] as const) {
      const lr = alg === 'adam' || alg === 'rmsprop' ? 0.08 : 0.03;
      const res = runGradientDescent2D(expr, 1.8, 1.5, lr, 250, 1e-6, alg);
      expect(res.finalFxy).toBeLessThan(res.history[0].fxy);
      expect(res.finalFxy).toBeLessThan(-0.5);
    }
  });

  it('exhibits slow convergence, damped oscillation, unbounded divergence, fixed-step stopping, and rejects invalid learning rates', () => {
    const slow = runGradientDescent1D('x**2', 5, 0.001, 25, 1e-9, 'both');
    expect(slow.status).toBe('max_iterations');
    expect(slow.totalIterations).toBe(25);
    expect(slow.finalFx).toBeLessThan(slow.history[0].fx);
    expect(slow.finalFx).toBeGreaterThan(10);

    const osc = runGradientDescent1D('x**2', 4, 0.85, 10, 1e-9, 'fixed');
    expect(osc.totalIterations).toBe(10);
    expect(osc.history[1].x).toBeLessThan(0);
    expect(osc.history[2].x).toBeGreaterThan(0);
    expect(osc.finalFx).toBeLessThan(osc.history[0].fx);

    const div = runGradientDescent1D('x**2', 2, 1.1, 60, 1e-6, 'both');
    expect(div.status).toBe('diverged');

    expect(() => runGradientDescent1D('x**2', 1, 0, 20, 1e-6)).toThrow();
    expect(() => runGradientDescent1D('x**2', 1, -0.1, 20, 1e-6)).toThrow();
    expect(() => runGradientDescent2D('x**2 + y**2', 1, 1, Number.NaN, 20, 1e-6, 'adam')).toThrow();
  });
});

describe('Experiment Storage Persistence & CSV Export Sanitization', () => {
  const sampleExp: SavedExperiment = {
    id: 'exp-1',
    name: '=SUM(A1:A2) Run',
    createdAt: '2026-11-25T08:00:00.000Z',
    expression: 'x**2 + y**2',
    dimension: 2,
    algorithm: 'adam',
    alpha: 0.1,
    x0: 3,
    y0: -2,
    maxIterations: 100,
    tolerance: 1e-6,
    seed: 42,
    softwareVersion: 'gradai@1.1.0',
    totalIterations: 38,
    finalX: 0.001,
    finalY: -0.001,
    finalLoss: 2e-6,
    finalGradNorm: 1e-4,
    status: 'Converged (Gradient Tolerance)',
    lossCurve: [13, 4.2, 2e-6],
    selectedForPlot: true,
  };

  it('roundtrips valid experiments with categories/descriptions and handles corrupted payloads safely', () => {
    const valid = parseStoredExperiments(JSON.stringify([sampleExp]));
    expect(valid.items.length).toBe(1);
    expect(valid.warning).toBeNull();
    expect(valid.items[0].name).toBe('=SUM(A1:A2) Run');
    expect(valid.items[0].category).toBe('Optimization');

    const withCat = parseStoredExperiments(
      JSON.stringify([{ ...sampleExp, category: 'Machine Learning', description: '=EVIL()' }])
    );
    expect(withCat.items[0].category).toBe('Machine Learning');

    const badJson = parseStoredExperiments('{broken-json');
    expect(badJson.items).toEqual([]);
    expect(badJson.warning).toContain('malformed JSON');

    const nonArray = parseStoredExperiments(JSON.stringify({ wrong: true }));
    expect(nonArray.items).toEqual([]);
    expect(nonArray.warning).toContain('Corrupted');

    const partial = parseStoredExperiments(JSON.stringify([sampleExp, { id: 'bad-record' }]));
    expect(partial.items.length).toBe(1);
    expect(partial.warning).toContain('Dropped 1 malformed');
  });

  it('neutralizes CSV spreadsheet formula injection and builds valid experiment exports', () => {
    expect(sanitizeCsvTextCell('=CMD()')).toBe('"\'=CMD()"');
    expect(sanitizeCsvTextCell('+1+1')).toBe('"\'+1+1"');
    expect(sanitizeCsvTextCell('-2+3')).toBe('"\'-2+3"');
    expect(sanitizeCsvTextCell('@SUM(A1)')).toBe('"\'@SUM(A1)"');
    expect(sanitizeCsvTextCell('Normal "Quoted" Name')).toBe('"Normal ""Quoted"" Name"');

    const csv = buildExperimentsCsv([{ ...sampleExp, description: '=HYPERLINK("bad")' }]);
    const lines = csv.split('\n');
    expect(lines.length).toBe(2);
    expect(lines[0]).toContain('Name,Category,Time,');
    expect(lines[0]).toContain('Seed,SoftwareVersion');
    expect(lines[0].endsWith(',Description')).toBe(true);
    expect(lines[1]).toContain('"\'=SUM(A1:A2) Run"');
    expect(lines[1]).toContain(',42,"gradai@1.1.0",');
    expect(lines[1]).toContain('"\'=HYPERLINK(""bad"")"');

    expect(() => buildExperimentsCsv([])).toThrow(/empty experiments/);
  });
});

describe('Mathematical Trace Console Event Builder', () => {
  it('builds timestamped 1D, 2D, and validation-error log entries accurately', () => {
    const fixedDate = new Date(2026, 10, 25, 8, 12, 34, 56);
    const res1D = runGradientDescent1D('x**2', 10, 0.1, 120, 1e-6);
    const entries1D = buildSimulationTraceEvents({ res1D, res2D: null, error: null }, fixedDate);
    expect(entries1D[0].timestamp).toBe('08:12:34.056');
    expect(entries1D[0].tag).toBe('EVAL');
    expect(entries1D.some((e) => e.message.includes('Step 10: Gradient norm'))).toBe(true);
    expect(entries1D[entries1D.length - 1].tag).toBe('CONV');

    const res2D = runGradientDescent2D('x**2 + y**2', 3, -4, 0.1, 25, 1e-6, 'adam');
    const entries2D = buildSimulationTraceEvents({ res1D: null, res2D, error: null }, fixedDate);
    expect(entries2D[0].message).toContain('2D (ADAM)');
    expect(entries2D.some((e) => e.message.includes('Step 0: Gradient norm'))).toBe(true);

    const errEntries = buildSimulationTraceEvents(
      { res1D: null, res2D: null, error: 'Learning rate must be positive' },
      fixedDate
    );
    expect(errEntries.length).toBe(1);
    expect(errEntries[0].tag).toBe('ERR');
    expect(formatTraceScalar(0.002)).toBe('0.0020');
    expect(formatTraceScalar(Number.NaN)).toBe('Undefined');
  });
});

describe('Workspace Navigation Catalog & Settings Persistence', () => {
  it('defines unique workspace IDs across all 6 navigation groups with valid metadata lookup', () => {
    expect(WORKSPACE_GROUPS).toEqual([
      'Overview',
      'Mathematical Analysis',
      'Optimization',
      'Machine Learning',
      'Workspace',
      'CDAO 2027',
    ]);
    expect(WORKSPACE_CATALOG.length).toBe(28);
    expect(getWorkspaceMeta('cas_lab').id).toBe('cas_lab');
    expect(getWorkspaceMeta('research').id).toBe('research');
    expect(getWorkspaceMeta('readiness').id).toBe('readiness');

    const ids = WORKSPACE_CATALOG.map((w) => w.id);
    expect(new Set(ids).size).toBe(WORKSPACE_CATALOG.length);

    for (const item of WORKSPACE_CATALOG) {
      expect(WORKSPACE_GROUPS.includes(item.group)).toBe(true);
      expect(item.label.length).toBeGreaterThan(0);
      expect(item.shortLabel.length).toBeGreaterThan(0);
      expect(item.keywords.length).toBeGreaterThan(0);
      expect(getWorkspaceMeta(item.id).id).toBe(item.id);
    }

    expect(PRIMARY_DASHBOARD_IDS.map((id) => getWorkspaceMeta(id).label)).toEqual([
      'Overview',
      'Mathematical Analysis',
      'Optimization Analytics',
      'Machine Learning',
      'Experiment Workspace',
    ]);

    expect(getWorkspaceMeta('unknown_id' as ActiveWorkspaceId).id).toBe('overview');
  });

  it('validates, clamps, and roundtrips GradAI settings safely', () => {
    const prevWindow = (globalThis as { window?: unknown }).window;
    const store = new Map<string, string>();

    try {
      (globalThis as { window?: unknown }).window = {
        localStorage: {
          getItem: (key: string) => store.get(key) ?? null,
          setItem: (key: string, val: string) => {
            store.set(key, val);
          },
          removeItem: (key: string) => {
            store.delete(key);
          },
        },
      };

      expect(loadGradAISettings()).toEqual(DEFAULT_GRADAI_SETTINGS);

      saveGradAISettings({
        defaultAlpha: 0.05,
        defaultMaxIterations: 300,
        defaultTolerance: 1e-8,
        defaultAlgorithm: 'adam',
      });
      expect(loadGradAISettings()).toEqual({
        defaultAlpha: 0.05,
        defaultMaxIterations: 300,
        defaultTolerance: 1e-8,
        defaultAlgorithm: 'adam',
      });

      store.set(
        SETTINGS_STORAGE_KEY,
        JSON.stringify({
          defaultAlpha: -5,
          defaultMaxIterations: 999999,
          defaultTolerance: 2,
          defaultAlgorithm: 'invalid_alg',
        })
      );
      expect(loadGradAISettings()).toEqual(DEFAULT_GRADAI_SETTINGS);

      store.set(SETTINGS_STORAGE_KEY, '{corrupt-json');
      expect(loadGradAISettings()).toEqual(DEFAULT_GRADAI_SETTINGS);
    } finally {
      if (prevWindow === undefined) {
        delete (globalThis as { window?: unknown }).window;
      } else {
        (globalThis as { window?: unknown }).window = prevWindow;
      }
    }
  });

  it('builds Recharts residual and predicted-vs-actual scatter datasets accurately', () => {
    const datasets = getBuiltinDatasets();
    const res = trainLinearRegressionFromScratch({
      dataset: datasets[0],
      inputCols: ['study_hours', 'attendance_pct'],
      targetCol: 'exam_score',
      optimizer: 'adam',
      learningRate: 0.2,
      epochs: 200,
      trainRatio: 0.75,
      seed: 2026,
    });

    const data = buildResidualRechartsData(res);
    expect(data.hasFinitePoints).toBe(true);
    expect(data.residualTrain.length).toBe(res.nTrain);
    expect(data.residualVal.length).toBe(res.nVal);
    expect(data.compareTrain.length).toBe(res.nTrain);
    expect(data.compareVal.length).toBe(res.nVal);

    const firstValRes = data.residualVal[0];
    const firstValCmp = data.compareVal[0];
    expect(firstValRes.residual).toBeCloseTo(
      res.yValActual[0] - res.yValPred[0],
      8
    );
    expect(firstValCmp.x).toBeCloseTo(res.yValActual[0], 3);
    expect(firstValCmp.y).toBeCloseTo(res.yValPred[0], 3);
    expect(data.residualYDomain[0]).toBeLessThanOrEqual(0);
    expect(data.residualYDomain[1]).toBeGreaterThanOrEqual(0);
    expect(data.maxAbsResidual).toBeGreaterThan(0);
  });
});

describe('CAS, Integrals, Limits, ODEs, 64-Digit BigNumber & n-D Algebra', () => {
  it('evaluates exact rationals and 64-digit BigNumber finite differences without float64 cancellation', () => {
    const frac = evaluateArbitraryPrecision('1/3 + 1/6');
    expect(frac.exactFractionStr).toBe('1/2');
    expect(frac.bigNumberStr.startsWith('0.5')).toBe(true);

    const pts = computeHighPrecisionFiniteDifferences1D('x^3', 2, [-2, -8, -16]);
    const at16 = pts.find((p) => p.hExp === -16);
    expect(at16).toBeDefined();
    expect(at16!.domainValid).toBe(true);
    expect(at16!.bigCentralErr).toBeLessThan(1e-25);
    expect(at16!.floatCentralErr).toBeGreaterThan(1e-3);
  });

  it('computes symbolic antiderivatives, definite FTC values, and Simpson quadrature for non-elementary integrands', () => {
    const poly = computeSymbolicAndDefiniteIntegral('x^2', 0, 3);
    expect(poly.hasClosedForm).toBe(true);
    expect(poly.verifiedByDifferentiation).toBe(true);
    expect(poly.definiteSymbolic).toBeCloseTo(9, 8);
    expect(poly.definiteNumeric).toBeCloseTo(9, 6);

    const trig = computeSymbolicAndDefiniteIntegral('sin(x)', 0, Math.PI);
    expect(trig.hasClosedForm).toBe(true);
    expect(trig.definiteSymbolic).toBeCloseTo(2, 6);

    const gauss = computeSymbolicAndDefiniteIntegral('exp(-x^2)', -1, 1);
    expect(gauss.hasClosedForm).toBe(false);
    expect(gauss.definiteNumeric).toBeCloseTo(1.493648, 4);
  });

  it("evaluates 0/0 limits via symbolic L'Hôpital and asymptotic limits at infinity", () => {
    const sinc = evaluateSymbolicLimit('sin(x) / x', '0');
    expect(sinc.status).toBe('Exists (Finite)');
    expect(Number(sinc.limitValue)).toBeCloseTo(1, 6);
    expect(sinc.lhopitalSteps.length).toBeGreaterThan(0);

    const infLim = evaluateSymbolicLimit('(3*x^2 + 1) / (x^2 - 4)', 'inf');
    expect(infLim.status).toBe('Exists (Finite)');
    expect(Number(infLim.limitValue)).toBeCloseTo(3, 3);
  });

  it('solves ODE initial-value problems with RK4 outperforming Forward Euler', () => {
    const ode = solveOdeInitialValue('y', 0, 1, 1, 50);
    expect(ode.error).toBeUndefined();
    expect(ode.finalY_RK4).toBeCloseTo(Math.E, 5);
    expect(Math.abs(ode.finalY_RK4 - Math.E)).toBeLessThan(Math.abs(ode.finalY_Euler - Math.E));
  });

  it('computes n-dimensional gradients, Hessians, Jacobi eigenvalues, and exact rational linear systems', () => {
    const nd = analyzeMultivariableND('x1^2 + 2*x2^2 + 3*x3^2', { x1: 1, x2: -1, x3: 0.5 });
    expect(nd.gradient).toEqual([2, -4, 3]);
    expect(nd.eigenvalues[0]).toBeCloseTo(2, 8);
    expect(nd.eigenvalues[1]).toBeCloseTo(4, 8);
    expect(nd.eigenvalues[2]).toBeCloseTo(6, 8);
    expect(nd.definiteness).toContain('Positive Definite');

    const lin = solveLinearSystemExact(
      [
        [2, 1],
        [1, 3],
      ],
      [1, 2]
    );
    expect(lin.singular).toBe(false);
    expect(lin.solutionRational).toEqual(['1/5', '3/5']);
    expect(lin.maxResidual).toBeLessThan(1e-12);
  });
});

describe('Classification, K-Fold CV, Configurable MLP & Portable Backup', () => {
  it('trains binary logistic regression and 5-fold cross-validation accurately', () => {
    const datasets = getBuiltinDatasets();
    const clfDataset = datasets[3];
    expect(clfDataset.name).toContain('Binary Classification');

    const clfRes = trainLogisticRegressionFromScratch({
      dataset: clfDataset,
      inputCols: ['study_hours', 'practice_score'],
      targetCol: 'passed',
      optimizer: 'adam',
      learningRate: 0.25,
      epochs: 300,
      trainRatio: 0.75,
      seed: 2026,
    });
    expect(clfRes.valMetrics.accuracy).toBeGreaterThanOrEqual(0.75);
    expect(clfRes.valMetrics.f1).toBeGreaterThanOrEqual(0.75);

    const regCv = runKFoldCrossValidation({
      taskType: 'regression',
      kFolds: 5,
      dataset: datasets[0],
      inputCols: ['study_hours', 'attendance_pct'],
      targetCol: 'exam_score',
      optimizer: 'batch_gd',
      learningRate: 0.2,
      epochs: 200,
      seed: 42,
    });
    expect(regCv.folds.length).toBe(5);
    expect(regCv.meanPrimary).toBeGreaterThan(0.8);

    const clfCv = runKFoldCrossValidation({
      taskType: 'classification',
      kFolds: 5,
      dataset: clfDataset,
      inputCols: ['study_hours', 'practice_score'],
      targetCol: 'passed',
      optimizer: 'adam',
      learningRate: 0.25,
      epochs: 200,
      seed: 42,
    });
    expect(clfCv.folds.length).toBe(5);
    expect(clfCv.meanPrimary).toBeGreaterThan(0.7);
  });

  it('supports configurable MLP hidden units, sigmoid/relu activations, and validation loss tracking', () => {
    const sigParams = createDeterministicInitialParams(17, 5, 'sigmoid');
    const sigCheck = verifyBackpropWithFiniteDifference(sigParams, TINY_NONLINEAR_DATASET, 1e-6);
    expect(sigCheck.maxAbsError).toBeLessThan(1e-7);

    const reluParams = createDeterministicInitialParams(17, 5, 'relu');
    const reluCheck = verifyBackpropWithFiniteDifference(reluParams, TINY_NONLINEAR_DATASET, 1e-6);
    expect(reluCheck.maxAbsError).toBeLessThan(1e-7);

    const preset = NEURAL_DATASET_PRESETS[1];
    const run = trainNeuralNetDemo('adam', 0.08, 150, 17, preset.samples, {
      hiddenUnits: 6,
      activation: 'tanh',
      valData: preset.valSamples,
    });
    expect(run.finalMse).toBeLessThan(run.history[0].mse);
    expect(run.finalValMse).toBeDefined();
  });

  it('serializes and restores portable .gradai.json workspace backups safely', () => {
    const exp: SavedExperiment = {
      id: 'backup-1',
      name: 'Backup Check',
      createdAt: '2026-11-28 00:00:00',
      expression: 'x**2',
      dimension: 1,
      algorithm: 'gd',
      alpha: 0.1,
      x0: 2,
      y0: 0,
      maxIterations: 40,
      tolerance: 1e-6,
      totalIterations: 20,
      finalX: 0,
      finalLoss: 1e-5,
      finalGradNorm: 1e-3,
      status: 'Converged',
      lossCurve: [4, 1, 1e-5],
      selectedForPlot: true,
    };

    const json = serializeWorkspaceBackup([exp]);
    const restored = parseWorkspaceBackup(json);
    expect(restored.experiments.length).toBe(1);
    expect(restored.experiments[0].id).toBe('backup-1');
    expect(() => parseWorkspaceBackup('{bad-json')).toThrow();
    expect(() => parseWorkspaceBackup(JSON.stringify({ nope: [] }))).toThrow();
  });

  it('builds 2D surface and gradient vector field magnitude grids for density heatmap rendering', () => {
    const quad = analyzeExpression('x**2 + 2*y**2', { allowedDimensions: [2] });
    const grid = buildMultivariableSurfaceAndGradGrid(quad, 4, 9);
    expect(grid.gx.length).toBe(9);
    expect(grid.gy.length).toBe(9);
    expect(grid.gradMag.length).toBe(9);
    // Center point (0, 0) at index [4][4] has ||∇f(0,0)|| = 0
    expect(grid.gradMag[4][4]).toBeCloseTo(0, 10);
    expect(grid.minGradNorm).toBeCloseTo(0, 10);
    // Corner (4, 4) has grad = (8, 16) -> norm = hypot(8, 16)
    const expectedCorner = Math.hypot(8, 16);
    expect(grid.gradMag[8][8]).toBeCloseTo(expectedCorner, 8);
    expect(grid.gradMagLog[8][8]).toBeCloseTo(Math.log10(1 + expectedCorner), 8);
    expect(grid.maxGradNorm).toBeCloseTo(expectedCorner, 8);

    const partial = analyzeExpression('log(x) + y**2', { allowedDimensions: [2] });
    const pGrid = buildMultivariableSurfaceAndGradGrid(partial, 2, 5);
    expect(Number.isNaN(pGrid.gradMag[2][0])).toBe(true);
    expect(Number.isFinite(pGrid.gradMag[2][4])).toBe(true);
  });
});

describe('CDAO 2027 Research Benchmarks, Practical Applications, Impact & Readiness', () => {
  it('documents mathematical models linked to valid workspace IDs and verified library attributions', () => {
    expect(MATH_MODEL_DOCS.length).toBeGreaterThanOrEqual(7);
    for (const model of MATH_MODEL_DOCS) {
      expect(getWorkspaceMeta(model.workspaceId).id).toBe(model.workspaceId);
      expect(model.equationTex.length).toBeGreaterThan(0);
      expect(model.limitations.length).toBeGreaterThan(0);
    }
    expect(VERIFIED_LIBRARY_ATTRIBUTIONS.some((l) => l.package.includes('mathjs'))).toBe(true);
  });

  it('executes the 4-dataset benchmark suite with live convergence across 1D, 2D & ML models', () => {
    const suite = runResearchBenchmarkSuite();
    expect(suite.totalRuns).toBeGreaterThanOrEqual(14);
    expect(suite.convergedRuns).toBeGreaterThanOrEqual(10);
    expect(new Set(suite.rows.map((r) => r.datasetId)).size).toBe(4);
    for (const row of suite.rows) {
      expect(Number.isFinite(row.finalObjective)).toBe(true);
      expect(row.executionMs).toBeGreaterThanOrEqual(0);
    }
  });

  it('executes all 4 practical application solvers dynamically without hardcoded results', () => {
    expect(PRACTICAL_APP_SPECS.length).toBe(4);
    const prod = executePracticalApplication('production_cost', 9);
    expect(prod.summaryMetrics[0].value).toContain('4.5000');
    const housing = executePracticalApplication('housing_pricing', 0.05);
    expect(housing.summaryMetrics.some((m) => m.label.includes('R²'))).toBe(true);
    const valley = executePracticalApplication('valley_optimizer', 0.09);
    expect(valley.summaryMetrics.length).toBe(4);
    const stable = executePracticalApplication('stability_tuning', 1.1);
    expect(stable.summaryMetrics[1].value).toContain('Divergent');
  });

  it('computes live impact indicators and exact manual-vs-engine contraction reproducibility', () => {
    const contraction = compareManualVsComputedContraction(10, 0.1, 20);
    expect(contraction.absError).toBeLessThan(1e-12);
    expect(contraction.analyticalXn).toBeCloseTo(10 * Math.pow(0.8, 20), 12);

    const impact = buildLiveImpactMetrics(28, 28, 3);
    expect(impact.indicators.length).toBe(6);
    expect(impact.indicators[0].actualMeasuredResult).toContain('28/28');
    expect(impact.indicators.every((i) => i.projectedResult.includes('Projected'))).toBe(true);
  });

  it('builds 100-pt CDAO readiness self-assessment flagging external evidence honestly', () => {
    const audit = buildCdaoReadinessAssessment({
      verificationPassed: 28,
      verificationTotal: 28,
      savedExperimentsCount: 2,
    });
    expect(audit.categories.length).toBe(6);
    const weightSum = audit.categories.reduce((acc, c) => acc + c.publishedWeightPts, 0);
    expect(weightSum).toBe(100);
    expect(audit.categories.every((c) => c.missingExternalEvidence.length > 0)).toBe(true);
  });

  it('normalizes notebook Unicode mathematical expressions and exposes complete notation glossary', () => {
    const quad1D = analyzeExpression('x⁴ − 3·x² + x', { allowedDimensions: [1] });
    expect(quad1D.dimension).toBe(1);
    expect(quad1D.evalF(2)).toBeCloseTo(2 ** 4 - 3 * 2 ** 2 + 2, 10);

    const bowl2D = analyzeExpression('x² + 2·y²', { allowedDimensions: [2] });
    expect(bowl2D.dimension).toBe(2);
    expect(bowl2D.evalF(3, 2)).toBeCloseTo(9 + 8, 10);

    expect(NOTEBOOK_NOTATION_GLOSSARY.length).toBeGreaterThanOrEqual(12);
    const domains = new Set(NOTEBOOK_NOTATION_GLOSSARY.map((n) => n.domain));
    expect(domains.size).toBe(5);
  });
});




