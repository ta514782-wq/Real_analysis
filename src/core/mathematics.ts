import { compile, derivative, EvalFunction, parse, simplify } from 'mathjs';
import { validateExpression } from './validation';

export interface ExpressionAnalysis {
  raw: string;
  normalized: string;
  dimension: 1 | 2;
  variables: ('x' | 'y')[];
  latexF: string;
  dfDxStr: string;
  dfDxLatex: string;
  dfDyStr: string;
  dfDyLatex: string;
  d2fDx2Str: string;
  d2fDx2Latex: string;
  d2fDy2Str: string;
  d2fDy2Latex: string;
  d2fDxDyStr: string;
  d2fDxDyLatex: string;
  evalF: (x: number, y?: number) => number;
  evalGrad: (x: number, y?: number) => [number, number];
  evalSecondPartials: (
    x: number,
    y?: number
  ) => { fxx: number; fyy: number; fxy: number };
}

export interface NumericalToleranceConfig {
  absTol?: number;
  relTol?: number;
}

export interface StationaryPoint1D {
  x: number;
  fx: number;
  fSecond: number;
  classification:
    | 'Local Minimum'
    | 'Local Maximum'
    | 'Local Minimum (Higher-Order)'
    | 'Local Maximum (Higher-Order)'
    | "Inflection Point (f''=0)"
    | 'Inconclusive — Higher-Order or Sign Test Required';
  evidenceNote: string;
}

export interface FiniteDifferenceComparison {
  x: number;
  h: number;
  exactSymbolic: number;
  forward: number;
  backward: number;
  central: number;
  forwardError: number;
  backwardError: number;
  centralError: number;
  domainValid: boolean;
  domainWarning?: string;
}

export type HessianDefiniteness =
  | 'Positive Definite'
  | 'Negative Definite'
  | 'Indefinite (Saddle)'
  | 'Positive Semidefinite'
  | 'Negative Semidefinite'
  | 'Zero / Degenerate'
  | 'Undefined / Out of Domain';

export interface HessianAnalysis2D {
  x: number;
  y: number;
  matrix: [[number, number], [number, number]];
  trace: number;
  determinant: number;
  eigenvalues: [number, number];
  definiteness: HessianDefiniteness;
  classification: string;
  convexityNote: string;
  gradNorm: number;
}

function safeEvalCompiled(fn: EvalFunction, x: number, y = 0): number {
  try {
    const val = fn.evaluate({ x, y });
    if (typeof val !== 'number' || !Number.isFinite(val)) {
      return Number.NaN;
    }
    return val;
  } catch {
    return Number.NaN;
  }
}

function safeToLatex(exprStr: string): string {
  try {
    return parse(exprStr).toTex({ parenthesis: 'auto' });
  } catch {
    return exprStr;
  }
}

/**
 * Estimates a local characteristic magnitude for f(x, y) near (x, y)
 * so tiny rescalings (e.g. 1e-12 * x^2) and huge rescalings (1e12 * x^2)
 * do not distort stationary/Hessian tolerances.
 */
function estimateLocalDerivativeScale1D(analysis: ExpressionAnalysis, x: number): number {
  const probePts = [x - 1, x - 0.1, x, x + 0.1, x + 1];
  let maxG = 0;
  for (const p of probePts) {
    const g = Math.abs(analysis.evalGrad(p)[0]);
    if (Number.isFinite(g) && g > maxG) maxG = g;
  }
  return maxG;
}

/**
 * Performs symbolic differentiation and builds safe compiled evaluators
 * for f, gradient, and second-order Hessian partials.
 */
export function analyzeExpression(
  rawExpr: string,
  options: { requireVariable?: boolean; allowedDimensions?: (1 | 2)[] } = {}
): ExpressionAnalysis {
  const validation = validateExpression(rawExpr, options);
  if (!validation.valid) {
    throw new Error(validation.error ?? 'Invalid mathematical expression.');
  }

  const { normalized, dimension, variables } = validation;
  const fNode = parse(normalized);

  const dfDxNode = simplify(derivative(fNode, 'x'));
  const dfDyNode = simplify(derivative(fNode, 'y'));

  const d2fDx2Node = simplify(derivative(dfDxNode, 'x'));
  const d2fDy2Node = simplify(derivative(dfDyNode, 'y'));
  const d2fDxDyNode = simplify(derivative(dfDxNode, 'y'));

  const fCompiled = compile(normalized);
  const dfDxCompiled = dfDxNode.compile();
  const dfDyCompiled = dfDyNode.compile();
  const d2fDx2Compiled = d2fDx2Node.compile();
  const d2fDy2Compiled = d2fDy2Node.compile();
  const d2fDxDyCompiled = d2fDxDyNode.compile();

  return {
    raw: rawExpr,
    normalized,
    dimension,
    variables,
    latexF: fNode.toTex({ parenthesis: 'auto' }),
    dfDxStr: dfDxNode.toString(),
    dfDxLatex: safeToLatex(dfDxNode.toString()),
    dfDyStr: dfDyNode.toString(),
    dfDyLatex: safeToLatex(dfDyNode.toString()),
    d2fDx2Str: d2fDx2Node.toString(),
    d2fDx2Latex: safeToLatex(d2fDx2Node.toString()),
    d2fDy2Str: d2fDy2Node.toString(),
    d2fDy2Latex: safeToLatex(d2fDy2Node.toString()),
    d2fDxDyStr: d2fDxDyNode.toString(),
    d2fDxDyLatex: safeToLatex(d2fDxDyNode.toString()),
    evalF: (x: number, y = 0) => safeEvalCompiled(fCompiled, x, y),
    evalGrad: (x: number, y = 0) => [
      safeEvalCompiled(dfDxCompiled, x, y),
      safeEvalCompiled(dfDyCompiled, x, y),
    ],
    evalSecondPartials: (x: number, y = 0) => ({
      fxx: safeEvalCompiled(d2fDx2Compiled, x, y),
      fyy: safeEvalCompiled(d2fDy2Compiled, x, y),
      fxy: safeEvalCompiled(d2fDxDyCompiled, x, y),
    }),
  };
}

/**
 * Compares symbolic f'(x) with forward, backward, and central finite differences,
 * guarding explicitly against out-of-domain evaluations at x, x+h, or x-h.
 */
export function computeFiniteDifferences1D(
  analysis: ExpressionAnalysis,
  x: number,
  h: number
): FiniteDifferenceComparison {
  if (!Number.isFinite(h) || h <= 0) {
    throw new Error('Step size h must be strictly positive.');
  }
  const fx = analysis.evalF(x);
  const fxPlus = analysis.evalF(x + h);
  const fxMinus = analysis.evalF(x - h);
  const [exactSymbolic] = analysis.evalGrad(x);

  const forwardOk = Number.isFinite(fx) && Number.isFinite(fxPlus);
  const backwardOk = Number.isFinite(fx) && Number.isFinite(fxMinus);
  const centralOk = Number.isFinite(fxPlus) && Number.isFinite(fxMinus);

  const forward = forwardOk ? (fxPlus - fx) / h : Number.NaN;
  const backward = backwardOk ? (fx - fxMinus) / h : Number.NaN;
  const central = centralOk ? (fxPlus - fxMinus) / (2 * h) : Number.NaN;

  const domainValid =
    Number.isFinite(exactSymbolic) && forwardOk && backwardOk && centralOk;

  let domainWarning: string | undefined;
  if (!Number.isFinite(fx) || !Number.isFinite(exactSymbolic)) {
    domainWarning = `f(x) or f'(x) is undefined/non-real at x = ${x}.`;
  } else if (!forwardOk || !backwardOk) {
    domainWarning = `Evaluation left the real domain at x ± h (x = ${x}, h = ${h.toExponential(1)}). Reduce h or choose an interior point.`;
  }

  return {
    x,
    h,
    exactSymbolic,
    forward,
    backward,
    central,
    forwardError:
      Number.isFinite(forward) && Number.isFinite(exactSymbolic)
        ? Math.abs(forward - exactSymbolic)
        : Number.NaN,
    backwardError:
      Number.isFinite(backward) && Number.isFinite(exactSymbolic)
        ? Math.abs(backward - exactSymbolic)
        : Number.NaN,
    centralError:
      Number.isFinite(central) && Number.isFinite(exactSymbolic)
        ? Math.abs(central - exactSymbolic)
        : Number.NaN,
    domainValid,
    domainWarning,
  };
}

/**
 * Computes exact 2x2 Hessian eigenvalues, definiteness, and critical-point classification
 * using scale-aware relative+absolute eigenvalue and gradient thresholds.
 */
export function analyzeHessian2D(
  analysis: ExpressionAnalysis,
  x: number,
  y: number,
  tolConfig: NumericalToleranceConfig = {}
): HessianAnalysis2D {
  const fxy = analysis.evalF(x, y);
  const { fxx, fyy, fxy: fxyMix } = analysis.evalSecondPartials(x, y);
  const [gx, gy] = analysis.evalGrad(x, y);
  const gradNorm = Math.hypot(gx, gy);

  if (
    !Number.isFinite(fxy) ||
    !Number.isFinite(fxx) ||
    !Number.isFinite(fyy) ||
    !Number.isFinite(fxyMix) ||
    !Number.isFinite(gradNorm)
  ) {
    return {
      x,
      y,
      matrix: [
        [fxx, fxyMix],
        [fxyMix, fyy],
      ],
      trace: Number.NaN,
      determinant: Number.NaN,
      eigenvalues: [Number.NaN, Number.NaN],
      definiteness: 'Undefined / Out of Domain',
      classification: 'Out of Real Domain / Non-Differentiable',
      convexityNote:
        'Function, gradient, or second partial derivatives are undefined or non-real at this point.',
      gradNorm,
    };
  }

  const trace = fxx + fyy;
  const determinant = fxx * fyy - fxyMix * fxyMix;
  const discriminant = Math.max(0, trace * trace - 4 * determinant);
  const sqrtDisc = Math.sqrt(discriminant);

  const lambda1 = 0.5 * (trace + sqrtDisc);
  const lambda2 = 0.5 * (trace - sqrtDisc);

  // Scale-aware zero threshold for eigenvalues: distinguishes exact 0 from tiny nonzero eigenvalues like 2e-12
  const absFloor = tolConfig.absTol ?? 1e-15;
  const relTol = tolConfig.relTol ?? 1e-9;
  const maxAbsEig = Math.max(Math.abs(lambda1), Math.abs(lambda2));
  const eps = Math.max(absFloor, relTol * maxAbsEig);

  // Scale-aware critical point threshold using surrounding Hessian norm * characteristic unit step
  const refGradScale = Math.max(1e-15, maxAbsEig, Math.abs(fxy));
  const isCriticalApprox = gradNorm <= Math.max(1e-15, 1e-4 * Math.min(1, refGradScale));

  let definiteness: HessianDefiniteness;
  let classification: string;
  let convexityNote: string;

  if (maxAbsEig <= absFloor) {
    definiteness = 'Zero / Degenerate';
    classification = 'Inconclusive — Higher-Order or Sign Test Required';
    convexityNote =
      'Both Hessian eigenvalues vanish within numerical precision (H ≈ 0). Second-order test is inconclusive (e.g., x^4 + y^4 has a minimum at (0,0) while x^3 + y^3 does not).';
  } else if (lambda1 > eps && lambda2 > eps) {
    definiteness = 'Positive Definite';
    classification = isCriticalApprox
      ? 'Strict Local Minimum (Numerical)'
      : 'Locally Strictly Convex Region';
    convexityNote =
      'Both eigenvalues are strictly positive (lambda_1 > 0, lambda_2 > 0), indicating local strict convexity.';
  } else if (lambda1 < -eps && lambda2 < -eps) {
    definiteness = 'Negative Definite';
    classification = isCriticalApprox
      ? 'Strict Local Maximum (Numerical)'
      : 'Locally Strictly Concave Region';
    convexityNote =
      'Both eigenvalues are strictly negative (lambda_1 < 0, lambda_2 < 0), indicating local strict concavity.';
  } else if (lambda1 > eps && lambda2 < -eps) {
    definiteness = 'Indefinite (Saddle)';
    classification = isCriticalApprox
      ? 'Saddle Point (Numerical)'
      : 'Indefinite Curvature (Non-Convex)';
    convexityNote =
      'Eigenvalues have opposite signs (lambda_1 > 0, lambda_2 < 0): upward curvature along one eigendirection and downward along the orthogonal eigendirection.';
  } else if (lambda1 >= -eps && lambda2 >= -eps) {
    definiteness = 'Positive Semidefinite';
    classification = isCriticalApprox
      ? 'Inconclusive — Higher-Order or Sign Test Required'
      : 'Weakly Convex / Flat Trough Direction';
    convexityNote =
      'Eigenvalues are non-negative with a zero/degenerate eigendirection (det H ≈ 0). At a critical point, second-order eigenvalues alone are inconclusive.';
  } else {
    definiteness = 'Negative Semidefinite';
    classification = isCriticalApprox
      ? 'Inconclusive — Higher-Order or Sign Test Required'
      : 'Weakly Concave / Flat Crest Direction';
    convexityNote =
      'Eigenvalues are non-positive with a zero/degenerate eigendirection (det H ≈ 0). At a critical point, second-order eigenvalues alone are inconclusive.';
  }

  return {
    x,
    y,
    matrix: [
      [fxx, fxyMix],
      [fxyMix, fyy],
    ],
    trace,
    determinant,
    eigenvalues: [lambda1, lambda2],
    definiteness,
    classification,
    convexityNote,
    gradNorm,
  };
}

/**
 * Locates and classifies stationary points of a 1D function f(x) in [minX, maxX]
 * using scale-aware root tolerance, bisection, golden-section tangent roots,
 * second-derivative test, and first-derivative sign test fallback when f''(x*) ≈ 0.
 */
export function findStationaryPoints1D(
  analysis: ExpressionAnalysis,
  minX = -6,
  maxX = 6,
  samples = 400,
  tolConfig: NumericalToleranceConfig = {}
): StationaryPoint1D[] {
  const roots: number[] = [];
  const step = (maxX - minX) / samples;
  const evalG = (x: number) => analysis.evalGrad(x)[0];

  const gridG: number[] = [];
  let maxGridG = 0;
  for (let i = 0; i <= samples; i++) {
    const gVal = evalG(minX + i * step);
    gridG.push(gVal);
    if (Number.isFinite(gVal)) {
      maxGridG = Math.max(maxGridG, Math.abs(gVal));
    }
  }

  // Scale-aware zero threshold so g(x)=1e-12*x^2 works identically to f(x)=x^2
  const absFloor = tolConfig.absTol ?? 1e-15;
  const relScale = Math.max(absFloor, maxGridG);
  const gridZeroTol = Math.max(absFloor, 1e-10 * relScale);
  const rootResidualTol = Math.max(absFloor, 1e-4 * relScale);
  const tangentSeedTol = Math.max(absFloor, 0.05 * relScale);

  let prevX = minX;
  let prevG = gridG[0];

  for (let i = 1; i <= samples; i++) {
    const currX = minX + i * step;
    const currG = gridG[i];

    if (!Number.isFinite(prevG) || !Number.isFinite(currG)) {
      prevX = currX;
      prevG = currG;
      continue;
    }

    if (Math.abs(currG) <= gridZeroTol) {
      roots.push(currX);
    } else if (prevG * currG < 0) {
      let lo = prevX;
      let hi = currX;
      let gLo = prevG;
      for (let b = 0; b < 50; b++) {
        const mid = 0.5 * (lo + hi);
        const gMid = evalG(mid);
        if (!Number.isFinite(gMid)) break;
        if (Math.abs(gMid) <= Math.max(absFloor, 1e-13 * relScale)) {
          lo = mid;
          hi = mid;
          break;
        }
        if (gLo * gMid <= 0) {
          hi = mid;
        } else {
          lo = mid;
          gLo = gMid;
        }
      }
      roots.push(0.5 * (lo + hi));
    } else if (
      i < samples &&
      Number.isFinite(gridG[i + 1]) &&
      Math.abs(currG) <= tangentSeedTol &&
      Math.abs(currG) <= Math.abs(prevG) &&
      Math.abs(currG) <= Math.abs(gridG[i + 1])
    ) {
      // Golden-section search on |f'(x)| to catch even-multiplicity tangent roots (e.g., (x-1)^3)
      let a = prevX;
      let b = minX + (i + 1) * step;
      const phi = (Math.sqrt(5) - 1) / 2;
      let x1 = b - phi * (b - a);
      let x2 = a + phi * (b - a);
      let f1 = Math.abs(evalG(x1));
      let f2 = Math.abs(evalG(x2));
      for (let k = 0; k < 48; k++) {
        if (!Number.isFinite(f1) || !Number.isFinite(f2)) break;
        if (f1 < f2) {
          b = x2;
          x2 = x1;
          f2 = f1;
          x1 = b - phi * (b - a);
          f1 = Math.abs(evalG(x1));
        } else {
          a = x1;
          x1 = x2;
          f1 = f2;
          x2 = a + phi * (b - a);
          f2 = Math.abs(evalG(x2));
        }
      }
      const cand = 0.5 * (a + b);
      if (Math.abs(evalG(cand)) <= rootResidualTol) {
        roots.push(cand);
      }
    }

    prevX = currX;
    prevG = currG;
  }

  // Scale-aware deduplication relative to interval span
  const dedupTol = Math.max(1e-6, 1e-4 * (maxX - minX));
  const uniqueRoots: number[] = [];
  for (const r of roots) {
    if (!uniqueRoots.some((u) => Math.abs(u - r) < dedupTol)) {
      uniqueRoots.push(r);
    }
  }

  return uniqueRoots
    .map((x) => {
      const cleanX = Math.abs(x) < 1e-9 ? 0 : x;
      const fx = analysis.evalF(cleanX);
      const { fxx } = analysis.evalSecondPartials(cleanX);
      const localScale = Math.max(1e-18, estimateLocalDerivativeScale1D(analysis, cleanX), maxGridG);
      const secondDerivEps = Math.max(1e-15, 1e-7 * localScale);

      let classification: StationaryPoint1D['classification'] =
        'Inconclusive — Higher-Order or Sign Test Required';
      let evidenceNote =
        'Numerical root estimate (bisection / golden-section); second-derivative test applied.';

      if (fxx > secondDerivEps) {
        classification = 'Local Minimum';
        evidenceNote = `f''(x*) = ${fxx.toExponential(3)} > 0: second-derivative test indicates strict local minimum.`;
      } else if (fxx < -secondDerivEps) {
        classification = 'Local Maximum';
        evidenceNote = `f''(x*) = ${fxx.toExponential(3)} < 0: second-derivative test indicates strict local maximum.`;
      } else {
        // f''(x*) ≈ 0: second-derivative test is INCONCLUSIVE; apply First-Derivative Sign Test
        const delta = Math.max(1e-4, 1e-3 * Math.max(1, Math.abs(cleanX)));
        const gLeft = evalG(cleanX - delta);
        const gRight = evalG(cleanX + delta);
        const signTol = Math.max(1e-18, 1e-12 * localScale);
        if (Number.isFinite(gLeft) && Number.isFinite(gRight)) {
          if (gLeft < -signTol && gRight > signTol) {
            classification = 'Local Minimum (Higher-Order)';
            evidenceNote =
              "f''(x*) ≈ 0 (second-derivative test inconclusive), but f' changes - to + across x*: numerical sign test indicates a local minimum (e.g. x^4).";
          } else if (gLeft > signTol && gRight < -signTol) {
            classification = 'Local Maximum (Higher-Order)';
            evidenceNote =
              "f''(x*) ≈ 0 (second-derivative test inconclusive), but f' changes + to - across x*: numerical sign test indicates a local maximum (e.g. -x^4).";
          } else if (
            (gLeft > signTol && gRight > signTol) ||
            (gLeft < -signTol && gRight < -signTol)
          ) {
            classification = "Inflection Point (f''=0)";
            evidenceNote =
              "f''(x*) ≈ 0 and f' keeps constant nonzero sign across x*: numerical sign test indicates a stationary inflection point (e.g. x^3).";
          } else {
            classification = 'Inconclusive — Higher-Order or Sign Test Required';
            evidenceNote =
              "f''(x*) ≈ 0 and first-derivative sign test is numerically indeterminate; verify analytically.";
          }
        }
      }

      return {
        x: cleanX,
        fx,
        fSecond: fxx,
        classification,
        evidenceNote,
      };
    })
    .filter((pt) => Number.isFinite(pt.fx) && Math.abs(evalG(pt.x)) <= rootResidualTol);
}

export interface GridConvexitySummary {
  xs: number[];
  ys: number[];
  minEigenGrid: number[][];
  bound: number;
  gridResolution: number;
  validCount: number;
  invalidCount: number;
  totalCount: number;
  coveragePct: number;
  globalClassification:
    | 'Strictly Convex on Grid'
    | 'Convex on Grid'
    | 'Strictly Concave on Grid'
    | 'Concave on Grid'
    | 'Non-Convex (Mixed Curvature)'
    | 'Partially Undefined on Grid'
    | 'Insufficient Domain Coverage'
    | 'Undefined on Grid';
  minEigenvalue: number;
  maxEigenvalue: number;
  evidenceDisclaimer: string;
}

/**
 * Evaluates Hessian eigenvalues across a 2D grid [-bound, bound]^2.
 * Explicitly counts valid and invalid domain points and refuses to make
 * a global grid convexity claim when any region is undefined.
 */
export function scanGridConvexity2D(
  analysis: ExpressionAnalysis,
  bound = 4,
  gridN = 21
): GridConvexitySummary {
  const xs: number[] = [];
  const ys: number[] = [];
  const minEigenGrid: number[][] = [];
  let globalMinEig = Infinity;
  let globalMaxEig = -Infinity;
  let validCount = 0;
  let invalidCount = 0;

  for (let i = 0; i < gridN; i++) {
    const v = -bound + (i / (gridN - 1)) * (2 * bound);
    xs.push(v);
    ys.push(v);
  }

  for (let j = 0; j < gridN; j++) {
    const row: number[] = [];
    for (let i = 0; i < gridN; i++) {
      const h = analyzeHessian2D(analysis, xs[i], ys[j]);
      const lMin = Math.min(h.eigenvalues[0], h.eigenvalues[1]);
      const lMax = Math.max(h.eigenvalues[0], h.eigenvalues[1]);
      if (Number.isFinite(lMin) && Number.isFinite(lMax)) {
        validCount += 1;
        globalMinEig = Math.min(globalMinEig, lMin);
        globalMaxEig = Math.max(globalMaxEig, lMax);
        row.push(lMin);
      } else {
        invalidCount += 1;
        row.push(Number.NaN);
      }
    }
    minEigenGrid.push(row);
  }

  const totalCount = gridN * gridN;
  const coveragePct = totalCount > 0 ? (validCount / totalCount) * 100 : 0;

  const maxAbsEig =
    Number.isFinite(globalMinEig) && Number.isFinite(globalMaxEig)
      ? Math.max(Math.abs(globalMinEig), Math.abs(globalMaxEig))
      : 0;
  const eps = Math.max(1e-15, 1e-9 * maxAbsEig);

  let globalClassification: GridConvexitySummary['globalClassification'];
  if (validCount === 0 || !Number.isFinite(globalMinEig) || !Number.isFinite(globalMaxEig)) {
    globalClassification = 'Undefined on Grid';
  } else if (invalidCount > 0) {
    globalClassification =
      coveragePct < 50 ? 'Insufficient Domain Coverage' : 'Partially Undefined on Grid';
  } else if (globalMinEig > eps) {
    globalClassification = 'Strictly Convex on Grid';
  } else if (globalMinEig >= -eps && globalMaxEig >= -eps) {
    globalClassification = 'Convex on Grid';
  } else if (globalMaxEig < -eps) {
    globalClassification = 'Strictly Concave on Grid';
  } else if (globalMaxEig <= eps) {
    globalClassification = 'Concave on Grid';
  } else {
    globalClassification = 'Non-Convex (Mixed Curvature)';
  }

  const evidenceDisclaimer =
    invalidCount > 0
      ? `Only ${validCount}/${totalCount} (${coveragePct.toFixed(1)}%) points in [-${bound}, ${bound}]² are in the real differentiable domain; no global convexity claim can be made across invalid regions.`
      : `Finite ${gridN}×${gridN} sample on [-${bound}, ${bound}]² provides numerical evidence only; continuous convexity requires H(X) ⪰ 0 everywhere on a convex domain.`;

  return {
    xs,
    ys,
    minEigenGrid,
    bound,
    gridResolution: gridN,
    validCount,
    invalidCount,
    totalCount,
    coveragePct,
    globalClassification,
    minEigenvalue: globalMinEig,
    maxEigenvalue: globalMaxEig,
    evidenceDisclaimer,
  };
}

export interface CriticalPoint2D {
  x: number;
  y: number;
  fxy: number;
  hessian: HessianAnalysis2D;
  iterations: number;
  usedRegularization: boolean;
  converged: boolean;
}

export interface CriticalPointCandidateDiagnostic {
  seedX: number;
  seedY: number;
  finalX: number;
  finalY: number;
  converged: boolean;
  iterations: number;
  finalGradNorm: number;
  usedRegularization: boolean;
  failureReason?: string;
}

export interface CriticalPointSearchSummary {
  points: CriticalPoint2D[];
  candidates: CriticalPointCandidateDiagnostic[];
  bound: number;
  seedResolution: number;
  disclaimer: string;
}

/**
 * Solves (H + lambda*I) * step = grad safely via partial pivoting,
 * falling back cleanly if matrix remains singular/ill-conditioned.
 */
function solve2x2Regularized(
  fxx: number,
  fxy: number,
  fyy: number,
  gx: number,
  gy: number
): { stepX: number; stepY: number; usedRegularization: boolean } | null {
  const frob = Math.hypot(fxx, fxy, fxy, fyy);
  const shifts = [0, Math.max(1e-6, 1e-4 * frob), Math.max(1e-3, 1e-2 * frob), 1e-1 * Math.max(1, frob)];

  for (let idx = 0; idx < shifts.length; idx++) {
    const mu = shifts[idx];
    const a = fxx + mu;
    const d = fyy + mu;
    const b = fxy;
    const det = a * d - b * b;
    const scale = Math.max(1e-30, Math.hypot(a, b, b, d));
    // Require determinant well away from floating-point singularity relative to matrix scale^2
    if (Number.isFinite(det) && Math.abs(det) > 1e-10 * scale * scale) {
      const stepX = (d * gx - b * gy) / det;
      const stepY = (-b * gx + a * gy) / det;
      if (Number.isFinite(stepX) && Number.isFinite(stepY)) {
        return { stepX, stepY, usedRegularization: idx > 0 };
      }
    }
  }
  return null;
}

/**
 * Detailed critical-point finder using multi-seed Backtracking Damped Newton
 * with Levenberg-Marquardt Hessian regularization for singular/ill-conditioned Hessians.
 */
export function findCriticalPoints2DDetailed(
  analysis: ExpressionAnalysis,
  bound = 4,
  seedResolution = 7,
  tolConfig: NumericalToleranceConfig = {}
): CriticalPointSearchSummary {
  const found: CriticalPoint2D[] = [];
  const candidates: CriticalPointCandidateDiagnostic[] = [];
  const seeds = Math.max(3, Math.min(15, Math.round(seedResolution)));

  // Scale-aware gradient tolerance sampled over the search box
  let maxBoxGrad = 0;
  for (let i = 0; i < seeds; i++) {
    for (let j = 0; j < seeds; j++) {
      const sx = -bound + (i / (seeds - 1)) * (2 * bound);
      const sy = -bound + (j / (seeds - 1)) * (2 * bound);
      const [gx, gy] = analysis.evalGrad(sx, sy);
      const gn = Math.hypot(gx, gy);
      if (Number.isFinite(gn) && gn > maxBoxGrad) maxBoxGrad = gn;
    }
  }

  const absFloor = tolConfig.absTol ?? 1e-15;
  const relScale = Math.max(absFloor, maxBoxGrad);
  const stopGradTol = Math.max(absFloor, 1e-10 * relScale);
  const acceptGradTol = Math.max(absFloor, 1e-5 * relScale);
  const dedupTol = Math.max(1e-6, 2e-3 * bound);

  for (let i = 0; i < seeds; i++) {
    for (let j = 0; j < seeds; j++) {
      const seedX = -bound + (i / (seeds - 1)) * (2 * bound);
      const seedY = -bound + (j / (seeds - 1)) * (2 * bound);
      let x = seedX;
      let y = seedY;
      let iterUsed = 0;
      let usedRegAny = false;
      let failureReason: string | undefined;

      for (let iter = 0; iter < 30; iter++) {
        const [gx, gy] = analysis.evalGrad(x, y);
        const gn = Math.hypot(gx, gy);
        if (!Number.isFinite(gn)) {
          failureReason = 'Out of real gradient domain';
          break;
        }
        if (gn <= stopGradTol) {
          break;
        }

        const { fxx, fyy, fxy } = analysis.evalSecondPartials(x, y);
        if (!Number.isFinite(fxx) || !Number.isFinite(fyy) || !Number.isFinite(fxy)) {
          failureReason = 'Undefined Hessian partial derivatives';
          break;
        }

        const solved = solve2x2Regularized(fxx, fxy, fyy, gx, gy);
        let dirX: number;
        let dirY: number;
        if (solved) {
          dirX = -solved.stepX;
          dirY = -solved.stepY;
          if (solved.usedRegularization) usedRegAny = true;
        } else {
          // Safe gradient-descent fallback on ||grad||^2 when Hessian is identically singular
          const unitScale = Math.min(0.5 * bound, 1) / Math.max(1e-12, gn);
          dirX = -gx * unitScale;
          dirY = -gy * unitScale;
          usedRegAny = true;
        }

        // Backtracking line search decreasing ||grad(x, y)||^2
        let accepted = false;
        let stepSize = 1.0;
        const currNormSq = gn * gn;
        for (let ls = 0; ls < 12; ls++) {
          const candX = x + stepSize * dirX;
          const candY = y + stepSize * dirY;
          if (
            Number.isFinite(candX) &&
            Number.isFinite(candY) &&
            Math.hypot(candX, candY) <= bound * 2.5
          ) {
            const [cgx, cgy] = analysis.evalGrad(candX, candY);
            const cgn = Math.hypot(cgx, cgy);
            if (Number.isFinite(cgn) && cgn * cgn <= currNormSq * (1 - 1e-4 * stepSize) + absFloor) {
              x = candX;
              y = candY;
              accepted = true;
              break;
            }
          }
          stepSize *= 0.5;
        }

        iterUsed = iter + 1;
        if (!accepted) {
          failureReason = 'Backtracking line search stalled without reducing ‖∇f‖';
          break;
        }
      }

      const [gxEnd, gyEnd] = analysis.evalGrad(x, y);
      const finalGradNorm = Math.hypot(gxEnd, gyEnd);
      const inBox = Number.isFinite(x) && Number.isFinite(y) && Math.abs(x) <= bound && Math.abs(y) <= bound;
      const converged = inBox && Number.isFinite(finalGradNorm) && finalGradNorm <= acceptGradTol;

      if (!converged && !failureReason) {
        failureReason = !inBox
          ? 'Iterates exited search box [−R, R]²'
          : `Stopped at ‖∇f‖ = ${Number.isFinite(finalGradNorm) ? finalGradNorm.toExponential(2) : 'NaN'}`;
      }

      candidates.push({
        seedX,
        seedY,
        finalX: x,
        finalY: y,
        converged,
        iterations: iterUsed,
        finalGradNorm,
        usedRegularization: usedRegAny,
        failureReason,
      });

      if (!converged) continue;

      const cleanX = Math.abs(x) < 1e-9 ? 0 : x;
      const cleanY = Math.abs(y) < 1e-9 ? 0 : y;

      if (!found.some((pt) => Math.hypot(pt.x - cleanX, pt.y - cleanY) < dedupTol)) {
        const fxyVal = analysis.evalF(cleanX, cleanY);
        if (Number.isFinite(fxyVal)) {
          found.push({
            x: cleanX,
            y: cleanY,
            fxy: fxyVal,
            hessian: analyzeHessian2D(analysis, cleanX, cleanY, tolConfig),
            iterations: iterUsed,
            usedRegularization: usedRegAny,
            converged: true,
          });
        }
      }
    }
  }

  return {
    points: found,
    candidates,
    bound,
    seedResolution: seeds,
    disclaimer: `Approximate numerical roots from ${seeds}×${seeds} starting seeds via backtracking damped Newton with Hessian regularization. Never proves all critical points in [-${bound}, ${bound}]² or ℝ² were found.`,
  };
}

/**
 * Convenience wrapper returning deduplicated approximate critical points in [-bound, bound]^2.
 */
export function findCriticalPoints2D(
  analysis: ExpressionAnalysis,
  bound = 4,
  seedResolution = 7,
  tolConfig: NumericalToleranceConfig = {}
): CriticalPoint2D[] {
  return findCriticalPoints2DDetailed(analysis, bound, seedResolution, tolConfig).points;
}

export interface MultivariableSurfaceGrid {
  gx: number[];
  gy: number[];
  gz: number[][];
  gradMag: number[][];
  gradMagLog: number[][];
  minGradNorm: number;
  maxGradNorm: number;
}

export function buildMultivariableSurfaceAndGradGrid(
  analysis: ExpressionAnalysis,
  domainBound: number,
  gridN = 45
): MultivariableSurfaceGrid {
  const gx: number[] = [];
  const gy: number[] = [];
  const gz: number[][] = [];
  const gradMag: number[][] = [];
  const gradMagLog: number[][] = [];
  let minGradNorm = Infinity;
  let maxGradNorm = -Infinity;

  for (let i = 0; i < gridN; i++) {
    const v = -domainBound + (i / (gridN - 1)) * (2 * domainBound);
    gx.push(v);
    gy.push(v);
  }
  for (let j = 0; j < gridN; j++) {
    const rowZ: number[] = [];
    const rowGrad: number[] = [];
    const rowGradLog: number[] = [];
    for (let i = 0; i < gridN; i++) {
      const val = analysis.evalF(gx[i], gy[j]);
      const inDomain = Number.isFinite(val) && Math.abs(val) < 1e4;
      rowZ.push(inDomain ? val : NaN);

      const [dfx, dfy] = analysis.evalGrad(gx[i], gy[j]);
      const norm = Math.hypot(dfx, dfy);
      if (inDomain && Number.isFinite(norm) && norm < 1e5) {
        rowGrad.push(norm);
        rowGradLog.push(Math.log10(1 + norm));
        if (norm < minGradNorm) minGradNorm = norm;
        if (norm > maxGradNorm) maxGradNorm = norm;
      } else {
        rowGrad.push(NaN);
        rowGradLog.push(NaN);
      }
    }
    gz.push(rowZ);
    gradMag.push(rowGrad);
    gradMagLog.push(rowGradLog);
  }

  return {
    gx,
    gy,
    gz,
    gradMag,
    gradMagLog,
    minGradNorm: Number.isFinite(minGradNorm) ? minGradNorm : 0,
    maxGradNorm: Number.isFinite(maxGradNorm) ? maxGradNorm : 0,
  };
}

