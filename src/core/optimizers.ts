import { analyzeExpression } from './mathematics';
import { validateOptimizerParams } from './validation';

export type OptimizerAlgorithm = 'gd' | 'momentum' | 'rmsprop' | 'adam';

export type DescentMode = 'classical' | 'subgradient';

export type ConvergenceStatus =
  | 'converged_grad'
  | 'converged_step'
  | 'max_iterations'
  | 'diverged'
  | 'derivative_undefined'
  | 'numerical_error';

export interface IterationRecord1D {
  iteration: number;
  x: number;
  fx: number;
  grad: number;
  absGrad: number;
  stepDelta: number;
  isSubgradient?: boolean;
}

export interface GradientDescentResult1D {
  expression: string;
  latexF: string;
  dfDxLatex: string;
  descentMode: DescentMode;
  alpha: number;
  x0: number;
  maxIterations: number;
  tolerance: number;
  effectiveTolerance: number;
  history: IterationRecord1D[];
  finalX: number;
  finalFx: number;
  finalGrad: number;
  totalIterations: number;
  status: ConvergenceStatus;
  statusLabel: string;
  explanation: string;
}

export interface IterationRecord2D {
  iteration: number;
  x: number;
  y: number;
  fxy: number;
  gradX: number;
  gradY: number;
  gradNorm: number;
  stepDelta: number;
}

export interface GradientDescentResult2D {
  expression: string;
  algorithm: OptimizerAlgorithm;
  latexF: string;
  dfDxLatex: string;
  dfDyLatex: string;
  alpha: number;
  x0: number;
  y0: number;
  maxIterations: number;
  tolerance: number;
  effectiveTolerance: number;
  history: IterationRecord2D[];
  finalX: number;
  finalY: number;
  finalFxy: number;
  finalGradNorm: number;
  totalIterations: number;
  status: ConvergenceStatus;
  statusLabel: string;
  explanation: string;
}

export interface OptimizerHyperparams {
  beta?: number; // Momentum factor (default 0.9)
  rho?: number; // RMSProp decay (default 0.9)
  beta1?: number; // Adam first moment (default 0.9)
  beta2?: number; // Adam second moment (default 0.999)
  epsilon?: number; // Numerical stability epsilon (default 1e-8)
}

export type StoppingCriterion = 'both' | 'gradient' | 'step' | 'fixed';

const DIVERGENCE_COORD_LIMIT = 1e8;
const DIVERGENCE_VALUE_LIMIT = 1e14;

/**
 * Evaluates subgradient bounds around a non-differentiable point x where f(x) is finite
 * but the symbolic derivative returned NaN (e.g. f(x) = |x| at x = 0).
 */
function resolveSubgradient1D(
  evalF: (x: number) => number,
  evalG: (x: number) => number,
  x: number
): { g: number; leftSlope: number; rightSlope: number; bracketsZero: boolean } {
  const delta = 1e-7;
  let leftSlope = evalG(x - delta);
  let rightSlope = evalG(x + delta);

  if (!Number.isFinite(leftSlope) || !Number.isFinite(rightSlope)) {
    const fx = evalF(x);
    const fL = evalF(x - delta);
    const fR = evalF(x + delta);
    if (Number.isFinite(fx) && Number.isFinite(fL)) leftSlope = (fx - fL) / delta;
    if (Number.isFinite(fx) && Number.isFinite(fR)) rightSlope = (fR - fx) / delta;
  }

  if (Number.isFinite(leftSlope) && Number.isFinite(rightSlope)) {
    const lo = Math.min(leftSlope, rightSlope);
    const hi = Math.max(leftSlope, rightSlope);
    if (lo <= 0 && hi >= 0) {
      return { g: 0, leftSlope, rightSlope, bracketsZero: true };
    }
    return { g: 0.5 * (leftSlope + rightSlope), leftSlope, rightSlope, bracketsZero: false };
  }

  return { g: Number.NaN, leftSlope, rightSlope, bracketsZero: false };
}

/**
 * Genuine 1D Gradient Descent (and optional Subgradient Descent) from scratch:
 * x(n+1) = x(n) - alpha * g(n)
 */
export function runGradientDescent1D(
  rawExpr: string,
  x0: number,
  alpha: number,
  maxIterations = 100,
  tolerance = 1e-6,
  stoppingCriterion: StoppingCriterion = 'both',
  descentMode: DescentMode = 'classical'
): GradientDescentResult1D {
  const paramCheck = validateOptimizerParams({
    alpha,
    maxIterations,
    tolerance,
    x0,
  });
  if (!paramCheck.valid) {
    throw new Error(paramCheck.error);
  }

  const analysis = analyzeExpression(rawExpr, { allowedDimensions: [1] });
  const history: IterationRecord1D[] = [];

  let x = x0;
  let fx = analysis.evalF(x);
  let grad = analysis.evalGrad(x)[0];
  let usedSubgradAtInit = false;

  if (!Number.isFinite(fx)) {
    return {
      expression: analysis.normalized,
      latexF: analysis.latexF,
      dfDxLatex: analysis.dfDxLatex,
      descentMode,
      alpha,
      x0,
      maxIterations,
      tolerance,
      effectiveTolerance: tolerance,
      history: [],
      finalX: x0,
      finalFx: fx,
      finalGrad: grad,
      totalIterations: 0,
      status: 'numerical_error',
      statusLabel: 'Out of Real Domain at Initialization',
      explanation: `f(x) is undefined or non-finite at x0 = ${x0}. Choose a starting point inside the domain.`,
    };
  }

  if (!Number.isFinite(grad)) {
    if (descentMode === 'classical') {
      return {
        expression: analysis.normalized,
        latexF: analysis.latexF,
        dfDxLatex: analysis.dfDxLatex,
        descentMode,
        alpha,
        x0,
        maxIterations,
        tolerance,
        effectiveTolerance: tolerance,
        history: [
          {
            iteration: 0,
            x,
            fx,
            grad: Number.NaN,
            absGrad: Number.NaN,
            stepDelta: 0,
          },
        ],
        finalX: x0,
        finalFx: fx,
        finalGrad: Number.NaN,
        totalIterations: 0,
        status: 'derivative_undefined',
        statusLabel: 'Classical Derivative Undefined at x₀',
        explanation: `f(${x0}) = ${fx.toFixed(4)} is finite, but the ordinary derivative f'(${x0}) does not exist (non-differentiable corner/kink). Switch to Subgradient Descent to use g ∈ ∂f(${x0}).`,
      };
    }

    const sub = resolveSubgradient1D((xv) => analysis.evalF(xv), (xv) => analysis.evalGrad(xv)[0], x);
    if (!Number.isFinite(sub.g)) {
      return {
        expression: analysis.normalized,
        latexF: analysis.latexF,
        dfDxLatex: analysis.dfDxLatex,
        descentMode,
        alpha,
        x0,
        maxIterations,
        tolerance,
        effectiveTolerance: tolerance,
        history: [],
        finalX: x0,
        finalFx: fx,
        finalGrad: Number.NaN,
        totalIterations: 0,
        status: 'numerical_error',
        statusLabel: 'Subgradient Undefined at x₀',
        explanation: `Neither derivative nor finite subgradient could be evaluated at x0 = ${x0}.`,
      };
    }
    grad = sub.g;
    usedSubgradAtInit = true;
    if (sub.bracketsZero) {
      history.push({
        iteration: 0,
        x,
        fx,
        grad: 0,
        absGrad: 0,
        stepDelta: 0,
        isSubgradient: true,
      });
      return {
        expression: analysis.normalized,
        latexF: analysis.latexF,
        dfDxLatex: analysis.dfDxLatex,
        descentMode,
        alpha,
        x0,
        maxIterations,
        tolerance,
        effectiveTolerance: tolerance,
        history,
        finalX: x,
        finalFx: fx,
        finalGrad: 0,
        totalIterations: 0,
        status: 'converged_grad',
        statusLabel: 'Optimality Reached (0 ∈ Subdifferential ∂f(x))',
        explanation: `Ordinary f'(${x}) is undefined, with left/right slopes [${sub.leftSlope.toFixed(2)}, ${sub.rightSlope.toFixed(2)}] bracketing 0. Selecting subgradient g = 0 ∈ ∂f(${x}) satisfies subgradient optimality (g = 0 is a subgradient choice, not an ordinary derivative).`,
      };
    }
  }

  // Scale-aware gradient stopping threshold: shrinks gracefully for tiny rescalings (e.g. 1e-12*x^2)
  // while keeping identical behavior for |grad0| >= 1.
  const initGradScale = Math.abs(grad);
  const effectiveGradTol =
    initGradScale > 0
      ? Math.min(tolerance, Math.max(1e-15, tolerance * Math.min(1, initGradScale)))
      : tolerance;

  history.push({
    iteration: 0,
    x,
    fx,
    grad,
    absGrad: Math.abs(grad),
    stepDelta: 0,
    isSubgradient: usedSubgradAtInit,
  });

  if (
    stoppingCriterion !== 'fixed' &&
    stoppingCriterion !== 'step' &&
    Math.abs(grad) <= effectiveGradTol
  ) {
    return {
      expression: analysis.normalized,
      latexF: analysis.latexF,
      dfDxLatex: analysis.dfDxLatex,
      descentMode,
      alpha,
      x0,
      maxIterations,
      tolerance,
      effectiveTolerance: effectiveGradTol,
      history,
      finalX: x,
      finalFx: fx,
      finalGrad: grad,
      totalIterations: 0,
      status: 'converged_grad',
      statusLabel: 'Converged at Initial Point',
      explanation: `Initial point x0 = ${x0} already satisfies |f'(x0)| <= ${effectiveGradTol.toExponential(1)}.`,
    };
  }

  let status: ConvergenceStatus = 'max_iterations';
  let statusLabel = 'Maximum Iterations Reached';
  let explanation = `Completed ${maxIterations} iterations without reaching stopping tolerance ${effectiveGradTol.toExponential(1)}.`;

  for (let n = 1; n <= maxIterations; n++) {
    const nextX = x - alpha * grad;

    if (!Number.isFinite(nextX) || Math.abs(nextX) > DIVERGENCE_COORD_LIMIT) {
      status = 'diverged';
      statusLabel = 'Diverged (Coordinate Overflow)';
      explanation = `Sequence diverged at iteration ${n}: |x(${n})| exceeded ${DIVERGENCE_COORD_LIMIT.toExponential(0)}. Learning rate alpha = ${alpha} is too large for local curvature.`;
      break;
    }

    const nextFx = analysis.evalF(nextX);
    let nextGrad = analysis.evalGrad(nextX)[0];
    let stepIsSubgrad = false;

    if (!Number.isFinite(nextFx) || Math.abs(nextFx) > DIVERGENCE_VALUE_LIMIT) {
      status = 'numerical_error';
      statusLabel =
        Math.abs(nextFx) > DIVERGENCE_VALUE_LIMIT
          ? 'Diverged (Function Overflow)'
          : 'Stopped (Left Real Function Domain)';
      if (Math.abs(nextFx) > DIVERGENCE_VALUE_LIMIT) status = 'diverged';
      explanation = `Iteration ${n} reached x = ${nextX.toFixed(4)} where f(x) is undefined or exceeded numeric bounds.`;
      break;
    }

    if (!Number.isFinite(nextGrad)) {
      const stepDelta = Math.abs(nextX - x);
      if (descentMode === 'classical') {
        x = nextX;
        fx = nextFx;
        grad = Number.NaN;
        history.push({
          iteration: n,
          x,
          fx,
          grad: Number.NaN,
          absGrad: Number.NaN,
          stepDelta,
        });
        status = 'derivative_undefined';
        statusLabel = 'Stopped: Ordinary Derivative Undefined at Corner/Kink';
        explanation = `Iterate reached x_${n} = ${nextX.toFixed(6)} where f(x) is finite (${nextFx.toFixed(6)}) but the ordinary derivative f'(x) does not exist. Classical Gradient Descent cannot continue; switch to Subgradient Descent to explore ∂f(${nextX.toFixed(4)}).`;
        break;
      }

      // Subgradient Descent mode at corner/kink
      const sub = resolveSubgradient1D((xv) => analysis.evalF(xv), (xv) => analysis.evalGrad(xv)[0], nextX);
      if (!Number.isFinite(sub.g)) {
        status = 'numerical_error';
        statusLabel = 'Stopped (Subgradient Evaluation Failed)';
        explanation = `Could not determine subgradient at x_${n} = ${nextX.toFixed(6)}.`;
        break;
      }
      nextGrad = sub.g;
      stepIsSubgrad = true;
      if (sub.bracketsZero) {
        x = nextX;
        fx = nextFx;
        grad = 0;
        history.push({
          iteration: n,
          x,
          fx,
          grad: 0,
          absGrad: 0,
          stepDelta,
          isSubgradient: true,
        });
        status = 'converged_grad';
        statusLabel = 'Optimality Reached (0 ∈ Subdifferential ∂f(x))';
        explanation = `Reached non-differentiable corner x_${n} = ${nextX.toFixed(6)} where ∂f(x) = [${Math.min(sub.leftSlope, sub.rightSlope).toFixed(2)}, ${Math.max(sub.leftSlope, sub.rightSlope).toFixed(2)}]. Choosing subgradient g = 0 ∈ ∂f(x) terminates Subgradient Descent (0 is a subgradient, not an ordinary derivative).`;
        break;
      }
    }

    const stepDelta = Math.abs(nextX - x);
    x = nextX;
    fx = nextFx;
    grad = nextGrad;

    history.push({
      iteration: n,
      x,
      fx,
      grad,
      absGrad: Math.abs(grad),
      stepDelta,
      isSubgradient: stepIsSubgrad,
    });

    if (
      (stoppingCriterion === 'both' || stoppingCriterion === 'gradient') &&
      Math.abs(grad) <= effectiveGradTol
    ) {
      status = 'converged_grad';
      statusLabel = 'Converged (Gradient Tolerance)';
      explanation = `Stopped at iteration ${n} because |f'(x_${n})| = ${Math.abs(grad).toExponential(3)} <= ${effectiveGradTol.toExponential(1)}.`;
      break;
    }

    const stepTol = stoppingCriterion === 'step' ? tolerance : tolerance * 1e-3;
    if (
      (stoppingCriterion === 'both' || stoppingCriterion === 'step') &&
      stepDelta <= stepTol &&
      n > 1
    ) {
      status = 'converged_step';
      statusLabel = 'Converged (Step Size Tolerance)';
      explanation = `Stopped at iteration ${n} because step change |x_${n} - x_${n - 1}| = ${stepDelta.toExponential(3)} fell below threshold.`;
      break;
    }
  }

  // Detect clear unbounded coordinate & gradient growth within maxIterations (both +∞ and -∞ blowup)
  if (
    status === 'max_iterations' &&
    history.length >= 6 &&
    Number.isFinite(history[history.length - 1].absGrad) &&
    Number.isFinite(history[0].absGrad) &&
    history[history.length - 1].absGrad > history[0].absGrad * 10 &&
    Math.abs(x) > Math.max(10, Math.abs(x0) * 10) &&
    Math.abs(x) > Math.abs(history[history.length - 4].x) * 1.2 &&
    history[history.length - 1].absGrad > history[history.length - 4].absGrad * 1.2
  ) {
    status = 'diverged';
    statusLabel = 'Diverged (Unbounded Growth)';
    explanation = `Iterate magnitudes grew unboundedly from |x0|=${Math.abs(x0)} to |x_${history.length - 1}|=${Math.abs(x).toExponential(3)} with alpha = ${alpha}.`;
  }

  return {
    expression: analysis.normalized,
    latexF: analysis.latexF,
    dfDxLatex: analysis.dfDxLatex,
    descentMode,
    alpha,
    x0,
    maxIterations,
    tolerance,
    effectiveTolerance: effectiveGradTol,
    history,
    finalX: x,
    finalFx: fx,
    finalGrad: grad,
    totalIterations: history.length - 1,
    status,
    statusLabel,
    explanation,
  };
}

/**
 * Genuine multivariable optimization from scratch supporting:
 * Batch GD, Momentum, RMSProp, and Adam.
 */
export function runGradientDescent2D(
  rawExpr: string,
  x0: number,
  y0: number,
  alpha: number,
  maxIterations = 100,
  tolerance = 1e-6,
  algorithm: OptimizerAlgorithm = 'gd',
  hyperparams: OptimizerHyperparams = {},
  stoppingCriterion: StoppingCriterion = 'both'
): GradientDescentResult2D {
  const paramCheck = validateOptimizerParams({
    alpha,
    maxIterations,
    tolerance,
    x0,
    y0,
  });
  if (!paramCheck.valid) {
    throw new Error(paramCheck.error);
  }

  const analysis = analyzeExpression(rawExpr, { allowedDimensions: [1, 2] });
  const beta = hyperparams.beta ?? 0.9;
  const rho = hyperparams.rho ?? 0.9;
  const beta1 = hyperparams.beta1 ?? 0.9;
  const beta2 = hyperparams.beta2 ?? 0.999;
  const epsilon = hyperparams.epsilon ?? 1e-8;

  const history: IterationRecord2D[] = [];
  let x = x0;
  let y = y0;
  let fxy = analysis.evalF(x, y);
  let [gx, gy] = analysis.evalGrad(x, y);
  let gradNorm = Math.hypot(gx, gy);

  if (!Number.isFinite(fxy) || !Number.isFinite(gradNorm)) {
    return {
      expression: analysis.normalized,
      algorithm,
      latexF: analysis.latexF,
      dfDxLatex: analysis.dfDxLatex,
      dfDyLatex: analysis.dfDyLatex,
      alpha,
      x0,
      y0,
      maxIterations,
      tolerance,
      effectiveTolerance: tolerance,
      history: [],
      finalX: x0,
      finalY: y0,
      finalFxy: fxy,
      finalGradNorm: gradNorm,
      totalIterations: 0,
      status: 'numerical_error',
      statusLabel: 'Numerical Error at Initialization',
      explanation: `Function or gradient is undefined at (${x0}, ${y0}).`,
    };
  }

  const effectiveGradTol =
    gradNorm > 0
      ? Math.min(tolerance, Math.max(1e-15, tolerance * Math.min(1, gradNorm)))
      : tolerance;

  history.push({
    iteration: 0,
    x,
    y,
    fxy,
    gradX: gx,
    gradY: gy,
    gradNorm,
    stepDelta: 0,
  });

  if (
    stoppingCriterion !== 'fixed' &&
    stoppingCriterion !== 'step' &&
    gradNorm <= effectiveGradTol
  ) {
    return {
      expression: analysis.normalized,
      algorithm,
      latexF: analysis.latexF,
      dfDxLatex: analysis.dfDxLatex,
      dfDyLatex: analysis.dfDyLatex,
      alpha,
      x0,
      y0,
      maxIterations,
      tolerance,
      effectiveTolerance: effectiveGradTol,
      history,
      finalX: x,
      finalY: y,
      finalFxy: fxy,
      finalGradNorm: gradNorm,
      totalIterations: 0,
      status: 'converged_grad',
      statusLabel: 'Converged at Initial Point',
      explanation: `Initial gradient norm ||grad f|| = ${gradNorm.toExponential(3)} <= ${effectiveGradTol.toExponential(1)}.`,
    };
  }

  // Optimizer state vectors
  let vx = 0;
  let vy = 0;
  let sx = 0;
  let sy = 0;
  let mx = 0;
  let my = 0;

  let status: ConvergenceStatus = 'max_iterations';
  let statusLabel = 'Maximum Iterations Reached';
  let explanation = `Completed ${maxIterations} iterations with ${algorithm.toUpperCase()}.`;

  for (let n = 1; n <= maxIterations; n++) {
    let nextX = x;
    let nextY = y;

    if (algorithm === 'gd') {
      nextX = x - alpha * gx;
      nextY = y - alpha * gy;
    } else if (algorithm === 'momentum') {
      vx = beta * vx - alpha * gx;
      vy = beta * vy - alpha * gy;
      nextX = x + vx;
      nextY = y + vy;
    } else if (algorithm === 'rmsprop') {
      sx = rho * sx + (1 - rho) * gx * gx;
      sy = rho * sy + (1 - rho) * gy * gy;
      nextX = x - (alpha / (Math.sqrt(sx) + epsilon)) * gx;
      nextY = y - (alpha / (Math.sqrt(sy) + epsilon)) * gy;
    } else if (algorithm === 'adam') {
      mx = beta1 * mx + (1 - beta1) * gx;
      my = beta1 * my + (1 - beta1) * gy;
      sx = beta2 * sx + (1 - beta2) * gx * gx;
      sy = beta2 * sy + (1 - beta2) * gy * gy;
      const mxHat = mx / (1 - Math.pow(beta1, n));
      const myHat = my / (1 - Math.pow(beta1, n));
      const sxHat = sx / (1 - Math.pow(beta2, n));
      const syHat = sy / (1 - Math.pow(beta2, n));
      nextX = x - (alpha / (Math.sqrt(sxHat) + epsilon)) * mxHat;
      nextY = y - (alpha / (Math.sqrt(syHat) + epsilon)) * myHat;
    }

    if (
      !Number.isFinite(nextX) ||
      !Number.isFinite(nextY) ||
      Math.hypot(nextX, nextY) > DIVERGENCE_COORD_LIMIT
    ) {
      status = 'diverged';
      statusLabel = 'Diverged (Coordinate Overflow)';
      explanation = `Coordinates exceeded safe bounds at iteration ${n} under ${algorithm.toUpperCase()} with alpha = ${alpha}.`;
      break;
    }

    const nextFxy = analysis.evalF(nextX, nextY);
    const [nextGx, nextGy] = analysis.evalGrad(nextX, nextY);
    const nextGradNorm = Math.hypot(nextGx, nextGy);

    if (
      !Number.isFinite(nextFxy) ||
      !Number.isFinite(nextGradNorm) ||
      Math.abs(nextFxy) > DIVERGENCE_VALUE_LIMIT
    ) {
      status = Math.abs(nextFxy) > DIVERGENCE_VALUE_LIMIT ? 'diverged' : 'numerical_error';
      statusLabel =
        status === 'diverged'
          ? 'Diverged (Function Overflow)'
          : 'Stopped (Out of Domain / Non-Differentiable)';
      explanation = `Objective value or gradient left safe real domain at iteration ${n}.`;
      break;
    }

    const stepDelta = Math.hypot(nextX - x, nextY - y);
    x = nextX;
    y = nextY;
    fxy = nextFxy;
    gx = nextGx;
    gy = nextGy;
    gradNorm = nextGradNorm;

    history.push({
      iteration: n,
      x,
      y,
      fxy,
      gradX: gx,
      gradY: gy,
      gradNorm,
      stepDelta,
    });

    if (
      (stoppingCriterion === 'both' || stoppingCriterion === 'gradient') &&
      gradNorm <= effectiveGradTol
    ) {
      status = 'converged_grad';
      statusLabel = 'Converged (Gradient Norm Tolerance)';
      explanation = `Stopped at iteration ${n}: ||grad f|| = ${gradNorm.toExponential(3)} <= ${effectiveGradTol.toExponential(1)}.`;
      break;
    }

    const stepTol = stoppingCriterion === 'step' ? tolerance : tolerance * 1e-4;
    if (
      (stoppingCriterion === 'both' || stoppingCriterion === 'step') &&
      stepDelta <= stepTol &&
      n > 3
    ) {
      status = 'converged_step';
      statusLabel = 'Converged (Step Size Tolerance)';
      explanation = `Stopped at iteration ${n}: step magnitude ${stepDelta.toExponential(3)} fell below threshold.`;
      break;
    }
  }

  if (status === 'max_iterations' && history.length >= 6) {
    const normLast = Math.hypot(x, y);
    const norm0 = Math.hypot(x0, y0);
    const prevRec = history[history.length - 4];
    const normPrev = Math.hypot(prevRec.x, prevRec.y);
    if (
      gradNorm > history[0].gradNorm * 10 &&
      normLast > Math.max(10, norm0 * 10) &&
      normLast > normPrev * 1.2 &&
      gradNorm > prevRec.gradNorm * 1.2
    ) {
      status = 'diverged';
      statusLabel = 'Diverged (Unbounded Growth)';
      explanation = `Coordinates and gradient norm expanded unboundedly (||grad|| from ${history[0].gradNorm.toExponential(2)} to ${gradNorm.toExponential(2)}) with alpha = ${alpha}.`;
    }
  }

  return {
    expression: analysis.normalized,
    algorithm,
    latexF: analysis.latexF,
    dfDxLatex: analysis.dfDxLatex,
    dfDyLatex: analysis.dfDyLatex,
    alpha,
    x0,
    y0,
    maxIterations,
    tolerance,
    effectiveTolerance: effectiveGradTol,
    history,
    finalX: x,
    finalY: y,
    finalFxy: fxy,
    finalGradNorm: gradNorm,
    totalIterations: history.length - 1,
    status,
    statusLabel,
    explanation,
  };
}
