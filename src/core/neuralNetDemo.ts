export type HiddenActivation = 'tanh' | 'relu' | 'sigmoid';

export interface NeuralSample {
  x: number;
  y: number;
}

export interface NeuralDatasetPreset {
  id: string;
  name: string;
  description: string;
  samples: NeuralSample[];
  valSamples?: NeuralSample[];
}

export interface NetworkParams {
  W1: number[]; // length H
  b1: number[]; // length H
  W2: number[]; // length H
  b2: number;
  activation?: HiddenActivation;
}

export interface ForwardSampleTrace {
  x: number;
  yTrue: number;
  z1: number[];
  a1: number[];
  yHat: number;
  sampleLoss: number;
}

export interface BackwardGradients {
  dW1: number[];
  db1: number[];
  dW2: number[];
  db2: number;
  dLossDyHatAvg: number;
  delta1FirstSample: number[];
}

export type NNOptimizer = 'gd' | 'momentum' | 'adam';

export interface NNEpochRecord {
  epoch: number;
  mse: number;
  valMse?: number;
  gradNorm: number;
}

export interface NNTrainingComparison {
  optimizer: NNOptimizer;
  label: string;
  history: NNEpochRecord[];
  finalMse: number;
  finalValMse?: number;
  finalGradNorm: number;
  finalParams: NetworkParams;
  predictions: number[];
}

export const TINY_NONLINEAR_DATASET: NeuralSample[] = [
  { x: -1.5, y: -0.09 },
  { x: -1.05, y: -0.78 },
  { x: -0.6, y: -0.83 },
  { x: -0.15, y: -0.26 },
  { x: 0.3, y: 0.53 },
  { x: 0.75, y: 1.06 },
  { x: 1.2, y: 1.05 },
  { x: 1.65, y: 0.58 },
];

export const NEURAL_DATASET_PRESETS: NeuralDatasetPreset[] = [
  {
    id: 'tiny_8',
    name: '8-Point Nonlinear Curve (Chain Rule)',
    description: 'Compact 8-sample curve ideal for inspecting exact per-sample gradients.',
    samples: TINY_NONLINEAR_DATASET,
  },
  {
    id: 'sine_wave_24',
    name: 'Multi-Frequency Wave (20 Train / 8 Val)',
    description: 'sin(2x) + 0.35*cos(x) with deterministic train/validation split.',
    samples: Array.from({ length: 20 }, (_, i) => {
      const x = -2.2 + (i / 19) * 4.4;
      return {
        x: Number(x.toFixed(3)),
        y: Number((Math.sin(2 * x) + 0.35 * Math.cos(x)).toFixed(4)),
      };
    }),
    valSamples: Array.from({ length: 8 }, (_, i) => {
      const x = -1.9 + (i / 7) * 3.8;
      return {
        x: Number(x.toFixed(3)),
        y: Number((Math.sin(2 * x) + 0.35 * Math.cos(x)).toFixed(4)),
      };
    }),
  },
  {
    id: 'gaussian_bump_24',
    name: 'Gaussian Peak + Tilt (20 Train / 8 Val)',
    description: 'exp(-1.2 x^2) + 0.25x testing hidden-layer capacity & activation choice.',
    samples: Array.from({ length: 20 }, (_, i) => {
      const x = -2.4 + (i / 19) * 4.8;
      return {
        x: Number(x.toFixed(3)),
        y: Number((Math.exp(-1.2 * x * x) + 0.25 * x).toFixed(4)),
      };
    }),
    valSamples: Array.from({ length: 8 }, (_, i) => {
      const x = -2.0 + (i / 7) * 4.0;
      return {
        x: Number(x.toFixed(3)),
        y: Number((Math.exp(-1.2 * x * x) + 0.25 * x).toFixed(4)),
      };
    }),
  },
];

function applyActivation(z: number, act: HiddenActivation): number {
  if (act === 'relu') return z > 0 ? z : 0;
  if (act === 'sigmoid') {
    if (z >= 0) return 1 / (1 + Math.exp(-z));
    const ez = Math.exp(z);
    return ez / (1 + ez);
  }
  return Math.tanh(z);
}

function applyActivationDeriv(z: number, a: number, act: HiddenActivation): number {
  if (act === 'relu') return z > 0 ? 1 : 0;
  if (act === 'sigmoid') return a * (1 - a);
  return 1 - a * a;
}

export function createDeterministicInitialParams(
  seed = 17,
  hiddenUnits = 3,
  activation: HiddenActivation = 'tanh'
): NetworkParams {
  let s = seed >>> 0;
  const nextRand = () => {
    s += 0x6d2b79f5;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const W1: number[] = [];
  const b1: number[] = [];
  const W2: number[] = [];
  for (let i = 0; i < hiddenUnits; i++) {
    W1.push(Number(((nextRand() - 0.5) * 2.2).toFixed(4)));
    b1.push(Number(((nextRand() - 0.5) * 0.8).toFixed(4)));
    W2.push(Number(((nextRand() - 0.5) * 1.8).toFixed(4)));
  }
  const b2 = Number(((nextRand() - 0.5) * 0.4).toFixed(4));
  return { W1, b1, W2, b2, activation };
}

export function cloneParams(p: NetworkParams): NetworkParams {
  return {
    W1: [...p.W1],
    b1: [...p.b1],
    W2: [...p.W2],
    b2: p.b2,
    activation: p.activation ?? 'tanh',
  };
}

export function forwardSample(params: NetworkParams, sample: NeuralSample): ForwardSampleTrace {
  const H = params.W1.length;
  const act: HiddenActivation = params.activation ?? 'tanh';
  const z1: number[] = [];
  const a1: number[] = [];
  let yHat = params.b2;

  for (let k = 0; k < H; k++) {
    const z = params.W1[k] * sample.x + params.b1[k];
    const a = applyActivation(z, act);
    z1.push(z);
    a1.push(a);
    yHat += params.W2[k] * a;
  }

  const err = yHat - sample.y;
  return {
    x: sample.x,
    yTrue: sample.y,
    z1,
    a1,
    yHat,
    sampleLoss: err * err,
  };
}

export function computeDatasetMse(params: NetworkParams, data: NeuralSample[]): number {
  if (data.length === 0) return NaN;
  let sum = 0;
  for (const s of data) {
    sum += forwardSample(params, s).sampleLoss;
  }
  return sum / data.length;
}

/**
 * Exact chain-rule backpropagation for L = (1/N) * sum((y_hat_i - y_i)^2).
 */
export function computeBackpropGradients(
  params: NetworkParams,
  data: NeuralSample[]
): BackwardGradients {
  const N = data.length;
  const H = params.W1.length;
  const act: HiddenActivation = params.activation ?? 'tanh';
  const dW1 = new Array<number>(H).fill(0);
  const db1 = new Array<number>(H).fill(0);
  const dW2 = new Array<number>(H).fill(0);
  let db2 = 0;
  let dLossDyHatAvg = 0;
  const delta1FirstSample = new Array<number>(H).fill(0);

  for (let i = 0; i < N; i++) {
    const sample = data[i];
    const fwd = forwardSample(params, sample);
    const dL_dyHat = (2 / N) * (fwd.yHat - sample.y);
    dLossDyHatAvg += Math.abs(dL_dyHat) / N;
    db2 += dL_dyHat;

    for (let k = 0; k < H; k++) {
      dW2[k] += dL_dyHat * fwd.a1[k];
      const dAct = applyActivationDeriv(fwd.z1[k], fwd.a1[k], act);
      const delta1 = dL_dyHat * params.W2[k] * dAct;
      db1[k] += delta1;
      dW1[k] += delta1 * sample.x;
      if (i === 0) {
        delta1FirstSample[k] = delta1;
      }
    }
  }

  return { dW1, db1, dW2, db2, dLossDyHatAvg, delta1FirstSample };
}

/**
 * Finite-difference gradient check validating chain-rule backpropagation against
 * central difference (L(theta + h) - L(theta - h)) / (2h).
 */
export function verifyBackpropWithFiniteDifference(
  params: NetworkParams,
  data: NeuralSample[],
  h = 1e-6
): { maxAbsError: number; analyticGradNorm: number } {
  const analytic = computeBackpropGradients(params, data);
  const H = params.W1.length;
  let maxErr = 0;

  const pCopy = cloneParams(params);
  const checkScalar = (getter: () => number, setter: (v: number) => void, analyticGrad: number) => {
    const orig = getter();
    setter(orig + h);
    const lPlus = computeDatasetMse(pCopy, data);
    setter(orig - h);
    const lMinus = computeDatasetMse(pCopy, data);
    setter(orig);
    const numGrad = (lPlus - lMinus) / (2 * h);
    maxErr = Math.max(maxErr, Math.abs(numGrad - analyticGrad));
  };

  for (let k = 0; k < H; k++) {
    checkScalar(() => pCopy.W1[k], (v) => { pCopy.W1[k] = v; }, analytic.dW1[k]);
    checkScalar(() => pCopy.b1[k], (v) => { pCopy.b1[k] = v; }, analytic.db1[k]);
    checkScalar(() => pCopy.W2[k], (v) => { pCopy.W2[k] = v; }, analytic.dW2[k]);
  }
  checkScalar(() => pCopy.b2, (v) => { pCopy.b2 = v; }, analytic.db2);

  const norm = Math.hypot(...analytic.dW1, ...analytic.db1, ...analytic.dW2, analytic.db2);
  return { maxAbsError: maxErr, analyticGradNorm: norm };
}

export function trainNeuralNetDemo(
  optimizer: NNOptimizer,
  learningRate: number,
  epochs: number,
  seed = 17,
  data: NeuralSample[] = TINY_NONLINEAR_DATASET,
  options?: {
    hiddenUnits?: number;
    activation?: HiddenActivation;
    valData?: NeuralSample[];
  }
): NNTrainingComparison {
  const hiddenUnits = Math.max(2, Math.min(12, options?.hiddenUnits ?? 3));
  const activation = options?.activation ?? 'tanh';
  const valData = options?.valData;

  const params = createDeterministicInitialParams(seed, hiddenUnits, activation);
  const H = params.W1.length;

  const vW1 = new Array<number>(H).fill(0);
  const vb1 = new Array<number>(H).fill(0);
  const vW2 = new Array<number>(H).fill(0);
  let vb2 = 0;

  const mW1 = new Array<number>(H).fill(0);
  const mb1 = new Array<number>(H).fill(0);
  const mW2 = new Array<number>(H).fill(0);
  let mb2 = 0;

  const sW1 = new Array<number>(H).fill(0);
  const sb1 = new Array<number>(H).fill(0);
  const sW2 = new Array<number>(H).fill(0);
  let sb2 = 0;

  const beta = 0.9;
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;

  const history: NNEpochRecord[] = [];
  for (let ep = 0; ep <= epochs; ep++) {
    const mse = computeDatasetMse(params, data);
    const valMse = valData && valData.length > 0 ? computeDatasetMse(params, valData) : undefined;
    const grads = computeBackpropGradients(params, data);
    const gradNorm = Math.hypot(...grads.dW1, ...grads.db1, ...grads.dW2, grads.db2);
    history.push({ epoch: ep, mse, valMse, gradNorm });
    if (ep === epochs || !Number.isFinite(mse)) break;

    if (optimizer === 'gd') {
      for (let k = 0; k < H; k++) {
        params.W1[k] -= learningRate * grads.dW1[k];
        params.b1[k] -= learningRate * grads.db1[k];
        params.W2[k] -= learningRate * grads.dW2[k];
      }
      params.b2 -= learningRate * grads.db2;
    } else if (optimizer === 'momentum') {
      for (let k = 0; k < H; k++) {
        vW1[k] = beta * vW1[k] - learningRate * grads.dW1[k];
        vb1[k] = beta * vb1[k] - learningRate * grads.db1[k];
        vW2[k] = beta * vW2[k] - learningRate * grads.dW2[k];
        params.W1[k] += vW1[k];
        params.b1[k] += vb1[k];
        params.W2[k] += vW2[k];
      }
      vb2 = beta * vb2 - learningRate * grads.db2;
      params.b2 += vb2;
    } else {
      const t = ep + 1;
      const b1Corr = 1 - Math.pow(beta1, t);
      const b2Corr = 1 - Math.pow(beta2, t);
      for (let k = 0; k < H; k++) {
        mW1[k] = beta1 * mW1[k] + (1 - beta1) * grads.dW1[k];
        sW1[k] = beta2 * sW1[k] + (1 - beta2) * grads.dW1[k] * grads.dW1[k];
        params.W1[k] -= (learningRate * (mW1[k] / b1Corr)) / (Math.sqrt(sW1[k] / b2Corr) + eps);

        mb1[k] = beta1 * mb1[k] + (1 - beta1) * grads.db1[k];
        sb1[k] = beta2 * sb1[k] + (1 - beta2) * grads.db1[k] * grads.db1[k];
        params.b1[k] -= (learningRate * (mb1[k] / b1Corr)) / (Math.sqrt(sb1[k] / b2Corr) + eps);

        mW2[k] = beta1 * mW2[k] + (1 - beta1) * grads.dW2[k];
        sW2[k] = beta2 * sW2[k] + (1 - beta2) * grads.dW2[k] * grads.dW2[k];
        params.W2[k] -= (learningRate * (mW2[k] / b1Corr)) / (Math.sqrt(sW2[k] / b2Corr) + eps);
      }
      mb2 = beta1 * mb2 + (1 - beta1) * grads.db2;
      sb2 = beta2 * sb2 + (1 - beta2) * grads.db2 * grads.db2;
      params.b2 -= (learningRate * (mb2 / b1Corr)) / (Math.sqrt(sb2 / b2Corr) + eps);
    }
  }

  const last = history[history.length - 1];
  const labelMap: Record<NNOptimizer, string> = {
    gd: 'Batch GD',
    momentum: 'Momentum (β=0.9)',
    adam: 'Adam',
  };
  return {
    optimizer,
    label: labelMap[optimizer],
    history,
    finalMse: last.mse,
    finalValMse: last.valMse,
    finalGradNorm: last.gradNorm,
    finalParams: params,
    predictions: data.map((s) => forwardSample(params, s).yHat),
  };
}

