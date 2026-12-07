import type { OptimizerAlgorithm } from './optimizers';

export interface GradAISettings {
  defaultAlpha: number;
  defaultMaxIterations: number;
  defaultTolerance: number;
  defaultAlgorithm: OptimizerAlgorithm;
}

export const DEFAULT_GRADAI_SETTINGS: GradAISettings = {
  defaultAlpha: 0.1,
  defaultMaxIterations: 150,
  defaultTolerance: 1e-6,
  defaultAlgorithm: 'gd',
};

export const SETTINGS_STORAGE_KEY = 'gradai_settings_v1';

export function loadGradAISettings(): GradAISettings {
  try {
    const raw = window.localStorage.getItem(SETTINGS_STORAGE_KEY);
    if (!raw) return DEFAULT_GRADAI_SETTINGS;
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object') return DEFAULT_GRADAI_SETTINGS;

    const alpha =
      typeof parsed.defaultAlpha === 'number' &&
      Number.isFinite(parsed.defaultAlpha) &&
      parsed.defaultAlpha > 0 &&
      parsed.defaultAlpha <= 10
        ? parsed.defaultAlpha
        : DEFAULT_GRADAI_SETTINGS.defaultAlpha;

    const maxIter =
      typeof parsed.defaultMaxIterations === 'number' &&
      Number.isInteger(parsed.defaultMaxIterations) &&
      parsed.defaultMaxIterations >= 5 &&
      parsed.defaultMaxIterations <= 5000
        ? parsed.defaultMaxIterations
        : DEFAULT_GRADAI_SETTINGS.defaultMaxIterations;

    const tol =
      typeof parsed.defaultTolerance === 'number' &&
      Number.isFinite(parsed.defaultTolerance) &&
      parsed.defaultTolerance > 0 &&
      parsed.defaultTolerance < 1
        ? parsed.defaultTolerance
        : DEFAULT_GRADAI_SETTINGS.defaultTolerance;

    const alg: OptimizerAlgorithm =
      parsed.defaultAlgorithm === 'gd' ||
      parsed.defaultAlgorithm === 'momentum' ||
      parsed.defaultAlgorithm === 'rmsprop' ||
      parsed.defaultAlgorithm === 'adam'
        ? parsed.defaultAlgorithm
        : DEFAULT_GRADAI_SETTINGS.defaultAlgorithm;

    return {
      defaultAlpha: alpha,
      defaultMaxIterations: maxIter,
      defaultTolerance: tol,
      defaultAlgorithm: alg,
    };
  } catch {
    return DEFAULT_GRADAI_SETTINGS;
  }
}

export function saveGradAISettings(settings: GradAISettings): void {
  try {
    window.localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(settings));
  } catch {
    // Ignore storage write errors
  }
}

export interface SimulatorHandoffPayload {
  expression: string;
  x0: number;
  y0: number;
  alpha: number;
  maxIterations: number;
  tolerance: number;
  algorithm: OptimizerAlgorithm;
  label?: string;
}
