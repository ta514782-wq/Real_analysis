import type { OptimizerAlgorithm } from './optimizers';

export type ExperimentCategory = 'Optimization' | 'Mathematical Analysis' | 'Machine Learning';

export interface SavedExperiment {
  id: string;
  name: string;
  category?: ExperimentCategory;
  description?: string;
  methodLabel?: string;
  datasetName?: string;
  metricsSummary?: string;
  createdAt: string;
  expression: string;
  dimension: 1 | 2;
  algorithm: OptimizerAlgorithm;
  alpha: number;
  x0: number;
  y0: number;
  maxIterations: number;
  tolerance: number;
  seed?: number;
  batchSize?: number;
  softwareVersion?: string;
  totalIterations: number;
  finalX: number;
  finalY?: number;
  finalLoss: number;
  finalGradNorm: number;
  status: string;
  lossCurve: number[];
  selectedForPlot: boolean;
}

export const EXPERIMENT_STORAGE_KEY = 'gradai_experiments_v1';
export const GRADAI_SOFTWARE_VERSION = 'gradai@1.1.0';

export function sanitizeCsvTextCell(value: string): string {
  const safe = /^[=+\-@\t\r]/.test(value) ? `'${value}` : value;
  return `"${safe.replace(/"/g, '""')}"`;
}

export function parseStoredExperiments(raw: string | null): {
  items: SavedExperiment[];
  warning: string | null;
} {
  if (!raw) return { items: [], warning: null };
  try {
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) {
      return {
        items: [],
        warning: 'Corrupted localStorage experiment array detected; reset to empty list.',
      };
    }
    const valid = parsed
      .filter(
        (item): item is SavedExperiment =>
          Boolean(item) &&
          typeof item === 'object' &&
          typeof item.id === 'string' &&
          typeof item.name === 'string' &&
          typeof item.expression === 'string' &&
          typeof item.alpha === 'number' &&
          typeof item.finalLoss === 'number' &&
          Array.isArray(item.lossCurve)
      )
      .map((item) => ({
        ...item,
        category:
          item.category === 'Mathematical Analysis' ||
          item.category === 'Machine Learning' ||
          item.category === 'Optimization'
            ? item.category
            : ('Optimization' as ExperimentCategory),
      }));
    const dropped = parsed.length - valid.length;
    return {
      items: valid,
      warning:
        dropped > 0
          ? `Dropped ${dropped} malformed saved experiment record(s) from browser storage.`
          : null,
    };
  } catch {
    return {
      items: [],
      warning: 'Failed to parse saved experiments from browser localStorage (malformed JSON).',
    };
  }
}

export function buildExperimentsCsv(experiments: SavedExperiment[]): string {
  if (experiments.length === 0) {
    throw new Error('Cannot export empty experiments list.');
  }
  const headers = [
    'Name',
    'Category',
    'Time',
    'Expression',
    'Dimension',
    'Optimizer',
    'Alpha',
    'x0',
    'y0',
    'Tolerance',
    'Seed',
    'SoftwareVersion',
    'Iterations',
    'FinalX',
    'FinalY',
    'FinalLoss',
    'FinalGradNorm',
    'Status',
    'Description',
  ];
  const rows = experiments.map((e) =>
    [
      sanitizeCsvTextCell(e.name),
      sanitizeCsvTextCell(e.category ?? 'Optimization'),
      e.createdAt,
      sanitizeCsvTextCell(e.expression),
      e.dimension,
      sanitizeCsvTextCell(e.methodLabel ?? e.algorithm.toUpperCase()),
      e.alpha,
      e.x0,
      e.y0,
      e.tolerance,
      e.seed ?? '',
      sanitizeCsvTextCell(e.softwareVersion ?? GRADAI_SOFTWARE_VERSION),
      e.totalIterations,
      e.finalX,
      e.finalY ?? '',
      e.finalLoss,
      e.finalGradNorm,
      sanitizeCsvTextCell(e.status),
      sanitizeCsvTextCell(e.description ?? ''),
    ].join(',')
  );
  return [headers.join(','), ...rows].join('\n');
}

// ============================================================================
// INDEXEDDB DUAL-TIER PERSISTENCE & PORTABLE WORKSPACE BACKUP
// ============================================================================

const IDB_NAME = 'gradai_workspace_db';
const IDB_STORE = 'kv';
const IDB_EXPERIMENTS_KEY = 'experiments_v1';

function openWorkspaceDb(): Promise<IDBDatabase | null> {
  if (typeof window === 'undefined' || !('indexedDB' in window) || !window.indexedDB) {
    return Promise.resolve(null);
  }
  return new Promise((resolve) => {
    try {
      const req = window.indexedDB.open(IDB_NAME, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(IDB_STORE)) {
          db.createObjectStore(IDB_STORE);
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

export async function saveExperimentsToIndexedDb(experiments: SavedExperiment[]): Promise<boolean> {
  const db = await openWorkspaceDb();
  if (!db) return false;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(IDB_STORE, 'readwrite');
      tx.objectStore(IDB_STORE).put(experiments, IDB_EXPERIMENTS_KEY);
      tx.oncomplete = () => {
        db.close();
        resolve(true);
      };
      tx.onerror = () => {
        db.close();
        resolve(false);
      };
    } catch {
      db.close();
      resolve(false);
    }
  });
}

export async function loadExperimentsFromIndexedDb(): Promise<SavedExperiment[] | null> {
  const db = await openWorkspaceDb();
  if (!db) return null;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(IDB_STORE, 'readonly');
      const req = tx.objectStore(IDB_STORE).get(IDB_EXPERIMENTS_KEY);
      req.onsuccess = () => {
        db.close();
        if (!Array.isArray(req.result)) {
          resolve(null);
          return;
        }
        const parsed = parseStoredExperiments(JSON.stringify(req.result));
        resolve(parsed.items);
      };
      req.onerror = () => {
        db.close();
        resolve(null);
      };
    } catch {
      db.close();
      resolve(null);
    }
  });
}

export interface WorkspaceBackupPayload {
  schema: 'gradai-workspace-backup-v1';
  exportedAt: string;
  softwareVersion: string;
  experiments: SavedExperiment[];
}

export function serializeWorkspaceBackup(experiments: SavedExperiment[]): string {
  const payload: WorkspaceBackupPayload = {
    schema: 'gradai-workspace-backup-v1',
    exportedAt: new Date().toISOString(),
    softwareVersion: GRADAI_SOFTWARE_VERSION,
    experiments,
  };
  return JSON.stringify(payload, null, 2);
}

export function parseWorkspaceBackup(rawJson: string): {
  experiments: SavedExperiment[];
  warning: string | null;
} {
  let parsed: unknown;
  try {
    parsed = JSON.parse(rawJson);
  } catch {
    throw new Error('Invalid JSON workspace backup file.');
  }

  if (Array.isArray(parsed)) {
    const check = parseStoredExperiments(JSON.stringify(parsed));
    if (check.items.length === 0) {
      throw new Error('No valid experiment records found in backup JSON.');
    }
    return { experiments: check.items, warning: check.warning };
  }

  if (
    !parsed ||
    typeof parsed !== 'object' ||
    !('experiments' in parsed) ||
    !Array.isArray((parsed as { experiments: unknown }).experiments)
  ) {
    throw new Error('Unrecognized workspace backup format (expected gradai-workspace-backup-v1).');
  }

  const check = parseStoredExperiments(
    JSON.stringify((parsed as { experiments: unknown }).experiments)
  );
  if (check.items.length === 0 && (parsed as { experiments: unknown[] }).experiments.length > 0) {
    throw new Error('All experiment entries in the backup file failed validation.');
  }
  return { experiments: check.items, warning: check.warning };
}

