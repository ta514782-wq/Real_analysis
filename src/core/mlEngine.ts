export type MLOptimizerType =
  | 'batch_gd'
  | 'sgd'
  | 'minibatch_gd'
  | 'momentum'
  | 'rmsprop'
  | 'adam';

export interface CsvSkippedRow {
  lineNumber: number;
  reason: string;
  preview: string;
}

export interface DatasetTable {
  name: string;
  headers: string[];
  rows: Record<string, number>[];
  warnings?: string[];
  skippedRows?: CsvSkippedRow[];
  totalDataRows?: number;
}

export interface CsvParseReport {
  dataset: DatasetTable;
  skippedRows: CsvSkippedRow[];
  ignoredNonNumericColumns: string[];
  totalDataRows: number;
}

export interface RegressionMetrics {
  mae: number;
  mse: number;
  rmse: number;
  r2: number;
}

export interface EpochRecord {
  epoch: number;
  trainMse: number;
  valMse: number;
  weightsNorm: number;
  /** Full training-dataset gradient norm ||∇L(w, b)|| evaluated at epoch end for fair cross-optimizer comparison */
  gradNorm: number;
  /** Last stochastic or mini-batch gradient norm during the epoch (only set for sgd / minibatch_gd) */
  batchGradNorm?: number;
  /** Cumulative parameter update steps completed up to this epoch */
  updatesCompleted: number;
  weightsPreview: number[];
  bias: number;
}

export interface MLTrainingResult {
  optimizer: MLOptimizerType;
  epochs: number;
  learningRate: number;
  batchSize: number;
  seed: number;
  nTrain: number;
  nVal: number;
  totalUpdates: number;
  standardized: boolean;
  degree: number;
  l2Lambda: number;
  objectiveFormula: string;
  featureNames: string[];
  targetName: string;
  weights: number[];
  bias: number;
  rawWeights: number[];
  rawBias: number;
  history: EpochRecord[];
  trainMetrics: RegressionMetrics;
  valMetrics: RegressionMetrics;
  yTrainActual: number[];
  yTrainPred: number[];
  yValActual: number[];
  yValPred: number[];
  xTrainPrimary: number[];
  xValPrimary: number[];
  preprocessingWarnings?: string[];
  olsBenchmark: {
    weights: number[];
    bias: number;
    trainMetrics: RegressionMetrics;
    valMetrics: RegressionMetrics;
  } | null;
  status: 'converged' | 'completed' | 'diverged';
  statusMessage: string;
}

function createRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s += 0x6d2b79f5;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussianNoise(rng: () => number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

export function getBuiltinDatasets(): DatasetTable[] {
  const rng1 = createRng(42);
  const studyRows: Record<string, number>[] = [];
  for (let i = 0; i < 60; i++) {
    const hours = 1 + (i / 59) * 9;
    const attendance = 65 + rng1() * 35;
    const score = 32 + 5.6 * hours + 0.18 * attendance + gaussianNoise(rng1) * 3.2;
    studyRows.push({
      study_hours: Number(hours.toFixed(2)),
      attendance_pct: Number(attendance.toFixed(1)),
      exam_score: Number(Math.min(100, Math.max(0, score)).toFixed(2)),
    });
  }

  const rng2 = createRng(108);
  const housingRows: Record<string, number>[] = [];
  for (let i = 0; i < 80; i++) {
    const area = 650 + rng2() * 2600;
    const rooms = Math.max(1, Math.round(area / 580 + (rng2() - 0.5) * 1.4));
    const price = 45 + 0.145 * area + 12.5 * rooms + gaussianNoise(rng2) * 18;
    housingRows.push({
      area_sqft: Math.round(area),
      rooms,
      price_k_usd: Number(price.toFixed(2)),
    });
  }

  const rng3 = createRng(777);
  const waveRows: Record<string, number>[] = [];
  for (let i = 0; i < 24; i++) {
    const x = -2.8 + (i / 23) * 5.6;
    const y = Math.sin(1.25 * x) + 0.25 * x + gaussianNoise(rng3) * 0.42;
    waveRows.push({
      x: Number(x.toFixed(3)),
      y: Number(y.toFixed(4)),
    });
  }

  const rng4 = createRng(909);
  const passFailRows: Record<string, number>[] = [];
  for (let i = 0; i < 64; i++) {
    const hours = 1 + rng4() * 9;
    const practice = 35 + rng4() * 65;
    const logit = -6.4 + 0.72 * hours + 0.048 * practice + gaussianNoise(rng4) * 0.65;
    const prob = 1 / (1 + Math.exp(-logit));
    passFailRows.push({
      study_hours: Number(hours.toFixed(2)),
      practice_score: Number(practice.toFixed(1)),
      passed: prob >= 0.5 ? 1 : 0,
    });
  }

  return [
    {
      name: 'Study Hours & Attendance vs Exam Score',
      headers: ['study_hours', 'attendance_pct', 'exam_score'],
      rows: studyRows,
    },
    {
      name: 'Housing Area & Rooms vs Price ($k)',
      headers: ['area_sqft', 'rooms', 'price_k_usd'],
      rows: housingRows,
    },
    {
      name: 'Nonlinear Signal (Overfitting / Underfitting Lab)',
      headers: ['x', 'y'],
      rows: waveRows,
    },
    {
      name: 'Student Exam Pass/Fail (Binary Classification)',
      headers: ['study_hours', 'practice_score', 'passed'],
      rows: passFailRows,
    },
  ];
}

interface ParsedRawRecord {
  lineNumber: number;
  cells: string[];
  rawPreview: string;
}

/**
 * Full-string RFC-4180 CSV parser supporting quoted commas, escaped double quotes (""),
 * CRLF/LF/CR line endings, and quoted multiline fields.
 */
function parseCsvRecords(csvText: string): ParsedRawRecord[] {
  const text = csvText.replace(/^\uFEFF/, ''); // Strip optional UTF-8 BOM
  const records: ParsedRawRecord[] = [];
  let row: string[] = [];
  let current = '';
  let inQuotes = false;
  let line = 1;
  let recordStartLine = 1;
  let hasContentInRow = false;

  const pushRecord = () => {
    row.push(current.trim());
    if (row.length > 1 || row[0] !== '') {
      const preview = row.join(', ');
      records.push({
        lineNumber: recordStartLine,
        cells: row,
        rawPreview: preview.length > 90 ? `${preview.slice(0, 87)}...` : preview,
      });
    }
    row = [];
    current = '';
    hasContentInRow = false;
  };

  for (let i = 0; i < text.length; i++) {
    const ch = text[i];

    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
          current += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        if (ch === '\r') {
          if (text[i + 1] === '\n') i += 1;
          line += 1;
          current += '\n';
        } else if (ch === '\n') {
          line += 1;
          current += '\n';
        } else {
          current += ch;
        }
      }
      continue;
    }

    if (ch === '"') {
      if (!hasContentInRow && current === '') {
        recordStartLine = line;
      }
      inQuotes = true;
      hasContentInRow = true;
    } else if (ch === ',') {
      if (!hasContentInRow && row.length === 0) {
        recordStartLine = line;
      }
      row.push(current.trim());
      current = '';
      hasContentInRow = true;
    } else if (ch === '\r' || ch === '\n') {
      if (ch === '\r' && text[i + 1] === '\n') {
        i += 1;
      }
      if (hasContentInRow || current.trim() !== '') {
        pushRecord();
      }
      line += 1;
      recordStartLine = line;
    } else {
      if (!hasContentInRow && current === '' && ch.trim() !== '') {
        recordStartLine = line;
        hasContentInRow = true;
      }
      current += ch;
    }
  }

  if (inQuotes) {
    throw new Error(`Malformed CSV: unclosed quotation mark starting near line ${recordStartLine}.`);
  }

  if (hasContentInRow || row.length > 0 || current.trim() !== '') {
    pushRecord();
  }

  return records;
}

function isMissingToken(cell: string): boolean {
  const normalized = cell.trim().toLowerCase();
  return (
    normalized === '' ||
    normalized === 'na' ||
    normalized === 'n/a' ||
    normalized === 'nan' ||
    normalized === 'null' ||
    normalized === 'none'
  );
}

/**
 * Validates and parses a CSV string using RFC-4180 rules, returning full skipped-row
 * diagnostics without silently discarding data.
 */
export function parseCsvDatasetDetailed(
  csvText: string,
  fileName = 'Uploaded CSV'
): CsvParseReport {
  if (!csvText || !csvText.trim()) {
    throw new Error('CSV input is empty.');
  }

  const records = parseCsvRecords(csvText);
  if (records.length < 5) {
    throw new Error(
      `CSV must contain a header row and at least 4 data rows (found ${records.length} non-empty record(s)).`
    );
  }

  const rawHeaders = records[0].cells.map((h, i) => (h.trim() ? h.trim() : `col_${i + 1}`));
  if (rawHeaders.length < 2) {
    throw new Error('CSV must contain at least 2 columns (input feature and target).');
  }

  // Reject duplicate column names explicitly
  const seenHeaders = new Set<string>();
  for (const h of rawHeaders) {
    if (seenHeaders.has(h)) {
      throw new Error(`Duplicate CSV column header detected: "${h}". Rename duplicate columns before importing.`);
    }
    seenHeaders.add(h);
  }

  const hasNonNumericText = rawHeaders.map(() => false);
  const numericCount = rawHeaders.map(() => 0);
  const alignedRecords: ParsedRawRecord[] = [];
  const skippedRows: CsvSkippedRow[] = [];

  for (let i = 1; i < records.length; i++) {
    const rec = records[i];
    if (rec.cells.length !== rawHeaders.length) {
      skippedRows.push({
        lineNumber: rec.lineNumber,
        reason: `Expected ${rawHeaders.length} columns, found ${rec.cells.length}`,
        preview: rec.rawPreview,
      });
      continue;
    }
    alignedRecords.push(rec);
    rec.cells.forEach((c, idx) => {
      if (isMissingToken(c)) return;
      const val = Number(c);
      if (Number.isFinite(val)) {
        numericCount[idx] += 1;
      } else {
        hasNonNumericText[idx] = true;
      }
    });
  }

  const numericMask = rawHeaders.map(
    (_, idx) => !hasNonNumericText[idx] && numericCount[idx] > 0
  );
  const numericHeaders = rawHeaders.filter((_, idx) => numericMask[idx]);
  const ignoredNonNumericColumns = rawHeaders.filter((_, idx) => !numericMask[idx]);

  if (numericHeaders.length < 2) {
    throw new Error(
      `CSV needs at least 2 strictly numeric columns for regression (found ${numericHeaders.length}: ${numericHeaders.join(', ') || 'none'}).`
    );
  }

  const rows: Record<string, number>[] = [];

  for (const rec of alignedRecords) {
    let badCol: string | null = null;
    let badReason = '';
    const parsedRow: Record<string, number> = {};

    for (let idx = 0; idx < rawHeaders.length; idx++) {
      if (!numericMask[idx]) continue;
      const cell = rec.cells[idx];
      if (isMissingToken(cell)) {
        badCol = rawHeaders[idx];
        badReason = `Missing value in numeric column "${badCol}"`;
        break;
      }
      const val = Number(cell);
      if (!Number.isFinite(val)) {
        badCol = rawHeaders[idx];
        badReason = `Non-finite or invalid number "${cell}" in column "${badCol}"`;
        break;
      }
      parsedRow[rawHeaders[idx]] = val;
    }

    if (badCol === null) {
      rows.push(parsedRow);
    } else {
      skippedRows.push({
        lineNumber: rec.lineNumber,
        reason: badReason,
        preview: rec.rawPreview,
      });
    }
  }

  if (rows.length < 4) {
    throw new Error(
      `Insufficient complete numeric observations after validation (${rows.length} valid, ${skippedRows.length} skipped; at least 4 required).`
    );
  }

  // Check zero-variance columns across valid rows as an early notice
  const constantCols: string[] = [];
  for (const h of numericHeaders) {
    const first = rows[0][h];
    if (rows.every((r) => Math.abs(r[h] - first) <= 1e-12)) {
      constantCols.push(h);
    }
  }

  const warnings: string[] = [];
  if (ignoredNonNumericColumns.length > 0) {
    warnings.push(`Ignored non-numeric column(s): ${ignoredNonNumericColumns.join(', ')}.`);
  }
  if (skippedRows.length > 0) {
    const previewLines = skippedRows
      .slice(0, 3)
      .map((s) => `line ${s.lineNumber} (${s.reason})`)
      .join('; ');
    warnings.push(
      `Skipped ${skippedRows.length} row(s): ${previewLines}${skippedRows.length > 3 ? '; ...' : ''}.`
    );
  }
  if (constantCols.length > 0) {
    warnings.push(`Zero-variance (constant) column(s) detected: ${constantCols.join(', ')}.`);
  }

  const dataset: DatasetTable = {
    name: fileName,
    headers: numericHeaders,
    rows,
    warnings: warnings.length > 0 ? warnings : undefined,
    skippedRows: skippedRows.length > 0 ? skippedRows : undefined,
    totalDataRows: records.length - 1,
  };

  return {
    dataset,
    skippedRows,
    ignoredNonNumericColumns,
    totalDataRows: records.length - 1,
  };
}

export function parseCsvDataset(csvText: string, fileName = 'Uploaded CSV'): DatasetTable {
  return parseCsvDatasetDetailed(csvText, fileName).dataset;
}

export function computeRegressionMetrics(
  yTrue: number[],
  yPred: number[]
): RegressionMetrics {
  const n = yTrue.length;
  if (n === 0) return { mae: NaN, mse: NaN, rmse: NaN, r2: NaN };

  let absSum = 0;
  let sqSum = 0;
  let meanY = 0;
  for (let i = 0; i < n; i++) meanY += yTrue[i];
  meanY /= n;

  let ssTot = 0;
  for (let i = 0; i < n; i++) {
    const err = yTrue[i] - yPred[i];
    absSum += Math.abs(err);
    sqSum += err * err;
    const diff = yTrue[i] - meanY;
    ssTot += diff * diff;
  }

  const mae = absSum / n;
  const mse = sqSum / n;
  const rmse = Math.sqrt(mse);
  const r2 = ssTot > 1e-15 ? 1 - sqSum / ssTot : sqSum <= 1e-15 ? 1 : 0;

  return { mae, mse, rmse, r2 };
}

/**
 * Solves (A + ridge*I) * x = b via Gaussian elimination with partial pivoting.
 */
function solveLinearSystem(A: number[][], b: number[]): number[] | null {
  const n = A.length;
  const M = A.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > maxVal) {
        maxVal = Math.abs(M[r][col]);
        pivotRow = r;
      }
    }
    if (maxVal < 1e-12) return null;
    if (pivotRow !== col) {
      const tmp = M[col];
      M[col] = M[pivotRow];
      M[pivotRow] = tmp;
    }

    const pivot = M[col][col];
    for (let j = col; j <= n; j++) M[col][j] /= pivot;

    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      for (let j = col; j <= n; j++) {
        M[r][j] -= factor * M[col][j];
      }
    }
  }

  return M.map((row) => row[n]);
}

function buildFeatureMatrix(
  rows: Record<string, number>[],
  inputCols: string[],
  degree: number
): { X: number[][]; expandedNames: string[] } {
  if (degree === 1 || inputCols.length > 1) {
    return {
      X: rows.map((r) => inputCols.map((c) => r[c])),
      expandedNames: [...inputCols],
    };
  }
  const col = inputCols[0];
  const expandedNames: string[] = [];
  for (let d = 1; d <= degree; d++) {
    expandedNames.push(d === 1 ? col : `${col}^${d}`);
  }
  const X = rows.map((r) => {
    const val = r[col];
    const feats: number[] = [];
    for (let d = 1; d <= degree; d++) {
      feats.push(Math.pow(val, d));
    }
    return feats;
  });
  return { X, expandedNames };
}

export interface MLTrainingConfig {
  dataset: DatasetTable;
  inputCols: string[];
  targetCol: string;
  optimizer: MLOptimizerType;
  learningRate: number;
  epochs: number;
  batchSize?: number;
  trainRatio?: number;
  standardize?: boolean;
  degree?: number;
  l2Lambda?: number;
  seed?: number;
  skipShuffle?: boolean;
}

/**
 * Trains linear or polynomial regression from scratch minimizing:
 *   L(w, b) = (1/m) * sum((y_hat_i - y_i)^2) + lambda * ||w||_2^2
 * Fit statistics (mean, std) are computed strictly on the training split to prevent data leakage.
 */
export function trainLinearRegressionFromScratch(
  config: MLTrainingConfig
): MLTrainingResult {
  const {
    dataset,
    inputCols,
    targetCol,
    optimizer,
    learningRate,
    epochs,
    batchSize = 16,
    trainRatio = 0.75,
    standardize = true,
    degree = 1,
    l2Lambda = 0,
    seed = 2026,
  } = config;

  if (!dataset || dataset.rows.length < 4) {
    throw new Error('Dataset must contain at least 4 complete numeric observations.');
  }
  if (inputCols.length === 0) {
    throw new Error('Select at least one input feature column.');
  }
  if (new Set(inputCols).size !== inputCols.length) {
    throw new Error('Duplicate feature columns selected; each input feature must be unique.');
  }
  if (inputCols.includes(targetCol)) {
    throw new Error('Target column cannot also be selected as an input feature.');
  }
  if (!Number.isFinite(learningRate) || learningRate <= 0) {
    throw new Error('Learning rate must be strictly positive.');
  }
  if (!Number.isInteger(epochs) || epochs < 1 || epochs > 5000) {
    throw new Error('Epochs must be an integer between 1 and 5000.');
  }
  if (!Number.isFinite(l2Lambda) || l2Lambda < 0) {
    throw new Error('L2 regularization λ must be non-negative (λ >= 0).');
  }
  if (!Number.isInteger(degree) || degree < 1 || degree > 12) {
    throw new Error('Polynomial degree must be an integer between 1 and 12.');
  }
  if (!Number.isInteger(batchSize) || batchSize < 1) {
    throw new Error('Batch size must be a positive integer.');
  }
  if (!Number.isFinite(trainRatio) || trainRatio <= 0.05 || trainRatio >= 0.95) {
    throw new Error('Train split ratio must lie strictly in (0.05, 0.95).');
  }
  if (!Number.isFinite(seed)) {
    throw new Error('Random seed must be a finite number.');
  }

  for (let i = 0; i < dataset.rows.length; i++) {
    const r = dataset.rows[i];
    if (!Number.isFinite(r[targetCol])) {
      throw new Error(`Row ${i + 1} has non-finite target value in "${targetCol}".`);
    }
    for (const col of inputCols) {
      if (!Number.isFinite(r[col])) {
        throw new Error(`Row ${i + 1} has non-finite feature value in "${col}".`);
      }
    }
  }

  // Deterministic Fisher-Yates shuffle & train/validation split (skipped when caller supplies exact fold order)
  const rng = createRng(seed);
  let shuffledRows = dataset.rows;
  if (!config.skipShuffle) {
    const indices = dataset.rows.map((_, i) => i);
    for (let i = indices.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = indices[i];
      indices[i] = indices[j];
      indices[j] = tmp;
    }
    shuffledRows = indices.map((i) => dataset.rows[i]);
  }
  const splitIdx = Math.max(
    2,
    Math.min(shuffledRows.length - 2, Math.floor(shuffledRows.length * trainRatio))
  );
  const trainRows = shuffledRows.slice(0, splitIdx);
  const valRows = shuffledRows.slice(splitIdx);

  const { X: XTrainRaw, expandedNames } = buildFeatureMatrix(
    trainRows,
    inputCols,
    degree
  );
  const { X: XValRaw } = buildFeatureMatrix(valRows, inputCols, degree);

  const yTrain = trainRows.map((r) => r[targetCol]);
  const yVal = valRows.map((r) => r[targetCol]);
  const nTrain = XTrainRaw.length;
  const nVal = XValRaw.length;
  const p = expandedNames.length;

  // Compute training-set statistics ONLY on training split (no leakage into validation)
  const means = new Array<number>(p).fill(0);
  const stds = new Array<number>(p).fill(1);
  const zeroVarianceFeatures: string[] = [];

  for (let j = 0; j < p; j++) {
    let sum = 0;
    for (let i = 0; i < nTrain; i++) sum += XTrainRaw[i][j];
    const mean = sum / nTrain;

    let sq = 0;
    for (let i = 0; i < nTrain; i++) {
      const d = XTrainRaw[i][j] - mean;
      sq += d * d;
    }
    const s = Math.sqrt(sq / nTrain);
    if (s <= 1e-10) {
      zeroVarianceFeatures.push(expandedNames[j]);
    }
    if (standardize) {
      means[j] = mean;
      stds[j] = s > 1e-10 ? s : 1;
    }
  }

  const preprocessingWarnings: string[] = [];
  if (zeroVarianceFeatures.length > 0) {
    preprocessingWarnings.push(
      `Constant / zero-variance training feature(s): ${zeroVarianceFeatures.join(', ')}. ${
        standardize ? 'Standardization centers them to 0 with unit scale.' : 'May cause collinear OLS benchmark.'
      }`
    );
  }

  const XTrain = XTrainRaw.map((row) =>
    row.map((v, j) => (standardize ? (v - means[j]) / stds[j] : v))
  );
  const XVal = XValRaw.map((row) =>
    row.map((v, j) => (standardize ? (v - means[j]) / stds[j] : v))
  );

  // Initialize parameters at zero
  const w = new Array<number>(p).fill(0);
  let b = 0;

  // Optimizer state
  const vw = new Array<number>(p).fill(0);
  let vb = 0;
  const sw = new Array<number>(p).fill(0);
  let sb = 0;
  const mw = new Array<number>(p).fill(0);
  let mb = 0;
  let adamStep = 0;

  const beta = 0.9;
  const rho = 0.9;
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;

  const predict = (X: number[][]) =>
    X.map((row) => {
      let s = b;
      for (let j = 0; j < p; j++) s += w[j] * row[j];
      return s;
    });

  const history: EpochRecord[] = [];
  let status: MLTrainingResult['status'] = 'completed';
  let statusMessage = `Completed ${epochs} epochs with ${optimizer.toUpperCase()}.`;
  let totalUpdates = 0;

  // Gradient of L(w, b) = (1/m)*sum((pred - y)^2) + lambda * ||w||_2^2
  const applyBatchUpdate = (batchIndices: number[]) => {
    const m = batchIndices.length;
    const gw = new Array<number>(p).fill(0);
    let gb = 0;

    for (const idx of batchIndices) {
      const row = XTrain[idx];
      let pred = b;
      for (let j = 0; j < p; j++) pred += w[j] * row[j];
      const err = pred - yTrain[idx];
      gb += (2 / m) * err;
      for (let j = 0; j < p; j++) {
        gw[j] += (2 / m) * err * row[j];
      }
    }

    for (let j = 0; j < p; j++) {
      gw[j] += 2 * l2Lambda * w[j];
    }

    if (optimizer === 'batch_gd' || optimizer === 'sgd' || optimizer === 'minibatch_gd') {
      for (let j = 0; j < p; j++) w[j] -= learningRate * gw[j];
      b -= learningRate * gb;
    } else if (optimizer === 'momentum') {
      for (let j = 0; j < p; j++) {
        vw[j] = beta * vw[j] - learningRate * gw[j];
        w[j] += vw[j];
      }
      vb = beta * vb - learningRate * gb;
      b += vb;
    } else if (optimizer === 'rmsprop') {
      for (let j = 0; j < p; j++) {
        sw[j] = rho * sw[j] + (1 - rho) * gw[j] * gw[j];
        w[j] -= (learningRate / (Math.sqrt(sw[j]) + eps)) * gw[j];
      }
      sb = rho * sb + (1 - rho) * gb * gb;
      b -= (learningRate / (Math.sqrt(sb) + eps)) * gb;
    } else if (optimizer === 'adam') {
      adamStep += 1;
      for (let j = 0; j < p; j++) {
        mw[j] = beta1 * mw[j] + (1 - beta1) * gw[j];
        sw[j] = beta2 * sw[j] + (1 - beta2) * gw[j] * gw[j];
        const mHat = mw[j] / (1 - Math.pow(beta1, adamStep));
        const sHat = sw[j] / (1 - Math.pow(beta2, adamStep));
        w[j] -= (learningRate / (Math.sqrt(sHat) + eps)) * mHat;
      }
      mb = beta1 * mb + (1 - beta1) * gb;
      sb = beta2 * sb + (1 - beta2) * gb * gb;
      const mbHat = mb / (1 - Math.pow(beta1, adamStep));
      const sbHat = sb / (1 - Math.pow(beta2, adamStep));
      b -= (learningRate / (Math.sqrt(sbHat) + eps)) * mbHat;
    }

    totalUpdates += 1;
    return Math.hypot(...gw, gb);
  };

  const computeFullGradNorm = () => {
    const gw = new Array<number>(p).fill(0);
    let gb = 0;
    for (let i = 0; i < nTrain; i++) {
      const row = XTrain[i];
      let pred = b;
      for (let j = 0; j < p; j++) pred += w[j] * row[j];
      const err = pred - yTrain[i];
      gb += (2 / nTrain) * err;
      for (let j = 0; j < p; j++) {
        gw[j] += (2 / nTrain) * err * row[j];
      }
    }
    for (let j = 0; j < p; j++) {
      gw[j] += 2 * l2Lambda * w[j];
    }
    return Math.hypot(...gw, gb);
  };

  const allTrainIndices = Array.from({ length: nTrain }, (_, i) => i);

  // Epoch 0: initial state before any gradient updates
  {
    const initTrainMse = computeRegressionMetrics(yTrain, predict(XTrain)).mse;
    const initValMse = computeRegressionMetrics(yVal, predict(XVal)).mse;
    history.push({
      epoch: 0,
      trainMse: initTrainMse,
      valMse: initValMse,
      weightsNorm: Math.hypot(...w),
      gradNorm: computeFullGradNorm(),
      updatesCompleted: 0,
      weightsPreview: [...w],
      bias: b,
    });
  }

  for (let epoch = 1; epoch <= epochs; epoch++) {
    let lastBatchGradNorm: number | undefined;
    if (optimizer === 'sgd') {
      const order = [...allTrainIndices];
      for (let i = order.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        [order[i], order[j]] = [order[j], order[i]];
      }
      for (const idx of order) {
        lastBatchGradNorm = applyBatchUpdate([idx]);
      }
    } else if (optimizer === 'minibatch_gd') {
      const order = [...allTrainIndices];
      for (let i = order.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        [order[i], order[j]] = [order[j], order[i]];
      }
      const effBatch = Math.max(1, Math.min(nTrain, batchSize));
      for (let start = 0; start < nTrain; start += effBatch) {
        lastBatchGradNorm = applyBatchUpdate(order.slice(start, start + effBatch));
      }
    } else {
      applyBatchUpdate(allTrainIndices);
    }

    // Always evaluate full training-dataset gradient norm at epoch end for fair cross-optimizer comparison
    const gradNorm = computeFullGradNorm();
    const trainPred = predict(XTrain);
    const valPred = predict(XVal);
    const trainMse = computeRegressionMetrics(yTrain, trainPred).mse;
    const valMse = computeRegressionMetrics(yVal, valPred).mse;

    if (
      !Number.isFinite(trainMse) ||
      !Number.isFinite(valMse) ||
      !Number.isFinite(gradNorm) ||
      trainMse > 1e15
    ) {
      status = 'diverged';
      statusMessage = `Training diverged at epoch ${epoch} (learning rate α = ${learningRate} is too large).`;
      break;
    }

    history.push({
      epoch,
      trainMse,
      valMse,
      weightsNorm: Math.hypot(...w),
      gradNorm,
      batchGradNorm: lastBatchGradNorm,
      updatesCompleted: totalUpdates,
      weightsPreview: [...w],
      bias: b,
    });

    if (epoch > 5 && gradNorm < 1e-7 && optimizer !== 'sgd' && optimizer !== 'minibatch_gd') {
      status = 'converged';
      statusMessage = `Converged at epoch ${epoch} (||∇L|| = ${gradNorm.toExponential(2)}).`;
      break;
    }
  }

  const yTrainPred = predict(XTrain);
  const yValPred = predict(XVal);
  const trainMetrics = computeRegressionMetrics(yTrain, yTrainPred);
  const valMetrics = computeRegressionMetrics(yVal, yValPred);

  // Map standardized weights back to original feature units
  const rawWeights = w.map((wj, j) => (standardize ? wj / stds[j] : wj));
  let rawBias = b;
  if (standardize) {
    for (let j = 0; j < p; j++) {
      rawBias -= (w[j] * means[j]) / stds[j];
    }
  }

  // Exact Closed-Form Ridge/OLS Benchmark on XTrain matching L(w,b) = MSE + lambda*||w||^2
  let olsBenchmark: MLTrainingResult['olsBenchmark'] = null;
  const dimAug = p + 1;
  const XtX: number[][] = Array.from({ length: dimAug }, () =>
    new Array<number>(dimAug).fill(0)
  );
  const Xty = new Array<number>(dimAug).fill(0);

  for (let i = 0; i < nTrain; i++) {
    const aug = [...XTrain[i], 1];
    for (let r = 0; r < dimAug; r++) {
      Xty[r] += aug[r] * yTrain[i];
      for (let c = 0; c < dimAug; c++) {
        XtX[r][c] += aug[r] * aug[c];
      }
    }
  }
  for (let r = 0; r < p; r++) {
    XtX[r][r] += nTrain * l2Lambda + 1e-10;
  }
  XtX[p][p] += 1e-10;

  const thetaOls = solveLinearSystem(XtX, Xty);
  if (thetaOls) {
    const wOls = thetaOls.slice(0, p);
    const bOls = thetaOls[p];
    const predOls = (X: number[][]) =>
      X.map((row) => {
        let s = bOls;
        for (let j = 0; j < p; j++) s += wOls[j] * row[j];
        return s;
      });
    olsBenchmark = {
      weights: wOls,
      bias: bOls,
      trainMetrics: computeRegressionMetrics(yTrain, predOls(XTrain)),
      valMetrics: computeRegressionMetrics(yVal, predOls(XVal)),
    };
  }

  return {
    optimizer,
    epochs: history.length - 1,
    learningRate,
    batchSize,
    seed,
    nTrain,
    nVal,
    totalUpdates,
    standardized: standardize,
    degree,
    l2Lambda,
    objectiveFormula: 'L(w, b) = (1/m) sum((y_hat_i - y_i)^2) + lambda * ||w||_2^2',
    featureNames: expandedNames,
    targetName: targetCol,
    weights: [...w],
    bias: b,
    rawWeights,
    rawBias,
    history,
    trainMetrics,
    valMetrics,
    yTrainActual: yTrain,
    yTrainPred,
    yValActual: yVal,
    yValPred,
    xTrainPrimary: trainRows.map((r) => r[inputCols[0]]),
    xValPrimary: valRows.map((r) => r[inputCols[0]]),
    preprocessingWarnings:
      preprocessingWarnings.length > 0 ? preprocessingWarnings : undefined,
    olsBenchmark,
    status,
    statusMessage,
  };
}

// ============================================================================
// BINARY LOGISTIC REGRESSION & K-FOLD CROSS-VALIDATION
// ============================================================================

export interface ClassificationMetrics {
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  logLoss: number;
  tp: number;
  fp: number;
  tn: number;
  fn: number;
}

export interface LogisticEpochRecord {
  epoch: number;
  trainBce: number;
  valBce: number;
  valAccuracy: number;
  gradNorm: number;
  updatesCompleted: number;
}

export interface LogisticTrainingResult {
  optimizer: MLOptimizerType;
  epochs: number;
  learningRate: number;
  batchSize: number;
  seed: number;
  nTrain: number;
  nVal: number;
  totalUpdates: number;
  standardized: boolean;
  l2Lambda: number;
  threshold: number;
  featureNames: string[];
  targetName: string;
  weights: number[];
  bias: number;
  history: LogisticEpochRecord[];
  trainMetrics: ClassificationMetrics;
  valMetrics: ClassificationMetrics;
  yValActual: number[];
  yValProb: number[];
  status: 'converged' | 'completed' | 'diverged';
  statusMessage: string;
}

function sigmoid(z: number): number {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

export function computeClassificationMetrics(
  yTrue: number[],
  yProb: number[],
  threshold = 0.5
): ClassificationMetrics {
  const n = yTrue.length;
  if (n === 0) {
    return {
      accuracy: NaN,
      precision: NaN,
      recall: NaN,
      f1: NaN,
      logLoss: NaN,
      tp: 0,
      fp: 0,
      tn: 0,
      fn: 0,
    };
  }
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;
  let bceSum = 0;
  const eps = 1e-12;

  for (let i = 0; i < n; i++) {
    const y = yTrue[i] >= 0.5 ? 1 : 0;
    const p = Math.min(1 - eps, Math.max(eps, yProb[i]));
    bceSum += -(y * Math.log(p) + (1 - y) * Math.log(1 - p));
    const pred = p >= threshold ? 1 : 0;
    if (pred === 1 && y === 1) tp++;
    else if (pred === 1 && y === 0) fp++;
    else if (pred === 0 && y === 0) tn++;
    else fn++;
  }

  const accuracy = (tp + tn) / n;
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

  return {
    accuracy,
    precision,
    recall,
    f1,
    logLoss: bceSum / n,
    tp,
    fp,
    tn,
    fn,
  };
}

export function trainLogisticRegressionFromScratch(
  config: MLTrainingConfig & { threshold?: number }
): LogisticTrainingResult {
  const {
    dataset,
    inputCols,
    targetCol,
    optimizer,
    learningRate,
    epochs,
    batchSize = 16,
    trainRatio = 0.75,
    standardize = true,
    l2Lambda = 0,
    seed = 2026,
    threshold = 0.5,
  } = config;

  if (!dataset || dataset.rows.length < 6) {
    throw new Error('Classification requires at least 6 observations.');
  }
  if (inputCols.length === 0) {
    throw new Error('Select at least one input feature column.');
  }
  if (inputCols.includes(targetCol)) {
    throw new Error('Target column cannot also be an input feature.');
  }
  if (!Number.isFinite(learningRate) || learningRate <= 0) {
    throw new Error('Learning rate must be strictly positive.');
  }

  for (let i = 0; i < dataset.rows.length; i++) {
    const tv = dataset.rows[i][targetCol];
    if (tv !== 0 && tv !== 1) {
      throw new Error(
        `Logistic classification requires binary target values {0, 1} in "${targetCol}" (found ${tv} at row ${i + 1}).`
      );
    }
  }

  const rng = createRng(seed);
  let shuffled = dataset.rows;
  if (!config.skipShuffle) {
    const indices = dataset.rows.map((_, i) => i);
    for (let i = indices.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [indices[i], indices[j]] = [indices[j], indices[i]];
    }
    shuffled = indices.map((i) => dataset.rows[i]);
  }
  const splitIdx = Math.max(3, Math.min(shuffled.length - 2, Math.floor(shuffled.length * trainRatio)));
  const trainRows = shuffled.slice(0, splitIdx);
  const valRows = shuffled.slice(splitIdx);

  const p = inputCols.length;
  const XTrainRaw = trainRows.map((r) => inputCols.map((c) => r[c]));
  const XValRaw = valRows.map((r) => inputCols.map((c) => r[c]));
  const yTrain = trainRows.map((r) => r[targetCol]);
  const yVal = valRows.map((r) => r[targetCol]);
  const nTrain = XTrainRaw.length;
  const nVal = XValRaw.length;

  const means = new Array<number>(p).fill(0);
  const stds = new Array<number>(p).fill(1);
  if (standardize) {
    for (let j = 0; j < p; j++) {
      let s = 0;
      for (let i = 0; i < nTrain; i++) s += XTrainRaw[i][j];
      const m = s / nTrain;
      let sq = 0;
      for (let i = 0; i < nTrain; i++) sq += (XTrainRaw[i][j] - m) ** 2;
      const sd = Math.sqrt(sq / nTrain);
      means[j] = m;
      stds[j] = sd > 1e-10 ? sd : 1;
    }
  }

  const XTrain = XTrainRaw.map((row) =>
    row.map((v, j) => (standardize ? (v - means[j]) / stds[j] : v))
  );
  const XVal = XValRaw.map((row) =>
    row.map((v, j) => (standardize ? (v - means[j]) / stds[j] : v))
  );

  const w = new Array<number>(p).fill(0);
  let b = 0;
  const vw = new Array<number>(p).fill(0);
  let vb = 0;
  const sw = new Array<number>(p).fill(0);
  let sb = 0;
  const mw = new Array<number>(p).fill(0);
  let mb = 0;
  let adamStep = 0;
  let totalUpdates = 0;

  const predictProbs = (X: number[][]) =>
    X.map((row) => {
      let z = b;
      for (let j = 0; j < p; j++) z += w[j] * row[j];
      return sigmoid(z);
    });

  const applyBatch = (idxs: number[]) => {
    const m = idxs.length;
    const gw = new Array<number>(p).fill(0);
    let gb = 0;
    for (const idx of idxs) {
      const row = XTrain[idx];
      let z = b;
      for (let j = 0; j < p; j++) z += w[j] * row[j];
      const diff = sigmoid(z) - yTrain[idx];
      gb += diff / m;
      for (let j = 0; j < p; j++) gw[j] += (diff * row[j]) / m;
    }
    for (let j = 0; j < p; j++) gw[j] += 2 * l2Lambda * w[j];

    if (optimizer === 'batch_gd' || optimizer === 'sgd' || optimizer === 'minibatch_gd') {
      for (let j = 0; j < p; j++) w[j] -= learningRate * gw[j];
      b -= learningRate * gb;
    } else if (optimizer === 'momentum') {
      for (let j = 0; j < p; j++) {
        vw[j] = 0.9 * vw[j] - learningRate * gw[j];
        w[j] += vw[j];
      }
      vb = 0.9 * vb - learningRate * gb;
      b += vb;
    } else if (optimizer === 'rmsprop') {
      for (let j = 0; j < p; j++) {
        sw[j] = 0.9 * sw[j] + 0.1 * gw[j] * gw[j];
        w[j] -= (learningRate / (Math.sqrt(sw[j]) + 1e-8)) * gw[j];
      }
      sb = 0.9 * sb + 0.1 * gb * gb;
      b -= (learningRate / (Math.sqrt(sb) + 1e-8)) * gb;
    } else {
      adamStep += 1;
      for (let j = 0; j < p; j++) {
        mw[j] = 0.9 * mw[j] + 0.1 * gw[j];
        sw[j] = 0.999 * sw[j] + 0.001 * gw[j] * gw[j];
        const mh = mw[j] / (1 - Math.pow(0.9, adamStep));
        const sh = sw[j] / (1 - Math.pow(0.999, adamStep));
        w[j] -= (learningRate / (Math.sqrt(sh) + 1e-8)) * mh;
      }
      mb = 0.9 * mb + 0.1 * gb;
      sb = 0.999 * sb + 0.001 * gb * gb;
      b -=
        (learningRate / (Math.sqrt(sb / (1 - Math.pow(0.999, adamStep))) + 1e-8)) *
        (mb / (1 - Math.pow(0.9, adamStep)));
    }
    totalUpdates += 1;
  };

  const computeFullGradNorm = () => {
    const gw = new Array<number>(p).fill(0);
    let gb = 0;
    for (let i = 0; i < nTrain; i++) {
      const row = XTrain[i];
      let z = b;
      for (let j = 0; j < p; j++) z += w[j] * row[j];
      const diff = sigmoid(z) - yTrain[i];
      gb += diff / nTrain;
      for (let j = 0; j < p; j++) gw[j] += (diff * row[j]) / nTrain;
    }
    for (let j = 0; j < p; j++) gw[j] += 2 * l2Lambda * w[j];
    return Math.hypot(...gw, gb);
  };

  const allIdx = Array.from({ length: nTrain }, (_, i) => i);
  const history: LogisticEpochRecord[] = [];
  let status: LogisticTrainingResult['status'] = 'completed';
  let statusMessage = `Completed ${epochs} epochs with ${optimizer.toUpperCase()}.`;

  const initTrain = computeClassificationMetrics(yTrain, predictProbs(XTrain), threshold);
  const initVal = computeClassificationMetrics(yVal, predictProbs(XVal), threshold);
  history.push({
    epoch: 0,
    trainBce: initTrain.logLoss,
    valBce: initVal.logLoss,
    valAccuracy: initVal.accuracy,
    gradNorm: computeFullGradNorm(),
    updatesCompleted: 0,
  });

  for (let ep = 1; ep <= epochs; ep++) {
    if (optimizer === 'sgd') {
      const ord = [...allIdx];
      for (let i = ord.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        [ord[i], ord[j]] = [ord[j], ord[i]];
      }
      for (const idx of ord) applyBatch([idx]);
    } else if (optimizer === 'minibatch_gd') {
      const ord = [...allIdx];
      for (let i = ord.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        [ord[i], ord[j]] = [ord[j], ord[i]];
      }
      const eff = Math.max(1, Math.min(nTrain, batchSize));
      for (let s = 0; s < nTrain; s += eff) applyBatch(ord.slice(s, s + eff));
    } else {
      applyBatch(allIdx);
    }

    const gradNorm = computeFullGradNorm();
    const tm = computeClassificationMetrics(yTrain, predictProbs(XTrain), threshold);
    const vm = computeClassificationMetrics(yVal, predictProbs(XVal), threshold);
    if (!Number.isFinite(tm.logLoss) || !Number.isFinite(gradNorm)) {
      status = 'diverged';
      statusMessage = `Logistic training diverged at epoch ${ep}.`;
      break;
    }
    history.push({
      epoch: ep,
      trainBce: tm.logLoss,
      valBce: vm.logLoss,
      valAccuracy: vm.accuracy,
      gradNorm,
      updatesCompleted: totalUpdates,
    });
    if (ep > 5 && gradNorm < 1e-6 && optimizer !== 'sgd' && optimizer !== 'minibatch_gd') {
      status = 'converged';
      statusMessage = `Converged at epoch ${ep} (||∇BCE|| = ${gradNorm.toExponential(2)}).`;
      break;
    }
  }

  const yTrainProb = predictProbs(XTrain);
  const yValProb = predictProbs(XVal);

  return {
    optimizer,
    epochs: history.length - 1,
    learningRate,
    batchSize,
    seed,
    nTrain,
    nVal,
    totalUpdates,
    standardized: standardize,
    l2Lambda,
    threshold,
    featureNames: [...inputCols],
    targetName: targetCol,
    weights: [...w],
    bias: b,
    history,
    trainMetrics: computeClassificationMetrics(yTrain, yTrainProb, threshold),
    valMetrics: computeClassificationMetrics(yVal, yValProb, threshold),
    yValActual: yVal,
    yValProb,
    status,
    statusMessage,
  };
}

export interface KFoldFoldMetric {
  fold: number;
  nTrain: number;
  nVal: number;
  primaryMetric: number;
  secondaryMetric: number;
}

export interface KFoldCrossValidationResult {
  taskType: 'regression' | 'classification';
  k: number;
  primaryMetricLabel: string;
  secondaryMetricLabel: string;
  folds: KFoldFoldMetric[];
  meanPrimary: number;
  stdPrimary: number;
  meanSecondary: number;
  stdSecondary: number;
}

export function runKFoldCrossValidation(
  config: MLTrainingConfig & { taskType: 'regression' | 'classification'; kFolds?: number }
): KFoldCrossValidationResult {
  const k = Math.max(2, Math.min(10, config.kFolds ?? 5));
  const rows = config.dataset.rows;
  if (rows.length < k * 2) {
    throw new Error(`Dataset needs at least ${k * 2} rows for ${k}-fold cross-validation.`);
  }

  const rng = createRng(config.seed ?? 2026);
  const indices = rows.map((_, i) => i);
  for (let i = indices.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [indices[i], indices[j]] = [indices[j], indices[i]];
  }

  const folds: KFoldFoldMetric[] = [];
  for (let f = 0; f < k; f++) {
    const start = Math.floor((f * indices.length) / k);
    const end = Math.floor(((f + 1) * indices.length) / k);
    const valSet = new Set(indices.slice(start, end));
    const orderedRows = [
      ...indices.filter((idx) => !valSet.has(idx)).map((idx) => rows[idx]),
      ...indices.slice(start, end).map((idx) => rows[idx]),
    ];
    const foldRatio = (indices.length - valSet.size) / indices.length;
    const foldDataset: DatasetTable = { ...config.dataset, rows: orderedRows };

    if (config.taskType === 'regression') {
      const res = trainLinearRegressionFromScratch({
        ...config,
        dataset: foldDataset,
        trainRatio: Math.min(0.92, Math.max(0.5, foldRatio)),
        seed: (config.seed ?? 2026) + f * 31,
        skipShuffle: true,
      });
      folds.push({
        fold: f + 1,
        nTrain: res.nTrain,
        nVal: res.nVal,
        primaryMetric: res.valMetrics.r2,
        secondaryMetric: res.valMetrics.rmse,
      });
    } else {
      const res = trainLogisticRegressionFromScratch({
        ...config,
        dataset: foldDataset,
        trainRatio: Math.min(0.92, Math.max(0.5, foldRatio)),
        seed: (config.seed ?? 2026) + f * 31,
        skipShuffle: true,
      });
      folds.push({
        fold: f + 1,
        nTrain: res.nTrain,
        nVal: res.nVal,
        primaryMetric: res.valMetrics.accuracy,
        secondaryMetric: res.valMetrics.f1,
      });
    }
  }

  const stats = (arr: number[]) => {
    const mean = arr.reduce((a, b) => a + b, 0) / arr.length;
    const variance = arr.reduce((a, b) => a + (b - mean) ** 2, 0) / arr.length;
    return { mean, std: Math.sqrt(variance) };
  };

  const pStats = stats(folds.map((f) => f.primaryMetric));
  const sStats = stats(folds.map((f) => f.secondaryMetric));

  return {
    taskType: config.taskType,
    k,
    primaryMetricLabel: config.taskType === 'regression' ? 'Val R²' : 'Val Accuracy',
    secondaryMetricLabel: config.taskType === 'regression' ? 'Val RMSE' : 'Val F1-Score',
    folds,
    meanPrimary: pStats.mean,
    stdPrimary: pStats.std,
    meanSecondary: sStats.mean,
    stdSecondary: sStats.std,
  };
}

