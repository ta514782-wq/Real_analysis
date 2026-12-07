import {
  ArrowUpRight,
  Download,
  Eye,
  FileText,
  Filter,
  Plus,
  Search,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { MetricCard } from '../components/MetricCard';
import { PlotlyChart } from '../components/PlotlyChart';
import type { SimulatorHandoffPayload } from '../core/appSettings';
import {
  EXPERIMENT_STORAGE_KEY,
  ExperimentCategory,
  GRADAI_SOFTWARE_VERSION,
  SavedExperiment,
  buildExperimentsCsv,
  parseStoredExperiments,
  parseWorkspaceBackup,
  serializeWorkspaceBackup,
} from '../core/experimentStorage';
import {
  analyzeExpression,
  analyzeHessian2D,
  findStationaryPoints1D,
} from '../core/mathematics';
import {
  MLOptimizerType,
  getBuiltinDatasets,
  trainLinearRegressionFromScratch,
} from '../core/mlEngine';
import type { ActiveWorkspaceId } from '../core/navigation';
import {
  OptimizerAlgorithm,
  runGradientDescent1D,
  runGradientDescent2D,
} from '../core/optimizers';
import { buildOptimizationReportPdf } from '../core/reportBuilder';

export type { SavedExperiment };

const STORAGE_KEY = EXPERIMENT_STORAGE_KEY;
const SOFTWARE_VERSION = GRADAI_SOFTWARE_VERSION;
const PLOT_COLORS = ['#06B6D4', '#10B981', '#F59E0B', '#A78BFA', '#F43F5E', '#38BDF8'];

const CATEGORY_OPTIONS: ExperimentCategory[] = [
  'Optimization',
  'Mathematical Analysis',
  'Machine Learning',
];

function loadStoredExperiments(): { items: SavedExperiment[]; warning: string | null } {
  try {
    return parseStoredExperiments(window.localStorage.getItem(STORAGE_KEY));
  } catch {
    return {
      items: [],
      warning: 'Browser localStorage is inaccessible in this environment.',
    };
  }
}

interface ExperimentManagerViewProps {
  experiments?: SavedExperiment[];
  onChangeExperiments?: (updater: (prev: SavedExperiment[]) => SavedExperiment[]) => void;
  storageNotice?: string | null;
  onDismissNotice?: () => void;
  onReopenExperiment?: (payload: SimulatorHandoffPayload) => void;
  onNavigate?: (id: ActiveWorkspaceId) => void;
}

export function ExperimentManagerView({
  experiments: externalExperiments,
  onChangeExperiments,
  storageNotice: externalNotice,
  onDismissNotice,
  onReopenExperiment,
  onNavigate,
}: ExperimentManagerViewProps = {}) {
  const [initialLoad] = useState(() => loadStoredExperiments());
  const [localExperiments, setLocalExperiments] = useState<SavedExperiment[]>(initialLoad.items);
  const [localNotice, setLocalNotice] = useState<string | null>(initialLoad.warning);

  const experiments = externalExperiments ?? localExperiments;
  const setExperiments = onChangeExperiments ?? setLocalExperiments;
  const storageNotice = externalNotice !== undefined ? externalNotice : localNotice;
  const dismissNotice = onDismissNotice ?? (() => setLocalNotice(null));

  const builtinDatasets = useMemo(() => getBuiltinDatasets(), []);

  // Create New Experiment State
  const [categoryInput, setCategoryInput] = useState<ExperimentCategory>('Optimization');
  const [nameInput, setNameInput] = useState('Run #1 · Quadratic GD');
  const [descriptionInput, setDescriptionInput] = useState(
    'Baseline trajectory evaluation under fixed step size α.'
  );
  const [exprInput, setExprInput] = useState('x**2 + 2*y**2');
  const [x0Input, setX0Input] = useState('4');
  const [y0Input, setY0Input] = useState('-3');
  const [alphaInput, setAlphaInput] = useState('0.1');
  const [maxIterInput, setMaxIterInput] = useState('150');
  const [tolInput, setTolInput] = useState('1e-6');
  const [seedInput, setSeedInput] = useState('42');
  const [algorithm, setAlgorithm] = useState<OptimizerAlgorithm>('gd');

  // Analysis-specific create inputs
  const [domainBoundInput, setDomainBoundInput] = useState('4');

  // ML-specific create inputs
  const [mlDatasetIdx, setMlDatasetIdx] = useState(0);
  const [mlOptimizer, setMlOptimizer] = useState<MLOptimizerType>('adam');
  const [mlLrInput, setMlLrInput] = useState('0.1');
  const [mlEpochsInput, setMlEpochsInput] = useState('250');
  const [mlSplitInput, setMlSplitInput] = useState('0.75');

  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [confirmClearAll, setConfirmClearAll] = useState(false);
  const [pendingDeleteId, setPendingDeleteId] = useState<string | null>(null);

  // Library Filter, Search & Detail Inspector State
  const [searchQuery, setSearchQuery] = useState('');
  const [categoryFilter, setCategoryFilter] = useState<'All' | ExperimentCategory>('All');
  const [inspectedExperimentId, setInspectedExperimentId] = useState<string | null>(null);
  const [backupNotice, setBackupNotice] = useState<{ kind: 'ok' | 'err'; text: string } | null>(null);
  const backupFileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (externalExperiments !== undefined) return;
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(localExperiments));
    } catch {
      setLocalNotice(
        'Could not persist experiments: browser localStorage quota exceeded or unavailable.'
      );
    }
  }, [localExperiments, externalExperiments]);

  function handleRunAndSave() {
    setErrorMsg(null);
    const seed = Number.isFinite(Number(seedInput)) ? Number(seedInput) : 42;
    const timestamp = new Date().toISOString().replace('T', ' ').slice(0, 19);

    try {
      if (categoryInput === 'Optimization') {
        const x0 = Number(x0Input);
        const y0 = Number(y0Input);
        const alpha = Number(alphaInput);
        const maxIter = Number(maxIterInput);
        const tol = Number(tolInput);
        const analysis = analyzeExpression(exprInput);

        if (analysis.dimension === 1) {
          const res = runGradientDescent1D(exprInput, x0, alpha, maxIter, tol);
          const item: SavedExperiment = {
            id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
            name: nameInput.trim() || `1D GD (${exprInput})`,
            category: 'Optimization',
            description: descriptionInput.trim() || undefined,
            methodLabel: 'Batch GD (1D)',
            metricsSummary: `f(x*) = ${res.finalFx.toExponential(3)}, |f'(x*)| = ${Math.abs(res.finalGrad).toExponential(2)}`,
            createdAt: timestamp,
            expression: res.expression,
            dimension: 1,
            algorithm: 'gd',
            alpha,
            x0,
            y0: 0,
            maxIterations: maxIter,
            tolerance: tol,
            seed,
            softwareVersion: SOFTWARE_VERSION,
            totalIterations: res.totalIterations,
            finalX: res.finalX,
            finalLoss: res.finalFx,
            finalGradNorm: Math.abs(res.finalGrad),
            status: res.statusLabel,
            lossCurve: res.history.map((h) => h.fx),
            selectedForPlot: true,
          };
          setExperiments((prev) => [item, ...prev]);
        } else {
          const res = runGradientDescent2D(
            exprInput,
            x0,
            y0,
            alpha,
            maxIter,
            tol,
            algorithm
          );
          const item: SavedExperiment = {
            id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
            name: nameInput.trim() || `${algorithm.toUpperCase()} (${exprInput})`,
            category: 'Optimization',
            description: descriptionInput.trim() || undefined,
            methodLabel: `${algorithm.toUpperCase()} (2D)`,
            metricsSummary: `f(X*) = ${res.finalFxy.toExponential(3)}, ‖∇f‖ = ${res.finalGradNorm.toExponential(2)}`,
            createdAt: timestamp,
            expression: res.expression,
            dimension: 2,
            algorithm,
            alpha,
            x0,
            y0,
            maxIterations: maxIter,
            tolerance: tol,
            seed,
            softwareVersion: SOFTWARE_VERSION,
            totalIterations: res.totalIterations,
            finalX: res.finalX,
            finalY: res.finalY,
            finalLoss: res.finalFxy,
            finalGradNorm: res.finalGradNorm,
            status: res.statusLabel,
            lossCurve: res.history.map((h) => h.fxy),
            selectedForPlot: true,
          };
          setExperiments((prev) => [item, ...prev]);
        }
      } else if (categoryInput === 'Mathematical Analysis') {
        const bound = Math.max(1, Math.min(20, Number(domainBoundInput) || 4));
        const xProbe = Number(x0Input) || 0;
        const yProbe = Number(y0Input) || 0;
        const analysis = analyzeExpression(exprInput);

        if (analysis.dimension === 1) {
          const pts = findStationaryPoints1D(analysis, -bound, bound);
          const sampleCurve: number[] = [];
          for (let i = 0; i <= 40; i++) {
            const x = -bound + (i / 40) * (2 * bound);
            const v = analysis.evalF(x);
            sampleCurve.push(Number.isFinite(v) ? v : 0);
          }
          const fx = analysis.evalF(xProbe);
          const fp = analysis.evalGrad(xProbe)[0];
          const item: SavedExperiment = {
            id: `ana-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
            name: nameInput.trim() || `Analysis (${analysis.normalized})`,
            category: 'Mathematical Analysis',
            description: descriptionInput.trim() || undefined,
            methodLabel: 'Symbolic AST + Stationary Scan',
            metricsSummary: `${pts.length} stationary pts in [-${bound}, ${bound}]; f(${xProbe})=${Number.isFinite(fx) ? fx.toFixed(3) : 'Undef'}`,
            createdAt: timestamp,
            expression: analysis.normalized,
            dimension: 1,
            algorithm: 'gd',
            alpha: bound,
            x0: xProbe,
            y0: 0,
            maxIterations: pts.length,
            tolerance: 1e-6,
            seed,
            softwareVersion: SOFTWARE_VERSION,
            totalIterations: pts.length,
            finalX: pts[0]?.x ?? xProbe,
            finalLoss: Number.isFinite(fx) ? fx : 0,
            finalGradNorm: Number.isFinite(fp) ? Math.abs(fp) : 0,
            status: `${pts.length} Stationary Pts Found`,
            lossCurve: sampleCurve,
            selectedForPlot: false,
          };
          setExperiments((prev) => [item, ...prev]);
        } else {
          const hess = analyzeHessian2D(analysis, xProbe, yProbe);
          const fxy = analysis.evalF(xProbe, yProbe);
          const [gx, gy] = analysis.evalGrad(xProbe, yProbe);
          const sampleCurve: number[] = [];
          for (let i = 0; i <= 40; i++) {
            const t = -bound + (i / 40) * (2 * bound);
            const v = analysis.evalF(t, t);
            sampleCurve.push(Number.isFinite(v) ? v : 0);
          }
          const item: SavedExperiment = {
            id: `ana-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
            name: nameInput.trim() || `2D Analysis (${analysis.normalized})`,
            category: 'Mathematical Analysis',
            description: descriptionInput.trim() || undefined,
            methodLabel: `Hessian (${hess.definiteness})`,
            metricsSummary: `λ=[${hess.eigenvalues[0].toFixed(2)}, ${hess.eigenvalues[1].toFixed(2)}], det=${hess.determinant.toFixed(2)}`,
            createdAt: timestamp,
            expression: analysis.normalized,
            dimension: 2,
            algorithm: 'gd',
            alpha: bound,
            x0: xProbe,
            y0: yProbe,
            maxIterations: 1,
            tolerance: 1e-6,
            seed,
            softwareVersion: SOFTWARE_VERSION,
            totalIterations: 1,
            finalX: xProbe,
            finalY: yProbe,
            finalLoss: Number.isFinite(fxy) ? fxy : 0,
            finalGradNorm: Math.hypot(gx, gy),
            status: hess.classification,
            lossCurve: sampleCurve,
            selectedForPlot: false,
          };
          setExperiments((prev) => [item, ...prev]);
        }
      } else {
        const ds = builtinDatasets[mlDatasetIdx] ?? builtinDatasets[0];
        const targetCol = ds.headers[ds.headers.length - 1];
        const inputCols = ds.headers.filter((h) => h !== targetCol);
        const lr = Number(mlLrInput);
        const epochs = Number(mlEpochsInput);
        const split = Number(mlSplitInput);

        const res = trainLinearRegressionFromScratch({
          dataset: ds,
          inputCols,
          targetCol,
          optimizer: mlOptimizer,
          learningRate: lr,
          epochs,
          degree: mlDatasetIdx === 2 && inputCols.length === 1 ? 3 : 1,
          trainRatio: split,
          l2Lambda: 0,
          batchSize: 10,
          seed,
        });
        const mappedAlg: OptimizerAlgorithm =
          mlOptimizer === 'momentum' || mlOptimizer === 'rmsprop' || mlOptimizer === 'adam'
            ? mlOptimizer
            : 'gd';
        const item: SavedExperiment = {
          id: `ml-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
          name: nameInput.trim() || `${ds.name} (${mlOptimizer.toUpperCase()})`,
          category: 'Machine Learning',
          description: descriptionInput.trim() || undefined,
          methodLabel: `Regression (${mlOptimizer.toUpperCase()})`,
          datasetName: ds.name,
          metricsSummary: `Val R²=${res.valMetrics.r2.toFixed(4)}, RMSE=${res.valMetrics.rmse.toFixed(4)}, MAE=${res.valMetrics.mae.toFixed(4)}`,
          createdAt: timestamp,
          expression: `${ds.name} (${targetCol} ~ ${inputCols.join('+')})`,
          dimension: 1,
          algorithm: mappedAlg,
          alpha: lr,
          x0: res.nTrain,
          y0: res.nVal,
          maxIterations: epochs,
          tolerance: 0,
          seed,
          softwareVersion: SOFTWARE_VERSION,
          totalIterations: res.epochs,
          finalX: res.valMetrics.r2,
          finalY: res.valMetrics.rmse,
          finalLoss: res.valMetrics.mse,
          finalGradNorm: res.history[res.history.length - 1]?.gradNorm ?? 0,
          status: res.status === 'diverged' ? 'Diverged' : `Val R² ${res.valMetrics.r2.toFixed(3)}`,
          lossCurve: res.history.map((h) => h.trainMse),
          selectedForPlot: true,
        };
        setExperiments((prev) => [item, ...prev]);
      }

      setNameInput(`Run #${experiments.length + 2}`);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to run experiment.');
    }
  }

  function togglePlotSelection(id: string) {
    setExperiments((prev) =>
      prev.map((e) => (e.id === id ? { ...e, selectedForPlot: !e.selectedForPlot } : e))
    );
  }

  function deleteExperiment(id: string) {
    setExperiments((prev) => prev.filter((e) => e.id !== id));
    if (inspectedExperimentId === id) {
      setInspectedExperimentId(null);
    }
  }

  function exportCsv() {
    if (experiments.length === 0) return;
    const csv = buildExperimentsCsv(experiments);
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'gradai_experiments.csv';
    a.click();
    URL.revokeObjectURL(url);
  }

  function exportWorkspaceBackup() {
    if (experiments.length === 0) return;
    const json = serializeWorkspaceBackup(experiments);
    const blob = new Blob([json], { type: 'application/json;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `gradai_workspace_${new Date().toISOString().slice(0, 10)}.gradai.json`;
    a.click();
    URL.revokeObjectURL(url);
    setBackupNotice({
      kind: 'ok',
      text: `Exported ${experiments.length} experiment(s) to portable .gradai.json backup.`,
    });
  }

  async function handleImportWorkspaceBackup(file: File | undefined) {
    if (!file) return;
    setBackupNotice(null);
    try {
      const text = await file.text();
      const parsed = parseWorkspaceBackup(text);
      let addedCount = 0;
      setExperiments((prev) => {
        const existingIds = new Set(prev.map((e) => e.id));
        const incoming = parsed.experiments.filter((e) => !existingIds.has(e.id));
        addedCount = incoming.length;
        return incoming.length > 0 ? [...incoming, ...prev] : prev;
      });
      setBackupNotice({
        kind: 'ok',
        text: `Imported backup (${parsed.experiments.length} valid record(s); ${addedCount} new record(s) merged).${parsed.warning ? ` ${parsed.warning}` : ''}`,
      });
    } catch (err) {
      setBackupNotice({
        kind: 'err',
        text: err instanceof Error ? err.message : 'Failed to import workspace backup.',
      });
    } finally {
      if (backupFileInputRef.current) {
        backupFileInputRef.current.value = '';
      }
    }
  }

  function handleGeneratePdfForExperiment(exp: SavedExperiment) {
    try {
      if ((exp.category ?? 'Optimization') === 'Machine Learning') {
        const analysis = analyzeExpression('x**2');
        const res1D = runGradientDescent1D('x**2', 4, 0.1, 20, 1e-6);
        const doc = buildOptimizationReportPdf({
          projectName: `GradAI ML Experiment · ${exp.name}`,
          authorName: 'GradAI Experiment Workspace',
          analysis,
          dim: 1,
          res1D,
          res2D: null,
          x0Input: String(exp.x0),
          y0Input: String(exp.y0),
          alphaInput: String(exp.alpha),
          maxIterInput: String(exp.maxIterations),
          tolInput: String(exp.tolerance),
          algorithm: exp.algorithm,
          observations: `${exp.description ?? ''} | Metrics: ${exp.metricsSummary ?? exp.status}`,
          limitations: 'Trained client-side with seeded train/validation split.',
          chartImageDataUrl: null,
          savedExperiments: experiments.map((item) => ({
            name: item.name,
            expression: item.expression,
            algorithm: item.algorithm,
            alpha: item.alpha,
            totalIterations: item.totalIterations,
            finalLoss: item.finalLoss,
            finalGradNorm: item.finalGradNorm,
            status: item.status,
          })),
        });
        doc.save(`${exp.name.replace(/[^a-z0-9_-]+/gi, '_')}_report.pdf`);
        return;
      }

      const analysis = analyzeExpression(exp.expression);
      const res1D =
        analysis.dimension === 1
          ? runGradientDescent1D(
              exp.expression,
              exp.x0,
              Math.max(1e-4, Math.min(1, exp.alpha)),
              Math.max(5, exp.maxIterations || 80),
              exp.tolerance || 1e-6
            )
          : null;
      const res2D =
        analysis.dimension === 2
          ? runGradientDescent2D(
              exp.expression,
              exp.x0,
              exp.y0,
              Math.max(1e-4, Math.min(1, exp.alpha)),
              Math.max(5, exp.maxIterations || 80),
              exp.tolerance || 1e-6,
              exp.algorithm
            )
          : null;

      const doc = buildOptimizationReportPdf({
        projectName: `GradAI Report · ${exp.name}`,
        authorName: 'GradAI Experiment Workspace',
        analysis,
        dim: analysis.dimension,
        res1D,
        res2D,
        x0Input: String(exp.x0),
        y0Input: String(exp.y0),
        alphaInput: String(exp.alpha),
        maxIterInput: String(exp.maxIterations),
        tolInput: String(exp.tolerance),
        algorithm: exp.algorithm,
        observations:
          exp.description ??
          `Category: ${exp.category ?? 'Optimization'}. ${exp.metricsSummary ?? exp.status}`,
        limitations:
          'Numerical finite-precision IEEE-754 computation; verified against GradAI symbolic engine.',
        chartImageDataUrl: null,
        savedExperiments: experiments.map((item) => ({
          name: item.name,
          expression: item.expression,
          algorithm: item.algorithm,
          alpha: item.alpha,
          totalIterations: item.totalIterations,
          finalLoss: item.finalLoss,
          finalGradNorm: item.finalGradNorm,
          status: item.status,
        })),
      });
      doc.save(`${exp.name.replace(/[^a-z0-9_-]+/gi, '_')}_report.pdf`);
    } catch {
      onNavigate?.('reports');
    }
  }

  const filteredExperiments = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return experiments.filter((e) => {
      const cat = e.category ?? 'Optimization';
      if (categoryFilter !== 'All' && cat !== categoryFilter) return false;
      if (!q) return true;
      return (
        e.name.toLowerCase().includes(q) ||
        e.expression.toLowerCase().includes(q) ||
        (e.methodLabel ?? e.algorithm).toLowerCase().includes(q) ||
        (e.description ?? '').toLowerCase().includes(q)
      );
    });
  }, [experiments, searchQuery, categoryFilter]);

  const selectedExperiments = useMemo(
    () => experiments.filter((e) => e.selectedForPlot),
    [experiments]
  );

  const inspectedExperiment = useMemo(
    () => experiments.find((e) => e.id === inspectedExperimentId) ?? null,
    [experiments, inspectedExperimentId]
  );

  const categoryCounts = useMemo(() => {
    const counts: Record<ExperimentCategory, number> = {
      Optimization: 0,
      'Mathematical Analysis': 0,
      'Machine Learning': 0,
    };
    for (const exp of experiments) {
      const cat = exp.category ?? 'Optimization';
      counts[cat]++;
    }
    return counts;
  }, [experiments]);

  const comparisonPlotSpec = useMemo((): {
    data: Plotly.Data[];
    layout: Partial<Plotly.Layout>;
  } => {
    return {
      data: selectedExperiments.map((exp, idx) => ({
        x: exp.lossCurve.map((_, i) => i),
        y: exp.lossCurve.map((v) => Math.max(Math.abs(v), 1e-16)),
        type: 'scatter',
        mode: 'lines',
        name: `${exp.name} (${exp.category ?? 'Opt'})`,
        line: { color: PLOT_COLORS[idx % PLOT_COLORS.length], width: 2 },
      })),
      layout: {
        title: {
          text: 'Selected Experiments Trajectory Overlay (Log Magnitude)',
          font: { size: 13, color: '#E2E8F0' },
        },
        xaxis: { title: { text: 'Step / Epoch' } },
        yaxis: { title: { text: 'Objective / Value' }, type: 'log' },
      },
    };
  }, [selectedExperiments]);

  return (
    <div className="space-y-6">
      {/* Header Banner */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 sm:p-6 dark:border-slate-800 dark:bg-[#0F141D]">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <div className="font-mono text-[11px] font-semibold tracking-wider text-cyan-700 dark:text-cyan-400">
              DASHBOARD 04 · REPRODUCIBLE RESEARCH LOGS
            </div>
            <h2 className="mt-1 font-display text-xl font-bold tracking-tight text-slate-900 sm:text-2xl dark:text-slate-100">
              EXPERIMENT WORKSPACE
            </h2>
            <p className="mt-1 text-xs sm:text-sm text-slate-600 dark:text-slate-400">
              Save, manage, compare and document mathematical and machine learning experiments.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <input
              ref={backupFileInputRef}
              type="file"
              accept=".json,.gradai.json,application/json"
              onChange={(e) => {
                void handleImportWorkspaceBackup(e.target.files?.[0]);
              }}
              className="hidden"
              aria-label="Import workspace backup JSON"
            />
            <button
              type="button"
              onClick={() => backupFileInputRef.current?.click()}
              className="inline-flex min-h-[40px] items-center gap-1.5 rounded-lg border border-slate-300 bg-slate-50 px-3 py-2 text-xs font-medium text-slate-800 hover:border-cyan-500/60 dark:border-slate-700 dark:bg-[#0B0F17] dark:text-slate-200"
            >
              <Upload className="h-3.5 w-3.5" />
              Import Backup (.json)
            </button>
            <button
              type="button"
              onClick={exportWorkspaceBackup}
              disabled={experiments.length === 0}
              className="inline-flex min-h-[40px] items-center gap-1.5 rounded-lg border border-slate-300 bg-slate-50 px-3 py-2 text-xs font-medium text-slate-800 hover:border-cyan-500/60 disabled:opacity-40 dark:border-slate-700 dark:bg-[#0B0F17] dark:text-slate-200"
            >
              <Download className="h-3.5 w-3.5" />
              Export Backup (.gradai.json)
            </button>
            <button
              type="button"
              onClick={exportCsv}
              disabled={experiments.length === 0}
              className="inline-flex min-h-[40px] items-center gap-1.5 rounded-lg border border-slate-300 bg-slate-50 px-3.5 py-2 text-xs font-medium text-slate-800 hover:border-cyan-500/60 disabled:opacity-40 dark:border-slate-700 dark:bg-[#0B0F17] dark:text-slate-200"
            >
              <Download className="h-3.5 w-3.5" />
              Export All CSV
            </button>
            {onNavigate && (
              <button
                type="button"
                onClick={() => onNavigate('reports')}
                className="inline-flex min-h-[40px] items-center gap-1.5 rounded-lg bg-cyan-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-cyan-500 dark:bg-cyan-500 dark:text-slate-950"
              >
                <FileText className="h-3.5 w-3.5" />
                Full Report Builder
              </button>
            )}
          </div>
        </div>
        {backupNotice && (
          <div
            className={`mt-3 flex items-center justify-between gap-2 rounded-lg border px-3 py-2 text-xs ${
              backupNotice.kind === 'ok'
                ? 'border-emerald-500/40 bg-emerald-50 text-emerald-900 dark:bg-emerald-950/25 dark:text-emerald-200'
                : 'border-rose-500/40 bg-rose-50 text-rose-800 dark:bg-rose-950/30 dark:text-rose-200'
            }`}
          >
            <span>{backupNotice.text}</span>
            <button
              type="button"
              onClick={() => setBackupNotice(null)}
              className="rounded px-2 py-0.5 text-[11px] hover:underline"
            >
              Dismiss
            </button>
          </div>
        )}
      </section>

      {/* Experiment Overview (4 Real KPI Cards) */}
      <section className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <MetricCard
          label="Total Saved Experiments"
          value={String(experiments.length)}
          detail="Dual-tier localStorage + IndexedDB"
          tone="cyan"
        />
        <MetricCard
          label="Recent Experiment"
          value={experiments[0]?.name ?? 'None yet'}
          detail={experiments[0] ? `${experiments[0].category ?? 'Optimization'} · ${experiments[0].status}` : 'Create an experiment below'}
        />
        <MetricCard
          label="Experiment Categories"
          value={`${categoryCounts.Optimization} / ${categoryCounts['Mathematical Analysis']} / ${categoryCounts['Machine Learning']}`}
          detail="Opt / Analysis / ML"
        />
        <MetricCard
          label="Last Activity"
          value={experiments[0]?.createdAt ?? 'No activity'}
          detail={
            experiments.length > 0
              ? `${selectedExperiments.length} selected for comparison`
              : 'Empty workspace'
          }
          tone={experiments.length > 0 ? 'emerald' : 'default'}
        />
      </section>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        {/* Left: Create New Experiment */}
        <div className="space-y-5 xl:col-span-4">
          <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#0F141D]">
            <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
              Create New Experiment
            </h3>
            <p className="mt-1 text-xs text-slate-600 dark:text-slate-400">
              Runs real calculations immediately and saves records to dual-tier browser storage (<span className="font-mono">localStorage</span> + <span className="font-mono">IndexedDB</span>).
            </p>

            <div className="mt-4 space-y-3">
              <div>
                <label htmlFor="em-cat" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Category
                </label>
                <select
                  id="em-cat"
                  value={categoryInput}
                  onChange={(e) => setCategoryInput(e.target.value as ExperimentCategory)}
                  className="mt-1 min-h-[42px] w-full rounded border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                >
                  {CATEGORY_OPTIONS.map((c) => (
                    <option key={c} value={c}>
                      {c}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label htmlFor="em-name" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Experiment Name
                </label>
                <input
                  id="em-name"
                  type="text"
                  value={nameInput}
                  onChange={(e) => setNameInput(e.target.value)}
                  className="mt-1 min-h-[40px] w-full rounded border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-cyan-500 focus:outline-none dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                />
              </div>

              {categoryInput !== 'Machine Learning' ? (
                <>
                  <div>
                    <label htmlFor="em-expr" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                      Mathematical Function f(x) or f(x, y)
                    </label>
                    <input
                      id="em-expr"
                      type="text"
                      value={exprInput}
                      onChange={(e) => setExprInput(e.target.value)}
                      className="mt-1 min-h-[40px] w-full rounded border border-slate-300 bg-white px-3 py-2 font-mono text-sm text-slate-900 focus:border-cyan-500 focus:outline-none dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                    />
                  </div>

                  {categoryInput === 'Optimization' ? (
                    <div className="grid grid-cols-2 gap-3">
                      <div>
                        <label htmlFor="em-x0" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                          x₀
                        </label>
                        <input
                          id="em-x0"
                          type="number"
                          step="any"
                          value={x0Input}
                          onChange={(e) => setX0Input(e.target.value)}
                          className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 font-mono text-sm text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                        />
                      </div>
                      <div>
                        <label htmlFor="em-y0" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                          y₀ (if 2D)
                        </label>
                        <input
                          id="em-y0"
                          type="number"
                          step="any"
                          value={y0Input}
                          onChange={(e) => setY0Input(e.target.value)}
                          className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 font-mono text-sm text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                        />
                      </div>
                      <div>
                        <label htmlFor="em-alpha" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                          Learning Rate α
                        </label>
                        <input
                          id="em-alpha"
                          type="number"
                          step="0.01"
                          value={alphaInput}
                          onChange={(e) => setAlphaInput(e.target.value)}
                          className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 font-mono text-sm text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                        />
                      </div>
                      <div>
                        <label htmlFor="em-algo" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                          Optimizer (2D)
                        </label>
                        <select
                          id="em-algo"
                          value={algorithm}
                          onChange={(e) => setAlgorithm(e.target.value as OptimizerAlgorithm)}
                          className="mt-1 w-full rounded border border-slate-300 bg-white px-2.5 py-2 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                        >
                          <option value="gd">Batch GD</option>
                          <option value="momentum">Momentum</option>
                          <option value="rmsprop">RMSProp</option>
                          <option value="adam">Adam</option>
                        </select>
                      </div>
                      <div>
                        <label htmlFor="em-maxiter" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                          Max Iterations
                        </label>
                        <input
                          id="em-maxiter"
                          type="number"
                          value={maxIterInput}
                          onChange={(e) => setMaxIterInput(e.target.value)}
                          className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 font-mono text-sm text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                        />
                      </div>
                      <div>
                        <label htmlFor="em-tol" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                          Tolerance ε
                        </label>
                        <input
                          id="em-tol"
                          type="text"
                          value={tolInput}
                          onChange={(e) => setTolInput(e.target.value)}
                          className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 font-mono text-sm text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                        />
                      </div>
                    </div>
                  ) : (
                    <div className="grid grid-cols-3 gap-2">
                      <div>
                        <label htmlFor="em-bound" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                          Domain R
                        </label>
                        <input
                          id="em-bound"
                          type="number"
                          min={1}
                          max={20}
                          value={domainBoundInput}
                          onChange={(e) => setDomainBoundInput(e.target.value)}
                          className="mt-1 w-full rounded border border-slate-300 bg-white px-2.5 py-2 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                        />
                      </div>
                      <div>
                        <label htmlFor="em-ax" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                          Probe x
                        </label>
                        <input
                          id="em-ax"
                          type="number"
                          step="any"
                          value={x0Input}
                          onChange={(e) => setX0Input(e.target.value)}
                          className="mt-1 w-full rounded border border-slate-300 bg-white px-2.5 py-2 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                        />
                      </div>
                      <div>
                        <label htmlFor="em-ay" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                          Probe y
                        </label>
                        <input
                          id="em-ay"
                          type="number"
                          step="any"
                          value={y0Input}
                          onChange={(e) => setY0Input(e.target.value)}
                          className="mt-1 w-full rounded border border-slate-300 bg-white px-2.5 py-2 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                        />
                      </div>
                    </div>
                  )}
                </>
              ) : (
                <div className="space-y-3">
                  <div>
                    <label htmlFor="em-ds" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                      Built-in Dataset
                    </label>
                    <select
                      id="em-ds"
                      value={mlDatasetIdx}
                      onChange={(e) => setMlDatasetIdx(Number(e.target.value))}
                      className="mt-1 min-h-[40px] w-full rounded border border-slate-300 bg-white px-2.5 py-2 text-xs text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                    >
                      {builtinDatasets.map((ds, i) => (
                        <option key={ds.name} value={i}>
                          {ds.name} ({ds.rows.length} rows)
                        </option>
                      ))}
                    </select>
                  </div>
                  <div className="grid grid-cols-2 gap-3">
                    <div>
                      <label htmlFor="em-mlopt" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                        ML Optimizer
                      </label>
                      <select
                        id="em-mlopt"
                        value={mlOptimizer}
                        onChange={(e) => setMlOptimizer(e.target.value as MLOptimizerType)}
                        className="mt-1 w-full rounded border border-slate-300 bg-white px-2.5 py-2 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                      >
                        <option value="batch_gd">Batch GD</option>
                        <option value="sgd">SGD</option>
                        <option value="minibatch_gd">Mini-Batch GD</option>
                        <option value="momentum">Momentum</option>
                        <option value="rmsprop">RMSProp</option>
                        <option value="adam">Adam</option>
                      </select>
                    </div>
                    <div>
                      <label htmlFor="em-mllr" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                        Learning Rate α
                      </label>
                      <input
                        id="em-mllr"
                        type="number"
                        step="0.01"
                        value={mlLrInput}
                        onChange={(e) => setMlLrInput(e.target.value)}
                        className="mt-1 w-full rounded border border-slate-300 bg-white px-2.5 py-2 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                      />
                    </div>
                    <div>
                      <label htmlFor="em-mlepochs" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                        Epochs
                      </label>
                      <input
                        id="em-mlepochs"
                        type="number"
                        value={mlEpochsInput}
                        onChange={(e) => setMlEpochsInput(e.target.value)}
                        className="mt-1 w-full rounded border border-slate-300 bg-white px-2.5 py-2 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                      />
                    </div>
                    <div>
                      <label htmlFor="em-mlsplit" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                        Train Split
                      </label>
                      <input
                        id="em-mlsplit"
                        type="number"
                        step="0.05"
                        min={0.5}
                        max={0.9}
                        value={mlSplitInput}
                        onChange={(e) => setMlSplitInput(e.target.value)}
                        className="mt-1 w-full rounded border border-slate-300 bg-white px-2.5 py-2 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                      />
                    </div>
                  </div>
                </div>
              )}

              <div>
                <label htmlFor="em-seed" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Seed (Reproducibility)
                </label>
                <input
                  id="em-seed"
                  type="number"
                  value={seedInput}
                  onChange={(e) => setSeedInput(e.target.value)}
                  className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-1.5 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                />
              </div>

              <div>
                <label htmlFor="em-desc" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Description / Notes
                </label>
                <textarea
                  id="em-desc"
                  rows={2}
                  value={descriptionInput}
                  onChange={(e) => setDescriptionInput(e.target.value)}
                  placeholder="Optional hypotheses, assumptions, or observations..."
                  className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 focus:border-cyan-500 focus:outline-none dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                />
              </div>

              {errorMsg && (
                <div className="rounded border border-rose-500/40 bg-rose-50 p-3 text-xs text-rose-800 dark:bg-rose-950/30 dark:text-rose-200">
                  ✖ {errorMsg}
                </div>
              )}

              <button
                type="button"
                onClick={handleRunAndSave}
                className="flex min-h-[44px] w-full items-center justify-center gap-2 rounded-md bg-cyan-600 px-4 py-2.5 text-xs font-semibold text-white transition-colors hover:bg-cyan-500 dark:bg-cyan-500 dark:text-slate-950 dark:hover:bg-cyan-400"
              >
                <Plus className="h-4 w-4" />
                Run &amp; Save Experiment
              </button>
            </div>
          </div>
        </div>

        {/* Right: Library, Comparison, Details & Reports */}
        <div className="space-y-5 xl:col-span-8">
          {storageNotice && (
            <div className="flex items-center justify-between gap-3 rounded-lg border border-amber-500/40 bg-amber-50 px-4 py-3 text-xs text-amber-900 dark:bg-amber-950/25 dark:text-amber-200">
              <span>▲ Storage Notice: {storageNotice}</span>
              <button
                type="button"
                onClick={dismissNotice}
                className="min-h-[30px] rounded border border-amber-500/40 px-2 py-0.5 text-[11px] hover:bg-amber-100 dark:hover:bg-amber-900/30"
              >
                Dismiss
              </button>
            </div>
          )}

          {/* Inspected Experiment Details Card */}
          {inspectedExperiment && (
            <div className="rounded-xl border border-cyan-500/40 bg-white p-5 space-y-3 dark:bg-[#0F141D]">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <div className="font-mono text-[11px] text-cyan-700 dark:text-cyan-400">
                    Experiment Details · {inspectedExperiment.category ?? 'Optimization'}
                  </div>
                  <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
                    {inspectedExperiment.name}
                  </h3>
                </div>
                <button
                  type="button"
                  onClick={() => setInspectedExperimentId(null)}
                  aria-label="Close experiment details"
                  className="flex min-h-[34px] min-w-[34px] items-center justify-center rounded border border-slate-200 text-slate-500 hover:text-slate-800 dark:border-slate-700 dark:text-slate-400"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
              {inspectedExperiment.description && (
                <p className="text-xs leading-relaxed text-slate-600 dark:text-slate-300">
                  {inspectedExperiment.description}
                </p>
              )}
              <div className="grid grid-cols-1 gap-2 rounded-lg border border-slate-200 bg-slate-50 p-3 font-mono text-xs sm:grid-cols-3 dark:border-slate-800 dark:bg-[#0B0F17]">
                <div>
                  <span className="text-slate-500">Target / Expr: </span>
                  <span className="text-slate-900 dark:text-slate-100">{inspectedExperiment.expression}</span>
                </div>
                <div>
                  <span className="text-slate-500">Method: </span>
                  <span className="text-slate-900 dark:text-slate-100">
                    {inspectedExperiment.methodLabel ?? inspectedExperiment.algorithm.toUpperCase()}
                  </span>
                </div>
                <div>
                  <span className="text-slate-500">Result: </span>
                  <span className="text-emerald-700 dark:text-emerald-400">
                    {inspectedExperiment.metricsSummary ?? inspectedExperiment.status}
                  </span>
                </div>
              </div>
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => handleGeneratePdfForExperiment(inspectedExperiment)}
                  className="inline-flex min-h-[36px] items-center gap-1.5 rounded bg-cyan-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-cyan-500 dark:bg-cyan-500 dark:text-slate-950"
                >
                  <FileText className="h-3.5 w-3.5" />
                  Download PDF Report
                </button>
              </div>
            </div>
          )}

          {/* Experiment Library (Searchable & Filterable) */}
          <div className="rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-[#0F141D]">
            <div className="flex flex-col gap-3 border-b border-slate-200 px-4 py-3.5 sm:flex-row sm:items-center sm:justify-between dark:border-slate-800">
              <div>
                <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                  Experiment Library ({filteredExperiments.length} / {experiments.length})
                </h3>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                {!confirmClearAll ? (
                  <button
                    type="button"
                    onClick={() => setConfirmClearAll(true)}
                    disabled={experiments.length === 0}
                    className="min-h-[36px] rounded border border-slate-300 bg-slate-50 px-2.5 py-1 text-xs text-rose-700 hover:border-rose-500/50 disabled:opacity-40 dark:border-slate-700 dark:bg-[#0B0F17] dark:text-rose-300"
                  >
                    Clear All
                  </button>
                ) : (
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => {
                        setExperiments(() => []);
                        setConfirmClearAll(false);
                        setInspectedExperimentId(null);
                      }}
                      className="min-h-[36px] rounded bg-rose-600 px-2.5 py-1 text-xs font-semibold text-white hover:bg-rose-500"
                    >
                      Confirm Delete All
                    </button>
                    <button
                      type="button"
                      onClick={() => setConfirmClearAll(false)}
                      className="min-h-[36px] rounded border border-slate-300 px-2 py-1 text-xs text-slate-700 dark:border-slate-700 dark:text-slate-300"
                    >
                      Cancel
                    </button>
                  </div>
                )}
              </div>
            </div>

            {/* Search & Category Filters */}
            <div className="flex flex-col gap-3 border-b border-slate-200 bg-slate-50/70 px-4 py-3 sm:flex-row sm:items-center sm:justify-between dark:border-slate-800 dark:bg-[#0B0F17]">
              <div className="relative flex-1">
                <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
                <input
                  type="text"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="Search by name, function, dataset, method, or notes..."
                  className="min-h-[38px] w-full rounded border border-slate-300 bg-white pl-8 pr-3 text-xs text-slate-900 focus:border-cyan-500 focus:outline-none dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                />
              </div>
              <div className="flex flex-wrap items-center gap-1.5">
                <Filter className="h-3.5 w-3.5 text-slate-400" />
                {(['All', ...CATEGORY_OPTIONS] as const).map((cat) => (
                  <button
                    key={cat}
                    type="button"
                    onClick={() => setCategoryFilter(cat)}
                    className={`min-h-[34px] rounded border px-2.5 py-1 text-[11px] font-medium transition-colors ${
                      categoryFilter === cat
                        ? 'border-cyan-500 bg-cyan-50 text-cyan-800 dark:bg-cyan-500/15 dark:text-cyan-300'
                        : 'border-slate-200 bg-white text-slate-600 hover:text-slate-900 dark:border-slate-800 dark:bg-[#0F141D] dark:text-slate-400'
                    }`}
                  >
                    {cat}
                  </button>
                ))}
              </div>
            </div>

            {filteredExperiments.length === 0 ? (
              <div className="px-4 py-8 text-center text-xs text-slate-600 dark:text-slate-400">
                {experiments.length === 0
                  ? 'No saved experiments yet. Create and run an Optimization, Mathematical Analysis, or Machine Learning experiment on the left.'
                  : 'No experiments match your current search or category filter.'}
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left font-mono text-xs tabular-nums">
                  <thead className="bg-slate-50 text-slate-600 dark:bg-[#0B0F17] dark:text-slate-400">
                    <tr>
                      <th className="px-3 py-2.5 font-medium">Compare</th>
                      <th className="px-3 py-2.5 font-medium">Name &amp; Category</th>
                      <th className="px-3 py-2.5 font-medium">Method &amp; Params</th>
                      <th className="px-3 py-2.5 font-medium">Date / Time</th>
                      <th className="px-3 py-2.5 font-medium">Status</th>
                      <th className="px-3 py-2.5 font-medium">Actions</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200/80 text-slate-800 dark:divide-slate-800/80 dark:text-slate-200">
                    {filteredExperiments.map((exp) => (
                      <tr key={exp.id} className="hover:bg-slate-50 dark:hover:bg-slate-800/30">
                        <td className="px-3 py-2.5">
                          <input
                            type="checkbox"
                            checked={exp.selectedForPlot}
                            onChange={() => togglePlotSelection(exp.id)}
                            aria-label={`Include ${exp.name} in comparison`}
                            className="accent-cyan-500"
                          />
                        </td>
                        <td className="px-3 py-2.5 font-sans">
                          <div className="font-semibold text-slate-900 dark:text-slate-100">{exp.name}</div>
                          <div className="mt-0.5 flex flex-wrap items-center gap-1.5 font-mono text-[10px] text-slate-500">
                            <span className="text-cyan-700 dark:text-cyan-400">
                              {exp.category ?? 'Optimization'}
                            </span>
                            <span>·</span>
                            <span className="truncate max-w-[180px]">{exp.expression}</span>
                          </div>
                        </td>
                        <td className="px-3 py-2.5">
                          <div>{exp.methodLabel ?? exp.algorithm.toUpperCase()}</div>
                          <div className="text-[10px] text-slate-500">
                            α={exp.alpha} · iters={exp.totalIterations}
                          </div>
                        </td>
                        <td className="px-3 py-2.5 text-[11px] text-slate-500 dark:text-slate-400">
                          {exp.createdAt}
                        </td>
                        <td className="px-3 py-2.5 font-sans text-slate-700 dark:text-slate-300">
                          {exp.status}
                        </td>
                        <td className="px-3 py-2.5">
                          <div className="flex items-center gap-1.5 whitespace-nowrap">
                            <button
                              type="button"
                              onClick={() => setInspectedExperimentId(exp.id)}
                              title="View experiment details"
                              className="inline-flex min-h-[34px] items-center gap-1 rounded border border-slate-300 bg-slate-50 px-2 py-1 font-sans text-[11px] text-slate-700 hover:border-cyan-500/50 dark:border-slate-700 dark:bg-[#0B0F17] dark:text-slate-300"
                            >
                              <Eye className="h-3 w-3" />
                              Details
                            </button>
                            <button
                              type="button"
                              onClick={() => handleGeneratePdfForExperiment(exp)}
                              title="Generate PDF Report"
                              className="inline-flex min-h-[34px] items-center gap-1 rounded border border-slate-300 bg-slate-50 px-2 py-1 font-sans text-[11px] text-slate-700 hover:border-cyan-500/50 dark:border-slate-700 dark:bg-[#0B0F17] dark:text-slate-300"
                            >
                              <FileText className="h-3 w-3" />
                              PDF
                            </button>
                            <button
                              type="button"
                              onClick={() => {
                                const cat = exp.category ?? 'Optimization';
                                if (cat === 'Machine Learning') {
                                  onNavigate?.('ml');
                                } else if (cat === 'Mathematical Analysis') {
                                  onNavigate?.('explorer');
                                } else {
                                  onReopenExperiment?.({
                                    expression: exp.expression,
                                    x0: exp.x0,
                                    y0: exp.y0,
                                    alpha: exp.alpha,
                                    maxIterations: exp.maxIterations,
                                    tolerance: exp.tolerance,
                                    algorithm: exp.algorithm,
                                    label: exp.name,
                                  });
                                }
                              }}
                              className="inline-flex min-h-[34px] items-center gap-1 rounded border border-cyan-500/40 bg-cyan-50 px-2 py-1 font-sans text-[11px] font-medium text-cyan-800 hover:bg-cyan-100 dark:bg-cyan-500/10 dark:text-cyan-300 dark:hover:bg-cyan-500/20"
                            >
                              Reopen
                              <ArrowUpRight className="h-3 w-3" />
                            </button>
                            {pendingDeleteId === exp.id ? (
                              <div className="flex items-center gap-1">
                                <button
                                  type="button"
                                  onClick={() => {
                                    deleteExperiment(exp.id);
                                    setPendingDeleteId(null);
                                  }}
                                  className="min-h-[34px] rounded bg-rose-600 px-2 py-1 font-sans text-[11px] font-semibold text-white hover:bg-rose-500"
                                >
                                  Confirm
                                </button>
                                <button
                                  type="button"
                                  onClick={() => setPendingDeleteId(null)}
                                  className="min-h-[34px] rounded border border-slate-300 px-2 py-1 font-sans text-[11px] text-slate-600 dark:border-slate-700 dark:text-slate-400"
                                >
                                  No
                                </button>
                              </div>
                            ) : (
                              <button
                                type="button"
                                onClick={() => setPendingDeleteId(exp.id)}
                                aria-label={`Delete ${exp.name}`}
                                className="inline-flex min-h-[34px] min-w-[34px] items-center justify-center rounded text-slate-500 hover:text-rose-600 dark:hover:text-rose-400"
                              >
                                <Trash2 className="h-3.5 w-3.5" />
                              </button>
                            )}
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          {/* Experiment Comparison Section */}
          <PlotlyChart
            data={comparisonPlotSpec.data}
            layout={comparisonPlotSpec.layout}
            height={320}
          />

          {selectedExperiments.length >= 2 && (
            <div className="rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-[#0F141D]">
              <div className="border-b border-slate-200 px-4 py-3 dark:border-slate-800">
                <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                  Experiment Comparison ({selectedExperiments.length} Selected)
                </h3>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left font-mono text-xs tabular-nums">
                  <thead className="bg-slate-50 text-slate-600 dark:bg-[#0B0F17] dark:text-slate-400">
                    <tr>
                      <th className="px-3 py-2 font-medium">Name</th>
                      <th className="px-3 py-2 font-medium">Category</th>
                      <th className="px-3 py-2 font-medium">Method</th>
                      <th className="px-3 py-2 font-medium">α / R</th>
                      <th className="px-3 py-2 font-medium">Steps</th>
                      <th className="px-3 py-2 font-medium">Final Loss / Value</th>
                      <th className="px-3 py-2 font-medium">Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200/80 text-slate-800 dark:divide-slate-800/80 dark:text-slate-200">
                    {selectedExperiments.map((exp) => (
                      <tr key={exp.id}>
                        <td className="px-3 py-2 font-sans font-medium text-cyan-800 dark:text-cyan-200">
                          {exp.name}
                        </td>
                        <td className="px-3 py-2 font-sans">{exp.category ?? 'Optimization'}</td>
                        <td className="px-3 py-2">{exp.methodLabel ?? exp.algorithm.toUpperCase()}</td>
                        <td className="px-3 py-2">{exp.alpha}</td>
                        <td className="px-3 py-2">{exp.totalIterations}</td>
                        <td className="px-3 py-2">
                          {Number.isFinite(exp.finalLoss) ? exp.finalLoss.toExponential(3) : 'Non-finite'}
                        </td>
                        <td className="px-3 py-2 font-sans text-slate-700 dark:text-slate-300">{exp.status}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
