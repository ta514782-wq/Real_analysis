import { BookmarkPlus, Check, Play, RotateCcw, Upload, X } from 'lucide-react';
import { ChangeEvent, useMemo, useState } from 'react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { MathTex } from '../components/MathTex';
import { MetricCard } from '../components/MetricCard';
import { PlotlyChart } from '../components/PlotlyChart';
import { ResidualRechartsCard } from '../components/ResidualRechartsCard';
import {
  GRADAI_SOFTWARE_VERSION,
  type SavedExperiment,
} from '../core/experimentStorage';
import {
  CsvParseReport,
  DatasetTable,
  MLOptimizerType,
  getBuiltinDatasets,
  parseCsvDatasetDetailed,
  runKFoldCrossValidation,
  trainLinearRegressionFromScratch,
  trainLogisticRegressionFromScratch,
} from '../core/mlEngine';
import type { OptimizerAlgorithm } from '../core/optimizers';

const OPTIMIZER_OPTIONS: { id: MLOptimizerType; label: string; color: string }[] = [
  { id: 'batch_gd', label: 'Batch GD', color: '#06B6D4' },
  { id: 'sgd', label: 'Stochastic GD (SGD)', color: '#F59E0B' },
  { id: 'minibatch_gd', label: 'Mini-Batch GD', color: '#38BDF8' },
  { id: 'momentum', label: 'Momentum', color: '#A78BFA' },
  { id: 'rmsprop', label: 'RMSProp', color: '#F43F5E' },
  { id: 'adam', label: 'Adam', color: '#10B981' },
];

interface MachineLearningLabViewProps {
  savedMlRunsCount?: number;
  onSaveExperiment?: (exp: SavedExperiment) => void;
}

export function MachineLearningLabView({
  savedMlRunsCount = 0,
  onSaveExperiment,
}: MachineLearningLabViewProps = {}) {
  const builtinDatasets = useMemo(() => getBuiltinDatasets(), []);
  const [datasets, setDatasets] = useState<DatasetTable[]>(builtinDatasets);
  const [selectedDatasetIdx, setSelectedDatasetIdx] = useState(0);
  const [csvError, setCsvError] = useState<string | null>(null);
  const [pendingCsv, setPendingCsv] = useState<CsvParseReport | null>(null);
  const [showDatasetPreview, setShowDatasetPreview] = useState(true);
  const [sessionTrainedCount, setSessionTrainedCount] = useState(0);
  const [savedNotice, setSavedNotice] = useState<string | null>(null);

  const activeDataset = datasets[selectedDatasetIdx] ?? datasets[0];

  const [inputCols, setInputCols] = useState<string[]>(() =>
    activeDataset.headers.slice(0, activeDataset.headers.length - 1)
  );
  const [targetCol, setTargetCol] = useState<string>(
    () => activeDataset.headers[activeDataset.headers.length - 1]
  );

  const [taskType, setTaskType] = useState<'regression' | 'classification'>('regression');
  const [enableKFold, setEnableKFold] = useState(true);
  const [optimizer, setOptimizer] = useState<MLOptimizerType>('batch_gd');
  const [learningRate, setLearningRate] = useState(0.08);
  const [epochs, setEpochs] = useState(250);
  const [batchSize, setBatchSize] = useState(12);
  const [trainRatio, setTrainRatio] = useState(0.75);
  const [seed, setSeed] = useState(2026);
  const [standardize, setStandardize] = useState(true);
  const [degree, setDegree] = useState(1);
  const [l2Lambda, setL2Lambda] = useState(0);
  const [compareAllOptimizers, setCompareAllOptimizers] = useState(false);

  function selectDataset(idx: number) {
    const ds = datasets[idx];
    if (!ds) return;
    setSelectedDatasetIdx(idx);
    const defaultTarget = ds.headers[ds.headers.length - 1];
    const defaultInputs = ds.headers.filter((h) => h !== defaultTarget);
    setInputCols(defaultInputs);
    setTargetCol(defaultTarget);
    const isBinaryDs = ds.rows.every((r) => r[defaultTarget] === 0 || r[defaultTarget] === 1);
    if (isBinaryDs) {
      setTaskType('classification');
      setDegree(1);
      setLearningRate(0.15);
    } else {
      setTaskType('regression');
      setDegree(idx === 2 ? 3 : 1);
      setLearningRate(idx === 2 ? 0.15 : 0.08);
    }
    setCsvError(null);
  }

  function switchTaskType(nextTask: 'regression' | 'classification') {
    setTaskType(nextTask);
    if (nextTask === 'classification') {
      const binIdx = datasets.findIndex((ds) => {
        const t = ds.headers[ds.headers.length - 1];
        return ds.rows.every((r) => r[t] === 0 || r[t] === 1);
      });
      if (binIdx >= 0) {
        const ds = datasets[binIdx];
        const t = ds.headers[ds.headers.length - 1];
        setSelectedDatasetIdx(binIdx);
        setTargetCol(t);
        setInputCols(ds.headers.filter((h) => h !== t));
        setDegree(1);
        setLearningRate(0.15);
      }
    } else if (selectedDatasetIdx === 3) {
      selectDataset(0);
    }
  }

  function resetDefaults() {
    const ds = datasets[0];
    setTaskType('regression');
    setEnableKFold(true);
    setSelectedDatasetIdx(0);
    const defaultTarget = ds.headers[ds.headers.length - 1];
    setTargetCol(defaultTarget);
    setInputCols(ds.headers.filter((h) => h !== defaultTarget));
    setOptimizer('batch_gd');
    setLearningRate(0.08);
    setEpochs(250);
    setBatchSize(12);
    setTrainRatio(0.75);
    setSeed(2026);
    setStandardize(true);
    setDegree(1);
    setL2Lambda(0);
    setCompareAllOptimizers(false);
    setPendingCsv(null);
    setCsvError(null);
  }

  function handleCsvUpload(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setCsvError(null);
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const text = typeof reader.result === 'string' ? reader.result : '';
        const report = parseCsvDatasetDetailed(text, file.name);
        setPendingCsv(report);
      } catch (err) {
        setPendingCsv(null);
        setCsvError(err instanceof Error ? err.message : 'Failed to parse CSV file.');
      }
    };
    reader.readAsText(file);
    e.target.value = '';
  }

  function confirmPendingCsv() {
    if (!pendingCsv) return;
    const parsed = pendingCsv.dataset;
    setDatasets((prev) => {
      const next = [...prev, parsed];
      const newIdx = next.length - 1;
      setSelectedDatasetIdx(newIdx);
      const tCol = parsed.headers[parsed.headers.length - 1];
      setTargetCol(tCol);
      setInputCols(parsed.headers.filter((h) => h !== tCol));
      setDegree(1);
      return next;
    });
    setPendingCsv(null);
  }

  function toggleInputCol(col: string) {
    if (col === targetCol) return;
    setInputCols((prev) =>
      prev.includes(col) ? prev.filter((c) => c !== col) : [...prev, col]
    );
  }

  const trainingState = useMemo(() => {
    if (taskType === 'classification') {
      return { primary: null, comparisons: [], error: null as string | null };
    }
    try {
      const effectiveDegree = inputCols.length === 1 ? degree : 1;
      const primary = trainLinearRegressionFromScratch({
        dataset: activeDataset,
        inputCols,
        targetCol,
        optimizer,
        learningRate,
        epochs,
        batchSize,
        trainRatio,
        standardize,
        degree: effectiveDegree,
        l2Lambda,
        seed,
      });

      const comparisons = compareAllOptimizers
        ? OPTIMIZER_OPTIONS.map((opt) => ({
            meta: opt,
            result: trainLinearRegressionFromScratch({
              dataset: activeDataset,
              inputCols,
              targetCol,
              optimizer: opt.id,
              learningRate,
              epochs,
              batchSize,
              trainRatio,
              standardize,
              degree: effectiveDegree,
              l2Lambda,
              seed,
            }),
          }))
        : [];

      return { primary, comparisons, error: null as string | null };
    } catch (err) {
      return {
        primary: null,
        comparisons: [],
        error: err instanceof Error ? err.message : 'Training configuration error.',
      };
    }
  }, [
    taskType,
    activeDataset,
    inputCols,
    targetCol,
    optimizer,
    learningRate,
    epochs,
    batchSize,
    trainRatio,
    standardize,
    degree,
    l2Lambda,
    seed,
    compareAllOptimizers,
  ]);

  const classificationState = useMemo(() => {
    if (taskType !== 'classification') {
      return { result: null, error: null as string | null };
    }
    try {
      const result = trainLogisticRegressionFromScratch({
        dataset: activeDataset,
        inputCols,
        targetCol,
        optimizer,
        learningRate,
        epochs,
        batchSize,
        trainRatio,
        standardize,
        l2Lambda,
        seed,
      });
      return { result, error: null as string | null };
    } catch (err) {
      return {
        result: null,
        error: err instanceof Error ? err.message : 'Classification configuration error.',
      };
    }
  }, [
    taskType,
    activeDataset,
    inputCols,
    targetCol,
    optimizer,
    learningRate,
    epochs,
    batchSize,
    trainRatio,
    standardize,
    l2Lambda,
    seed,
  ]);

  const kFoldState = useMemo(() => {
    if (!enableKFold) return { result: null, error: null as string | null };
    try {
      const effectiveDegree = taskType === 'regression' && inputCols.length === 1 ? degree : 1;
      const result = runKFoldCrossValidation({
        taskType,
        kFolds: 5,
        dataset: activeDataset,
        inputCols,
        targetCol,
        optimizer,
        learningRate,
        epochs,
        batchSize,
        standardize,
        degree: effectiveDegree,
        l2Lambda,
        seed,
      });
      return { result, error: null as string | null };
    } catch (err) {
      return {
        result: null,
        error: err instanceof Error ? err.message : 'k-Fold CV unavailable.',
      };
    }
  }, [
    enableKFold,
    taskType,
    activeDataset,
    inputCols,
    targetCol,
    optimizer,
    learningRate,
    epochs,
    batchSize,
    standardize,
    degree,
    l2Lambda,
    seed,
  ]);

  const lossCurveSpec = useMemo((): {
    data: Plotly.Data[];
    layout: Partial<Plotly.Layout>;
  } => {
    if (!trainingState.primary) return { data: [], layout: {} };

    if (compareAllOptimizers && trainingState.comparisons.length > 0) {
      return {
        data: trainingState.comparisons.map((c) => ({
          x: c.result.history.map((h) => h.epoch),
          y: c.result.history.map((h) => h.trainMse),
          type: 'scatter',
          mode: 'lines',
          name: c.meta.label,
          line: { color: c.meta.color, width: 2 },
        })),
        layout: {
          title: {
            text: '6-Optimizer Full-Train Loss Comparison (MSE)',
            font: { size: 13, color: '#E2E8F0' },
          },
          xaxis: { title: { text: 'Epoch' } },
          yaxis: { title: { text: 'Full Training MSE' }, type: 'log' },
        },
      };
    }

    const hist = trainingState.primary.history;
    return {
      data: [
        {
          x: hist.map((h) => h.epoch),
          y: hist.map((h) => h.trainMse),
          type: 'scatter',
          mode: 'lines',
          name: 'Training MSE',
          line: { color: '#06B6D4', width: 2.2 },
        },
        {
          x: hist.map((h) => h.epoch),
          y: hist.map((h) => h.valMse),
          type: 'scatter',
          mode: 'lines',
          name: 'Validation MSE',
          line: { color: '#F59E0B', width: 2, dash: 'dash' },
        },
      ],
      layout: {
        title: {
          text: `Train vs Validation Loss Curve (${trainingState.primary.optimizer.toUpperCase()})`,
          font: { size: 13, color: '#E2E8F0' },
        },
        xaxis: { title: { text: 'Epoch' } },
        yaxis: { title: { text: 'Mean Squared Error (MSE)' } },
      },
    };
  }, [trainingState, compareAllOptimizers]);

  const gradComparisonSpec = useMemo((): {
    data: Plotly.Data[];
    layout: Partial<Plotly.Layout>;
  } => {
    if (!compareAllOptimizers || trainingState.comparisons.length === 0) {
      return { data: [], layout: {} };
    }
    return {
      data: trainingState.comparisons.map((c) => ({
        x: c.result.history.map((h) => h.epoch),
        y: c.result.history.map((h) => Math.max(h.gradNorm, 1e-12)),
        type: 'scatter',
        mode: 'lines',
        name: c.meta.label,
        line: { color: c.meta.color, width: 2 },
      })),
      layout: {
        title: {
          text: '6-Optimizer Full-Dataset Gradient Norm ||∇L|| Comparison',
          font: { size: 13, color: '#E2E8F0' },
        },
        xaxis: { title: { text: 'Epoch' } },
        yaxis: { title: { text: 'Full-Train ||∇L(w, b)||' }, type: 'log' },
      },
    };
  }, [compareAllOptimizers, trainingState.comparisons]);

  const scatterSpec = useMemo((): {
    data: Plotly.Data[];
    layout: Partial<Plotly.Layout>;
  } => {
    const res = trainingState.primary;
    if (!res) return { data: [], layout: {} };

    if (inputCols.length === 1) {
      const allX = [...res.xTrainPrimary, ...res.xValPrimary];
      const minX = Math.min(...allX);
      const maxX = Math.max(...allX);
      const curveX: number[] = [];
      const curveY: number[] = [];
      const steps = 120;
      for (let i = 0; i <= steps; i++) {
        const xv = minX + (i / steps) * (maxX - minX);
        let yHat = res.rawBias;
        for (let d = 0; d < res.rawWeights.length; d++) {
          yHat += res.rawWeights[d] * Math.pow(xv, d + 1);
        }
        curveX.push(xv);
        curveY.push(yHat);
      }

      return {
        data: [
          {
            x: res.xTrainPrimary,
            y: res.yTrainActual,
            type: 'scatter',
            mode: 'markers',
            name: 'Train Split',
            marker: { color: '#38BDF8', size: 7, opacity: 0.85 },
          },
          {
            x: res.xValPrimary,
            y: res.yValActual,
            type: 'scatter',
            mode: 'markers',
            name: 'Validation Split',
            marker: { color: '#F59E0B', size: 8, symbol: 'diamond' },
          },
          {
            x: curveX,
            y: curveY,
            type: 'scatter',
            mode: 'lines',
            name: `GD Model (deg=${res.degree})`,
            line: { color: '#10B981', width: 2.5 },
          },
        ],
        layout: {
          title: {
            text: `${targetCol} vs ${inputCols[0]} (Train/Val & Model Fit)`,
            font: { size: 13, color: '#E2E8F0' },
          },
          xaxis: { title: { text: inputCols[0] } },
          yaxis: { title: { text: targetCol } },
        },
      };
    }

    const allActual = [...res.yTrainActual, ...res.yValActual];
    const minVal = Math.min(...allActual);
    const maxVal = Math.max(...allActual);

    return {
      data: [
        {
          x: res.yTrainActual,
          y: res.yTrainPred,
          type: 'scatter',
          mode: 'markers',
          name: 'Train Split',
          marker: { color: '#38BDF8', size: 7, opacity: 0.8 },
        },
        {
          x: res.yValActual,
          y: res.yValPred,
          type: 'scatter',
          mode: 'markers',
          name: 'Validation Split',
          marker: { color: '#F59E0B', size: 8, symbol: 'diamond' },
        },
        {
          x: [minVal, maxVal],
          y: [minVal, maxVal],
          type: 'scatter',
          mode: 'lines',
          name: 'Ideal y = ŷ',
          line: { color: '#10B981', width: 1.5, dash: 'dot' },
        },
      ],
      layout: {
        title: {
          text: 'Actual vs Predicted Values',
          font: { size: 13, color: '#E2E8F0' },
        },
        xaxis: { title: { text: `Actual ${targetCol}` } },
        yaxis: { title: { text: `Predicted ${targetCol}` } },
      },
    };
  }, [trainingState.primary, inputCols, targetCol]);

  const modelEquationTex = useMemo(() => {
    const res = trainingState.primary;
    if (!res) return '';
    const terms = res.rawWeights.map((wj, idx) => {
      const name = res.featureNames[idx].replace(/_/g, '\\_');
      const sign = wj >= 0 ? (idx === 0 ? '' : ' + ') : ' - ';
      return `${sign}${Math.abs(wj).toFixed(3)}\\cdot\\text{${name}}`;
    });
    const bSign = res.rawBias >= 0 ? ' + ' : ' - ';
    return `\\hat{y} = ${terms.join('')}${bSign}${Math.abs(res.rawBias).toFixed(3)}`;
  }, [trainingState.primary]);

  const showBatchGradCol =
    trainingState.primary?.optimizer === 'sgd' ||
    trainingState.primary?.optimizer === 'minibatch_gd';

  const activeOptMeta = OPTIMIZER_OPTIONS.find((o) => o.id === optimizer) ?? OPTIMIZER_OPTIONS[0];
  const selectedModelLabel =
    taskType === 'classification'
      ? 'Logistic Classifier (BCE)'
      : inputCols.length === 1 && degree > 1
      ? `Polynomial Regression (deg=${degree})`
      : 'Linear Regression';

  function mapMlOptimizerToStorage(opt: MLOptimizerType): OptimizerAlgorithm {
    if (opt === 'momentum' || opt === 'rmsprop' || opt === 'adam') return opt;
    return 'gd';
  }

  function handleSaveMlRun() {
    if (!onSaveExperiment) return;
    if (taskType === 'classification' && classificationState.result) {
      const cres = classificationState.result;
      setSessionTrainedCount((c) => c + 1);
      const saved: SavedExperiment = {
        id: `ml-clf-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        name: `${activeDataset.name} · Logistic (${activeOptMeta.label})`,
        category: 'Machine Learning',
        description: `Binary Logistic Classifier on "${activeDataset.name}" predicting ${targetCol}. Val Acc=${(cres.valMetrics.accuracy * 100).toFixed(1)}%, F1=${cres.valMetrics.f1.toFixed(4)}, BCE=${cres.valMetrics.logLoss.toFixed(4)}.`,
        methodLabel: `Logistic Classifier (${activeOptMeta.label})`,
        datasetName: activeDataset.name,
        metricsSummary: `Val Acc=${(cres.valMetrics.accuracy * 100).toFixed(1)}%, F1=${cres.valMetrics.f1.toFixed(3)}, BCE=${cres.valMetrics.logLoss.toFixed(3)}`,
        createdAt: new Date().toISOString().slice(11, 19),
        expression: `${activeDataset.name} (${targetCol} ~ ${inputCols.join('+')})`,
        dimension: 1,
        algorithm: mapMlOptimizerToStorage(cres.optimizer),
        alpha: cres.learningRate,
        x0: cres.nTrain,
        y0: cres.nVal,
        maxIterations: cres.epochs,
        tolerance: cres.l2Lambda,
        seed: cres.seed,
        batchSize: cres.batchSize,
        softwareVersion: GRADAI_SOFTWARE_VERSION,
        totalIterations: cres.epochs,
        finalX: cres.valMetrics.accuracy,
        finalY: cres.valMetrics.f1,
        finalLoss: cres.valMetrics.logLoss,
        finalGradNorm: cres.history[cres.history.length - 1]?.gradNorm ?? 0,
        status:
          cres.status === 'diverged'
            ? 'Diverged'
            : `Acc ${(cres.valMetrics.accuracy * 100).toFixed(1)}%`,
        lossCurve: cres.history.map((h) => h.trainBce),
        selectedForPlot: true,
      };
      onSaveExperiment(saved);
      setSavedNotice(`Saved "${saved.name}" to Experiment Workspace.`);
      window.setTimeout(() => setSavedNotice(null), 2600);
      return;
    }

    const res = trainingState.primary;
    if (!res) return;
    setSessionTrainedCount((c) => c + 1);
    const saved: SavedExperiment = {
      id: `ml-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      name: `${activeDataset.name} · ${activeOptMeta.label}`,
      category: 'Machine Learning',
      description: `${selectedModelLabel} on "${activeDataset.name}" predicting ${targetCol} from [${inputCols.join(', ')}]. Val MSE=${res.valMetrics.mse.toFixed(4)}, Val R²=${res.valMetrics.r2.toFixed(4)}.`,
      methodLabel: `${selectedModelLabel} (${activeOptMeta.label})`,
      datasetName: activeDataset.name,
      metricsSummary: `Val R²=${res.valMetrics.r2.toFixed(4)}, RMSE=${res.valMetrics.rmse.toFixed(4)}, MAE=${res.valMetrics.mae.toFixed(4)}`,
      createdAt: new Date().toISOString().slice(11, 19),
      expression: `${activeDataset.name} (${targetCol} ~ ${inputCols.join('+')})`,
      dimension: 1,
      algorithm: mapMlOptimizerToStorage(res.optimizer),
      alpha: res.learningRate,
      x0: res.nTrain,
      y0: res.nVal,
      maxIterations: res.epochs,
      tolerance: res.l2Lambda,
      seed: res.seed,
      batchSize: res.batchSize,
      softwareVersion: GRADAI_SOFTWARE_VERSION,
      totalIterations: res.epochs,
      finalX: res.valMetrics.r2,
      finalY: res.valMetrics.rmse,
      finalLoss: res.valMetrics.mse,
      finalGradNorm: res.history[res.history.length - 1]?.gradNorm ?? 0,
      status: res.status === 'diverged' ? 'Diverged' : `Val R² ${res.valMetrics.r2.toFixed(3)}`,
      lossCurve: res.history.map((h) => h.trainMse),
      selectedForPlot: true,
    };
    onSaveExperiment(saved);
    setSavedNotice(`Saved "${saved.name}" to Experiment Workspace.`);
    window.setTimeout(() => setSavedNotice(null), 2600);
  }

  return (
    <div className="space-y-6">
      {/* Studio Banner */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 sm:p-6 dark:border-slate-800 dark:bg-[#0F141D]">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <div className="font-mono text-[11px] font-semibold tracking-wider text-cyan-700 dark:text-cyan-400">
              DASHBOARD 03 · SUPERVISED LEARNING &amp; EMPIRICAL RISK
            </div>
            <h2 className="mt-1 font-display text-xl font-bold tracking-tight text-slate-900 sm:text-2xl dark:text-slate-100">
              MACHINE LEARNING STUDIO
            </h2>
            <p className="mt-1 text-xs sm:text-sm text-slate-600 dark:text-slate-400">
              Train, analyze and visualize mathematical machine learning models.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setSessionTrainedCount((c) => c + 1)}
              className="inline-flex min-h-[40px] items-center gap-1.5 rounded-lg bg-cyan-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-cyan-500 dark:bg-cyan-500 dark:text-slate-950"
            >
              <Play className="h-3.5 w-3.5" />
              Run / Log Training
            </button>
            {onSaveExperiment && (
              <button
                type="button"
                onClick={handleSaveMlRun}
                disabled={
                  taskType === 'classification'
                    ? !classificationState.result
                    : !trainingState.primary
                }
                className="inline-flex min-h-[40px] items-center gap-1.5 rounded-lg border border-emerald-500/50 bg-emerald-50 px-3.5 py-2 text-xs font-semibold text-emerald-800 hover:bg-emerald-100 disabled:opacity-40 dark:bg-emerald-500/15 dark:text-emerald-300"
              >
                <BookmarkPlus className="h-3.5 w-3.5" />
                Save to Experiment Workspace
              </button>
            )}
            <button
              type="button"
              onClick={resetDefaults}
              className="inline-flex min-h-[40px] items-center gap-1.5 rounded-lg border border-slate-300 bg-slate-50 px-3 py-2 text-xs font-medium text-slate-700 hover:border-slate-400 dark:border-slate-700 dark:bg-[#0B0F17] dark:text-slate-300"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Reset
            </button>
          </div>
        </div>
        {savedNotice && (
          <div className="mt-3 rounded-lg border border-emerald-500/40 bg-emerald-50 px-3.5 py-2 text-xs font-medium text-emerald-800 dark:bg-emerald-950/30 dark:text-emerald-300">
            ✓ {savedNotice}
          </div>
        )}
      </section>

      {/* 4 Required Studio Overview Cards */}
      <section className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <MetricCard
          label="Available Datasets"
          value={String(datasets.length)}
          detail={`${builtinDatasets.length} built-in · ${datasets.length - builtinDatasets.length} uploaded`}
          tone="cyan"
        />
        <MetricCard
          label="Training Experiments"
          value={String(savedMlRunsCount + sessionTrainedCount)}
          detail={`${savedMlRunsCount} saved · ${sessionTrainedCount} logged this session`}
        />
        <MetricCard
          label="Selected Model"
          value={selectedModelLabel}
          detail={`Optimizer: ${activeOptMeta.label}`}
        />
        <MetricCard
          label="Latest Training Status"
          value={
            trainingState.error || classificationState.error
              ? 'Configuration Error'
              : (taskType === 'classification'
                  ? classificationState.result?.status
                  : trainingState.primary?.status) === 'diverged'
              ? 'Diverged'
              : (taskType === 'classification'
                  ? classificationState.result?.status
                  : trainingState.primary?.status) === 'converged'
              ? 'Converged'
              : 'Trained'
          }
          detail={
            taskType === 'classification' && classificationState.result
              ? `${classificationState.result.epochs} epochs · Val Acc = ${(classificationState.result.valMetrics.accuracy * 100).toFixed(1)}%`
              : trainingState.primary
              ? `${trainingState.primary.epochs} epochs · Val R² = ${trainingState.primary.valMetrics.r2.toFixed(3)}`
              : trainingState.error ?? classificationState.error ?? undefined
          }
          tone={
            trainingState.error ||
            classificationState.error ||
            trainingState.primary?.status === 'diverged' ||
            classificationState.result?.status === 'diverged'
              ? 'rose'
              : 'emerald'
          }
        />
      </section>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        {/* Left Configuration */}
        <div className="space-y-5 xl:col-span-4">
          <div className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#0F141D]">
            <div className="flex items-start justify-between gap-2">
              <div>
                <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
                  Dataset Explorer &amp; Model Config
                </h3>
                <p className="mt-1 text-xs text-slate-600 dark:text-slate-400">
                  Inspect rows/columns, select features and target, and train from scratch.
                </p>
              </div>
            </div>

          <div className="mt-4 space-y-3">
            <div>
              <div className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                Learning Task Mode
              </div>
              <div className="mt-1 grid grid-cols-2 gap-1.5">
                <button
                  type="button"
                  onClick={() => switchTaskType('regression')}
                  className={`min-h-[34px] rounded border px-2.5 py-1 text-xs font-medium transition-colors ${
                    taskType === 'regression'
                      ? 'border-cyan-500/60 bg-cyan-50 text-cyan-800 dark:bg-cyan-500/15 dark:text-cyan-300'
                      : 'border-slate-200 bg-slate-50 text-slate-600 dark:border-slate-800 dark:bg-[#0B0F17] dark:text-slate-400'
                  }`}
                >
                  Regression (MSE)
                </button>
                <button
                  type="button"
                  onClick={() => switchTaskType('classification')}
                  className={`min-h-[34px] rounded border px-2.5 py-1 text-xs font-medium transition-colors ${
                    taskType === 'classification'
                      ? 'border-cyan-500/60 bg-cyan-50 text-cyan-800 dark:bg-cyan-500/15 dark:text-cyan-300'
                      : 'border-slate-200 bg-slate-50 text-slate-600 dark:border-slate-800 dark:bg-[#0B0F17] dark:text-slate-400'
                  }`}
                >
                  Classification (BCE)
                </button>
              </div>
            </div>

            <div>
              <label htmlFor="ml-dataset" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                Dataset Selection
              </label>
              <select
                id="ml-dataset"
                value={selectedDatasetIdx}
                onChange={(e) => selectDataset(Number(e.target.value))}
                className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 focus:border-cyan-500 focus:outline-none dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
              >
                {datasets.map((ds, idx) => (
                  <option key={ds.name + idx} value={idx}>
                    {ds.name} ({ds.rows.length} rows)
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="flex min-h-[40px] cursor-pointer items-center justify-center gap-2 rounded border border-dashed border-slate-300 bg-slate-50 px-3 py-2 text-xs text-slate-700 hover:border-cyan-500/60 hover:text-cyan-700 dark:border-slate-700 dark:bg-[#0B0F17] dark:text-slate-300 dark:hover:text-cyan-300">
                <Upload className="h-3.5 w-3.5" />
                <span>Upload Custom CSV Dataset</span>
                <input
                  type="file"
                  accept=".csv,text/csv"
                  onChange={handleCsvUpload}
                  className="hidden"
                />
              </label>
              {csvError && <p className="mt-1.5 text-xs text-rose-700 dark:text-rose-400">✖ {csvError}</p>}

              {pendingCsv && (
                <div className="mt-2 space-y-2.5 rounded-lg border border-cyan-500/50 bg-slate-50 p-3 text-xs dark:bg-[#0B0F17]">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-cyan-700 dark:text-cyan-300">
                      CSV Preview · {pendingCsv.dataset.name}
                    </span>
                    <span className="font-mono text-[11px] text-slate-600 dark:text-slate-400">
                      {pendingCsv.dataset.rows.length}/{pendingCsv.totalDataRows} valid rows
                    </span>
                  </div>

                  {pendingCsv.ignoredNonNumericColumns.length > 0 && (
                    <div className="text-[11px] text-amber-700 dark:text-amber-300">
                      Ignored non-numeric columns: {pendingCsv.ignoredNonNumericColumns.join(', ')}
                    </div>
                  )}

                  {pendingCsv.skippedRows.length > 0 && (
                    <div className="space-y-1 rounded border border-amber-500/40 bg-amber-50 p-2 text-[11px] text-amber-900 dark:bg-amber-950/25 dark:text-amber-200">
                      <div className="font-semibold">
                        ▲ {pendingCsv.skippedRows.length} row(s) will be skipped:
                      </div>
                      <ul className="max-h-24 space-y-0.5 overflow-auto font-mono text-[10px]">
                        {pendingCsv.skippedRows.slice(0, 10).map((s, idx) => (
                          <li key={idx}>
                            Line {s.lineNumber}: {s.reason}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}

                  <div className="overflow-x-auto rounded border border-slate-200 dark:border-slate-800">
                    <table className="w-full text-left font-mono text-[10px] tabular-nums">
                      <thead className="bg-slate-100 text-slate-600 dark:bg-[#07090E] dark:text-slate-400">
                        <tr>
                          {pendingCsv.dataset.headers.map((h) => (
                            <th key={h} className="px-2 py-1">
                              {h}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-200/80 text-slate-800 dark:divide-slate-800/60 dark:text-slate-200">
                        {pendingCsv.dataset.rows.slice(0, 4).map((r, idx) => (
                          <tr key={idx}>
                            {pendingCsv.dataset.headers.map((h) => (
                              <td key={h} className="px-2 py-1">
                                {r[h]}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>

                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={confirmPendingCsv}
                      className="flex min-h-[36px] flex-1 items-center justify-center gap-1 rounded bg-cyan-600 px-2.5 py-1.5 text-xs font-semibold text-white hover:bg-cyan-500 dark:bg-cyan-500 dark:text-slate-950 dark:hover:bg-cyan-400"
                    >
                      <Check className="h-3.5 w-3.5" />
                      Confirm &amp; Load
                    </button>
                    <button
                      type="button"
                      onClick={() => setPendingCsv(null)}
                      className="flex min-h-[36px] items-center justify-center gap-1 rounded border border-slate-300 px-2.5 py-1.5 text-xs text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
                    >
                      <X className="h-3.5 w-3.5" />
                      Cancel
                    </button>
                  </div>
                </div>
              )}

              {activeDataset.warnings && activeDataset.warnings.length > 0 && (
                <div className="mt-2 space-y-1 rounded border border-amber-500/40 bg-amber-50 px-2.5 py-2 text-[11px] text-amber-900 dark:bg-amber-950/25 dark:text-amber-200">
                  <div className="font-semibold">CSV Parsing Notices:</div>
                  {activeDataset.warnings.map((w, idx) => (
                    <div key={idx}>• {w}</div>
                  ))}
                </div>
              )}
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label htmlFor="ml-target" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Target Column (y)
                </label>
                <select
                  id="ml-target"
                  value={targetCol}
                  onChange={(e) => {
                    const nextT = e.target.value;
                    setTargetCol(nextT);
                    setInputCols((prev) => {
                      const filtered = prev.filter((c) => c !== nextT);
                      return filtered.length > 0
                        ? filtered
                        : activeDataset.headers.filter((h) => h !== nextT).slice(0, 1);
                    });
                  }}
                  className="mt-1 w-full rounded border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                >
                  {activeDataset.headers.map((h) => (
                    <option key={h} value={h}>
                      {h}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label htmlFor="ml-opt" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Optimizer
                </label>
                <select
                  id="ml-opt"
                  value={optimizer}
                  onChange={(e) => setOptimizer(e.target.value as MLOptimizerType)}
                  className="mt-1 w-full rounded border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                >
                  {OPTIMIZER_OPTIONS.map((opt) => (
                    <option key={opt.id} value={opt.id}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div>
              <div className="text-xs font-medium text-slate-700 dark:text-slate-300">Input Features (X)</div>
              <div className="mt-1.5 flex flex-wrap gap-1.5">
                {activeDataset.headers
                  .filter((h) => h !== targetCol)
                  .map((h) => {
                    const active = inputCols.includes(h);
                    return (
                      <button
                        key={h}
                        type="button"
                        onClick={() => toggleInputCol(h)}
                        className={`min-h-[32px] rounded border px-2.5 py-1 font-mono text-xs transition-colors ${
                          active
                            ? 'border-cyan-500/60 bg-cyan-50 text-cyan-800 dark:bg-cyan-500/15 dark:text-cyan-300'
                            : 'border-slate-200 bg-slate-50 text-slate-600 hover:text-slate-900 dark:border-slate-800 dark:bg-[#0B0F17] dark:text-slate-400 dark:hover:text-slate-200'
                        }`}
                      >
                        {h}
                      </button>
                    );
                  })}
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label htmlFor="ml-lr" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Learning Rate α
                </label>
                <input
                  id="ml-lr"
                  type="number"
                  step="0.01"
                  value={learningRate}
                  onChange={(e) => setLearningRate(Number(e.target.value))}
                  className="mt-1 w-full rounded border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                />
              </div>
              <div>
                <label htmlFor="ml-epochs" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Epochs
                </label>
                <input
                  id="ml-epochs"
                  type="number"
                  min={10}
                  max={2000}
                  step={20}
                  value={epochs}
                  onChange={(e) => setEpochs(Number(e.target.value))}
                  className="mt-1 w-full rounded border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                />
              </div>

              {optimizer === 'minibatch_gd' && (
                <div>
                  <label htmlFor="ml-bs" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                    Batch Size
                  </label>
                  <input
                    id="ml-bs"
                    type="number"
                    min={1}
                    max={128}
                    value={batchSize}
                    onChange={(e) => setBatchSize(Number(e.target.value))}
                    className="mt-1 w-full rounded border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                  />
                </div>
              )}

              <div>
                <label htmlFor="ml-split" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Train Split ({Math.round(trainRatio * 100)}%)
                </label>
                <input
                  id="ml-split"
                  type="range"
                  min={0.5}
                  max={0.9}
                  step={0.05}
                  value={trainRatio}
                  onChange={(e) => setTrainRatio(Number(e.target.value))}
                  className="mt-2 w-full accent-cyan-500"
                />
              </div>

              {inputCols.length === 1 && (
                <div>
                  <label htmlFor="ml-deg" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                    Poly Degree (d = {degree})
                  </label>
                  <input
                    id="ml-deg"
                    type="range"
                    min={1}
                    max={9}
                    step={1}
                    value={degree}
                    onChange={(e) => setDegree(Number(e.target.value))}
                    className="mt-2 w-full accent-amber-500"
                  />
                </div>
              )}

              <div>
                <label htmlFor="ml-l2" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  L2 Regularization λ
                </label>
                <input
                  id="ml-l2"
                  type="number"
                  min={0}
                  step="0.01"
                  value={l2Lambda}
                  onChange={(e) => setL2Lambda(Number(e.target.value))}
                  className="mt-1 w-full rounded border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                />
              </div>

              <div>
                <label htmlFor="ml-seed" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Random Seed
                </label>
                <input
                  id="ml-seed"
                  type="number"
                  step={1}
                  value={seed}
                  onChange={(e) => setSeed(Number(e.target.value))}
                  className="mt-1 w-full rounded border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                />
              </div>
            </div>

            <div className="space-y-2 pt-1 text-xs text-slate-700 dark:text-slate-300">
              <label className="flex cursor-pointer items-center gap-2">
                <input
                  type="checkbox"
                  checked={standardize}
                  onChange={(e) => setStandardize(e.target.checked)}
                  className="accent-cyan-500"
                />
                Standardize features (fit μ, σ on train split only)
              </label>
              <label className="flex cursor-pointer items-center gap-2">
                <input
                  type="checkbox"
                  checked={enableKFold}
                  onChange={(e) => setEnableKFold(e.target.checked)}
                  className="accent-violet-500"
                />
                Run 5-Fold Cross-Validation pipeline
              </label>
              {taskType === 'regression' && (
                <label className="flex cursor-pointer items-center gap-2">
                  <input
                    type="checkbox"
                    checked={compareAllOptimizers}
                    onChange={(e) => setCompareAllOptimizers(e.target.checked)}
                    className="accent-emerald-500"
                  />
                  Compare all 6 optimizers (same split, seed, init)
                </label>
              )}
            </div>
          </div>
        </div>

        {/* Exact Objective, Gradients & Learned Equation */}
        {trainingState.primary && (
          <div className="space-y-3 rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#0F141D]">
            <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              Regularized Objective &amp; Learned Model
            </h3>
            <div className="space-y-1 rounded border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-[#0B0F17]">
              <div className="text-[11px] text-slate-600 dark:text-slate-400">
                Exact Training Objective &amp; Analytical Gradients
              </div>
              <MathTex
                block
                tex="L(w, b) = \frac{1}{m}\sum_{i=1}^{m}(\hat{y}_i - y_i)^2 + \lambda\|w\|_2^2"
              />
              <MathTex
                block
                tex="\nabla_w L = \frac{2}{m}X^\top(\hat{y} - y) + 2\lambda w, \quad \frac{\partial L}{\partial b} = \frac{2}{m}\sum_{i=1}^{m}(\hat{y}_i - y_i)"
              />
            </div>
            <div className="rounded border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-[#0B0F17]">
              <div className="text-[11px] text-slate-600 dark:text-slate-400">Fitted Model (Original Units)</div>
              <MathTex block tex={modelEquationTex} />
            </div>
            <div className="space-y-1 text-xs text-slate-600 dark:text-slate-400">
              <div>
                {trainingState.primary.statusMessage} ({trainingState.primary.nTrain} train /{' '}
                {trainingState.primary.nVal} val · {trainingState.primary.totalUpdates} updates · seed={trainingState.primary.seed}).
              </div>
              <div className="text-[11px]">
                No data leakage: standardization μ and σ are fitted strictly on the {trainingState.primary.nTrain} training rows and applied unchanged to the {trainingState.primary.nVal} held-out validation rows. Held-out R² can be negative if the model performs worse than the validation target mean.
              </div>
              {trainingState.primary.preprocessingWarnings?.map((w, idx) => (
                <div key={idx} className="text-amber-700 dark:text-amber-300">
                  ▲ {w}
                </div>
              ))}
              {degree >= 6 &&
                trainingState.primary.valMetrics.mse >
                  trainingState.primary.trainMetrics.mse * 1.4 && (
                  <span className="mt-1 block text-amber-700 dark:text-amber-300">
                    ▲ Overfitting indicator: high polynomial degree (d={degree}) lowers training MSE while validation MSE increases. Try d=3 or L2 regularization λ &gt; 0.
                  </span>
                )}
            </div>
          </div>
        )}
      </div>

      {/* Right Stage */}
      <div className="space-y-5 xl:col-span-8">
        {(trainingState.error || classificationState.error) && (
          <div className="rounded-lg border border-rose-500/40 bg-rose-50 p-4 text-sm text-rose-800 dark:bg-rose-950/30 dark:text-rose-200">
            <span className="font-mono font-semibold">✖ Training Error: </span>
            {trainingState.error ?? classificationState.error}
          </div>
        )}

        {taskType === 'classification' && classificationState.result && (
          <>
            <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
              <MetricCard
                label="Validation Accuracy"
                value={`${(classificationState.result.valMetrics.accuracy * 100).toFixed(1)}%`}
                detail={`Train Acc = ${(classificationState.result.trainMetrics.accuracy * 100).toFixed(1)}%`}
                tone={classificationState.result.valMetrics.accuracy >= 0.75 ? 'emerald' : 'amber'}
              />
              <MetricCard
                label="Validation F1-Score"
                value={classificationState.result.valMetrics.f1.toFixed(4)}
                detail={`Prec ${classificationState.result.valMetrics.precision.toFixed(2)} · Rec ${classificationState.result.valMetrics.recall.toFixed(2)}`}
                tone="cyan"
              />
              <MetricCard
                label="Val Log-Loss (BCE)"
                value={classificationState.result.valMetrics.logLoss.toFixed(4)}
                detail={`Train BCE = ${classificationState.result.trainMetrics.logLoss.toFixed(4)}`}
              />
              <MetricCard
                label="Confusion Counts"
                value={`TP ${classificationState.result.valMetrics.tp} / TN ${classificationState.result.valMetrics.tn}`}
                detail={`FP ${classificationState.result.valMetrics.fp} · FN ${classificationState.result.valMetrics.fn}`}
              />
            </div>

            <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
              <div className="h-[320px] rounded-lg border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-[#0F141D]">
                <h4 className="mb-2 font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                  Binary Cross-Entropy &amp; Val Accuracy
                </h4>
                <div className="h-[255px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={classificationState.result.history}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                      <XAxis dataKey="epoch" tick={{ fontSize: 11 }} />
                      <YAxis tick={{ fontSize: 11 }} width={42} />
                      <Tooltip />
                      <Legend />
                      <Line type="monotone" dataKey="trainBce" name="Train BCE" stroke="#06B6D4" dot={false} isAnimationActive={false} />
                      <Line type="monotone" dataKey="valBce" name="Val BCE" stroke="#F59E0B" dot={false} isAnimationActive={false} />
                      <Line type="monotone" dataKey="valAccuracy" name="Val Accuracy" stroke="#10B981" dot={false} isAnimationActive={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="h-[320px] rounded-lg border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-[#0F141D]">
                <h4 className="mb-2 font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                  Predicted Probability P(y=1) vs Actual Label
                </h4>
                <div className="h-[255px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <ScatterChart>
                      <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.25} />
                      <XAxis type="number" dataKey="actual" name="Actual Class" domain={[-0.2, 1.2]} ticks={[0, 1]} />
                      <YAxis type="number" dataKey="prob" name="P(y=1)" domain={[0, 1]} width={42} />
                      <ReferenceLine y={0.5} stroke="#10B981" strokeDasharray="4 4" />
                      <Tooltip />
                      <Scatter
                        name="Validation Samples"
                        data={classificationState.result.yValActual.map((y, idx) => ({
                          actual: y,
                          prob: Number(classificationState.result!.yValProb[idx].toFixed(4)),
                        }))}
                        fill="#06B6D4"
                        isAnimationActive={false}
                      />
                    </ScatterChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          </>
        )}

        {trainingState.primary && (
          <>
            <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
              <MetricCard
                label="Validation R²"
                value={
                  Number.isFinite(trainingState.primary.valMetrics.r2)
                    ? trainingState.primary.valMetrics.r2.toFixed(4)
                    : 'NaN'
                }
                detail={`Train R² = ${trainingState.primary.trainMetrics.r2.toFixed(4)}`}
                tone={trainingState.primary.valMetrics.r2 > 0.7 ? 'emerald' : 'amber'}
              />
              <MetricCard
                label="Validation MSE / RMSE"
                value={
                  Number.isFinite(trainingState.primary.valMetrics.mse)
                    ? trainingState.primary.valMetrics.mse.toFixed(4)
                    : 'NaN'
                }
                detail={`Val RMSE = ${trainingState.primary.valMetrics.rmse.toFixed(4)} · Train MSE = ${trainingState.primary.trainMetrics.mse.toFixed(4)}`}
                tone="cyan"
              />
              <MetricCard
                label="Validation MAE"
                value={
                  Number.isFinite(trainingState.primary.valMetrics.mae)
                    ? trainingState.primary.valMetrics.mae.toFixed(4)
                    : 'NaN'
                }
                detail={`Train MAE = ${trainingState.primary.trainMetrics.mae.toFixed(4)}`}
              />
              <MetricCard
                label="OLS Analytical R²"
                value={
                  trainingState.primary.olsBenchmark
                    ? trainingState.primary.olsBenchmark.valMetrics.r2.toFixed(4)
                    : '—'
                }
                detail={
                  trainingState.primary.olsBenchmark
                    ? `OLS Val RMSE = ${trainingState.primary.olsBenchmark.valMetrics.rmse.toFixed(4)}`
                    : 'Collinear matrix'
                }
              />
            </div>

            {/* Structured ML Pipeline Summary */}
            <div className="grid grid-cols-1 gap-2 rounded-lg border border-slate-200 bg-white p-4 text-xs sm:grid-cols-2 lg:grid-cols-5 dark:border-slate-800 dark:bg-[#0F141D]">
              <div>
                <div className="text-[11px] text-slate-500 dark:text-slate-400">Dataset Summary</div>
                <div className="mt-0.5 font-mono font-semibold text-slate-900 dark:text-slate-100 truncate" title={activeDataset.name}>
                  {activeDataset.name}
                </div>
                <div className="font-mono text-[11px] text-slate-600 dark:text-slate-400">
                  {activeDataset.rows.length} rows × {activeDataset.headers.length} cols
                </div>
              </div>
              <div>
                <div className="text-[11px] text-slate-500 dark:text-slate-400">Target Column</div>
                <div className="mt-0.5 font-mono font-semibold text-cyan-700 dark:text-cyan-300">
                  {targetCol}
                </div>
                <div className="text-[11px] text-slate-600 dark:text-slate-400">Regression scalar</div>
              </div>
              <div>
                <div className="text-[11px] text-slate-500 dark:text-slate-400">Selected Features</div>
                <div className="mt-0.5 font-mono font-semibold text-slate-900 dark:text-slate-100 truncate">
                  {inputCols.join(', ')}
                </div>
                <div className="font-mono text-[11px] text-slate-600 dark:text-slate-400">
                  degree={trainingState.primary.degree} · {standardize ? 'Z-scored' : 'Raw units'}
                </div>
              </div>
              <div>
                <div className="text-[11px] text-slate-500 dark:text-slate-400">Train / Val Split</div>
                <div className="mt-0.5 font-mono font-semibold text-slate-900 dark:text-slate-100 tabular-nums">
                  {Math.round(trainRatio * 100)}% / {100 - Math.round(trainRatio * 100)}%
                </div>
                <div className="font-mono text-[11px] text-slate-600 dark:text-slate-400">
                  {trainingState.primary.nTrain} train / {trainingState.primary.nVal} val
                </div>
              </div>
              <div>
                <div className="text-[11px] text-slate-500 dark:text-slate-400">Evaluation Method</div>
                <div className="mt-0.5 font-mono font-semibold text-emerald-700 dark:text-emerald-400">
                  Hold-out + OLS
                </div>
                <div className="text-[11px] text-slate-600 dark:text-slate-400">
                  MAE, MSE, RMSE, R², ||∇L||
                </div>
              </div>
            </div>

            {/* Active Dataset Explorer Preview */}
            <div className="rounded-lg border border-slate-200 bg-white dark:border-slate-800 dark:bg-[#0F141D]">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-4 py-3 dark:border-slate-800">
                <div>
                  <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                    Dataset Explorer Preview · {activeDataset.name}
                  </h3>
                  <p className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
                    {activeDataset.rows.length} valid observations × {activeDataset.headers.length} numeric columns · Target: {targetCol}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => setShowDatasetPreview((v) => !v)}
                  className="min-h-[34px] rounded border border-slate-300 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-700 hover:border-cyan-500/50 dark:border-slate-700 dark:bg-[#0B0F17] dark:text-slate-300"
                >
                  {showDatasetPreview ? 'Hide Rows' : 'Preview Rows'}
                </button>
              </div>
              {showDatasetPreview && (
                <div className="overflow-x-auto">
                  <table className="w-full text-left font-mono text-xs tabular-nums">
                    <thead className="bg-slate-50 text-slate-600 dark:bg-[#0B0F17] dark:text-slate-400">
                      <tr>
                        <th className="px-3 py-2 font-medium">#</th>
                        {activeDataset.headers.map((h) => (
                          <th key={h} className="px-3 py-2 font-medium">
                            {h} {h === targetCol ? '(target)' : inputCols.includes(h) ? '(X)' : ''}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200/80 text-slate-800 dark:divide-slate-800/80 dark:text-slate-200">
                      {activeDataset.rows.slice(0, 6).map((row, idx) => (
                        <tr key={idx} className="hover:bg-slate-50 dark:hover:bg-slate-800/30">
                          <td className="px-3 py-1.5 text-slate-500">{idx + 1}</td>
                          {activeDataset.headers.map((h) => (
                            <td key={h} className="px-3 py-1.5">
                              {row[h]}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>

            <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
              <PlotlyChart
                data={lossCurveSpec.data}
                layout={lossCurveSpec.layout}
                height={380}
              />
              <PlotlyChart
                data={scatterSpec.data}
                layout={scatterSpec.layout}
                height={380}
              />
            </div>

            <ResidualRechartsCard
              result={trainingState.primary}
              modelLabel={selectedModelLabel}
              optimizerLabel={activeOptMeta.label}
            />

            {compareAllOptimizers && trainingState.comparisons.length > 0 && (
              <>
                <PlotlyChart
                  data={gradComparisonSpec.data}
                  layout={gradComparisonSpec.layout}
                  height={300}
                />

                {/* 6-Optimizer Comparison Table */}
                <div className="rounded-lg border border-slate-200 bg-white dark:border-slate-800 dark:bg-[#0F141D]">
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-4 py-3 dark:border-slate-800">
                    <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                      6-Optimizer Benchmark (α = {learningRate}, {epochs} epochs, seed = {seed})
                    </h3>
                    <span className="font-mono text-[11px] text-slate-600 dark:text-slate-400">
                      Full-dataset ||∇L|| evaluated at epoch end for every optimizer
                    </span>
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left font-mono text-xs tabular-nums">
                      <thead className="bg-slate-50 text-slate-600 dark:bg-[#0B0F17] dark:text-slate-400">
                        <tr>
                          <th className="px-4 py-2.5 font-medium">Optimizer</th>
                          <th className="px-4 py-2.5 font-medium">Updates</th>
                          <th className="px-4 py-2.5 font-medium">Train MSE</th>
                          <th className="px-4 py-2.5 font-medium">Val RMSE</th>
                          <th className="px-4 py-2.5 font-medium">Val R²</th>
                          <th className="px-4 py-2.5 font-medium">Final Full ||∇L||</th>
                          <th className="px-4 py-2.5 font-medium">Status</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-200/80 text-slate-800 dark:divide-slate-800/80 dark:text-slate-200">
                        {trainingState.comparisons.map((c) => {
                          const lastHist = c.result.history[c.result.history.length - 1];
                          return (
                            <tr key={c.meta.id} className="hover:bg-slate-50 dark:hover:bg-slate-800/30">
                              <td className="px-4 py-2.5 font-sans font-medium text-slate-900 dark:text-slate-100">
                                <span
                                  className="mr-2 inline-block h-2 w-2 rounded-full"
                                  style={{ backgroundColor: c.meta.color }}
                                />
                                {c.meta.label}
                              </td>
                              <td className="px-4 py-2.5">{c.result.totalUpdates}</td>
                              <td className="px-4 py-2.5">
                                {Number.isFinite(c.result.trainMetrics.mse)
                                  ? c.result.trainMetrics.mse.toFixed(4)
                                  : 'Diverged'}
                              </td>
                              <td className="px-4 py-2.5">
                                {Number.isFinite(c.result.valMetrics.rmse)
                                  ? c.result.valMetrics.rmse.toFixed(4)
                                  : 'Diverged'}
                              </td>
                              <td className="px-4 py-2.5 text-cyan-700 dark:text-cyan-300">
                                {Number.isFinite(c.result.valMetrics.r2)
                                  ? c.result.valMetrics.r2.toFixed(4)
                                  : '—'}
                              </td>
                              <td className="px-4 py-2.5">
                                {lastHist && Number.isFinite(lastHist.gradNorm)
                                  ? lastHist.gradNorm.toExponential(2)
                                  : 'NaN'}
                              </td>
                              <td className="px-4 py-2.5 font-sans">
                                <span
                                  className={
                                    c.result.status === 'diverged'
                                      ? 'text-rose-700 dark:text-rose-400'
                                      : 'text-emerald-700 dark:text-emerald-400'
                                  }
                                >
                                  {c.result.status === 'diverged' ? '✖ Diverged' : '● Complete'}
                                </span>
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              </>
            )}

            {/* Parameter Updates Table */}
            <div className="rounded-lg border border-slate-200 bg-white dark:border-slate-800 dark:bg-[#0F141D]">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-4 py-3 dark:border-slate-800">
                <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                  Training Parameter Updates Log
                </h3>
                <span className="font-mono text-xs text-slate-600 dark:text-slate-400">
                  Full-Train ||∇L|| at epoch end ({trainingState.primary.totalUpdates} total parameter updates)
                </span>
              </div>
              <div className="max-h-64 overflow-auto">
                <table className="w-full text-left font-mono text-xs tabular-nums">
                  <thead className="sticky top-0 bg-slate-50 text-slate-600 dark:bg-[#0B0F17] dark:text-slate-400">
                    <tr>
                      <th className="px-4 py-2 font-medium">Epoch</th>
                      <th className="px-4 py-2 font-medium">Updates</th>
                      <th className="px-4 py-2 font-medium">Train MSE</th>
                      <th className="px-4 py-2 font-medium">Val MSE</th>
                      <th className="px-4 py-2 font-medium">Bias b</th>
                      <th className="px-4 py-2 font-medium">Full-Train ||∇L||</th>
                      {showBatchGradCol && (
                        <th className="px-4 py-2 font-medium">Last Batch ||∇L||</th>
                      )}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200/80 text-slate-800 dark:divide-slate-800/80 dark:text-slate-200">
                    {trainingState.primary.history
                      .filter(
                        (_, i, arr) =>
                          i < 10 ||
                          i === arr.length - 1 ||
                          i % Math.max(1, Math.floor(arr.length / 25)) === 0
                      )
                      .map((row) => (
                        <tr key={row.epoch} className="hover:bg-slate-50 dark:hover:bg-slate-800/30">
                          <td className="px-4 py-2 text-slate-500 dark:text-slate-400">{row.epoch}</td>
                          <td className="px-4 py-2 text-slate-500 dark:text-slate-400">{row.updatesCompleted}</td>
                          <td className="px-4 py-2">{row.trainMse.toFixed(4)}</td>
                          <td className="px-4 py-2">{row.valMse.toFixed(4)}</td>
                          <td className="px-4 py-2">{row.bias.toFixed(4)}</td>
                          <td className="px-4 py-2 text-cyan-700 dark:text-cyan-300">
                            {row.gradNorm.toExponential(2)}
                          </td>
                          {showBatchGradCol && (
                            <td className="px-4 py-2 text-amber-700 dark:text-amber-300">
                              {row.batchGradNorm !== undefined
                                ? row.batchGradNorm.toExponential(2)
                                : '—'}
                            </td>
                          )}
                        </tr>
                      ))}
                  </tbody>
                </table>
              </div>
            </div>
          </>
        )}

        {enableKFold && kFoldState.result && (
          <div className="rounded-lg border border-slate-200 bg-white dark:border-slate-800 dark:bg-[#0F141D]">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-4 py-3 dark:border-slate-800">
              <div>
                <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                  5-Fold Cross-Validation Pipeline ({kFoldState.result.taskType === 'regression' ? 'Regression' : 'Classification'})
                </h3>
                <p className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
                  {kFoldState.result.primaryMetricLabel}: {kFoldState.result.meanPrimary.toFixed(4)} ± {kFoldState.result.stdPrimary.toFixed(4)} ·{' '}
                  {kFoldState.result.secondaryMetricLabel}: {kFoldState.result.meanSecondary.toFixed(4)} ± {kFoldState.result.stdSecondary.toFixed(4)}
                </p>
              </div>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left font-mono text-xs tabular-nums">
                <thead className="bg-slate-50 text-slate-600 dark:bg-[#0B0F17] dark:text-slate-400">
                  <tr>
                    <th className="px-4 py-2 font-medium">Fold</th>
                    <th className="px-4 py-2 font-medium">Train / Val</th>
                    <th className="px-4 py-2 font-medium">{kFoldState.result.primaryMetricLabel}</th>
                    <th className="px-4 py-2 font-medium">{kFoldState.result.secondaryMetricLabel}</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200/80 text-slate-800 dark:divide-slate-800/80 dark:text-slate-200">
                  {kFoldState.result.folds.map((f) => (
                    <tr key={f.fold}>
                      <td className="px-4 py-2">Fold {f.fold}</td>
                      <td className="px-4 py-2">{f.nTrain} / {f.nVal}</td>
                      <td className="px-4 py-2 text-cyan-700 dark:text-cyan-300">{f.primaryMetric.toFixed(4)}</td>
                      <td className="px-4 py-2">{f.secondaryMetric.toFixed(4)}</td>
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
