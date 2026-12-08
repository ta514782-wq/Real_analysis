import { useMemo, useState } from 'react';
import {
  CartesianGrid,
  Legend,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { MLTrainingResult } from '../core/mlEngine';
import { useTheme } from '../core/themeContext';

export interface ResidualPlotPoint {
  index: number;
  split: 'Train' | 'Validation';
  x: number;
  y: number;
  actual: number;
  predicted: number;
  residual: number;
  absError: number;
}

export interface ResidualChartDataset {
  residualTrain: ResidualPlotPoint[];
  residualVal: ResidualPlotPoint[];
  compareTrain: ResidualPlotPoint[];
  compareVal: ResidualPlotPoint[];
  residualXDomain: [number, number];
  residualYDomain: [number, number];
  compareDomain: [number, number];
  trainMeanResidual: number | null;
  valMeanResidual: number | null;
  maxAbsResidual: number | null;
  hasFinitePoints: boolean;
}

type PlotMode = 'residuals' | 'predicted_vs_actual';

function paddedDomain(values: number[], includeZero = false): [number, number] {
  if (values.length === 0) return includeZero ? [-1, 1] : [0, 1];
  let min = Math.min(...values);
  let max = Math.max(...values);
  if (includeZero) {
    min = Math.min(min, 0);
    max = Math.max(max, 0);
  }
  const span = max - min;
  const pad = span > 1e-9 ? span * 0.08 : Math.max(Math.abs(min) * 0.1, 1);
  return [Number((min - pad).toFixed(4)), Number((max + pad).toFixed(4))];
}

export function buildResidualRechartsData(
  result: MLTrainingResult
): ResidualChartDataset {
  const residualTrain: ResidualPlotPoint[] = [];
  const residualVal: ResidualPlotPoint[] = [];
  const compareTrain: ResidualPlotPoint[] = [];
  const compareVal: ResidualPlotPoint[] = [];

  let trainResSum = 0;
  let valResSum = 0;
  let maxAbs = 0;

  for (let i = 0; i < result.yTrainActual.length; i++) {
    const actual = result.yTrainActual[i];
    const predicted = result.yTrainPred[i];
    if (!Number.isFinite(actual) || !Number.isFinite(predicted)) continue;
    const residual = actual - predicted;
    if (!Number.isFinite(residual)) continue;
    const absError = Math.abs(residual);
    trainResSum += residual;
    if (absError > maxAbs) maxAbs = absError;

    residualTrain.push({
      index: i + 1,
      split: 'Train',
      x: Number(predicted.toFixed(4)),
      y: Number(residual.toFixed(4)),
      actual,
      predicted,
      residual,
      absError,
    });
    compareTrain.push({
      index: i + 1,
      split: 'Train',
      x: Number(actual.toFixed(4)),
      y: Number(predicted.toFixed(4)),
      actual,
      predicted,
      residual,
      absError,
    });
  }

  for (let i = 0; i < result.yValActual.length; i++) {
    const actual = result.yValActual[i];
    const predicted = result.yValPred[i];
    if (!Number.isFinite(actual) || !Number.isFinite(predicted)) continue;
    const residual = actual - predicted;
    if (!Number.isFinite(residual)) continue;
    const absError = Math.abs(residual);
    valResSum += residual;
    if (absError > maxAbs) maxAbs = absError;

    residualVal.push({
      index: i + 1,
      split: 'Validation',
      x: Number(predicted.toFixed(4)),
      y: Number(residual.toFixed(4)),
      actual,
      predicted,
      residual,
      absError,
    });
    compareVal.push({
      index: i + 1,
      split: 'Validation',
      x: Number(actual.toFixed(4)),
      y: Number(predicted.toFixed(4)),
      actual,
      predicted,
      residual,
      absError,
    });
  }

  const allResX = [...residualTrain, ...residualVal].map((p) => p.x);
  const allResY = [...residualTrain, ...residualVal].map((p) => p.y);
  const allCompareCoords = [...compareTrain, ...compareVal].flatMap((p) => [
    p.x,
    p.y,
  ]);

  const hasFinitePoints =
    residualTrain.length > 0 || residualVal.length > 0;

  return {
    residualTrain,
    residualVal,
    compareTrain,
    compareVal,
    residualXDomain: paddedDomain(allResX, false),
    residualYDomain: paddedDomain(allResY, true),
    compareDomain: paddedDomain(allCompareCoords, false),
    trainMeanResidual:
      residualTrain.length > 0 ? trainResSum / residualTrain.length : null,
    valMeanResidual:
      residualVal.length > 0 ? valResSum / residualVal.length : null,
    maxAbsResidual: hasFinitePoints ? maxAbs : null,
    hasFinitePoints,
  };
}

interface ResidualTooltipEntry {
  payload?: ResidualPlotPoint;
}

interface ResidualTooltipProps {
  active?: boolean;
  payload?: ReadonlyArray<ResidualTooltipEntry>;
}

function ResidualScatterTooltip({ active, payload }: ResidualTooltipProps) {
  if (!active || !payload || payload.length === 0) return null;
  const pt = payload[0]?.payload;
  if (!pt) return null;

  const isTrain = pt.split === 'Train';

  return (
    <div className="rounded-lg border border-slate-200 bg-white/95 px-3 py-2 text-xs shadow-md backdrop-blur-xs dark:border-slate-700 dark:bg-[#11161F]/95">
      <div className="flex items-center justify-between gap-3 font-mono font-semibold">
        <span
          className={
            isTrain
              ? 'text-blue-700 dark:text-blue-400'
              : 'text-amber-700 dark:text-amber-400'
          }
        >
          {pt.split} #{pt.index}
        </span>
        <span className="text-[11px] text-slate-500 dark:text-slate-400">
          |e| = {pt.absError.toFixed(4)}
        </span>
      </div>
      <div className="mt-1 space-y-0.5 font-mono tabular-nums text-slate-800 dark:text-slate-200">
        <div>Actual y = {pt.actual.toFixed(4)}</div>
        <div>Predicted ŷ = {pt.predicted.toFixed(4)}</div>
        <div
          className={
            pt.residual >= 0
              ? 'text-teal-700 dark:text-teal-400'
              : 'text-rose-700 dark:text-rose-400'
          }
        >
          Residual (y − ŷ) = {pt.residual >= 0 ? '+' : ''}
          {pt.residual.toFixed(4)}
        </div>
      </div>
    </div>
  );
}

interface ResidualRechartsCardProps {
  result: MLTrainingResult;
  modelLabel: string;
  optimizerLabel: string;
}

export function ResidualRechartsCard({
  result,
  modelLabel,
  optimizerLabel,
}: ResidualRechartsCardProps) {
  const { theme } = useTheme();
  const isDark = theme === 'dark';

  const [mode, setMode] = useState<PlotMode>('residuals');
  const [showTrain, setShowTrain] = useState(true);
  const [showVal, setShowVal] = useState(true);
  const [showRmseBand, setShowRmseBand] = useState(true);

  const chartData = useMemo(
    () => buildResidualRechartsData(result),
    [result]
  );

  const trainColor = isDark ? '#60A5FA' : '#1D4ED8';
  const valColor = isDark ? '#F59E0B' : '#D97706';
  const refZeroColor = isDark ? '#2DD4BF' : '#0D9488';
  const rmseBandColor = isDark ? '#A78BFA' : '#7C3AED';
  const gridStroke = isDark ? '#1E293B' : '#E2E8F0';
  const axisStroke = isDark ? '#475569' : '#94A3B8';
  const tickColor = isDark ? '#94A3B8' : '#475569';

  const valRmse = Number.isFinite(result.valMetrics.rmse)
    ? result.valMetrics.rmse
    : null;

  const activeTrain =
    mode === 'residuals' ? chartData.residualTrain : chartData.compareTrain;
  const activeVal =
    mode === 'residuals' ? chartData.residualVal : chartData.compareVal;

  const xDomain =
    mode === 'residuals' ? chartData.residualXDomain : chartData.compareDomain;
  const yDomain =
    mode === 'residuals' ? chartData.residualYDomain : chartData.compareDomain;

  return (
    <section
      aria-label="Recharts Residual Visualization"
      className="min-w-0 rounded-lg border border-slate-200 bg-white p-4 sm:p-5 space-y-4 dark:border-slate-800 dark:bg-[#151B26]"
    >
      <div className="flex flex-col gap-3 lg:flex-row lg:items-start lg:justify-between">
        <div className="space-y-1">
          <div className="font-mono text-[11px] font-medium text-blue-700 dark:text-blue-400">
            Diagnostic Plot · {modelLabel} ({optimizerLabel})
          </div>
          <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
            {mode === 'residuals'
              ? 'Residual Visualization: (y − ŷ) vs Predicted ŷ'
              : `Predicted ŷ vs Actual ${result.targetName}`}
          </h3>
          <p className="text-xs text-slate-600 dark:text-slate-400">
            {mode === 'residuals'
              ? 'Points clustered symmetrically around r = 0 indicate unbiased predictions across fitted magnitudes.'
              : 'Points aligned closely along the diagonal y = ŷ line indicate high predictive accuracy.'}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-1.5 shrink-0">
          <button
            type="button"
            onClick={() => setMode('residuals')}
            className={`min-h-[34px] rounded-md border px-2.5 py-1 text-xs font-medium transition-colors ${
              mode === 'residuals'
                ? 'border-blue-600 bg-blue-50 text-blue-800 dark:border-blue-500/60 dark:bg-blue-500/15 dark:text-blue-300'
                : 'border-slate-200 bg-slate-50 text-slate-600 hover:text-slate-900 dark:border-slate-800 dark:bg-[#11161F] dark:text-slate-400 dark:hover:text-slate-200'
            }`}
          >
            Residuals (y − ŷ)
          </button>
          <button
            type="button"
            onClick={() => setMode('predicted_vs_actual')}
            className={`min-h-[34px] rounded-md border px-2.5 py-1 text-xs font-medium transition-colors ${
              mode === 'predicted_vs_actual'
                ? 'border-blue-600 bg-blue-50 text-blue-800 dark:border-blue-500/60 dark:bg-blue-500/15 dark:text-blue-300'
                : 'border-slate-200 bg-slate-50 text-slate-600 hover:text-slate-900 dark:border-slate-800 dark:bg-[#11161F] dark:text-slate-400 dark:hover:text-slate-200'
            }`}
          >
            Predicted vs Actual
          </button>
          <button
            type="button"
            onClick={() => setShowTrain((v) => !v)}
            className={`min-h-[34px] rounded-md border px-2.5 py-1 text-xs font-medium transition-colors ${
              showTrain
                ? 'border-blue-600 bg-blue-50 text-blue-800 dark:border-blue-500/60 dark:bg-blue-500/15 dark:text-blue-300'
                : 'border-slate-200 bg-slate-50 text-slate-500 dark:border-slate-800 dark:bg-[#11161F] dark:text-slate-400'
            }`}
          >
            Train ({chartData.residualTrain.length})
          </button>
          <button
            type="button"
            onClick={() => setShowVal((v) => !v)}
            className={`min-h-[34px] rounded-md border px-2.5 py-1 text-xs font-medium transition-colors ${
              showVal
                ? 'border-amber-500/60 bg-amber-50 text-amber-800 dark:bg-amber-500/15 dark:text-amber-300'
                : 'border-slate-200 bg-slate-50 text-slate-500 dark:border-slate-800 dark:bg-[#11161F] dark:text-slate-400'
            }`}
          >
            Val ({chartData.residualVal.length})
          </button>
          {mode === 'residuals' && valRmse !== null && (
            <button
              type="button"
              onClick={() => setShowRmseBand((v) => !v)}
              className={`min-h-[34px] rounded-md border px-2.5 py-1 text-xs font-medium transition-colors ${
                showRmseBand
                  ? 'border-violet-500/60 bg-violet-50 text-violet-800 dark:bg-violet-500/15 dark:text-violet-300'
                  : 'border-slate-200 bg-slate-50 text-slate-500 dark:border-slate-800 dark:bg-[#11161F] dark:text-slate-400'
              }`}
            >
              ±RMSE Band
            </button>
          )}
        </div>
      </div>

      {!chartData.hasFinitePoints ? (
        <div className="flex h-[300px] items-center justify-center rounded-lg border border-rose-500/30 bg-rose-50 px-4 text-center text-xs text-rose-800 dark:bg-rose-950/25 dark:text-rose-200">
          Model predictions diverged to non-finite values; lower the learning rate α or adjust regularization λ to inspect finite residuals.
        </div>
      ) : (
        <div className="h-[320px] w-full min-w-0 rounded-lg border border-slate-200 bg-slate-50/70 p-2 sm:h-[340px] dark:border-slate-800 dark:bg-[#11161F]">
          <ResponsiveContainer width="100%" height="100%">
            <ScatterChart margin={{ top: 14, right: 18, left: 6, bottom: 20 }}>
              <CartesianGrid stroke={gridStroke} strokeDasharray="3 3" />
              <XAxis
                type="number"
                dataKey="x"
                domain={xDomain}
                name={
                  mode === 'residuals'
                    ? `Predicted ${result.targetName}`
                    : `Actual ${result.targetName}`
                }
                stroke={axisStroke}
                tick={{
                  fill: tickColor,
                  fontSize: 11,
                  fontFamily: 'JetBrains Mono, monospace',
                }}
                tickFormatter={(v: number) =>
                  Math.abs(v) >= 100 ? v.toFixed(0) : Number(v).toFixed(1)
                }
                label={{
                  value:
                    mode === 'residuals'
                      ? `Predicted ${result.targetName} (ŷ)`
                      : `Actual ${result.targetName} (y)`,
                  position: 'insideBottom',
                  offset: -10,
                  fill: tickColor,
                  fontSize: 11,
                }}
              />
              <YAxis
                type="number"
                dataKey="y"
                domain={yDomain}
                width={52}
                name={
                  mode === 'residuals'
                    ? 'Residual (y − ŷ)'
                    : `Predicted ${result.targetName}`
                }
                stroke={axisStroke}
                tick={{
                  fill: tickColor,
                  fontSize: 11,
                  fontFamily: 'JetBrains Mono, monospace',
                }}
                tickFormatter={(v: number) =>
                  Math.abs(v) >= 100 ? v.toFixed(0) : Number(v).toFixed(1)
                }
                label={{
                  value:
                    mode === 'residuals'
                      ? 'Residual (y − ŷ)'
                      : `Predicted ${result.targetName} (ŷ)`,
                  angle: -90,
                  position: 'insideLeft',
                  offset: 6,
                  fill: tickColor,
                  fontSize: 11,
                }}
              />

              {mode === 'residuals' ? (
                <>
                  <ReferenceLine
                    y={0}
                    stroke={refZeroColor}
                    strokeWidth={1.75}
                    strokeDasharray="5 4"
                  />
                  {showRmseBand && valRmse !== null && valRmse > 0 && (
                    <>
                      <ReferenceLine
                        y={valRmse}
                        stroke={rmseBandColor}
                        strokeWidth={1.2}
                        strokeDasharray="3 3"
                      />
                      <ReferenceLine
                        y={-valRmse}
                        stroke={rmseBandColor}
                        strokeWidth={1.2}
                        strokeDasharray="3 3"
                      />
                    </>
                  )}
                </>
              ) : (
                <ReferenceLine
                  segment={[
                    { x: chartData.compareDomain[0], y: chartData.compareDomain[0] },
                    { x: chartData.compareDomain[1], y: chartData.compareDomain[1] },
                  ]}
                  stroke={refZeroColor}
                  strokeWidth={1.75}
                  strokeDasharray="5 4"
                />
              )}

              <Tooltip
                cursor={{ strokeDasharray: '3 3', stroke: axisStroke }}
                content={(props) => (
                  <ResidualScatterTooltip
                    active={props.active}
                    payload={
                      props.payload as ReadonlyArray<ResidualTooltipEntry> | undefined
                    }
                  />
                )}
              />
              <Legend
                verticalAlign="top"
                wrapperStyle={{ fontSize: '12px', paddingBottom: '6px' }}
              />

              {showTrain && activeTrain.length > 0 && (
                <Scatter
                  name="Train Split"
                  data={activeTrain}
                  fill={trainColor}
                  fillOpacity={0.8}
                  isAnimationActive={false}
                />
              )}
              {showVal && activeVal.length > 0 && (
                <Scatter
                  name="Validation Split"
                  data={activeVal}
                  fill={valColor}
                  shape="diamond"
                  fillOpacity={0.9}
                  isAnimationActive={false}
                />
              )}
            </ScatterChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* Residual Error Summary Strip */}
      <div className="grid grid-cols-2 gap-2 text-xs lg:grid-cols-4">
        <div className="rounded border border-slate-200 bg-slate-50 px-3 py-2 font-mono tabular-nums dark:border-slate-800 dark:bg-[#11161F]">
          <span className="text-slate-500 dark:text-slate-400">Mean Train Res: </span>
          <span className="font-semibold text-blue-700 dark:text-blue-300">
            {chartData.trainMeanResidual !== null
              ? `${chartData.trainMeanResidual >= 0 ? '+' : ''}${chartData.trainMeanResidual.toFixed(4)}`
              : '—'}
          </span>
        </div>
        <div className="rounded border border-slate-200 bg-slate-50 px-3 py-2 font-mono tabular-nums dark:border-slate-800 dark:bg-[#11161F]">
          <span className="text-slate-500 dark:text-slate-400">Mean Val Res: </span>
          <span className="font-semibold text-amber-700 dark:text-amber-300">
            {chartData.valMeanResidual !== null
              ? `${chartData.valMeanResidual >= 0 ? '+' : ''}${chartData.valMeanResidual.toFixed(4)}`
              : '—'}
          </span>
        </div>
        <div className="rounded border border-slate-200 bg-slate-50 px-3 py-2 font-mono tabular-nums dark:border-slate-800 dark:bg-[#11161F]">
          <span className="text-slate-500 dark:text-slate-400">Max |y − ŷ|: </span>
          <span className="font-semibold text-slate-900 dark:text-slate-100">
            {chartData.maxAbsResidual !== null
              ? chartData.maxAbsResidual.toFixed(4)
              : '—'}
          </span>
        </div>
        <div className="rounded border border-slate-200 bg-slate-50 px-3 py-2 font-mono tabular-nums dark:border-slate-800 dark:bg-[#11161F]">
          <span className="text-slate-500 dark:text-slate-400">Val RMSE / R²: </span>
          <span className="font-semibold text-teal-700 dark:text-teal-300">
            {valRmse !== null ? valRmse.toFixed(3) : 'NaN'} /{' '}
            {Number.isFinite(result.valMetrics.r2)
              ? result.valMetrics.r2.toFixed(3)
              : 'NaN'}
          </span>
        </div>
      </div>
    </section>
  );
}
