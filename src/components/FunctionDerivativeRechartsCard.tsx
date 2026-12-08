import { useMemo, useState } from 'react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceDot,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { ExpressionAnalysis } from '../core/mathematics';
import { useTheme } from '../core/themeContext';
import { MathTex } from './MathTex';

export interface DerivativeGridPoint {
  x: number;
  fx: number | null;
  dfx: number | null;
}

export interface DerivativeSeriesSummary {
  points: DerivativeGridPoint[];
  validFxCount: number;
  validDfxCount: number;
  undefinedCount: number;
}

const CLIP_MAGNITUDE = 1e3;

export function buildRechartsDerivativeSeries(
  analysis: ExpressionAnalysis,
  domainBound: number,
  sampleCount = 160
): DerivativeSeriesSummary {
  if (analysis.dimension !== 1 || !Number.isFinite(domainBound) || domainBound <= 0) {
    return { points: [], validFxCount: 0, validDfxCount: 0, undefinedCount: 0 };
  }

  const n = Math.max(20, Math.min(400, Math.round(sampleCount)));
  const points: DerivativeGridPoint[] = [];
  let validFxCount = 0;
  let validDfxCount = 0;
  let undefinedCount = 0;

  for (let i = 0; i <= n; i++) {
    const xRaw = -domainBound + (i / n) * (2 * domainBound);
    const x = Number(xRaw.toFixed(4));
    const yVal = analysis.evalF(xRaw);
    const dyVal = analysis.evalGrad(xRaw)[0];

    const fxValid = Number.isFinite(yVal) && Math.abs(yVal) <= CLIP_MAGNITUDE;
    const dfxValid = Number.isFinite(dyVal) && Math.abs(dyVal) <= CLIP_MAGNITUDE;

    if (fxValid) validFxCount++;
    if (dfxValid) validDfxCount++;
    if (!fxValid || !dfxValid) undefinedCount++;

    points.push({
      x,
      fx: fxValid ? Number(yVal.toFixed(5)) : null,
      dfx: dfxValid ? Number(dyVal.toFixed(5)) : null,
    });
  }

  return { points, validFxCount, validDfxCount, undefinedCount };
}

interface GridTooltipEntry {
  payload?: DerivativeGridPoint;
}

interface GridTooltipProps {
  active?: boolean;
  payload?: ReadonlyArray<GridTooltipEntry>;
  label?: string | number;
}

function CoordinateGridTooltip({ active, payload, label }: GridTooltipProps) {
  if (!active || !payload || payload.length === 0) return null;
  const pt = payload[0]?.payload;
  const xVal = pt ? pt.x : Number(label);
  const fxVal = pt?.fx ?? null;
  const dfxVal = pt?.dfx ?? null;

  const slopeNote =
    dfxVal === null
      ? 'Derivative undefined here'
      : Math.abs(dfxVal) < 1e-4
      ? "f'(x) ≈ 0 (stationary candidate)"
      : dfxVal > 0
      ? "f'(x) > 0 (increasing)"
      : "f'(x) < 0 (decreasing)";

  return (
    <div className="rounded-lg border border-slate-200 bg-white/95 px-3 py-2 text-xs shadow-md backdrop-blur-xs dark:border-slate-700 dark:bg-[#11161F]/95">
      <div className="font-mono font-semibold text-slate-900 dark:text-slate-100 tabular-nums">
        x = {Number.isFinite(xVal) ? xVal.toFixed(3) : '—'}
      </div>
      <div className="mt-1 space-y-0.5 font-mono tabular-nums">
        <div className="text-blue-700 dark:text-blue-400">
          f(x) = {fxVal !== null ? fxVal.toFixed(4) : 'Undefined'}
        </div>
        <div className="text-violet-700 dark:text-violet-400">
          f&apos;(x) = {dfxVal !== null ? dfxVal.toFixed(4) : 'Undefined'}
        </div>
      </div>
      <div className="mt-1 border-t border-slate-200 pt-1 text-[11px] text-slate-600 dark:border-slate-800 dark:text-slate-400">
        {slopeNote}
      </div>
    </div>
  );
}

interface FunctionDerivativeRechartsCardProps {
  analysis: ExpressionAnalysis;
  domainBound: number;
  probeX: number;
  onSelectProbeX?: (x: number) => void;
}

export function FunctionDerivativeRechartsCard({
  analysis,
  domainBound,
  probeX,
  onSelectProbeX,
}: FunctionDerivativeRechartsCardProps) {
  const { theme } = useTheme();
  const isDark = theme === 'dark';

  const [showFx, setShowFx] = useState(true);
  const [showDfx, setShowDfx] = useState(true);
  const [showProbe, setShowProbe] = useState(true);

  const series = useMemo(
    () => buildRechartsDerivativeSeries(analysis, domainBound, 160),
    [analysis, domainBound]
  );

  const probeEval = useMemo(() => {
    const fx = analysis.evalF(probeX);
    const dfx = analysis.evalGrad(probeX)[0];
    return {
      fx: Number.isFinite(fx) && Math.abs(fx) <= CLIP_MAGNITUDE ? fx : null,
      dfx: Number.isFinite(dfx) && Math.abs(dfx) <= CLIP_MAGNITUDE ? dfx : null,
    };
  }, [analysis, probeX]);

  if (analysis.dimension !== 1) return null;

  const fxStroke = isDark ? '#60A5FA' : '#1D4ED8';
  const dfxStroke = isDark ? '#A78BFA' : '#7C3AED';
  const gridStroke = isDark ? '#1E293B' : '#E2E8F0';
  const axisLineStroke = isDark ? '#475569' : '#94A3B8';
  const tickColor = isDark ? '#94A3B8' : '#475569';
  const probeColor = isDark ? '#F59E0B' : '#D97706';

  return (
    <section
      aria-label="Recharts Function and Analytical Derivative Grid"
      className="min-w-0 rounded-lg border border-slate-200 bg-white p-4 sm:p-5 space-y-4 dark:border-slate-800 dark:bg-[#151B26]"
    >
      <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
        <div className="space-y-1">
          <div className="font-mono text-[11px] font-medium text-blue-700 dark:text-blue-400">
            Coordinate Grid
          </div>
          <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
            Simultaneous <span className="font-mono">f(x)</span> &amp; Analytical{' '}
            <span className="font-mono">f&apos;(x)</span> Overlay
          </h3>
          <p className="text-xs text-slate-600 dark:text-slate-400">
            Compare function height against its exact symbolic derivative on one Cartesian grid. Click the chart to move the probe coordinate.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-1.5 shrink-0">
          <button
            type="button"
            onClick={() => setShowFx((v) => !v)}
            className={`min-h-[36px] rounded-md border px-2.5 py-1 text-xs font-medium transition-colors ${
              showFx
                ? 'border-blue-600 bg-blue-50 text-blue-800 dark:border-blue-500/60 dark:bg-blue-500/15 dark:text-blue-300'
                : 'border-slate-200 bg-slate-50 text-slate-500 dark:border-slate-800 dark:bg-[#11161F] dark:text-slate-400'
            }`}
          >
            f(x)
          </button>
          <button
            type="button"
            onClick={() => setShowDfx((v) => !v)}
            className={`min-h-[36px] rounded-md border px-2.5 py-1 text-xs font-medium transition-colors ${
              showDfx
                ? 'border-violet-500/60 bg-violet-50 text-violet-800 dark:bg-violet-500/15 dark:text-violet-300'
                : 'border-slate-200 bg-slate-50 text-slate-500 dark:border-slate-800 dark:bg-[#11161F] dark:text-slate-400'
            }`}
          >
            f&apos;(x)
          </button>
          <button
            type="button"
            onClick={() => setShowProbe((v) => !v)}
            className={`min-h-[36px] rounded-md border px-2.5 py-1 text-xs font-medium transition-colors ${
              showProbe
                ? 'border-amber-500/60 bg-amber-50 text-amber-800 dark:bg-amber-500/15 dark:text-amber-300'
                : 'border-slate-200 bg-slate-50 text-slate-500 dark:border-slate-800 dark:bg-[#11161F] dark:text-slate-400'
            }`}
          >
            Probe
          </button>
        </div>
      </div>

      {/* Paired Symbolic Formula Strip */}
      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
        <div className="rounded border border-slate-200 bg-slate-50 px-3 py-2 dark:border-slate-800 dark:bg-[#11161F]">
          <div className="text-[11px] font-medium text-blue-700 dark:text-blue-400">
            Original Function
          </div>
          <div className="overflow-x-auto">
            <MathTex tex={`f(x) = ${analysis.latexF}`} />
          </div>
        </div>
        <div className="rounded border border-slate-200 bg-slate-50 px-3 py-2 dark:border-slate-800 dark:bg-[#11161F]">
          <div className="text-[11px] font-medium text-violet-700 dark:text-violet-400">
            Analytical Derivative
          </div>
          <div className="overflow-x-auto">
            <MathTex tex={`f'(x) = ${analysis.dfDxLatex}`} />
          </div>
        </div>
      </div>

      {/* Recharts Dual Coordinate Grid */}
      <div className="h-[320px] w-full min-w-0 rounded-lg border border-slate-200 bg-slate-50/70 p-2 sm:h-[350px] dark:border-slate-800 dark:bg-[#11161F]">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart
            data={series.points}
            margin={{ top: 12, right: 16, left: 4, bottom: 8 }}
            onClick={(state) => {
              if (!onSelectProbeX) return;
              const rawLabel = state?.activeLabel;
              if (rawLabel !== undefined && rawLabel !== null) {
                const parsed = Number(rawLabel);
                if (Number.isFinite(parsed)) {
                  onSelectProbeX(Number(parsed.toFixed(2)));
                }
              }
            }}
          >
            <CartesianGrid stroke={gridStroke} strokeDasharray="3 3" />
            <XAxis
              type="number"
              dataKey="x"
              domain={[-domainBound, domainBound]}
              tickCount={9}
              stroke={axisLineStroke}
              tick={{ fill: tickColor, fontSize: 11, fontFamily: 'JetBrains Mono, monospace' }}
              tickFormatter={(v: number) => Number(v).toFixed(1)}
            />
            <YAxis
              width={48}
              stroke={axisLineStroke}
              tick={{ fill: tickColor, fontSize: 11, fontFamily: 'JetBrains Mono, monospace' }}
              tickFormatter={(v: number) =>
                Math.abs(v) >= 100 ? v.toFixed(0) : Number(v).toFixed(1)
              }
            />
            <ReferenceLine x={0} stroke={axisLineStroke} strokeWidth={1.25} />
            <ReferenceLine y={0} stroke={axisLineStroke} strokeWidth={1.25} />

            {showProbe && (
              <ReferenceLine
                x={probeX}
                stroke={probeColor}
                strokeDasharray="4 4"
                strokeWidth={1.5}
              />
            )}

            <Tooltip
              content={(props) => (
                <CoordinateGridTooltip
                  active={props.active}
                  payload={props.payload as ReadonlyArray<GridTooltipEntry> | undefined}
                  label={props.label}
                />
              )}
            />
            <Legend
              wrapperStyle={{
                fontSize: '12px',
                paddingTop: '6px',
              }}
            />

            {showFx && (
              <Line
                type="monotone"
                dataKey="fx"
                name="f(x)"
                stroke={fxStroke}
                strokeWidth={2.4}
                dot={false}
                connectNulls={false}
                isAnimationActive={false}
              />
            )}

            {showDfx && (
              <Line
                type="monotone"
                dataKey="dfx"
                name="f'(x) (Analytical)"
                stroke={dfxStroke}
                strokeWidth={2}
                strokeDasharray="6 4"
                dot={false}
                connectNulls={false}
                isAnimationActive={false}
              />
            )}

            {showProbe && showFx && probeEval.fx !== null && (
              <ReferenceDot
                x={probeX}
                y={probeEval.fx}
                r={5}
                fill={fxStroke}
                stroke={isDark ? '#0D1117' : '#FFFFFF'}
                strokeWidth={1.5}
              />
            )}

            {showProbe && showDfx && probeEval.dfx !== null && (
              <ReferenceDot
                x={probeX}
                y={probeEval.dfx}
                r={5}
                fill={dfxStroke}
                stroke={isDark ? '#0D1117' : '#FFFFFF'}
                strokeWidth={1.5}
              />
            )}
          </LineChart>
        </ResponsiveContainer>
      </div>

      {/* Probe Synchronization Readout */}
      <div className="grid grid-cols-1 gap-2 text-xs sm:grid-cols-3">
        <div className="rounded border border-slate-200 bg-slate-50 px-3 py-2 font-mono tabular-nums dark:border-slate-800 dark:bg-[#11161F]">
          <span className="text-slate-500 dark:text-slate-400">Probe x: </span>
          <span className="font-semibold text-amber-700 dark:text-amber-300">
            {probeX.toFixed(2)}
          </span>
        </div>
        <div className="rounded border border-slate-200 bg-slate-50 px-3 py-2 font-mono tabular-nums dark:border-slate-800 dark:bg-[#11161F]">
          <span className="text-slate-500 dark:text-slate-400">f(x): </span>
          <span className="font-semibold text-blue-700 dark:text-blue-300">
            {probeEval.fx !== null ? probeEval.fx.toFixed(4) : 'Undefined / Clipped'}
          </span>
        </div>
        <div className="rounded border border-slate-200 bg-slate-50 px-3 py-2 font-mono tabular-nums dark:border-slate-800 dark:bg-[#11161F]">
          <span className="text-slate-500 dark:text-slate-400">f&apos;(x): </span>
          <span className="font-semibold text-violet-700 dark:text-violet-300">
            {probeEval.dfx !== null ? probeEval.dfx.toFixed(4) : 'Undefined / Clipped'}
          </span>
          {series.undefinedCount > 0 && (
            <span className="ml-2 text-[10px] text-slate-500 dark:text-slate-400">
              ({series.undefinedCount} domain-clipped pts)
            </span>
          )}
        </div>
      </div>
    </section>
  );
}
