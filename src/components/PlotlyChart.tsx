import Plotly from 'plotly.js-dist-min';
import { useEffect, useRef, useState } from 'react';
import { useTheme } from '../core/themeContext';

interface PlotlyChartProps {
  data: Plotly.Data[];
  layout?: Partial<Plotly.Layout>;
  config?: Partial<Plotly.Config>;
  className?: string;
  height?: number;
  chartId?: string;
}

function getBaseLayout(isDark: boolean, isCompact: boolean): Partial<Plotly.Layout> {
  return {
    paper_bgcolor: isDark ? '#151B26' : '#FFFFFF',
    plot_bgcolor: isDark ? '#0D1117' : '#F8FAFC',
    font: {
      family: 'IBM Plex Sans, system-ui, sans-serif',
      color: isDark ? '#CBD5E1' : '#1E293B',
      size: isCompact ? 11 : 12,
    },
    margin: isCompact
      ? { t: 40, r: 14, b: 78, l: 44 }
      : { t: 48, r: 22, b: 50, l: 54 },
    xaxis: {
      gridcolor: isDark ? '#212936' : '#E2E8F0',
      zerolinecolor: isDark ? '#334155' : '#94A3B8',
      tickfont: {
        family: 'JetBrains Mono, monospace',
        size: isCompact ? 10 : 11,
        color: isDark ? '#94A3B8' : '#475569',
      },
    },
    yaxis: {
      gridcolor: isDark ? '#212936' : '#E2E8F0',
      zerolinecolor: isDark ? '#334155' : '#94A3B8',
      tickfont: {
        family: 'JetBrains Mono, monospace',
        size: isCompact ? 10 : 11,
        color: isDark ? '#94A3B8' : '#475569',
      },
    },
    legend: {
      bgcolor: isDark ? 'rgba(21, 27, 38, 0.90)' : 'rgba(255, 255, 255, 0.94)',
      bordercolor: isDark ? '#212936' : '#E2E8F0',
      borderwidth: 1,
      font: { size: isCompact ? 10 : 11, color: isDark ? '#CBD5E1' : '#1E293B' },
      ...(isCompact
        ? {
            orientation: 'h' as const,
            x: 0.5,
            xanchor: 'center' as const,
            y: -0.3,
            yanchor: 'top' as const,
          }
        : {}),
    },
  };
}

function adaptColorForTheme(color: unknown, isDark: boolean): string | undefined {
  if (typeof color !== 'string') return undefined;
  const upper = color.toUpperCase();
  if (!isDark && (upper === '#E2E8F0' || upper === '#F8FAFC' || upper === '#CBD5E1')) {
    return '#0F172A';
  }
  if (!isDark && upper === '#F59E0B') {
    return '#B45309';
  }
  if (!isDark && (upper === '#38BDF8' || upper === '#06B6D4')) {
    return '#1D4ED8';
  }
  return color;
}

export function PlotlyChart({
  data,
  layout,
  config,
  className = '',
  height = 420,
  chartId,
}: PlotlyChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const { theme } = useTheme();
  const isDark = theme === 'dark';
  const [isCompact, setIsCompact] = useState<boolean>(() =>
    typeof window !== 'undefined' ? window.innerWidth < 640 : false
  );

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const widthNow = el.clientWidth || (typeof window !== 'undefined' ? window.innerWidth : 1024);
    const compactNow = widthNow < 640;
    if (compactNow !== isCompact) {
      setIsCompact(compactNow);
    }

    const base = getBaseLayout(isDark, compactNow);
    const hasTitle = Boolean(layout?.title);
    const titleObj =
      typeof layout?.title === 'object' && layout.title !== null
        ? {
            ...layout.title,
            x: 0.01,
            xanchor: 'left' as const,
            font: {
              ...(layout.title.font ?? {}),
              size: compactNow ? 12 : (layout.title.font?.size ?? 13),
              color:
                adaptColorForTheme(layout.title.font?.color, isDark) ??
                (isDark ? '#E2E8F0' : '#0F172A'),
            },
          }
        : layout?.title;

    const rawScene = (layout as Record<string, unknown> | undefined)?.scene as
      | Record<string, unknown>
      | undefined;

    const scenePatch = rawScene
      ? {
          scene: {
            ...rawScene,
            bgcolor: isDark ? '#0D1117' : '#F8FAFC',
            xaxis: {
              ...((rawScene.xaxis as Record<string, unknown>) ?? {}),
              gridcolor: isDark ? '#212936' : '#CBD5E1',
              backgroundcolor: isDark ? '#0D1117' : '#F8FAFC',
              color: isDark ? '#CBD5E1' : '#334155',
            },
            yaxis: {
              ...((rawScene.yaxis as Record<string, unknown>) ?? {}),
              gridcolor: isDark ? '#212936' : '#CBD5E1',
              backgroundcolor: isDark ? '#0D1117' : '#F8FAFC',
              color: isDark ? '#CBD5E1' : '#334155',
            },
            zaxis: {
              ...((rawScene.zaxis as Record<string, unknown>) ?? {}),
              gridcolor: isDark ? '#212936' : '#CBD5E1',
              backgroundcolor: isDark ? '#0D1117' : '#F8FAFC',
              color: isDark ? '#CBD5E1' : '#334155',
            },
          },
        }
      : {};

    const showLegend = layout?.showlegend !== false && data.length > 1;
    const defaultTopMargin = hasTitle ? (compactNow ? 44 : 50) : compactNow ? 18 : 34;
    const defaultBottomMargin = compactNow ? (showLegend && !rawScene ? 98 : 44) : 52;

    const mergedLayout: Partial<Plotly.Layout> = {
      ...base,
      ...layout,
      ...(titleObj ? { title: titleObj } : {}),
      xaxis: { ...base.xaxis, ...(layout?.xaxis ?? {}) },
      yaxis: { ...base.yaxis, ...(layout?.yaxis ?? {}) },
      legend: {
        ...base.legend,
        ...(layout?.legend ?? {}),
        ...(compactNow && !rawScene
          ? {
              orientation: 'h' as const,
              x: 0.5,
              xanchor: 'center' as const,
              y: -0.3,
              yanchor: 'top' as const,
            }
          : {}),
      },
      ...(layout?.yaxis2
        ? {
            yaxis2: {
              ...layout.yaxis2,
              tickfont: {
                ...(layout.yaxis2.tickfont ?? {}),
                color:
                  adaptColorForTheme(layout.yaxis2.tickfont?.color, isDark) ??
                  (isDark ? '#F59E0B' : '#B45309'),
              },
            },
          }
        : {}),
      margin: {
        ...base.margin,
        t: layout?.margin?.t ?? defaultTopMargin,
        b: layout?.margin?.b ?? defaultBottomMargin,
        ...(layout?.margin ?? {}),
      },
      ...scenePatch,
      autosize: true,
      height,
    };

    const mergedConfig: Partial<Plotly.Config> = {
      responsive: true,
      displaylogo: false,
      displayModeBar: compactNow ? false : 'hover',
      modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d'],
      ...config,
    };

    Plotly.react(el, data, mergedLayout, mergedConfig);

    const observer = new ResizeObserver((entries) => {
      if (!el) return;
      const w = entries[0]?.contentRect.width ?? el.clientWidth;
      if (w > 0) {
        const nextCompact = w < 640;
        if (nextCompact !== isCompact) {
          setIsCompact(nextCompact);
        }
      }
      Plotly.Plots.resize(el);
    });
    observer.observe(el);

    return () => {
      observer.disconnect();
    };
  }, [data, layout, config, height, isDark, isCompact]);

  useEffect(() => {
    const el = containerRef.current;
    return () => {
      if (el) {
        Plotly.purge(el);
      }
    };
  }, []);

  return (
    <div
      id={chartId}
      ref={containerRef}
      style={{ height }}
      className={`w-full overflow-hidden rounded-lg border border-slate-200 bg-white dark:border-slate-800 dark:bg-[#151B26] ${className}`}
    />
  );
}
