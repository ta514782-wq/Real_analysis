import Plotly from 'plotly.js-dist-min';
import { useEffect, useRef } from 'react';
import { useTheme } from '../core/themeContext';

interface PlotlyChartProps {
  data: Plotly.Data[];
  layout?: Partial<Plotly.Layout>;
  config?: Partial<Plotly.Config>;
  className?: string;
  height?: number;
  chartId?: string;
}

function getBaseLayout(isDark: boolean): Partial<Plotly.Layout> {
  return {
    paper_bgcolor: isDark ? '#0F141D' : '#FFFFFF',
    plot_bgcolor: isDark ? '#0B0F17' : '#F8FAFC',
    font: {
      family: 'IBM Plex Sans, system-ui, sans-serif',
      color: isDark ? '#CBD5E1' : '#1E293B',
      size: 12,
    },
    margin: { t: 40, r: 22, b: 48, l: 54 },
    xaxis: {
      gridcolor: isDark ? '#1E293B' : '#E2E8F0',
      zerolinecolor: isDark ? '#334155' : '#94A3B8',
      tickfont: {
        family: 'JetBrains Mono, monospace',
        size: 11,
        color: isDark ? '#94A3B8' : '#475569',
      },
    },
    yaxis: {
      gridcolor: isDark ? '#1E293B' : '#E2E8F0',
      zerolinecolor: isDark ? '#334155' : '#94A3B8',
      tickfont: {
        family: 'JetBrains Mono, monospace',
        size: 11,
        color: isDark ? '#94A3B8' : '#475569',
      },
    },
    legend: {
      bgcolor: isDark ? 'rgba(15, 20, 29, 0.88)' : 'rgba(255, 255, 255, 0.92)',
      bordercolor: isDark ? '#1E293B' : '#E2E8F0',
      borderwidth: 1,
      font: { size: 11, color: isDark ? '#CBD5E1' : '#1E293B' },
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
  if (!isDark && upper === '#38BDF8') {
    return '#0284C7';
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

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const base = getBaseLayout(isDark);
    const titleObj =
      typeof layout?.title === 'object' && layout.title !== null
        ? {
            ...layout.title,
            font: {
              ...(layout.title.font ?? {}),
              color: adaptColorForTheme(layout.title.font?.color, isDark) ?? (isDark ? '#E2E8F0' : '#0F172A'),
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
            bgcolor: isDark ? '#0B0F17' : '#F8FAFC',
            xaxis: {
              ...((rawScene.xaxis as Record<string, unknown>) ?? {}),
              gridcolor: isDark ? '#1E293B' : '#CBD5E1',
              backgroundcolor: isDark ? '#0B0F17' : '#F8FAFC',
              color: isDark ? '#CBD5E1' : '#334155',
            },
            yaxis: {
              ...((rawScene.yaxis as Record<string, unknown>) ?? {}),
              gridcolor: isDark ? '#1E293B' : '#CBD5E1',
              backgroundcolor: isDark ? '#0B0F17' : '#F8FAFC',
              color: isDark ? '#CBD5E1' : '#334155',
            },
            zaxis: {
              ...((rawScene.zaxis as Record<string, unknown>) ?? {}),
              gridcolor: isDark ? '#1E293B' : '#CBD5E1',
              backgroundcolor: isDark ? '#0B0F17' : '#F8FAFC',
              color: isDark ? '#CBD5E1' : '#334155',
            },
          },
        }
      : {};

    const mergedLayout: Partial<Plotly.Layout> = {
      ...base,
      ...layout,
      ...(titleObj ? { title: titleObj } : {}),
      xaxis: { ...base.xaxis, ...(layout?.xaxis ?? {}) },
      yaxis: { ...base.yaxis, ...(layout?.yaxis ?? {}) },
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
      margin: { ...base.margin, ...(layout?.margin ?? {}) },
      ...scenePatch,
      autosize: true,
      height,
    };

    const mergedConfig: Partial<Plotly.Config> = {
      responsive: true,
      displaylogo: false,
      modeBarButtonsToRemove: ['lasso2d', 'select2d'],
      ...config,
    };

    Plotly.react(el, data, mergedLayout, mergedConfig);

    const observer = new ResizeObserver(() => {
      if (el) {
        Plotly.Plots.resize(el);
      }
    });
    observer.observe(el);

    return () => {
      observer.disconnect();
    };
  }, [data, layout, config, height, isDark]);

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
      className={`w-full overflow-hidden rounded-lg border border-slate-200 bg-white dark:border-slate-800 dark:bg-[#0F141D] ${className}`}
    />
  );
}
