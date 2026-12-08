import { Download, FileText } from 'lucide-react';
import Plotly from 'plotly.js-dist-min';
import { useMemo, useState } from 'react';
import { MathTex } from '../components/MathTex';
import { MetricCard } from '../components/MetricCard';
import { PlotlyChart } from '../components/PlotlyChart';
import { EXPERIMENT_STORAGE_KEY } from '../core/experimentStorage';
import { analyzeExpression } from '../core/mathematics';
import {
  OptimizerAlgorithm,
  runGradientDescent1D,
  runGradientDescent2D,
} from '../core/optimizers';
import {
  ReportExperimentSummary,
  buildIterationHistoryCsv,
  buildOptimizationReportPdf,
} from '../core/reportBuilder';

function readSavedExperimentsForReport(): ReportExperimentSummary[] {
  try {
    const raw = window.localStorage.getItem(EXPERIMENT_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (item): item is ReportExperimentSummary =>
        Boolean(item) &&
        typeof item === 'object' &&
        typeof item.name === 'string' &&
        typeof item.expression === 'string' &&
        typeof item.alpha === 'number'
    );
  } catch {
    return [];
  }
}

export function ReportGeneratorView() {
  const [projectName, setProjectName] = useState(
    'GradAI — MATH 303 Gradient Descent Analysis'
  );
  const [authorName, setAuthorName] = useState('BS Mathematics Student');
  const [exprInput, setExprInput] = useState('x**2');
  const [x0Input, setX0Input] = useState('10');
  const [y0Input, setY0Input] = useState('0');
  const [alphaInput, setAlphaInput] = useState('0.1');
  const [maxIterInput, setMaxIterInput] = useState('150');
  const [tolInput, setTolInput] = useState('1e-6');
  const [algorithm, setAlgorithm] = useState<OptimizerAlgorithm>('gd');
  const [includeSavedExperiments, setIncludeSavedExperiments] = useState(true);
  const [observations, setObservations] = useState(
    'Iterates follow x(n+1) = x(n) - alpha * f\'(x(n)). Convergence depends on smoothness, local curvature, and selecting a step size within the stability bound.'
  );
  const [limitations, setLimitations] = useState(
    'Floating-point IEEE-754 precision limits accuracy near 1e-16. On non-convex objectives, vanishing gradients may indicate a saddle point or local minimum rather than a global optimum.'
  );

  const reportRun = useMemo(() => {
    try {
      const analysis = analyzeExpression(exprInput);
      const x0 = Number(x0Input);
      const y0 = Number(y0Input);
      const alpha = Number(alphaInput);
      const maxIter = Number(maxIterInput);
      const tol = Number(tolInput);

      if (analysis.dimension === 1) {
        const res1D = runGradientDescent1D(exprInput, x0, alpha, maxIter, tol);
        return { analysis, dim: 1 as const, res1D, res2D: null, error: null as string | null };
      }
      const res2D = runGradientDescent2D(
        exprInput,
        x0,
        y0,
        alpha,
        maxIter,
        tol,
        algorithm
      );
      return { analysis, dim: 2 as const, res1D: null, res2D, error: null as string | null };
    } catch (err) {
      return {
        analysis: null,
        dim: 1 as const,
        res1D: null,
        res2D: null,
        error: err instanceof Error ? err.message : 'Invalid report configuration.',
      };
    }
  }, [exprInput, x0Input, y0Input, alphaInput, maxIterInput, tolInput, algorithm]);

  const activeResult = reportRun.res1D ?? reportRun.res2D;

  const previewChartSpec = useMemo((): {
    data: Plotly.Data[];
    layout: Partial<Plotly.Layout>;
  } => {
    if (!activeResult) return { data: [], layout: {} };
    if (reportRun.dim === 1 && reportRun.res1D) {
      return {
        data: [
          {
            x: reportRun.res1D.history.map((h) => h.iteration),
            y: reportRun.res1D.history.map((h) => h.fx),
            type: 'scatter',
            mode: 'lines+markers',
            name: 'f(xₙ)',
            line: { color: '#2563EB', width: 2 },
          },
          {
            x: reportRun.res1D.history.map((h) => h.iteration),
            y: reportRun.res1D.history.map((h) => h.x),
            type: 'scatter',
            mode: 'lines',
            name: 'xₙ',
            yaxis: 'y2',
            line: { color: '#D97706', width: 1.8, dash: 'dot' },
          },
        ],
        layout: {
          title: {
            text: 'Report Convergence Preview: f(xₙ) & xₙ',
          },
          xaxis: { title: { text: 'Iteration n' } },
          yaxis: { title: { text: 'f(xₙ)' } },
          yaxis2: {
            title: { text: 'xₙ' },
            overlaying: 'y',
            side: 'right',
            gridcolor: 'rgba(0,0,0,0)',
          },
        },
      };
    }

    if (reportRun.dim === 2 && reportRun.res2D) {
      return {
        data: [
          {
            x: reportRun.res2D.history.map((h) => h.iteration),
            y: reportRun.res2D.history.map((h) => h.fxy),
            type: 'scatter',
            mode: 'lines+markers',
            name: 'f(xₙ, yₙ)',
            line: { color: '#2563EB', width: 2 },
          },
          {
            x: reportRun.res2D.history.map((h) => h.iteration),
            y: reportRun.res2D.history.map((h) => Math.max(h.gradNorm, 1e-16)),
            type: 'scatter',
            mode: 'lines',
            name: '‖∇f‖',
            yaxis: 'y2',
            line: { color: '#D97706', width: 1.8, dash: 'dot' },
          },
        ],
        layout: {
          title: {
            text: `Report Convergence Preview (${reportRun.res2D.algorithm.toUpperCase()})`,
          },
          xaxis: { title: { text: 'Iteration n' } },
          yaxis: { title: { text: 'f(Xₙ)' } },
          yaxis2: {
            title: { text: '‖∇f‖' },
            overlaying: 'y',
            side: 'right',
            type: 'log',
            gridcolor: 'rgba(0,0,0,0)',
          },
        },
      };
    }

    return { data: [], layout: {} };
  }, [activeResult, reportRun.dim, reportRun.res1D, reportRun.res2D]);

  function handleExportCsv() {
    if (!activeResult) return;
    const csv = buildIterationHistoryCsv(reportRun.dim, reportRun.res1D, reportRun.res2D);
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'gradai_iteration_history.csv';
    a.click();
    URL.revokeObjectURL(url);
  }

  async function handleExportPdf() {
    if (!activeResult || !reportRun.analysis) return;

    let chartImageDataUrl: string | null = null;
    const chartEl = document.getElementById('gradai-report-chart');
    if (chartEl) {
      try {
        chartImageDataUrl = await Plotly.toImage(chartEl, {
          format: 'png',
          width: 900,
          height: 380,
        });
      } catch {
        chartImageDataUrl = null;
      }
    }

    const savedExperiments = includeSavedExperiments ? readSavedExperimentsForReport() : [];
    const doc = buildOptimizationReportPdf({
      projectName,
      authorName,
      analysis: reportRun.analysis,
      dim: reportRun.dim,
      res1D: reportRun.res1D,
      res2D: reportRun.res2D,
      x0Input,
      y0Input,
      alphaInput,
      maxIterInput,
      tolInput,
      algorithm,
      observations,
      limitations,
      chartImageDataUrl,
      savedExperiments,
    });

    doc.save('gradai_mathematical_report.pdf');
  }

  return (
    <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
      {/* Left Report Builder */}
      <div className="space-y-5 xl:col-span-5">
        <div className="rounded-lg border border-slate-200 bg-white p-5 space-y-3 dark:border-slate-800 dark:bg-[#151B26]">
          <h2 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
            Mathematical Report Generator
          </h2>
          <p className="text-xs text-slate-600 dark:text-slate-400">
            Compile a downloadable PDF laboratory report and CSV iteration log containing symbolic derivatives, optimization metrics, interpretation, and limitations.
          </p>

          <div>
            <label htmlFor="rep-proj" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
              Project / Report Title
            </label>
            <input
              id="rep-proj"
              type="text"
              value={projectName}
              onChange={(e) => setProjectName(e.target.value)}
              className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 focus:border-blue-600 focus:outline-none dark:border-slate-700 dark:bg-[#0D1117] dark:text-slate-100"
            />
          </div>

          <div>
            <label htmlFor="rep-author" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
              Author / Course Context
            </label>
            <input
              id="rep-author"
              type="text"
              value={authorName}
              onChange={(e) => setAuthorName(e.target.value)}
              className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 focus:border-blue-600 focus:outline-none dark:border-slate-700 dark:bg-[#0D1117] dark:text-slate-100"
            />
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div className="col-span-2">
              <label htmlFor="rep-expr" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                Objective Function
              </label>
              <input
                id="rep-expr"
                type="text"
                value={exprInput}
                onChange={(e) => setExprInput(e.target.value)}
                className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 font-mono text-xs text-slate-900 focus:border-blue-600 focus:outline-none dark:border-slate-700 dark:bg-[#0D1117] dark:text-slate-100"
              />
            </div>

            <div>
              <label htmlFor="rep-x0" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                Initial x₀
              </label>
              <input
                id="rep-x0"
                type="number"
                step="any"
                value={x0Input}
                onChange={(e) => setX0Input(e.target.value)}
                className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-1.5 font-mono text-xs text-slate-900 focus:border-blue-600 focus:outline-none dark:border-slate-700 dark:bg-[#0D1117] dark:text-slate-100"
              />
            </div>

            {reportRun.dim === 2 && (
              <div>
                <label htmlFor="rep-y0" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Initial y₀
                </label>
                <input
                  id="rep-y0"
                  type="number"
                  step="any"
                  value={y0Input}
                  onChange={(e) => setY0Input(e.target.value)}
                  className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-1.5 font-mono text-xs text-slate-900 focus:border-blue-600 focus:outline-none dark:border-slate-700 dark:bg-[#0D1117] dark:text-slate-100"
                />
              </div>
            )}

            <div>
              <label htmlFor="rep-alpha" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                Learning Rate α
              </label>
              <input
                id="rep-alpha"
                type="number"
                step="0.01"
                value={alphaInput}
                onChange={(e) => setAlphaInput(e.target.value)}
                className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-1.5 font-mono text-xs text-slate-900 focus:border-blue-600 focus:outline-none dark:border-slate-700 dark:bg-[#0D1117] dark:text-slate-100"
              />
            </div>

            <div>
              <label htmlFor="rep-iter" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                Max Iterations
              </label>
              <input
                id="rep-iter"
                type="number"
                value={maxIterInput}
                onChange={(e) => setMaxIterInput(e.target.value)}
                className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-1.5 font-mono text-xs text-slate-900 focus:border-blue-600 focus:outline-none dark:border-slate-700 dark:bg-[#0D1117] dark:text-slate-100"
              />
            </div>

            <div>
              <label htmlFor="rep-tol" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                Tolerance ε
              </label>
              <input
                id="rep-tol"
                type="text"
                value={tolInput}
                onChange={(e) => setTolInput(e.target.value)}
                className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-1.5 font-mono text-xs text-slate-900 focus:border-blue-600 focus:outline-none dark:border-slate-700 dark:bg-[#0D1117] dark:text-slate-100"
              />
            </div>

            {reportRun.dim === 2 && (
              <div>
                <label htmlFor="rep-algo" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Optimizer
                </label>
                <select
                  id="rep-algo"
                  value={algorithm}
                  onChange={(e) => setAlgorithm(e.target.value as OptimizerAlgorithm)}
                  className="mt-1 w-full rounded border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-900 focus:border-blue-600 focus:outline-none dark:border-slate-700 dark:bg-[#0D1117] dark:text-slate-100"
                >
                  <option value="gd">Batch GD</option>
                  <option value="momentum">Momentum</option>
                  <option value="rmsprop">RMSProp</option>
                  <option value="adam">Adam</option>
                </select>
              </div>
            )}
          </div>

          <div>
            <label htmlFor="rep-obs" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
              Mathematical Observations
            </label>
            <textarea
              id="rep-obs"
              rows={3}
              value={observations}
              onChange={(e) => setObservations(e.target.value)}
              className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 focus:border-blue-600 focus:outline-none dark:border-slate-700 dark:bg-[#0D1117] dark:text-slate-100"
            />
          </div>

          <div>
            <label htmlFor="rep-lim" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
              Numerical & Theoretical Limitations
            </label>
            <textarea
              id="rep-lim"
              rows={2}
              value={limitations}
              onChange={(e) => setLimitations(e.target.value)}
              className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 focus:border-blue-600 focus:outline-none dark:border-slate-700 dark:bg-[#0D1117] dark:text-slate-100"
            />
          </div>

          <label className="flex items-center gap-2 rounded border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-700 cursor-pointer dark:border-slate-800 dark:bg-[#11161F] dark:text-slate-300">
            <input
              type="checkbox"
              checked={includeSavedExperiments}
              onChange={(e) => setIncludeSavedExperiments(e.target.checked)}
              className="accent-blue-600"
            />
            <span>Include saved experiments comparison table (from browser storage)</span>
          </label>

          <div className="flex flex-wrap gap-2 pt-2">
            <button
              type="button"
              onClick={handleExportPdf}
              disabled={!activeResult}
              className="flex min-h-[42px] flex-1 items-center justify-center gap-2 rounded-md bg-blue-700 px-4 py-2.5 text-xs font-semibold text-white hover:bg-blue-800 disabled:opacity-40 dark:bg-blue-600 dark:text-white dark:hover:bg-blue-500 whitespace-nowrap"
            >
              <FileText className="h-4 w-4" />
              Download PDF Report
            </button>
            <button
              type="button"
              onClick={handleExportCsv}
              disabled={!activeResult}
              className="flex min-h-[42px] items-center gap-2 rounded-md border border-slate-300 bg-slate-50 px-4 py-2.5 text-xs font-medium text-slate-800 hover:border-blue-500/50 disabled:opacity-40 dark:border-slate-700 dark:bg-[#11161F] dark:text-slate-200 whitespace-nowrap"
            >
              <Download className="h-4 w-4" />
              Export CSV
            </button>
          </div>
        </div>
      </div>

      {/* Right Preview */}
      <div className="space-y-5 xl:col-span-7">
        {reportRun.error && (
          <div className="rounded-lg border border-rose-500/40 bg-rose-50 p-4 text-sm text-rose-800 dark:bg-rose-950/30 dark:text-rose-200">
            <span className="font-mono font-semibold">✖ Error: </span>
            {reportRun.error}
          </div>
        )}

        {activeResult && reportRun.analysis && (
          <>
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <MetricCard
                label="Convergence Status"
                value={activeResult.statusLabel}
                tone={
                  activeResult.status.startsWith('converged')
                    ? 'teal'
                    : activeResult.status === 'diverged'
                    ? 'rose'
                    : 'amber'
                }
              />
              <MetricCard
                label="Iterations Logged"
                value={String(activeResult.totalIterations)}
                detail={`α = ${activeResult.alpha}`}
                tone="blue"
              />
              <MetricCard
                label="Final Objective"
                value={
                  reportRun.dim === 1 && reportRun.res1D
                    ? Number.isFinite(reportRun.res1D.finalFx)
                      ? reportRun.res1D.finalFx.toExponential(3)
                      : 'Non-finite'
                    : reportRun.res2D
                    ? Number.isFinite(reportRun.res2D.finalFxy)
                      ? reportRun.res2D.finalFxy.toExponential(3)
                      : 'Non-finite'
                    : '—'
                }
              />
            </div>

            <div className="rounded-lg border border-slate-200 bg-white p-5 space-y-2 dark:border-slate-800 dark:bg-[#151B26]">
              <div className="text-xs text-slate-600 dark:text-slate-400">Symbolic Expressions Included in Report</div>
              <MathTex
                block
                tex={
                  reportRun.dim === 1
                    ? `f(x) = ${reportRun.analysis.latexF}, \\quad f'(x) = ${reportRun.analysis.dfDxLatex}`
                    : `f(x,y) = ${reportRun.analysis.latexF}, \\quad \\nabla f = \\begin{bmatrix} ${reportRun.analysis.dfDxLatex} \\\\ ${reportRun.analysis.dfDyLatex} \\end{bmatrix}`
                }
              />
            </div>

            <PlotlyChart
              chartId="gradai-report-chart"
              data={previewChartSpec.data}
              layout={previewChartSpec.layout}
              height={360}
            />
          </>
        )}
      </div>
    </div>
  );
}
