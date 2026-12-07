import { jsPDF } from 'jspdf';
import autoTable from 'jspdf-autotable';
import type { ExpressionAnalysis } from './mathematics';
import type { GradientDescentResult1D, GradientDescentResult2D, OptimizerAlgorithm } from './optimizers';

export interface ReportExperimentSummary {
  name: string;
  expression: string;
  algorithm: string;
  alpha: number;
  seed?: number;
  batchSize?: number;
  totalIterations: number;
  finalLoss: number;
  finalGradNorm: number;
  status: string;
  softwareVersion?: string;
}

export interface OptimizationReportPayload {
  projectName: string;
  authorName: string;
  analysis: ExpressionAnalysis;
  dim: 1 | 2;
  res1D: GradientDescentResult1D | null;
  res2D: GradientDescentResult2D | null;
  x0Input: string;
  y0Input: string;
  alphaInput: string;
  maxIterInput: string;
  tolInput: string;
  algorithm: OptimizerAlgorithm;
  observations: string;
  limitations: string;
  chartImageDataUrl?: string | null;
  savedExperiments?: ReportExperimentSummary[];
  generatedAt?: string;
}

/**
 * Generates CSV text with explicit column headers and consistent units for a 1D or 2D optimization trace.
 */
export function buildIterationHistoryCsv(
  dim: 1 | 2,
  res1D: GradientDescentResult1D | null,
  res2D: GradientDescentResult2D | null
): string {
  if (dim === 1 && res1D) {
    return [
      'iteration_n,x,f_of_x,derivative_df_dx,abs_derivative,step_delta_x,is_subgradient',
      ...res1D.history.map((h) =>
        [
          h.iteration,
          h.x,
          h.fx,
          Number.isFinite(h.grad) ? h.grad : 'Undefined',
          Number.isFinite(h.absGrad) ? h.absGrad : 'Undefined',
          h.stepDelta,
          h.isSubgradient ? 'true' : 'false',
        ].join(',')
      ),
    ].join('\n');
  }

  if (dim === 2 && res2D) {
    return [
      'iteration_n,x,y,f_of_xy,partial_df_dx,partial_df_dy,grad_norm_l2,step_delta_l2',
      ...res2D.history.map((h) =>
        [
          h.iteration,
          h.x,
          h.y,
          h.fxy,
          h.gradX,
          h.gradY,
          h.gradNorm,
          h.stepDelta,
        ].join(',')
      ),
    ].join('\n');
  }

  throw new Error('Cannot build CSV: missing optimization trajectory.');
}

/**
 * Builds the GradAI PDF Mathematical Report document cleanly with sections, assumptions,
 * formulas, sampled iteration tables, optional saved-experiment comparison, and page numbers.
 */
export function buildOptimizationReportPdf(payload: OptimizationReportPayload): jsPDF {
  const {
    projectName,
    authorName,
    analysis,
    dim,
    res1D,
    res2D,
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
    generatedAt = new Date().toISOString().slice(0, 19).replace('T', ' '),
  } = payload;

  const activeResult = res1D ?? res2D;
  if (!activeResult) {
    throw new Error('Cannot build PDF report without an optimization result.');
  }

  const doc = new jsPDF({ orientation: 'portrait', unit: 'mm', format: 'a4' });
  const pageW = doc.internal.pageSize.getWidth();
  const pageH = doc.internal.pageSize.getHeight();

  doc.setFont('helvetica', 'bold');
  doc.setFontSize(16);
  doc.text(projectName || 'GradAI Mathematical Report', 14, 18);

  doc.setFont('helvetica', 'normal');
  doc.setFontSize(9.5);
  doc.setTextColor(90);
  doc.text(`Author: ${authorName}  |  Generated (UTC): ${generatedAt}`, 14, 25);

  doc.setDrawColor(200);
  doc.line(14, 28, pageW - 14, 28);

  doc.setTextColor(20);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(11);
  doc.text('1. Mathematical Formulation, Assumptions & Parameters', 14, 35);

  doc.setFont('helvetica', 'normal');
  doc.setFontSize(9.5);
  const derivLine =
    dim === 1
      ? `f'(x) = ${analysis.dfDxStr}`
      : `grad f(x, y) = [${analysis.dfDxStr}, ${analysis.dfDyStr}]`;
  const updateFormula =
    dim === 1
      ? res1D?.descentMode === 'subgradient'
        ? 'x_{n+1} = x_n - alpha * g_n,  g_n in subdifferential d f(x_n)'
        : "x_{n+1} = x_n - alpha * f'(x_n)"
      : `X_{n+1} = Update_${algorithm.toUpperCase()}(X_n, grad f(X_n), alpha = ${alphaInput})`;
  const initLine =
    dim === 1
      ? `x0 = ${x0Input}, mode = ${res1D?.descentMode ?? 'classical'}`
      : `(x0, y0) = (${x0Input}, ${y0Input}), Optimizer = ${algorithm.toUpperCase()}`;

  const finalGradText =
    dim === 1 && res1D
      ? Number.isFinite(res1D.finalGrad)
        ? Math.abs(res1D.finalGrad).toExponential(4)
        : 'Undefined (corner)'
      : res2D
      ? res2D.finalGradNorm.toExponential(4)
      : 'N/A';

  const solutionLine =
    dim === 1 && res1D
      ? `Final Iterate: x* = ${res1D.finalX.toExponential(6)}, f(x*) = ${res1D.finalFx.toExponential(6)}, |f'(x*)| = ${finalGradText}`
      : res2D
      ? `Final Iterate: (x*, y*) = (${res2D.finalX.toExponential(5)}, ${res2D.finalY.toExponential(5)}), f(X*) = ${res2D.finalFxy.toExponential(6)}, ||grad|| = ${finalGradText}`
      : '';

  const summaryLines = [
    `Objective Function: f = ${analysis.normalized}`,
    `Symbolic Derivative / Gradient: ${derivLine}`,
    `Update Equation: ${updateFormula}`,
    `Assumptions: Real-valued evaluation; local differentiability along iterates (unless subgradient mode).`,
    `Configuration: ${initLine}, alpha = ${alphaInput}, maxIter = ${maxIterInput}, tol = ${tolInput}`,
    `Status: ${activeResult.statusLabel} (${activeResult.totalIterations} iterations)`,
    solutionLine,
  ];
  const wrappedSummary = doc.splitTextToSize(summaryLines.join('\n'), pageW - 28) as string[];
  doc.text(wrappedSummary, 14, 41);

  let yCursor = 41 + wrappedSummary.length * 4.3 + 6;
  if (yCursor + 30 > pageH - 20) {
    doc.addPage();
    yCursor = 18;
  }

  doc.setFont('helvetica', 'bold');
  doc.setFontSize(11);
  doc.text('2. Mathematical Interpretation, Evidence & Limitations', 14, yCursor);
  yCursor += 6;
  doc.setFont('helvetica', 'normal');
  doc.setFontSize(9.5);
  const notesText = `Automated Diagnosis: ${activeResult.explanation}\n\nObservations: ${observations}\n\nLimitations & Proof Caveat: ${limitations} Numerical iterates demonstrate empirical behavior on finite precision hardware and do not constitute an analytic global proof.`;
  const wrappedNotes = doc.splitTextToSize(notesText, pageW - 28) as string[];
  doc.text(wrappedNotes, 14, yCursor);
  yCursor += wrappedNotes.length * 4.3 + 8;

  let sectionIdx = 3;

  if (chartImageDataUrl) {
    if (yCursor + 84 > pageH - 20) {
      doc.addPage();
      yCursor = 18;
    }
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(11);
    doc.text(`${sectionIdx}. Convergence Visualization`, 14, yCursor);
    doc.addImage(chartImageDataUrl, 'PNG', 14, yCursor + 4, pageW - 28, 72);
    yCursor += 84;
    sectionIdx += 1;
  }

  if (yCursor + 24 > pageH - 20) {
    doc.addPage();
    yCursor = 18;
  }
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(11);
  doc.text(`${sectionIdx}. Iteration History (Sampled up to 40 Rows)`, 14, yCursor);
  const tableStartY = yCursor + 4;
  sectionIdx += 1;

  if (dim === 1 && res1D) {
    const hist = res1D.history;
    const sampled = hist.filter(
      (_, i) =>
        i < 15 ||
        i === hist.length - 1 ||
        i % Math.max(1, Math.floor(hist.length / 25)) === 0
    );
    autoTable(doc, {
      startY: tableStartY,
      head: [['n', 'x_n', 'f(x_n)', "f'(x_n) / subgrad", 'Step Delta']],
      body: sampled.slice(0, 40).map((r) => [
        r.iteration,
        r.x.toFixed(6),
        r.fx.toExponential(4),
        Number.isFinite(r.grad)
          ? `${r.grad.toExponential(4)}${r.isSubgradient ? ' (sub)' : ''}`
          : 'Undefined',
        r.stepDelta.toExponential(3),
      ]),
      styles: { fontSize: 8, font: 'courier' },
      headStyles: { fillColor: [15, 23, 42] },
      margin: { bottom: 18 },
    });
  } else if (res2D) {
    const hist = res2D.history;
    const sampled = hist.filter(
      (_, i) =>
        i < 15 ||
        i === hist.length - 1 ||
        i % Math.max(1, Math.floor(hist.length / 25)) === 0
    );
    autoTable(doc, {
      startY: tableStartY,
      head: [['n', 'x_n', 'y_n', 'f(X_n)', '||grad||', 'Step Delta']],
      body: sampled.slice(0, 40).map((r) => [
        r.iteration,
        r.x.toFixed(5),
        r.y.toFixed(5),
        r.fxy.toExponential(4),
        r.gradNorm.toExponential(4),
        r.stepDelta.toExponential(3),
      ]),
      styles: { fontSize: 8, font: 'courier' },
      headStyles: { fillColor: [15, 23, 42] },
      margin: { bottom: 18 },
    });
  }

  if (savedExperiments && savedExperiments.length > 0) {
    const lastTableY =
      (doc as unknown as { lastAutoTable?: { finalY: number } }).lastAutoTable?.finalY ??
      tableStartY + 30;
    let expY = lastTableY + 10;
    if (expY + 26 > pageH - 20) {
      doc.addPage();
      expY = 18;
    }
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(11);
    doc.text(`${sectionIdx}. Saved Experiments Comparison Summary`, 14, expY);
    autoTable(doc, {
      startY: expY + 4,
      head: [['Label', 'f', 'Opt', 'alpha', 'Seed', 'Iters', 'Final Loss', '||grad||', 'Status']],
      body: savedExperiments.slice(0, 20).map((e) => [
        e.name,
        e.expression,
        e.algorithm.toUpperCase(),
        String(e.alpha),
        e.seed !== undefined ? String(e.seed) : '—',
        String(e.totalIterations),
        Number.isFinite(e.finalLoss) ? e.finalLoss.toExponential(2) : 'NaN',
        Number.isFinite(e.finalGradNorm) ? e.finalGradNorm.toExponential(2) : 'NaN',
        e.status,
      ]),
      styles: { fontSize: 7.5, font: 'courier' },
      headStyles: { fillColor: [15, 23, 42] },
      margin: { bottom: 18 },
    });
  }

  // Stamp consistent footer and Page X of Y across all generated pages
  const totalPages = doc.getNumberOfPages();
  for (let p = 1; p <= totalPages; p++) {
    doc.setPage(p);
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(8);
    doc.setTextColor(120);
    doc.text('GradAI Mathematical Optimization & Real Analysis Laboratory', 14, pageH - 10);
    doc.text(`Page ${p} of ${totalPages}`, pageW - 14, pageH - 10, { align: 'right' });
  }

  return doc;
}
