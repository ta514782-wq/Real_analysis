import { Download, Play, Search } from 'lucide-react';
import { useMemo, useState } from 'react';
import { MetricCard } from '../components/MetricCard';
import { sanitizeCsvTextCell } from '../core/experimentStorage';
import { VerificationTestCase, runAllVerificationTests } from '../tests/test_optimizers';

export function VerificationCenterView() {
  const [runCount, setRunCount] = useState(1);
  const [categoryFilter, setCategoryFilter] = useState<string>('All');
  const [statusFilter, setStatusFilter] = useState<'all' | 'pass' | 'fail'>('all');
  const [searchQuery, setSearchQuery] = useState('');

  const testResults = useMemo(() => {
    void runCount;
    return runAllVerificationTests();
  }, [runCount]);

  const categories = useMemo(
    () => ['All', ...Array.from(new Set(testResults.map((t) => t.category)))],
    [testResults]
  );

  const filteredTests = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return testResults.filter((t) => {
      if (categoryFilter !== 'All' && t.category !== categoryFilter) return false;
      if (statusFilter === 'pass' && !t.passed) return false;
      if (statusFilter === 'fail' && t.passed) return false;
      if (q) {
        const hay = `${t.id} ${t.name} ${t.category} ${t.expected} ${t.actualOutput}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [testResults, categoryFilter, statusFilter, searchQuery]);

  const passedCount = testResults.filter((t) => t.passed).length;
  const totalCount = testResults.length;
  const totalMs = testResults.reduce((acc, t) => acc + t.durationMs, 0);

  function exportCsvReport(rows: VerificationTestCase[]) {
    const header = ['Test_ID', 'Category', 'Name', 'Expected', 'Actual_Output', 'Passed', 'Duration_ms'].join(',');
    const body = rows.map((r) =>
      [
        sanitizeCsvTextCell(r.id),
        sanitizeCsvTextCell(r.category),
        sanitizeCsvTextCell(r.name),
        sanitizeCsvTextCell(r.expected),
        sanitizeCsvTextCell(r.actualOutput),
        r.passed ? 'PASS' : 'FAIL',
        r.durationMs.toFixed(3),
      ].join(',')
    );
    const blob = new Blob([[header, ...body].join('\n')], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `gradai_verification_report_run${runCount}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="font-display text-lg font-semibold text-slate-900 dark:text-slate-100">
            Mathematical Verification Center ({totalCount} Live Checks)
          </h2>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Live execution of deterministic verification tests covering convergence, divergence, limits, Cauchy sequence tails, Taylor Lagrange bounds, integrals/ODEs, BigNumber precision, Hessian classification, and ML regression.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => exportCsvReport(filteredTests)}
            className="flex min-h-[40px] items-center gap-2 rounded-md border border-slate-300 bg-white px-3.5 py-2 text-xs font-medium text-slate-800 transition-colors hover:border-cyan-500/60 dark:border-slate-700 dark:bg-[#0F141D] dark:text-slate-200 whitespace-nowrap"
          >
            <Download className="h-3.5 w-3.5" />
            Export CSV Report
          </button>
          <button
            type="button"
            onClick={() => setRunCount((c) => c + 1)}
            className="flex min-h-[40px] items-center gap-2 rounded-md bg-cyan-600 px-4 py-2 text-xs font-semibold text-white transition-colors hover:bg-cyan-500 dark:bg-cyan-500 dark:text-slate-950 dark:hover:bg-cyan-400 whitespace-nowrap"
          >
            <Play className="h-3.5 w-3.5" />
            Re-Run Test Suite
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <MetricCard
          label="Suite Status"
          value={
            passedCount === totalCount
              ? `● ${passedCount}/${totalCount} Passed`
              : `✖ ${passedCount}/${totalCount} Passed`
          }
          tone={passedCount === totalCount ? 'emerald' : 'rose'}
          detail="Live computed results (zero simulated pass flags)"
        />
        <MetricCard
          label="Execution Time"
          value={totalMs.toFixed(1)}
          unit="ms"
          tone="cyan"
          detail={`Live Suite Run #${runCount}`}
        />
        <MetricCard
          label="Covered Subsystems"
          value={String(categories.length - 1)}
          unit="domains"
          detail={categories.filter((c) => c !== 'All').join(' · ')}
        />
      </div>

      {/* Filters & Search */}
      <div className="flex flex-col gap-3 rounded-lg border border-slate-200 bg-white p-4 sm:flex-row sm:items-center sm:justify-between dark:border-slate-800 dark:bg-[#0F141D]">
        <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label="Filter tests by category"
            value={categoryFilter}
            onChange={(e) => setCategoryFilter(e.target.value)}
            className="min-h-[40px] rounded-md border border-slate-300 bg-slate-50 px-3 py-1.5 text-xs text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
          >
            {categories.map((cat) => (
              <option key={cat} value={cat}>
                {cat === 'All' ? `All Categories (${totalCount})` : cat}
              </option>
            ))}
          </select>

          <div className="flex items-center gap-1 rounded-md border border-slate-200 bg-slate-50 p-1 dark:border-slate-800 dark:bg-[#07090E]">
            {(['all', 'pass', 'fail'] as const).map((s) => (
              <button
                key={s}
                type="button"
                onClick={() => setStatusFilter(s)}
                className={`min-h-[32px] rounded px-2.5 py-1 text-xs font-medium capitalize transition-colors ${
                  statusFilter === s
                    ? 'bg-cyan-600 text-white dark:bg-cyan-500/20 dark:text-cyan-300'
                    : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100'
                }`}
              >
                {s}
              </button>
            ))}
          </div>
        </div>

        <div className="relative w-full sm:w-64">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Filter tests by ID or topic..."
            className="min-h-[40px] w-full rounded-md border border-slate-300 bg-slate-50 pl-8 pr-3 text-xs text-slate-900 placeholder:text-slate-400 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
          />
        </div>
      </div>

      <div className="overflow-hidden rounded-lg border border-slate-200 bg-white dark:border-slate-800 dark:bg-[#0F141D]">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-slate-600 dark:bg-[#0B0F17] dark:text-slate-400">
              <tr>
                <th className="px-4 py-3 font-medium">ID</th>
                <th className="px-4 py-3 font-medium">Verification Scenario</th>
                <th className="px-4 py-3 font-medium">Expected Behavior</th>
                <th className="px-4 py-3 font-medium">Actual Computed Output</th>
                <th className="px-4 py-3 font-medium">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 dark:divide-slate-800/80">
              {filteredTests.length === 0 ? (
                <tr>
                  <td colSpan={5} className="px-4 py-8 text-center text-slate-500 dark:text-slate-400">
                    No verification checks match your current filter.
                  </td>
                </tr>
              ) : (
                filteredTests.map((t) => (
                  <tr key={t.id} className="hover:bg-slate-50 dark:hover:bg-slate-800/30">
                    <td className="px-4 py-3 font-mono text-slate-600 dark:text-slate-400 whitespace-nowrap tabular-nums">
                      {t.id}
                    </td>
                    <td className="px-4 py-3">
                      <div className="font-medium text-slate-900 dark:text-slate-100">{t.name}</div>
                      <div className="mt-0.5 text-slate-500 tabular-nums">
                        {t.category} · {t.durationMs.toFixed(1)} ms
                      </div>
                    </td>
                    <td className="px-4 py-3 text-slate-700 dark:text-slate-300">{t.expected}</td>
                    <td className="px-4 py-3 font-mono text-slate-800 dark:text-slate-200 tabular-nums">
                      {t.actualOutput}
                    </td>
                    <td className="px-4 py-3 font-mono whitespace-nowrap">
                      <span className={t.passed ? 'text-emerald-700 dark:text-emerald-400' : 'text-rose-700 dark:text-rose-400'}>
                        {t.passed ? 'PASS' : 'FAIL'}
                      </span>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
