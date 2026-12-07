import { ArrowRight, CheckSquare, ExternalLink, Info, Square } from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import { MetricCard } from '../components/MetricCard';
import {
  VERIFIED_LIBRARY_ATTRIBUTIONS,
  buildCdaoReadinessAssessment,
} from '../core/cdaoResearchEngine';
import type { ActiveWorkspaceId } from '../core/navigation';

interface CdaoReadinessViewProps {
  coreTestsSummary: { passed: number; total: number };
  savedExperimentsCount: number;
  onNavigate: (id: ActiveWorkspaceId) => void;
}

const CHECKLIST_STORAGE_KEY = 'gradai_cdao_checklist_v1';

export function CdaoReadinessView({
  coreTestsSummary,
  savedExperimentsCount,
  onNavigate,
}: CdaoReadinessViewProps) {
  const assessment = useMemo(
    () =>
      buildCdaoReadinessAssessment({
        verificationPassed: coreTestsSummary.passed,
        verificationTotal: coreTestsSummary.total,
        savedExperimentsCount,
      }),
    [coreTestsSummary.passed, coreTestsSummary.total, savedExperimentsCount]
  );

  const [manualChecks, setManualChecks] = useState<Record<string, boolean>>(() => {
    try {
      const raw = window.localStorage.getItem(CHECKLIST_STORAGE_KEY);
      if (!raw) return {};
      const parsed = JSON.parse(raw);
      return typeof parsed === 'object' && parsed ? parsed : {};
    } catch {
      return {};
    }
  });

  useEffect(() => {
    try {
      window.localStorage.setItem(CHECKLIST_STORAGE_KEY, JSON.stringify(manualChecks));
    } catch {
      // Ignore storage failures
    }
  }, [manualChecks]);

  const checklistItems = assessment.checklistDefaults.map((item) => {
    const checked = item.requiresExternal ? Boolean(manualChecks[item.id]) : item.autoSatisfied;
    return { ...item, checked };
  });

  const completedChecklistCount = checklistItems.filter((c) => c.checked).length;
  const strongCategoriesCount = assessment.categories.filter(
    (c) => c.selfAssessedStatus === 'Strong Internal Artifact Evidence'
  ).length;

  return (
    <div className="space-y-6">
      {/* Explicit Honest Disclaimer Header */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 sm:p-6 dark:border-slate-800 dark:bg-[#0F141D]">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          <div className="max-w-3xl space-y-2">
            <div className="font-mono text-xs text-cyan-700 dark:text-cyan-400">
              CDAO 2027 Preparation · Evidence Audit &amp; Documentation Transparency
            </div>
            <h2 className="font-display text-xl font-bold tracking-tight text-slate-900 sm:text-2xl dark:text-slate-100">
              CDAO Readiness Self-Assessment &amp; Architecture Inventory
            </h2>
            <p className="text-xs sm:text-sm leading-relaxed text-slate-600 dark:text-slate-400">
              Internal audit mapping GradAI&apos;s live workspace capabilities against the 6 published CASPAM Digital Artifact Olympiad rubric categories (100 total rubric points).
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('presentation')}
            className="inline-flex min-h-[42px] shrink-0 items-center gap-1.5 self-start rounded-lg bg-cyan-600 px-4 py-2 text-xs font-semibold text-white hover:bg-cyan-500 dark:bg-cyan-500 dark:text-slate-950 whitespace-nowrap"
          >
            Open Presentation Mode
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>

        <div className="mt-4 flex items-start gap-2.5 rounded-lg border border-amber-500/40 bg-amber-50 p-3.5 text-xs leading-relaxed text-amber-900 dark:border-amber-500/30 dark:bg-amber-950/20 dark:text-amber-200">
          <Info className="mt-0.5 h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400" />
          <div>
            <span className="font-semibold">Self-Assessment Notice (Not an Official Score): </span>
            Rubric status below reflects internal engineering evidence inside this application and explicitly flags items that still require external peer/faculty validation or live judge evaluation.
          </div>
        </div>
      </section>

      {/* Summary KPI Cards */}
      <section className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        <MetricCard
          label="Published Rubric Categories"
          value={String(assessment.categories.length)}
          unit={`(${assessment.totalPublishedWeightPts} pts)`}
          detail="Official published CDAO criteria weights"
          tone="cyan"
        />
        <MetricCard
          label="Strong Internal Evidence"
          value={`${strongCategoriesCount}/${assessment.categories.length}`}
          detail="Categories fully backed by live app modules"
          tone="emerald"
        />
        <MetricCard
          label="Checklist Progress"
          value={`${completedChecklistCount}/${checklistItems.length}`}
          detail="Includes manual external validation milestones"
        />
      </section>

      {/* 6 Published CDAO Categories Breakdown */}
      <section className="space-y-4">
        <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
          Category-by-Category Self-Assessment (Published CDAO 2027 Criteria)
        </h3>
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          {assessment.categories.map((cat) => {
            const strong = cat.selfAssessedStatus === 'Strong Internal Artifact Evidence';
            return (
              <article
                key={cat.id}
                className="flex flex-col justify-between rounded-xl border border-slate-200 bg-white p-5 space-y-4 dark:border-slate-800 dark:bg-[#0F141D]"
              >
                <div className="space-y-3">
                  <div className="flex items-start justify-between gap-3">
                    <div>
                      <div className="font-mono text-xs text-slate-500 dark:text-slate-400 tabular-nums">
                        Weight: {cat.publishedWeightPts} pts ·{' '}
                        <span className={strong ? 'text-emerald-700 dark:text-emerald-400' : 'text-amber-700 dark:text-amber-300'}>
                          {cat.selfAssessedStatus}
                        </span>
                      </div>
                      <h4 className="mt-1 font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                        {cat.category}
                      </h4>
                    </div>
                  </div>

                  <p className="text-xs leading-relaxed text-slate-600 dark:text-slate-400">
                    <span className="font-semibold text-slate-900 dark:text-slate-100">Required Evidence: </span>
                    {cat.requiredEvidence}
                  </p>

                  <div className="space-y-1.5 text-xs">
                    <div className="font-semibold text-emerald-700 dark:text-emerald-400">
                      Available In-App Evidence
                    </div>
                    <ul className="list-disc space-y-1 pl-4 text-slate-700 dark:text-slate-300">
                      {cat.availableEvidenceInApp.map((ev, idx) => (
                        <li key={idx}>{ev}</li>
                      ))}
                    </ul>
                  </div>

                  <div className="space-y-1.5 text-xs">
                    <div className="font-semibold text-amber-700 dark:text-amber-300">
                      Missing / External Evidence Still Needed
                    </div>
                    <ul className="list-disc space-y-1 pl-4 text-slate-600 dark:text-slate-400">
                      {cat.missingExternalEvidence.map((m, idx) => (
                        <li key={idx}>{m}</li>
                      ))}
                    </ul>
                  </div>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-200 pt-3 text-xs dark:border-slate-800">
                  <span className="text-slate-600 dark:text-slate-400">
                    <strong className="text-slate-800 dark:text-slate-200">Next: </strong>
                    {cat.suggestedNextAction}
                  </span>
                  <button
                    type="button"
                    onClick={() => onNavigate(cat.targetWorkspaceId)}
                    className="inline-flex min-h-[34px] items-center gap-1 font-medium text-cyan-700 hover:underline dark:text-cyan-400 whitespace-nowrap"
                  >
                    Inspect Evidence
                    <ArrowRight className="h-3.5 w-3.5" />
                  </button>
                </div>
              </article>
            );
          })}
        </div>
      </section>

      {/* Interactive Pre-Competition Checklist */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 space-y-3 dark:border-slate-800 dark:bg-[#0F141D]">
        <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
          Interactive Competition Readiness Checklist
        </h3>
        <p className="text-xs text-slate-600 dark:text-slate-400">
          Automated software milestones reflect live engine checks; external pilot &amp; deployment checks can be toggled manually as you complete them.
        </p>
        <div className="divide-y divide-slate-200 dark:divide-slate-800/80">
          {checklistItems.map((item) => {
            const Icon = item.checked ? CheckSquare : Square;
            return (
              <div key={item.id} className="flex items-center justify-between gap-3 py-3 text-xs">
                <button
                  type="button"
                  disabled={!item.requiresExternal}
                  onClick={() =>
                    setManualChecks((prev) => ({ ...prev, [item.id]: !prev[item.id] }))
                  }
                  className="flex min-h-[36px] items-center gap-2.5 text-left disabled:cursor-default"
                >
                  <Icon
                    className={`h-4 w-4 shrink-0 ${
                      item.checked
                        ? 'text-emerald-600 dark:text-emerald-400'
                        : 'text-slate-400 dark:text-slate-600'
                    }`}
                  />
                  <span className="font-medium text-slate-800 dark:text-slate-200">
                    {item.label}
                  </span>
                </button>
                <span className="shrink-0 font-mono text-[11px] text-slate-500">
                  {item.requiresExternal ? 'Manual External' : 'Auto-Verified'}
                </span>
              </div>
            );
          })}
        </div>
      </section>

      {/* Architecture Overview & Verified Library Attributions */}
      <section className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <div className="rounded-xl border border-slate-200 bg-white p-5 space-y-3 lg:col-span-5 dark:border-slate-800 dark:bg-[#0F141D]">
          <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
            Layered System Architecture
          </h3>
          <div className="space-y-2 font-mono text-xs">
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-[#0B0F17]">
              <div className="font-semibold text-cyan-700 dark:text-cyan-400">
                1. Presentation Layer (src/modules/* &amp; App.tsx)
              </div>
              <div className="mt-1 text-[11px] text-slate-600 dark:text-slate-400">
                5 Workspace Groups · Plotly 3D/Contour · Recharts · KaTeX · Light/Dark Tailwind v4
              </div>
            </div>
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-[#0B0F17]">
              <div className="font-semibold text-emerald-700 dark:text-emerald-400">
                2. Numerical &amp; Symbolic Engines (src/core/*)
              </div>
              <div className="mt-1 text-[11px] text-slate-600 dark:text-slate-400">
                mathematics.ts · casPrecisionEngine.ts · optimizers.ts · mlEngine.ts · cdaoResearchEngine.ts
              </div>
            </div>
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-[#0B0F17]">
              <div className="font-semibold text-amber-700 dark:text-amber-300">
                3. Validation, Persistence &amp; QA
              </div>
              <div className="mt-1 text-[11px] text-slate-600 dark:text-slate-400">
                validation.ts AST Guard · localStorage/IndexedDB · reportBuilder.ts PDF/CSV · Vitest + 28 Live Checks
              </div>
            </div>
          </div>
          <a
            href="/gradai-repository.zip"
            download="gradai-repository.zip"
            className="inline-flex min-h-[38px] items-center gap-1.5 text-xs font-medium text-cyan-700 hover:underline dark:text-cyan-400"
          >
            <ExternalLink className="h-3.5 w-3.5" />
            Download Complete Source Bundle (.zip)
          </a>
        </div>

        <div className="overflow-hidden rounded-xl border border-slate-200 bg-white lg:col-span-7 dark:border-slate-800 dark:bg-[#0F141D]">
          <div className="border-b border-slate-200 px-5 py-3.5 dark:border-slate-800">
            <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              Verified Library Attributions &amp; Licenses (from package.json)
            </h3>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs tabular-nums">
              <thead className="bg-slate-50 text-slate-600 dark:bg-[#0B0F17] dark:text-slate-400">
                <tr>
                  <th className="px-4 py-2.5 font-medium">Package</th>
                  <th className="px-4 py-2.5 font-medium">Version</th>
                  <th className="px-4 py-2.5 font-medium">License</th>
                  <th className="px-4 py-2.5 font-medium">Role in GradAI</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 dark:divide-slate-800/80">
                {VERIFIED_LIBRARY_ATTRIBUTIONS.map((lib) => (
                  <tr key={lib.package} className="hover:bg-slate-50 dark:hover:bg-slate-800/30">
                    <td className="px-4 py-2 font-mono font-medium text-slate-900 dark:text-slate-100">
                      {lib.package}
                    </td>
                    <td className="px-4 py-2 font-mono text-slate-500">{lib.version}</td>
                    <td className="px-4 py-2 font-mono text-cyan-700 dark:text-cyan-400">{lib.license}</td>
                    <td className="px-4 py-2 text-slate-600 dark:text-slate-400">{lib.purpose}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>
    </div>
  );
}
