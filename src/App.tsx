/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import {
  Activity,
  BarChart3,
  BookOpen,
  Box,
  BrainCircuit,
  Briefcase,
  Calculator,
  CheckSquare,
  ClipboardCheck,
  Compass,
  Download,
  FileText,
  FlaskConical,
  FolderKanban,
  Gauge,
  GitCompare,
  GraduationCap,
  Grid,
  HelpCircle,
  Home,
  LayoutDashboard,
  LineChart,
  Menu,
  Moon,
  Network,
  PanelLeftClose,
  PanelLeftOpen,
  Presentation,
  Search,
  Settings,
  Sigma,
  Sliders,
  Sparkles,
  Sun,
  X,
} from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import { CommandPaletteModal } from './components/CommandPaletteModal';
import { HelpDocsModal } from './components/HelpDocsModal';
import {
  GradAISettings,
  SimulatorHandoffPayload,
  loadGradAISettings,
} from './core/appSettings';
import {
  EXPERIMENT_STORAGE_KEY,
  SavedExperiment,
  loadExperimentsFromIndexedDb,
  parseStoredExperiments,
  saveExperimentsToIndexedDb,
} from './core/experimentStorage';
import {
  ActiveWorkspaceId,
  PRIMARY_DASHBOARD_IDS,
  WORKSPACE_CATALOG,
  WORKSPACE_GROUPS,
  getWorkspaceMeta,
} from './core/navigation';
import { ThemeProvider, useTheme } from './core/themeContext';
import { AnalysisDashboardView } from './modules/AnalysisDashboardView';
import { CasPrecisionLabView } from './modules/CasPrecisionLabView';
import { CdaoPresentationView } from './modules/CdaoPresentationView';
import { CdaoReadinessView } from './modules/CdaoReadinessView';
import { ConvergenceAnalyzerView } from './modules/ConvergenceAnalyzerView';
import { ExperimentManagerView } from './modules/ExperimentManagerView';
import { FunctionExplorerView } from './modules/FunctionExplorerView';
import { GradientDescentSimulatorView } from './modules/GradientDescentSimulatorView';
import { HessianAnalyzerView } from './modules/HessianAnalyzerView';
import { ImpactDashboardView } from './modules/ImpactDashboardView';
import { InteractiveAssessmentView } from './modules/InteractiveAssessmentView';
import { MachineLearningLabView } from './modules/MachineLearningLabView';
import { Multivariable3DLabView } from './modules/Multivariable3DLabView';
import { NeuralNetDemoView } from './modules/NeuralNetDemoView';
import { NumericalDiffLabView } from './modules/NumericalDiffLabView';
import { OptimizationDashboardView } from './modules/OptimizationDashboardView';
import { OverviewDashboardView } from './modules/OverviewDashboardView';
import { ReportGeneratorView } from './modules/ReportGeneratorView';
import { ResearchValidationView } from './modules/ResearchValidationView';
import { SettingsView } from './modules/SettingsView';
import { StageRoadmapView } from './modules/StageRoadmapView';
import { TheoryLaboratoryView } from './modules/TheoryLaboratoryView';
import { VerificationCenterView } from './modules/VerificationCenterView';
import { runAllVerificationTests } from './tests/test_optimizers';

const WORKSPACE_ICONS: Record<ActiveWorkspaceId, typeof Activity> = {
  overview: Home,
  analysis_hub: LayoutDashboard,
  explorer: LineChart,
  numdiff: Sigma,
  cas_lab: Calculator,
  theory_sequences: BookOpen,
  theory_epsdelta: Sliders,
  theory_continuity: Compass,
  theory_taylor: Sparkles,
  theory_proofs: BookOpen,
  assessment: GraduationCap,
  optimization_hub: BarChart3,
  simulator: Activity,
  multivariable3d: Box,
  hessian: Grid,
  convergence: GitCompare,
  ml: BrainCircuit,
  neuralnet: Network,
  experiments: FolderKanban,
  reports: FileText,
  verification: CheckSquare,
  settings: Settings,
  roadmap: Compass,
  research: FlaskConical,
  practical_apps: Briefcase,
  impact: Gauge,
  presentation: Presentation,
  readiness: ClipboardCheck,
};

function readInitialExperiments(): { items: SavedExperiment[]; warning: string | null } {
  try {
    return parseStoredExperiments(window.localStorage.getItem(EXPERIMENT_STORAGE_KEY));
  } catch {
    return { items: [], warning: null };
  }
}

function AppShell() {
  const { theme, toggleTheme } = useTheme();
  const [activeTab, setActiveTab] = useState<ActiveWorkspaceId>('overview');
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [commandPaletteOpen, setCommandPaletteOpen] = useState(false);
  const [helpOpen, setHelpOpen] = useState(false);

  const [settings, setSettings] = useState<GradAISettings>(() => loadGradAISettings());
  const [initialExpLoad] = useState(() => readInitialExperiments());
  const [experiments, setExperiments] = useState<SavedExperiment[]>(initialExpLoad.items);
  const [idbReady, setIdbReady] = useState(false);
  const [storageNotice, setStorageNotice] = useState<string | null>(initialExpLoad.warning);
  const [handoffPayload, setHandoffPayload] = useState<SimulatorHandoffPayload | null>(null);

  useEffect(() => {
    let active = true;
    void loadExperimentsFromIndexedDb().then((idbItems) => {
      if (!active) return;
      if (idbItems && idbItems.length > 0) {
        setExperiments((prev) => {
          if (prev.length === 0) return idbItems;
          const existingIds = new Set(prev.map((item) => item.id));
          const recovered = idbItems.filter((item) => !existingIds.has(item.id));
          return recovered.length > 0 ? [...prev, ...recovered] : prev;
        });
      }
      setIdbReady(true);
    });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    try {
      window.localStorage.setItem(EXPERIMENT_STORAGE_KEY, JSON.stringify(experiments));
    } catch {
      setStorageNotice(
        'Could not persist experiments: browser localStorage quota exceeded or unavailable.'
      );
    }
    if (idbReady) {
      void saveExperimentsToIndexedDb(experiments);
    }
  }, [experiments, idbReady]);

  useEffect(() => {
    const handleKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setCommandPaletteOpen((v) => !v);
      }
    };
    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, []);

  const coreTestsSummary = useMemo(() => {
    const results = runAllVerificationTests();
    const passed = results.filter((r) => r.passed).length;
    return { passed, total: results.length };
  }, []);

  const currentMeta = useMemo(() => getWorkspaceMeta(activeTab), [activeTab]);

  function navigateTo(id: ActiveWorkspaceId) {
    setActiveTab(id);
    setMobileMenuOpen(false);
  }

  function handleReopenExperiment(payload: SimulatorHandoffPayload) {
    setHandoffPayload({ ...payload });
    setActiveTab('simulator');
    setMobileMenuOpen(false);
  }

  function handleSaveExperimentFromSimulator(exp: SavedExperiment) {
    setExperiments((prev) => [exp, ...prev]);
  }

  const isTheoryTab =
    activeTab === 'theory_sequences' ||
    activeTab === 'theory_epsdelta' ||
    activeTab === 'theory_continuity' ||
    activeTab === 'theory_taylor' ||
    activeTab === 'theory_proofs';

  const theoryInitialTopic =
    activeTab === 'theory_epsdelta'
      ? 'epsdelta'
      : activeTab === 'theory_continuity'
      ? 'continuity'
      : activeTab === 'theory_taylor'
      ? 'taylor'
      : activeTab === 'theory_proofs'
      ? 'proofs'
      : 'sequences';

  return (
    <div className="min-h-screen overflow-x-hidden bg-slate-50 text-slate-900 dark:bg-[#07090E] dark:text-slate-100 lg:flex">
      {/* Desktop Collapsible Left Sidebar */}
      <aside
        className={`hidden shrink-0 flex-col border-r border-slate-200 bg-white transition-[width] duration-200 dark:border-slate-800 dark:bg-[#0B0E17] lg:flex ${
          sidebarCollapsed ? 'w-[68px]' : 'w-64'
        }`}
      >
        <div className="flex h-14 items-center justify-between border-b border-slate-200 px-3.5 dark:border-slate-800">
          {!sidebarCollapsed && (
            <button
              type="button"
              onClick={() => navigateTo('overview')}
              className="text-left focus:outline-none"
            >
              <div className="font-display text-base font-bold tracking-tight text-slate-900 dark:text-slate-100">
                GradAI
              </div>
              <div className="font-mono text-[10px] text-slate-500 dark:text-slate-400">
                MATH 303 Laboratory
              </div>
            </button>
          )}
          <button
            type="button"
            onClick={() => setSidebarCollapsed((c) => !c)}
            aria-label={sidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            title={sidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            className={`flex min-h-[36px] min-w-[36px] items-center justify-center rounded-md text-slate-500 hover:bg-slate-100 hover:text-slate-800 dark:text-slate-400 dark:hover:bg-slate-800 dark:hover:text-slate-100 ${
              sidebarCollapsed ? 'mx-auto' : ''
            }`}
          >
            {sidebarCollapsed ? (
              <PanelLeftOpen className="h-4 w-4" />
            ) : (
              <PanelLeftClose className="h-4 w-4" />
            )}
          </button>
        </div>

        <nav className="flex-1 space-y-4 overflow-y-auto p-2.5" aria-label="Laboratory Navigation">
          {/* Primary Dashboards */}
          <div className="space-y-1 border-b border-slate-200 pb-3 dark:border-slate-800">
            {!sidebarCollapsed && (
              <div className="px-2.5 pb-0.5 text-[11px] font-semibold tracking-wide text-cyan-700 dark:text-cyan-400">
                Dashboards
              </div>
            )}
            {PRIMARY_DASHBOARD_IDS.map((dashId) => {
              const item = getWorkspaceMeta(dashId);
              const Icon = WORKSPACE_ICONS[item.id];
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => navigateTo(item.id)}
                  title={sidebarCollapsed ? item.label : undefined}
                  className={`flex min-h-[38px] w-full items-center gap-2.5 rounded-md px-2.5 py-1.5 text-left text-xs font-medium transition-colors whitespace-nowrap ${
                    active
                      ? 'bg-cyan-600 text-white dark:bg-cyan-500/20 dark:text-cyan-300'
                      : 'text-slate-700 hover:bg-slate-100 hover:text-slate-900 dark:text-slate-300 dark:hover:bg-slate-800/50 dark:hover:text-slate-100'
                  } ${sidebarCollapsed ? 'justify-center px-0' : ''}`}
                >
                  <Icon className="h-4 w-4 shrink-0" />
                  {!sidebarCollapsed && <span className="truncate">{item.label}</span>}
                </button>
              );
            })}
          </div>

          {WORKSPACE_GROUPS.filter((g) => g !== 'Overview').map((group) => {
            const items = WORKSPACE_CATALOG.filter(
              (w) => w.group === group && !PRIMARY_DASHBOARD_IDS.includes(w.id)
            );
            if (items.length === 0) return null;
            return (
              <div key={group} className="space-y-1">
                {!sidebarCollapsed && (
                  <div className="px-2.5 pb-0.5 text-[11px] font-semibold tracking-wide text-slate-500 dark:text-slate-500">
                    {group}
                  </div>
                )}
                {items.map((item) => {
                  const Icon = WORKSPACE_ICONS[item.id];
                  const active = activeTab === item.id;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      onClick={() => navigateTo(item.id)}
                      title={sidebarCollapsed ? item.label : undefined}
                      className={`flex min-h-[38px] w-full items-center gap-2.5 rounded-md px-2.5 py-1.5 text-left text-xs font-medium transition-colors whitespace-nowrap ${
                        active
                          ? 'bg-cyan-50 text-cyan-800 dark:bg-cyan-500/15 dark:text-cyan-300'
                          : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900 dark:text-slate-400 dark:hover:bg-slate-800/50 dark:hover:text-slate-100'
                      } ${sidebarCollapsed ? 'justify-center px-0' : ''}`}
                    >
                      <Icon className="h-4 w-4 shrink-0" />
                      {!sidebarCollapsed && <span className="truncate">{item.label}</span>}
                    </button>
                  );
                })}
              </div>
            );
          })}
        </nav>

        <div className="border-t border-slate-200 p-3 text-xs text-slate-500 dark:border-slate-800">
          {!sidebarCollapsed ? (
            <div className="space-y-2">
              <div className="flex items-center justify-between font-mono text-[11px]">
                <span>Tests</span>
                <button
                  type="button"
                  onClick={() => navigateTo('verification')}
                  className={
                    coreTestsSummary.passed === coreTestsSummary.total
                      ? 'text-emerald-700 hover:underline dark:text-emerald-400'
                      : 'text-rose-700 hover:underline dark:text-rose-400'
                  }
                >
                  {coreTestsSummary.passed}/{coreTestsSummary.total} Passing
                </button>
              </div>
              <a
                href="/gradai-repository.zip"
                download="gradai-repository.zip"
                className="inline-flex items-center gap-1.5 font-mono text-[11px] text-cyan-700 hover:underline dark:text-cyan-400"
              >
                <Download className="h-3.5 w-3.5" />
                Download Source (.zip)
              </a>
            </div>
          ) : (
            <a
              href="/gradai-repository.zip"
              download="gradai-repository.zip"
              aria-label="Download Source Archive"
              title="Download Source Archive"
              className="mx-auto flex h-9 w-9 items-center justify-center rounded-md text-cyan-700 hover:bg-slate-100 dark:text-cyan-400 dark:hover:bg-slate-800"
            >
              <Download className="h-4 w-4" />
            </a>
          )}
        </div>
      </aside>

      {/* Main Workspace Column */}
      <div className="flex min-w-0 flex-1 flex-col">
        {/* Compact Sticky Top Bar (< 15% Android mobile cap: h-14 = 56px) */}
        <header className="sticky top-0 z-30 flex h-14 items-center justify-between gap-3 border-b border-slate-200 bg-white/95 px-3 backdrop-blur-xs sm:px-6 dark:border-slate-800 dark:bg-[#0B0E17]/95">
          <div className="flex min-w-0 items-center gap-2.5">
            <button
              type="button"
              onClick={() => setMobileMenuOpen((v) => !v)}
              aria-label="Toggle navigation menu"
              className="flex min-h-[40px] min-w-[40px] items-center justify-center rounded-md border border-slate-200 text-slate-700 hover:bg-slate-100 dark:border-slate-800 dark:text-slate-300 dark:hover:bg-slate-800 lg:hidden"
            >
              {mobileMenuOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
            </button>
            <div className="flex min-w-0 items-center gap-1.5 text-sm">
              <span className="hidden font-medium text-slate-500 sm:inline dark:text-slate-400">
                {currentMeta.group}
              </span>
              <span className="hidden text-slate-400 sm:inline" aria-hidden="true">
                /
              </span>
              <h1 className="truncate font-display text-sm font-semibold text-slate-900 sm:text-base dark:text-slate-100">
                {currentMeta.label}
              </h1>
            </div>
          </div>

          <div className="flex shrink-0 items-center gap-2">
            <button
              type="button"
              onClick={() => setCommandPaletteOpen(true)}
              aria-label="Search workspaces"
              className="flex min-h-[38px] items-center gap-2 rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs text-slate-600 transition-colors hover:border-cyan-500/60 hover:text-slate-900 dark:border-slate-800 dark:bg-[#07090E] dark:text-slate-300 dark:hover:text-slate-100 whitespace-nowrap"
            >
              <Search className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">Search</span>
              <kbd className="hidden rounded border border-slate-300 px-1 font-mono text-[10px] text-slate-500 md:inline dark:border-slate-700">
                ⌘K
              </kbd>
            </button>

            <button
              type="button"
              onClick={toggleTheme}
              aria-label={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
              title={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
              className="flex min-h-[38px] items-center gap-1.5 rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-medium text-slate-700 transition-colors hover:border-cyan-500/60 dark:border-slate-800 dark:bg-[#07090E] dark:text-slate-200 whitespace-nowrap"
            >
              {theme === 'dark' ? (
                <>
                  <Sun className="h-3.5 w-3.5 text-amber-400" />
                  <span className="hidden sm:inline">Light</span>
                </>
              ) : (
                <>
                  <Moon className="h-3.5 w-3.5 text-cyan-700" />
                  <span className="hidden sm:inline">Dark</span>
                </>
              )}
            </button>

            <button
              type="button"
              onClick={() => setHelpOpen(true)}
              aria-label="Open documentation and syntax help"
              title="Syntax & Documentation"
              className="flex min-h-[38px] min-w-[38px] items-center justify-center rounded-md border border-slate-200 bg-slate-50 text-slate-700 transition-colors hover:border-cyan-500/60 dark:border-slate-800 dark:bg-[#07090E] dark:text-slate-200"
            >
              <HelpCircle className="h-4 w-4" />
            </button>
          </div>
        </header>

        {/* Mobile Drawer Navigation */}
        {mobileMenuOpen && (
          <nav
            className="max-h-[75vh] overflow-y-auto border-b border-slate-200 bg-white p-4 lg:hidden dark:border-slate-800 dark:bg-[#0B0E17]"
            aria-label="Mobile Laboratory Navigation"
          >
            <div className="space-y-4">
              <div className="space-y-1.5 border-b border-slate-200 pb-3 dark:border-slate-800">
                <div className="px-1 text-xs font-semibold text-cyan-700 dark:text-cyan-400">
                  Dashboards
                </div>
                <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2">
                  {PRIMARY_DASHBOARD_IDS.map((dashId) => {
                    const item = getWorkspaceMeta(dashId);
                    const Icon = WORKSPACE_ICONS[item.id];
                    const active = activeTab === item.id;
                    return (
                      <button
                        key={item.id}
                        type="button"
                        onClick={() => navigateTo(item.id)}
                        className={`flex min-h-[44px] w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left text-xs font-medium transition-colors ${
                          active
                            ? 'bg-cyan-600 text-white dark:bg-cyan-500/20 dark:text-cyan-300'
                            : 'border border-slate-200 bg-slate-50 text-slate-800 dark:border-slate-800 dark:bg-[#0F141D] dark:text-slate-200'
                        }`}
                      >
                        <Icon className="h-4 w-4 shrink-0" />
                        <span className="truncate">{item.label}</span>
                      </button>
                    );
                  })}
                </div>
              </div>

              {WORKSPACE_GROUPS.filter((g) => g !== 'Overview').map((group) => {
                const items = WORKSPACE_CATALOG.filter(
                  (w) => w.group === group && !PRIMARY_DASHBOARD_IDS.includes(w.id)
                );
                if (items.length === 0) return null;
                return (
                  <div key={group} className="space-y-1.5">
                    <div className="px-1 text-xs font-semibold text-slate-500">{group}</div>
                    <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2">
                      {items.map((item) => {
                        const Icon = WORKSPACE_ICONS[item.id];
                        const active = activeTab === item.id;
                        return (
                          <button
                            key={item.id}
                            type="button"
                            onClick={() => navigateTo(item.id)}
                            className={`flex min-h-[44px] w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left text-xs font-medium transition-colors ${
                              active
                                ? 'bg-cyan-50 text-cyan-800 dark:bg-cyan-500/15 dark:text-cyan-300'
                                : 'border border-slate-200 bg-slate-50 text-slate-700 dark:border-slate-800 dark:bg-[#0F141D] dark:text-slate-300'
                            }`}
                          >
                            <Icon className="h-4 w-4 shrink-0" />
                            <span className="truncate">{item.label}</span>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                );
              })}

              <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-200 pt-3 text-xs dark:border-slate-800">
                <button
                  type="button"
                  onClick={() => navigateTo('verification')}
                  className={`inline-flex min-h-[38px] items-center gap-1.5 font-mono text-xs hover:underline ${
                    coreTestsSummary.passed === coreTestsSummary.total
                      ? 'text-emerald-700 dark:text-emerald-400'
                      : 'text-rose-700 dark:text-rose-400'
                  }`}
                >
                  Tests: {coreTestsSummary.passed}/{coreTestsSummary.total} Passing
                </button>
                <a
                  href="/gradai-repository.zip"
                  download="gradai-repository.zip"
                  className="inline-flex min-h-[38px] items-center gap-1.5 font-mono text-xs text-cyan-700 hover:underline dark:text-cyan-400"
                >
                  <Download className="h-3.5 w-3.5" />
                  Download Source (.zip)
                </a>
              </div>
            </div>
          </nav>
        )}

        {/* Active Workspace Canvas */}
        <main className="mx-auto w-full max-w-[1440px] flex-1 p-4 sm:p-6">
          {activeTab === 'overview' && (
            <OverviewDashboardView
              experiments={experiments}
              coreTestsSummary={coreTestsSummary}
              onNavigate={navigateTo}
              onReopenExperiment={handleReopenExperiment}
            />
          )}
          {activeTab === 'analysis_hub' && <AnalysisDashboardView onNavigate={navigateTo} />}
          {activeTab === 'explorer' && <FunctionExplorerView />}
          {activeTab === 'numdiff' && <NumericalDiffLabView />}
          {activeTab === 'cas_lab' && <CasPrecisionLabView />}
          {isTheoryTab && <TheoryLaboratoryView initialTopic={theoryInitialTopic} />}
          {activeTab === 'assessment' && <InteractiveAssessmentView />}
          {activeTab === 'optimization_hub' && (
            <OptimizationDashboardView
              experiments={experiments}
              onNavigate={navigateTo}
              onReopenExperiment={handleReopenExperiment}
            />
          )}
          {activeTab === 'simulator' && (
            <GradientDescentSimulatorView
              defaultSettings={settings}
              handoffPayload={handoffPayload}
              onSaveExperiment={handleSaveExperimentFromSimulator}
            />
          )}
          {activeTab === 'multivariable3d' && <Multivariable3DLabView />}
          {activeTab === 'hessian' && <HessianAnalyzerView />}
          {activeTab === 'convergence' && <ConvergenceAnalyzerView />}
          {activeTab === 'ml' && (
            <MachineLearningLabView
              savedMlRunsCount={experiments.filter((e) => e.category === 'Machine Learning').length}
              onSaveExperiment={handleSaveExperimentFromSimulator}
            />
          )}
          {activeTab === 'neuralnet' && <NeuralNetDemoView />}
          {activeTab === 'experiments' && (
            <ExperimentManagerView
              experiments={experiments}
              onChangeExperiments={setExperiments}
              storageNotice={storageNotice}
              onDismissNotice={() => setStorageNotice(null)}
              onReopenExperiment={handleReopenExperiment}
              onNavigate={navigateTo}
            />
          )}
          {activeTab === 'reports' && <ReportGeneratorView />}
          {activeTab === 'verification' && <VerificationCenterView />}
          {activeTab === 'settings' && (
            <SettingsView
              settings={settings}
              onUpdateSettings={setSettings}
              experiments={experiments}
              onClearExperiments={() => setExperiments([])}
            />
          )}
          {activeTab === 'roadmap' && <StageRoadmapView />}
          {activeTab === 'research' && (
            <ResearchValidationView key="research-tab" initialTab="problem" onNavigate={navigateTo} />
          )}
          {activeTab === 'practical_apps' && (
            <ResearchValidationView key="apps-tab" initialTab="applications" onNavigate={navigateTo} />
          )}
          {activeTab === 'impact' && (
            <ImpactDashboardView
              coreTestsSummary={coreTestsSummary}
              savedExperimentsCount={experiments.length}
              onNavigate={navigateTo}
            />
          )}
          {activeTab === 'presentation' && (
            <CdaoPresentationView
              coreTestsSummary={coreTestsSummary}
              savedExperimentsCount={experiments.length}
              onNavigate={navigateTo}
            />
          )}
          {activeTab === 'readiness' && (
            <CdaoReadinessView
              coreTestsSummary={coreTestsSummary}
              savedExperimentsCount={experiments.length}
              onNavigate={navigateTo}
            />
          )}
        </main>
      </div>

      <CommandPaletteModal
        open={commandPaletteOpen}
        onClose={() => setCommandPaletteOpen(false)}
        onSelectWorkspace={navigateTo}
      />
      <HelpDocsModal open={helpOpen} onClose={() => setHelpOpen(false)} />
    </div>
  );
}

export default function App() {
  return (
    <ThemeProvider>
      <AppShell />
    </ThemeProvider>
  );
}
