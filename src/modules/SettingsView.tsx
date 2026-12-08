import { Download, Moon, RotateCcw, Sun, Trash2 } from 'lucide-react';
import { useState } from 'react';
import {
  DEFAULT_GRADAI_SETTINGS,
  GradAISettings,
  saveGradAISettings,
} from '../core/appSettings';
import { SavedExperiment, buildExperimentsCsv } from '../core/experimentStorage';
import type { OptimizerAlgorithm } from '../core/optimizers';
import { useTheme } from '../core/themeContext';

interface SettingsViewProps {
  settings: GradAISettings;
  onUpdateSettings: (next: GradAISettings) => void;
  experiments: SavedExperiment[];
  onClearExperiments: () => void;
}

export function SettingsView({
  settings,
  onUpdateSettings,
  experiments,
  onClearExperiments,
}: SettingsViewProps) {
  const { theme, setTheme } = useTheme();
  const [confirmClear, setConfirmClear] = useState(false);
  const [savedToast, setSavedToast] = useState(false);

  const [alphaInput, setAlphaInput] = useState(String(settings.defaultAlpha));
  const [maxIterInput, setMaxIterInput] = useState(String(settings.defaultMaxIterations));
  const [tolInput, setTolInput] = useState(String(settings.defaultTolerance));
  const [algInput, setAlgInput] = useState<OptimizerAlgorithm>(settings.defaultAlgorithm);
  const [formError, setFormError] = useState<string | null>(null);

  function handleSavePreferences() {
    setFormError(null);
    const alpha = Number(alphaInput);
    const maxIter = Number(maxIterInput);
    const tol = Number(tolInput);

    if (!Number.isFinite(alpha) || alpha <= 0 || alpha > 10) {
      setFormError('Default learning rate α must lie in (0, 10].');
      return;
    }
    if (!Number.isInteger(maxIter) || maxIter < 5 || maxIter > 5000) {
      setFormError('Default max iterations must be an integer between 5 and 5000.');
      return;
    }
    if (!Number.isFinite(tol) || tol <= 0 || tol >= 1) {
      setFormError('Default tolerance must lie in (0, 1).');
      return;
    }

    const next: GradAISettings = {
      defaultAlpha: alpha,
      defaultMaxIterations: maxIter,
      defaultTolerance: tol,
      defaultAlgorithm: algInput,
    };
    saveGradAISettings(next);
    onUpdateSettings(next);
    setSavedToast(true);
    window.setTimeout(() => setSavedToast(false), 1800);
  }

  function handleResetDefaults() {
    setAlphaInput(String(DEFAULT_GRADAI_SETTINGS.defaultAlpha));
    setMaxIterInput(String(DEFAULT_GRADAI_SETTINGS.defaultMaxIterations));
    setTolInput(String(DEFAULT_GRADAI_SETTINGS.defaultTolerance));
    setAlgInput(DEFAULT_GRADAI_SETTINGS.defaultAlgorithm);
    saveGradAISettings(DEFAULT_GRADAI_SETTINGS);
    onUpdateSettings(DEFAULT_GRADAI_SETTINGS);
    setFormError(null);
  }

  function handleExportCsv() {
    if (experiments.length === 0) return;
    const csv = buildExperimentsCsv(experiments);
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'gradai_experiments.csv';
    a.click();
    URL.revokeObjectURL(url);
  }

  return (
    <div className="mx-auto max-w-4xl space-y-6">
      <div>
        <h2 className="font-display text-xl font-semibold text-slate-900 dark:text-slate-100">
          Settings &amp; Workspace Preferences
        </h2>
        <p className="mt-1 text-xs text-slate-600 dark:text-slate-400">
          Customize appearance theme, default optimizer parameters, and local browser storage.
        </p>
      </div>

      {/* Theme Appearance Selector */}
      <section className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#151B26]">
        <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
          Interface Theme
        </h3>
        <p className="mt-1 text-xs text-slate-600 dark:text-slate-400">
          Select dark scientific slate or light daylight contrast across all simulators, equations, and Plotly charts.
        </p>
        <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
          <button
            type="button"
            onClick={() => setTheme('dark')}
            className={`flex min-h-[56px] items-center justify-between rounded-md border px-4 py-3 text-left transition-colors ${
              theme === 'dark'
                ? 'border-blue-600 bg-blue-50 text-blue-900 dark:border-blue-500/60 dark:bg-blue-500/15 dark:text-blue-200'
                : 'border-slate-200 bg-slate-50 text-slate-700 dark:border-slate-800 dark:bg-[#11161F] dark:text-slate-300'
            }`}
          >
            <div className="flex items-center gap-3">
              <Moon className="h-4 w-4 text-blue-600 dark:text-blue-400" />
              <div>
                <div className="text-xs font-semibold">Dark Scientific Mode</div>
                <div className="text-[11px] opacity-75">Dark slate surfaces &amp; muted cobalt accents</div>
              </div>
            </div>
            <span className="font-mono text-xs">{theme === 'dark' ? 'Active' : 'Select'}</span>
          </button>

          <button
            type="button"
            onClick={() => setTheme('light')}
            className={`flex min-h-[56px] items-center justify-between rounded-md border px-4 py-3 text-left transition-colors ${
              theme === 'light'
                ? 'border-blue-600 bg-blue-50 text-blue-900 dark:border-blue-500/60 dark:bg-blue-500/15 dark:text-blue-200'
                : 'border-slate-200 bg-slate-50 text-slate-700 dark:border-slate-800 dark:bg-[#11161F] dark:text-slate-300'
            }`}
          >
            <div className="flex items-center gap-3">
              <Sun className="h-4 w-4 text-amber-600 dark:text-amber-400" />
              <div>
                <div className="text-xs font-semibold">Light Academic Mode</div>
                <div className="text-[11px] opacity-75">High-legibility paper &amp; slate contrast</div>
              </div>
            </div>
            <span className="font-mono text-xs">{theme === 'light' ? 'Active' : 'Select'}</span>
          </button>
        </div>
      </section>

      {/* Default Simulator Parameters */}
      <section className="rounded-lg border border-slate-200 bg-white p-5 space-y-4 dark:border-slate-800 dark:bg-[#151B26]">
        <div>
          <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
            Default Simulator Configuration
          </h3>
          <p className="mt-1 text-xs text-slate-600 dark:text-slate-400">
            Applied when launching or resetting Gradient Descent Simulator runs.
          </p>
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div>
            <label htmlFor="st-alpha" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
              Default α
            </label>
            <input
              id="st-alpha"
              type="number"
              step="0.01"
              value={alphaInput}
              onChange={(e) => setAlphaInput(e.target.value)}
              className="mt-1 min-h-[44px] w-full rounded-md border border-slate-300 bg-slate-50 px-3 py-2 font-mono text-sm text-slate-900 dark:border-slate-700 dark:bg-[#0D1117] dark:text-slate-100"
            />
          </div>
          <div>
            <label htmlFor="st-iter" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
              Default Max Iter
            </label>
            <input
              id="st-iter"
              type="number"
              value={maxIterInput}
              onChange={(e) => setMaxIterInput(e.target.value)}
              className="mt-1 min-h-[44px] w-full rounded-md border border-slate-300 bg-slate-50 px-3 py-2 font-mono text-sm text-slate-900 dark:border-slate-700 dark:bg-[#0D1117] dark:text-slate-100"
            />
          </div>
          <div>
            <label htmlFor="st-tol" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
              Default Tolerance ε
            </label>
            <input
              id="st-tol"
              type="text"
              value={tolInput}
              onChange={(e) => setTolInput(e.target.value)}
              className="mt-1 min-h-[44px] w-full rounded-md border border-slate-300 bg-slate-50 px-3 py-2 font-mono text-sm text-slate-900 dark:border-slate-700 dark:bg-[#0D1117] dark:text-slate-100"
            />
          </div>
          <div>
            <label htmlFor="st-alg" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
              Default 2D Optimizer
            </label>
            <select
              id="st-alg"
              value={algInput}
              onChange={(e) => setAlgInput(e.target.value as OptimizerAlgorithm)}
              className="mt-1 min-h-[44px] w-full rounded-md border border-slate-300 bg-slate-50 px-3 py-2 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-[#0D1117] dark:text-slate-100"
            >
              <option value="gd">Batch GD</option>
              <option value="momentum">Momentum</option>
              <option value="rmsprop">RMSProp</option>
              <option value="adam">Adam</option>
            </select>
          </div>
        </div>

        {formError && (
          <div className="rounded-md border border-rose-500/40 bg-rose-50 p-3 text-xs text-rose-800 dark:bg-rose-950/30 dark:text-rose-200">
            {formError}
          </div>
        )}

        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={handleSavePreferences}
            className="min-h-[44px] rounded-md bg-blue-700 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-800 dark:bg-blue-600 dark:hover:bg-blue-500"
          >
            {savedToast ? 'Preferences Saved' : 'Save Preferences'}
          </button>
          <button
            type="button"
            onClick={handleResetDefaults}
            className="inline-flex min-h-[44px] items-center gap-1.5 rounded-md border border-slate-300 bg-slate-50 px-4 py-2 text-xs font-medium text-slate-700 hover:border-slate-400 dark:border-slate-700 dark:bg-[#11161F] dark:text-slate-300"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Reset to Defaults
          </button>
        </div>
      </section>

      {/* Local Browser Data Management */}
      <section className="rounded-lg border border-slate-200 bg-white p-5 space-y-3 dark:border-slate-800 dark:bg-[#151B26]">
        <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
          Local Experiment Storage ({experiments.length} Saved)
        </h3>
        <p className="text-xs text-slate-600 dark:text-slate-400">
          All experiments persist strictly in your browser&apos;s <span className="font-mono">localStorage</span>. Export a backup CSV before clearing history.
        </p>
        <div className="flex flex-wrap items-center gap-3 pt-1">
          <button
            type="button"
            onClick={handleExportCsv}
            disabled={experiments.length === 0}
            className="inline-flex min-h-[44px] items-center gap-1.5 rounded-md border border-slate-300 bg-slate-50 px-4 py-2 text-xs font-medium text-slate-800 hover:border-blue-500/60 disabled:opacity-40 dark:border-slate-700 dark:bg-[#11161F] dark:text-slate-200"
          >
            <Download className="h-3.5 w-3.5" />
            Export Experiments CSV
          </button>

          {!confirmClear ? (
            <button
              type="button"
              onClick={() => setConfirmClear(true)}
              disabled={experiments.length === 0}
              className="inline-flex min-h-[44px] items-center gap-1.5 rounded-md border border-rose-300 bg-rose-50 px-4 py-2 text-xs font-medium text-rose-700 hover:bg-rose-100 disabled:opacity-40 dark:border-rose-500/40 dark:bg-rose-950/30 dark:text-rose-300"
            >
              <Trash2 className="h-3.5 w-3.5" />
              Clear Stored Experiments
            </button>
          ) : (
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => {
                  onClearExperiments();
                  setConfirmClear(false);
                }}
                className="min-h-[44px] rounded-md bg-rose-600 px-4 py-2 text-xs font-semibold text-white hover:bg-rose-500"
              >
                Confirm Delete All ({experiments.length})
              </button>
              <button
                type="button"
                onClick={() => setConfirmClear(false)}
                className="min-h-[44px] rounded-md border border-slate-300 px-3 py-2 text-xs text-slate-700 dark:border-slate-700 dark:text-slate-300"
              >
                Cancel
              </button>
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
