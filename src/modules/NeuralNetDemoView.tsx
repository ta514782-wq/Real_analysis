import { RotateCcw } from 'lucide-react';
import { useMemo, useState } from 'react';
import { MathTex } from '../components/MathTex';
import { MetricCard } from '../components/MetricCard';
import { PlotlyChart } from '../components/PlotlyChart';
import { useTheme } from '../core/themeContext';
import {
  type HiddenActivation,
  NEURAL_DATASET_PRESETS,
  computeBackpropGradients,
  createDeterministicInitialParams,
  forwardSample,
  trainNeuralNetDemo,
  verifyBackpropWithFiniteDifference,
} from '../core/neuralNetDemo';

export function NeuralNetDemoView() {
  const { theme } = useTheme();
  const isDark = theme === 'dark';
  const [presetId, setPresetId] = useState(NEURAL_DATASET_PRESETS[0].id);
  const [hiddenUnits, setHiddenUnits] = useState(3);
  const [activation, setActivation] = useState<HiddenActivation>('tanh');
  const [learningRate, setLearningRate] = useState(0.08);
  const [epochs, setEpochs] = useState(200);
  const [seed, setSeed] = useState(17);
  const [inspectSampleIdx, setInspectSampleIdx] = useState(0);

  const activePreset = useMemo(
    () => NEURAL_DATASET_PRESETS.find((p) => p.id === presetId) ?? NEURAL_DATASET_PRESETS[0],
    [presetId]
  );

  const initialParams = useMemo(
    () => createDeterministicInitialParams(seed, hiddenUnits, activation),
    [seed, hiddenUnits, activation]
  );
  const gradCheck = useMemo(
    () => verifyBackpropWithFiniteDifference(initialParams, activePreset.samples),
    [initialParams, activePreset]
  );

  const sampleTrace = useMemo(() => {
    const sample = activePreset.samples[inspectSampleIdx] ?? activePreset.samples[0];
    return forwardSample(initialParams, sample);
  }, [initialParams, activePreset, inspectSampleIdx]);

  const initialGrads = useMemo(
    () => computeBackpropGradients(initialParams, activePreset.samples),
    [initialParams, activePreset]
  );

  const runs = useMemo(() => {
    const opts = { hiddenUnits, activation, valData: activePreset.valSamples };
    const gd = trainNeuralNetDemo('gd', learningRate, epochs, seed, activePreset.samples, opts);
    const momentum = trainNeuralNetDemo(
      'momentum',
      learningRate,
      epochs,
      seed,
      activePreset.samples,
      opts
    );
    const adam = trainNeuralNetDemo('adam', learningRate, epochs, seed, activePreset.samples, opts);
    return { gd, momentum, adam };
  }, [learningRate, epochs, seed, activePreset, hiddenUnits, activation]);

  const curveGrid = useMemo(() => {
    const minX = Math.min(...activePreset.samples.map((s) => s.x)) - 0.2;
    const maxX = Math.max(...activePreset.samples.map((s) => s.x)) + 0.2;
    const xs: number[] = [];
    for (let i = 0; i <= 80; i++) {
      xs.push(minX + (i / 80) * (maxX - minX));
    }
    const evalCurve = (params: typeof runs.adam.finalParams) =>
      xs.map((x) => forwardSample(params, { x, y: 0 }).yHat);
    return {
      xs,
      gdY: evalCurve(runs.gd.finalParams),
      momY: evalCurve(runs.momentum.finalParams),
      adamY: evalCurve(runs.adam.finalParams),
    };
  }, [runs, activePreset]);

  return (
    <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
      {/* Left Configuration & Chain Rule Equations */}
      <div className="space-y-5 xl:col-span-4">
        <div className="rounded-lg border border-slate-200 bg-white p-5 space-y-4 dark:border-slate-800 dark:bg-[#151B26]">
          <div className="flex items-start justify-between gap-2">
            <h2 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
              Educational Backpropagation &amp; Neural Net Demo
            </h2>
            <button
              type="button"
              onClick={() => {
                setPresetId(NEURAL_DATASET_PRESETS[0].id);
                setHiddenUnits(3);
                setActivation('tanh');
                setLearningRate(0.08);
                setEpochs(200);
                setSeed(17);
                setInspectSampleIdx(0);
              }}
              className="inline-flex min-h-[34px] shrink-0 items-center gap-1 rounded border border-slate-300 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-700 hover:border-slate-400 dark:border-slate-700 dark:bg-[#11161F] dark:text-slate-300 dark:hover:border-slate-600"
            >
              <RotateCcw className="h-3 w-3" />
              Reset
            </button>
          </div>
          <p className="text-xs leading-relaxed text-slate-600 dark:text-slate-400">
            Configurable <span className="font-mono">1 → {hiddenUnits} ({activation}) → 1</span> MLP trained from identical weights across Batch GD, Momentum, and Adam, with finite-difference gradient verification.
          </p>

          <div className="space-y-3">
            <div>
              <label htmlFor="nn-dataset" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                Dataset &amp; Split
              </label>
              <select
                id="nn-dataset"
                value={presetId}
                onChange={(e) => {
                  setPresetId(e.target.value);
                  setInspectSampleIdx(0);
                }}
                className="mt-1 w-full rounded border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-[#0D1117] dark:text-slate-100"
              >
                {NEURAL_DATASET_PRESETS.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))}
              </select>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <div className="flex justify-between text-xs">
                  <label htmlFor="nn-units" className="text-slate-700 dark:text-slate-300">
                    Hidden Units H
                  </label>
                  <span className="font-mono text-blue-700 dark:text-blue-300">{hiddenUnits}</span>
                </div>
                <input
                  id="nn-units"
                  type="range"
                  min={2}
                  max={10}
                  step={1}
                  value={hiddenUnits}
                  onChange={(e) => setHiddenUnits(Number(e.target.value))}
                  className="mt-1.5 w-full accent-blue-600 dark:accent-blue-500"
                />
              </div>
              <div>
                <label htmlFor="nn-act" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Activation σ(z)
                </label>
                <select
                  id="nn-act"
                  value={activation}
                  onChange={(e) => setActivation(e.target.value as HiddenActivation)}
                  className="mt-1 w-full rounded border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-[#0D1117] dark:text-slate-100"
                >
                  <option value="tanh">tanh</option>
                  <option value="relu">ReLU</option>
                  <option value="sigmoid">sigmoid</option>
                </select>
              </div>
            </div>

            <div>
              <div className="flex justify-between text-xs">
                <label htmlFor="nn-lr" className="text-slate-700 dark:text-slate-300">
                  Learning Rate α
                </label>
                <span className="font-mono text-blue-700 dark:text-blue-300">{learningRate.toFixed(3)}</span>
              </div>
              <input
                id="nn-lr"
                type="range"
                min={0.005}
                max={0.25}
                step={0.005}
                value={learningRate}
                onChange={(e) => setLearningRate(Number(e.target.value))}
                className="mt-1.5 w-full accent-blue-600 dark:accent-blue-500"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs">
                <label htmlFor="nn-epochs" className="text-slate-700 dark:text-slate-300">
                  Epochs
                </label>
                <span className="font-mono text-blue-700 dark:text-blue-300">{epochs}</span>
              </div>
              <input
                id="nn-epochs"
                type="range"
                min={20}
                max={500}
                step={20}
                value={epochs}
                onChange={(e) => setEpochs(Number(e.target.value))}
                className="mt-1.5 w-full accent-blue-600 dark:accent-blue-500"
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label htmlFor="nn-seed" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Weight Init Seed
                </label>
                <input
                  id="nn-seed"
                  type="number"
                  value={seed}
                  onChange={(e) => setSeed(Number(e.target.value) || 0)}
                  className="mt-1 w-full rounded border border-slate-300 bg-white px-3 py-1.5 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-[#0D1117] dark:text-slate-100"
                />
              </div>
              <div>
                <label htmlFor="nn-sample" className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Inspect Sample i
                </label>
                <select
                  id="nn-sample"
                  value={inspectSampleIdx}
                  onChange={(e) => setInspectSampleIdx(Number(e.target.value))}
                  className="mt-1 w-full rounded border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-[#0D1117] dark:text-slate-100"
                >
                  {activePreset.samples.map((s, idx) => (
                    <option key={idx} value={idx}>
                      #{idx + 1}: x={s.x}, y={s.y}
                    </option>
                  ))}
                </select>
              </div>
            </div>
          </div>
        </div>

        <div className="rounded-lg border border-slate-200 bg-white p-5 space-y-2.5 text-xs leading-relaxed text-slate-700 dark:border-slate-800 dark:bg-[#151B26] dark:text-slate-300">
          <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
            Multivariable Chain Rule (Backpropagation)
          </h3>
          <div className="rounded border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-[#11161F]">
            <MathTex block tex="z_k^{[1]} = w_k^{[1]} x + b_k^{[1]},\quad a_k^{[1]} = \tanh(z_k^{[1]}),\quad \hat{y} = \sum_{k=1}^3 w_k^{[2]} a_k^{[1]} + b^{[2]}" />
            <MathTex block tex="\delta^{[2]} = \frac{\partial L}{\partial \hat{y}} = \frac{2}{N}(\hat{y} - y),\quad \delta_k^{[1]} = \delta^{[2]} w_k^{[2]} \bigl(1 - (a_k^{[1]})^2\bigr)" />
            <MathTex block tex="\frac{\partial L}{\partial w_k^{[1]}} = \delta_k^{[1]} x,\qquad \frac{\partial L}{\partial w_k^{[2]}} = \delta^{[2]} a_k^{[1]}" />
          </div>
          <p className="text-slate-600 dark:text-slate-400">
            <span className="font-semibold text-amber-700 dark:text-amber-300">Educational Scope &amp; Limitations:</span> Non-convexity in neural weights produces local minima and plateaus; on this fixed 8-point synthetic set, training MSE measures optimization fit only, not held-out generalization.
          </p>
        </div>
      </div>

      {/* Right Stage */}
      <div className="space-y-5 xl:col-span-8">
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <MetricCard
            label="Finite-Diff Grad Check"
            value={gradCheck.maxAbsError.toExponential(2)}
            detail="Max |∇_backprop - ∇_central|"
            tone={gradCheck.maxAbsError < 1e-6 ? 'teal' : 'amber'}
          />
          <MetricCard
            label="Final Batch GD MSE"
            value={runs.gd.finalMse.toExponential(3)}
            detail={`||∇L|| = ${runs.gd.finalGradNorm.toExponential(2)}`}
            tone="blue"
          />
          <MetricCard
            label="Final Momentum MSE"
            value={runs.momentum.finalMse.toExponential(3)}
            detail={`||∇L|| = ${runs.momentum.finalGradNorm.toExponential(2)}`}
            tone="amber"
          />
          <MetricCard
            label="Final Adam MSE"
            value={runs.adam.finalMse.toExponential(3)}
            detail={
              runs.adam.finalValMse !== undefined
                ? `Val MSE = ${runs.adam.finalValMse.toExponential(2)}`
                : `||∇L|| = ${runs.adam.finalGradNorm.toExponential(2)}`
            }
            tone="teal"
          />
        </div>

        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          <PlotlyChart
            data={[
              {
                x: runs.gd.history.map((h) => h.epoch),
                y: runs.gd.history.map((h) => Math.max(h.mse, 1e-12)),
                type: 'scatter',
                mode: 'lines',
                name: 'Batch GD',
                line: { color: '#2563EB', width: 2 },
              },
              {
                x: runs.momentum.history.map((h) => h.epoch),
                y: runs.momentum.history.map((h) => Math.max(h.mse, 1e-12)),
                type: 'scatter',
                mode: 'lines',
                name: 'Momentum',
                line: { color: '#D97706', width: 2 },
              },
              {
                x: runs.adam.history.map((h) => h.epoch),
                y: runs.adam.history.map((h) => Math.max(h.mse, 1e-12)),
                type: 'scatter',
                mode: 'lines',
                name: 'Adam',
                line: { color: '#0D9488', width: 2.5 },
              },
            ]}
            layout={{
              title: {
                text: 'Neural Net Training Loss L_MSE (Log Scale)',
              },
              xaxis: { title: { text: 'Epoch' } },
              yaxis: { title: { text: 'MSE Loss' }, type: 'log' },
            }}
            height={340}
          />

          <PlotlyChart
            data={[
              {
                x: activePreset.samples.map((s) => s.x),
                y: activePreset.samples.map((s) => s.y),
                type: 'scatter',
                mode: 'markers',
                name: `Train (${activePreset.samples.length} pts)`,
                marker: { size: 8, color: '#E11D48', line: { color: isDark ? '#0D1117' : '#FFFFFF', width: 1.5 } },
              },
              ...(activePreset.valSamples
                ? [
                    {
                      x: activePreset.valSamples.map((s) => s.x),
                      y: activePreset.valSamples.map((s) => s.y),
                      type: 'scatter' as const,
                      mode: 'markers' as const,
                      name: `Val (${activePreset.valSamples.length} pts)`,
                      marker: { size: 8, color: '#7C3AED', symbol: 'diamond' as const },
                    },
                  ]
                : []),
              {
                x: curveGrid.xs,
                y: curveGrid.gdY,
                type: 'scatter',
                mode: 'lines',
                name: 'GD Fit',
                line: { color: '#2563EB', width: 1.8, dash: 'dot' },
              },
              {
                x: curveGrid.xs,
                y: curveGrid.momY,
                type: 'scatter',
                mode: 'lines',
                name: 'Momentum Fit',
                line: { color: '#D97706', width: 1.8, dash: 'dash' },
              },
              {
                x: curveGrid.xs,
                y: curveGrid.adamY,
                type: 'scatter',
                mode: 'lines',
                name: 'Adam Fit',
                line: { color: '#0D9488', width: 2.3 },
              },
            ]}
            layout={{
              title: {
                text: `Learned 1→${hiddenUnits}(${activation})→1 Approximations`,
              },
              xaxis: { title: { text: 'x' } },
              yaxis: { title: { text: 'y' } },
            }}
            height={340}
          />
        </div>

        {/* Step-by-Step Epoch 0 Forward & Backprop Inspection */}
        <div className="rounded-lg border border-slate-200 bg-white dark:border-slate-800 dark:bg-[#151B26]">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-4 py-3 dark:border-slate-800">
            <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              Epoch 0 Forward &amp; Backprop Trace (Sample #{inspectSampleIdx + 1}: x ={' '}
              {sampleTrace.x}, y = {sampleTrace.yTrue})
            </h3>
            <span className="font-mono text-xs text-blue-700 dark:text-blue-300">
              ŷ = {sampleTrace.yHat.toFixed(4)} · Sample Error² = {sampleTrace.sampleLoss.toFixed(4)}
            </span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left font-mono text-xs tabular-nums">
              <thead className="bg-slate-50 text-slate-600 dark:bg-[#11161F] dark:text-slate-400">
                <tr>
                  <th className="px-4 py-2.5 font-medium">Hidden Unit k</th>
                  <th className="px-4 py-2.5 font-medium">w_k^[1], b_k^[1]</th>
                  <th className="px-4 py-2.5 font-medium">z_k^[1]</th>
                  <th className="px-4 py-2.5 font-medium">a_k = {activation}(z_k)</th>
                  <th className="px-4 py-2.5 font-medium">w_k^[2]</th>
                  <th className="px-4 py-2.5 font-medium">Full ∂L/∂w_k^[1]</th>
                  <th className="px-4 py-2.5 font-medium">Full ∂L/∂w_k^[2]</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 text-slate-800 dark:divide-slate-800/80 dark:text-slate-200">
                {Array.from({ length: hiddenUnits }, (_, k) => k).map((k) => (
                  <tr key={k} className="hover:bg-slate-50 dark:hover:bg-slate-800/30">
                    <td className="px-4 py-2 text-blue-700 dark:text-blue-300">Unit {k + 1}</td>
                    <td className="px-4 py-2">
                      ({initialParams.W1[k].toFixed(3)}, {initialParams.b1[k].toFixed(3)})
                    </td>
                    <td className="px-4 py-2">{sampleTrace.z1[k].toFixed(4)}</td>
                    <td className="px-4 py-2">{sampleTrace.a1[k].toFixed(4)}</td>
                    <td className="px-4 py-2">{initialParams.W2[k].toFixed(3)}</td>
                    <td className="px-4 py-2 text-amber-700 dark:text-amber-300">
                      {initialGrads.dW1[k].toExponential(3)}
                    </td>
                    <td className="px-4 py-2 text-teal-700 dark:text-teal-300">
                      {initialGrads.dW2[k].toExponential(3)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
