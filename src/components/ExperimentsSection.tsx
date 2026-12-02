import React, { Suspense, lazy, useEffect, useMemo, useRef, useState } from 'react';
import {
  Play,
  Square,
  Database,
  CheckCircle2,
  AlertCircle,
  Download,
  ChevronDown,
  Layers,
  Box,
  Activity,
  History,
} from 'lucide-react';
import {
  ARCHIVE_CATALOG,
  ArchiveCatalogEntry,
  DEFAULT_CONFIG,
  ExperimentConfigState,
  ExperimentPayload,
  RECORDED_PRESETS,
  fetchAndNormalizeArtifact,
  loadRecordedExperimentForConfig,
  resolveRecordedExperimentForConfig,
  validateExperimentConfig,
} from '../data/experimentsCatalog';
import { ExperimentChart2D } from './ExperimentChart2D';

const ExperimentChart3D = lazy(() =>
  import('./ExperimentChart3D').then((m) => ({ default: m.ExperimentChart3D }))
);

type StudioMode = 'config' | 'recorded';
type GraphDimension = '2d' | '3d';
type RunState = 'ready' | 'validating' | 'replaying' | 'completed' | 'stopped' | 'failed';

const ALGORITHM_OPTIONS: { name: ExperimentConfigState['algorithm']; implemented: boolean }[] = [
  { name: 'FedAvg', implemented: true },
  { name: 'FCCL', implemented: true },
  { name: 'FCCL+', implemented: true },
  { name: 'FedHARM', implemented: true },
  { name: 'FedFoA', implemented: true },
];

const DATASET_OPTIONS = [
  { id: 'SyntheticDomainDataset', name: 'SyntheticDomainDataset', available: true },
];

export const ExperimentsSection: React.FC = () => {
  const [mode, setMode] = useState<StudioMode>('config');
  const [graphMode, setGraphMode] = useState<GraphDimension>('2d');
  const [config, setConfig] = useState<ExperimentConfigState>(DEFAULT_CONFIG);
  const [selectedPresetId, setSelectedPresetId] = useState<string>('prototype_instrumented');

  // Replay & loaded experiment state
  const [runState, setRunState] = useState<RunState>('ready');
  const [activeExpId, setActiveExpId] = useState<string | null>(null);
  const [progressMsg, setProgressMsg] = useState<string>(
    'Select a configuration or recorded preset and click Run Experiment to replay verified archive telemetry.'
  );
  const [progressPct, setProgressPct] = useState<number>(0);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [suggestions, setSuggestions] = useState<ArchiveCatalogEntry[]>([]);
  const [experiment, setExperiment] = useState<ExperimentPayload | null>(null);
  const [showProvenance, setShowProvenance] = useState<boolean>(false);

  const replayAbortRef = useRef<boolean>(false);
  const validation = useMemo(() => validateExperimentConfig(config), [config]);

  // Load initial verified recorded artifact on mount (cached statically)
  useEffect(() => {
    let mounted = true;
    loadRecordedExperimentForConfig(DEFAULT_CONFIG, 'prototype_instrumented')
      .then((payload) => {
        if (!mounted) return;
        setExperiment(payload);
        setActiveExpId(payload.experiment_id);
        setRunState('completed');
        setProgressPct(100);
        setProgressMsg(`Loaded verified repository archive (${payload.experiment_name}).`);
      })
      .catch(() => {
        if (!mounted) return;
        setRunState('failed');
        setErrorMsg('Failed to load initial recorded repository artifact.');
      });

    return () => {
      mounted = false;
      replayAbortRef.current = true;
    };
  }, []);

  const replayExperimentRounds = async (payload: ExperimentPayload) => {
    replayAbortRef.current = false;
    setActiveExpId(payload.experiment_id);
    setSuggestions([]);
    const totalRounds = payload.history.length;

    if (totalRounds <= 1) {
      setExperiment(payload);
      setRunState('completed');
      setProgressPct(100);
      setProgressMsg(
        `Loaded ${payload.experiment_name} · Final Accuracy: ${
          payload.final_accuracy !== undefined ? `${(payload.final_accuracy * 100).toFixed(2)}%` : '—'
        }`
      );
      return;
    }

    setRunState('replaying');
    setProgressPct(10);
    setProgressMsg(`Replaying precomputed rounds for ${payload.experiment_name} (${totalRounds} rounds)...`);

    for (let idx = 0; idx < totalRounds; idx++) {
      if (replayAbortRef.current) {
        setRunState('stopped');
        setProgressMsg(`Archive replay paused at round ${idx}/${totalRounds}.`);
        return;
      }

      const currentRoundNum = payload.history[idx]?.round ?? idx + 1;
      const partialHistory = payload.history.slice(0, idx + 1);
      const partialClients = payload.client_history.filter((c) => c.round <= currentRoundNum);
      const isLast = idx === totalRounds - 1;
      const pct = Math.round(((idx + 1) / totalRounds) * 100);

      setExperiment({
        ...payload,
        history: partialHistory,
        client_history: partialClients,
        final_test_metrics: isLast ? payload.final_test_metrics : {},
        final_accuracy: isLast ? payload.final_accuracy : partialHistory[idx]?.val_accuracy,
      });
      setProgressPct(pct);
      const stepAcc =
        partialHistory[idx]?.val_accuracy ?? partialHistory[idx]?.test_accuracy;
      setProgressMsg(
        `Round ${currentRoundNum}/${totalRounds} · Loss: ${partialHistory[idx]?.train_loss?.toFixed(4) ?? '—'}${
          stepAcc !== undefined ? ` · Acc: ${(stepAcc * 100).toFixed(2)}%` : ''
        }`
      );

      if (!isLast) {
        await new Promise((resolve) => setTimeout(resolve, 260));
      }
    }

    setExperiment(payload);
    setRunState('completed');
    setProgressPct(100);
    setProgressMsg(
      `Completed ${payload.experiment_name} · Final Accuracy: ${
        payload.final_accuracy !== undefined ? `${(payload.final_accuracy * 100).toFixed(2)}%` : '—'
      }`
    );
  };

  const handleLoadRecordedPreset = async (presetId: string) => {
    setSelectedPresetId(presetId);
    const preset = RECORDED_PRESETS.find((p) => p.id === presetId);
    if (!preset) return;
    setConfig(preset.defaultConfig);
    setRunState('validating');
    setProgressPct(35);
    setProgressMsg(`Loading repository archive ${preset.file}...`);
    setErrorMsg(null);
    setSuggestions([]);
    try {
      const payload = await loadRecordedExperimentForConfig(preset.defaultConfig, preset.id);
      await replayExperimentRounds(payload);
    } catch (err) {
      setRunState('failed');
      setProgressPct(0);
      setErrorMsg(err instanceof Error ? err.message : 'Failed to load recorded artifact.');
    }
  };

  const handleLoadCatalogEntry = async (entry: ArchiveCatalogEntry) => {
    setConfig(entry.config);
    setErrorMsg(null);
    setSuggestions([]);
    setRunState('validating');
    setProgressPct(35);
    setProgressMsg(`Loading archived record ${entry.id}...`);
    try {
      const payload = await fetchAndNormalizeArtifact(
        entry.file,
        `Loaded archived repository record (${entry.id}).`,
        {
          focusAlgo: entry.focusAlgo,
          focusSeed: entry.focusSeed,
          caseName: entry.caseName,
          regimeKey: entry.regimeKey,
        }
      );
      await replayExperimentRounds(payload);
    } catch (err) {
      setRunState('failed');
      setProgressPct(0);
      setErrorMsg(err instanceof Error ? err.message : 'Failed to load archived record.');
    }
  };

  const handleStopExperiment = () => {
    if (runState !== 'replaying') return;
    replayAbortRef.current = true;
    setRunState('stopped');
    setProgressMsg('Replay stopped by user.');
  };

  const handleRunExperiment = async () => {
    if (runState === 'replaying' || runState === 'validating') {
      return;
    }

    setErrorMsg(null);
    setSuggestions([]);
    setRunState('validating');
    setProgressPct(10);
    setProgressMsg('Matching configuration against repository experiment archives...');

    if (!validation.valid) {
      setRunState('failed');
      setProgressPct(0);
      setErrorMsg(validation.errors[0]);
      return;
    }

    if (mode === 'recorded') {
      await handleLoadRecordedPreset(selectedPresetId);
      return;
    }

    try {
      const resolved = await resolveRecordedExperimentForConfig(config);
      if (!resolved.matched) {
        setExperiment(null);
        setActiveExpId(null);
        setRunState('failed');
        setProgressPct(0);
        setSuggestions(resolved.suggestions);
        setErrorMsg(resolved.reason);
        return;
      }
      await replayExperimentRounds(resolved.payload);
    } catch (err) {
      setExperiment(null);
      setActiveExpId(null);
      setRunState('failed');
      setProgressPct(0);
      setErrorMsg(err instanceof Error ? err.message : 'Failed to replay archived experiment.');
    }
  };

  const exportJson = () => {
    if (!experiment) return;
    const blob = new Blob([JSON.stringify(experiment, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${experiment.experiment_id}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const exportCsv = () => {
    if (!experiment || experiment.history.length === 0) return;
    const keys = Object.keys(experiment.history[0]);
    const rows = [
      keys.join(','),
      ...experiment.history.map((r) =>
        keys.map((k) => String((r as unknown as Record<string, unknown>)[k] ?? '')).join(',')
      ),
    ];
    const blob = new Blob([rows.join('\n')], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${experiment.experiment_id}_rounds.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const cfgAlgo = String(experiment?.config.algorithm ?? config.algorithm);
  const cfgDataset = String(experiment?.config.dataset ?? config.dataset);
  const cfgClients = String(experiment?.config.num_clients ?? '—');
  const cfgRounds = String(experiment?.history.length || experiment?.config.rounds || '—');

  const selectableAlgorithms = ALGORITHM_OPTIONS;
  const runnableDatasets = DATASET_OPTIONS;

  return (
    <section
      id="experiments"
      className="border-t border-[var(--border-hairline)] bg-[var(--bg-band)] py-24 sm:py-28"
    >
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-10">
        {/* Header & Mode Switch */}
        <div className="mb-10 flex flex-col justify-between gap-6 lg:flex-row lg:items-end">
          <div className="max-w-2xl">
            <span className="font-mono text-[11px] uppercase tracking-[0.2em] text-[var(--accent)]">
              Section H · Precomputed Experiment Studio
            </span>
            <h2 className="mt-2 text-3xl font-bold tracking-tight text-[var(--ink-primary)] sm:text-4xl">
              Experiment Analytics &amp; Dual-Dimension Telemetry
            </h2>
            <p className="mt-3 text-sm leading-relaxed text-[var(--ink-secondary)] sm:text-base">
              Replay verified Federated Learning experiments from committed repository JSON archives (<code className="font-mono text-xs text-[var(--accent)]">public/research-experiments/</code>) or browse presets, then explore each experiment in synchronized <strong className="text-[var(--ink-primary)]">2D</strong> and <strong className="text-[var(--ink-primary)]">3D</strong> coordinates.
            </p>
          </div>

          <div className="inline-flex rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-1.5">
            <button
              type="button"
              onClick={() => {
                setMode('config');
                setErrorMsg(null);
              }}
              className={`inline-flex items-center gap-2 rounded-xl px-4 py-2 text-xs font-medium transition ${
                mode === 'config'
                  ? 'border border-[var(--border-accent)] bg-[var(--accent-soft)] text-[var(--accent)]'
                  : 'text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
              }`}
            >
              <Layers className="h-3.5 w-3.5" />
              Archive Replay Mode
            </button>
            <button
              type="button"
              onClick={() => {
                setMode('recorded');
                setErrorMsg(null);
              }}
              className={`inline-flex items-center gap-2 rounded-xl px-4 py-2 text-xs font-medium transition ${
                mode === 'recorded'
                  ? 'border border-[var(--border-accent)] bg-[var(--accent-soft)] text-[var(--accent)]'
                  : 'text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
              }`}
            >
              <Database className="h-3.5 w-3.5" />
              Recorded Archives
            </button>
          </div>
        </div>

        {/* Main Studio Grid */}
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* LEFT CONSOLE: Config + Archive Index + Execute */}
          <div className="surface-card flex flex-col justify-between rounded-3xl p-6 lg:col-span-4">
            <div className="space-y-4">
              {mode === 'config' ? (
                <div className="space-y-2 rounded-2xl border border-[var(--border-hairline)] bg-[#080c0a] p-3.5">
                  <div className="flex items-center justify-between">
                    <span className="font-mono text-[10px] uppercase tracking-wider text-[var(--accent)]">
                      Repository Archive Engine
                    </span>
                    <span className="font-mono text-[10px] text-[var(--accent)]">
                      ● Ready ({ARCHIVE_CATALOG.length} runs)
                    </span>
                  </div>
                  <p className="font-mono text-[11px] leading-relaxed text-[var(--ink-secondary)]">
                    Static local replay powered by committed benchmark, non-IID, and instrumented JSON archives. Zero backend calls required.
                  </p>
                </div>
              ) : (
                <div>
                  <label
                    htmlFor="preset-select"
                    className="block font-mono text-[10px] uppercase tracking-wider text-[var(--accent)]"
                  >
                    Recorded Repository Archive
                  </label>
                  <select
                    id="preset-select"
                    value={selectedPresetId}
                    onChange={(e) => handleLoadRecordedPreset(e.target.value)}
                    className="mt-2 w-full rounded-xl border border-[var(--border-hairline)] bg-[#080c0a] px-3 py-2 text-xs text-[var(--ink-primary)]"
                  >
                    {RECORDED_PRESETS.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.label}
                      </option>
                    ))}
                  </select>
                </div>
              )}

              {/* Step 1: Config Inputs */}
              <div className="grid grid-cols-2 gap-3">
                <div className="col-span-2">
                  <label className="font-mono text-[10px] uppercase text-[var(--ink-muted)]">
                    Dataset ({runnableDatasets.length} catalog entries)
                  </label>
                  <select
                    value={config.dataset}
                    onChange={(e) =>
                      setConfig((c) => ({
                        ...c,
                        dataset: e.target.value as ExperimentConfigState['dataset'],
                      }))
                    }
                    className="mt-1 w-full rounded-xl border border-[var(--border-hairline)] bg-[#080c0a] px-2.5 py-2 text-xs text-[var(--ink-primary)]"
                  >
                    {runnableDatasets.map((ds) => (
                      <option
                        key={ds.id}
                        value={ds.id}
                        disabled={ds.available === false}
                      >
                        {ds.name}
                        {ds.available === false ? ' (NOT DOWNLOADED / LOCKED)' : ''}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="font-mono text-[10px] uppercase text-[var(--ink-muted)]">
                    Algorithm
                  </label>
                  <select
                    value={config.algorithm}
                    onChange={(e) =>
                      setConfig((c) => ({
                        ...c,
                        algorithm: e.target.value as ExperimentConfigState['algorithm'],
                      }))
                    }
                    className="mt-1 w-full rounded-xl border border-[var(--border-hairline)] bg-[#080c0a] px-2.5 py-2 text-xs text-[var(--ink-primary)]"
                  >
                    {selectableAlgorithms.map((a) => (
                      <option key={a.name} value={a.name}>
                        {a.name}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="font-mono text-[10px] uppercase text-[var(--ink-muted)]">
                    Architecture
                  </label>
                  <select
                    value={config.model_name}
                    onChange={(e) =>
                      setConfig((c) => ({
                        ...c,
                        model_name: e.target.value as ExperimentConfigState['model_name'],
                      }))
                    }
                    className="mt-1 w-full rounded-xl border border-[var(--border-hairline)] bg-[#080c0a] px-2.5 py-2 text-xs text-[var(--ink-primary)]"
                  >
                    {['SimpleCNN', 'ResNetMini', 'MobileNetMini', 'EfficientNetMini', 'HeterogeneousMix'].map((m) => (
                      <option key={m} value={m}>
                        {m}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="font-mono text-[10px] uppercase text-[var(--ink-muted)]">
                    Clients ({config.num_clients})
                  </label>
                  <input
                    type="range"
                    min={2}
                    max={12}
                    value={config.num_clients}
                    onChange={(e) =>
                      setConfig((c) => ({ ...c, num_clients: Number(e.target.value) }))
                    }
                    className="mt-2 w-full accent-[var(--accent)]"
                  />
                </div>

                <div>
                  <label className="font-mono text-[10px] uppercase text-[var(--ink-muted)]">
                    Rounds ({config.rounds})
                  </label>
                  <input
                    type="range"
                    min={1}
                    max={25}
                    value={config.rounds}
                    onChange={(e) =>
                      setConfig((c) => ({ ...c, rounds: Number(e.target.value) }))
                    }
                    className="mt-2 w-full accent-[var(--accent)]"
                  />
                </div>

                <div>
                  <label className="font-mono text-[10px] uppercase text-[var(--ink-muted)]">
                    Partition
                  </label>
                  <select
                    value={config.partition}
                    onChange={(e) =>
                      setConfig((c) => ({
                        ...c,
                        partition: e.target.value as ExperimentConfigState['partition'],
                      }))
                    }
                    className="mt-1 w-full rounded-xl border border-[var(--border-hairline)] bg-[#080c0a] px-2.5 py-2 text-xs text-[var(--ink-primary)]"
                  >
                    <option value="dirichlet">Dirichlet (Non-IID)</option>
                    <option value="iid">IID</option>
                    <option value="quantity_skew">Quantity Skew</option>
                  </select>
                </div>

                <div>
                  <label className="font-mono text-[10px] uppercase text-[var(--ink-muted)]">
                    {config.partition === 'dirichlet'
                      ? 'Dirichlet α'
                      : config.partition === 'quantity_skew'
                      ? 'Quantity β'
                      : 'Local Epochs'}
                  </label>
                  {config.partition === 'dirichlet' ? (
                    <input
                      type="number"
                      step="0.1"
                      min="0.1"
                      max="10"
                      value={config.dirichlet_alpha}
                      onChange={(e) =>
                        setConfig((c) => ({ ...c, dirichlet_alpha: Number(e.target.value) }))
                      }
                      className="mt-1 w-full rounded-xl border border-[var(--border-hairline)] bg-[#080c0a] px-2.5 py-1.5 font-mono text-xs text-[var(--ink-primary)]"
                    />
                  ) : config.partition === 'quantity_skew' ? (
                    <input
                      type="number"
                      step="0.1"
                      min="0.1"
                      max="10"
                      value={config.quantity_beta}
                      onChange={(e) =>
                        setConfig((c) => ({ ...c, quantity_beta: Number(e.target.value) }))
                      }
                      className="mt-1 w-full rounded-xl border border-[var(--border-hairline)] bg-[#080c0a] px-2.5 py-1.5 font-mono text-xs text-[var(--ink-primary)]"
                    />
                  ) : (
                    <input
                      type="number"
                      min={1}
                      max={10}
                      value={config.local_epochs}
                      onChange={(e) =>
                        setConfig((c) => ({ ...c, local_epochs: Number(e.target.value) }))
                      }
                      className="mt-1 w-full rounded-xl border border-[var(--border-hairline)] bg-[#080c0a] px-2.5 py-1.5 font-mono text-xs text-[var(--ink-primary)]"
                    />
                  )}
                </div>

                <div>
                  <label className="font-mono text-[10px] uppercase text-[var(--ink-muted)]">
                    Local Epochs
                  </label>
                  <input
                    type="number"
                    min={1}
                    max={10}
                    value={config.local_epochs}
                    onChange={(e) =>
                      setConfig((c) => ({ ...c, local_epochs: Number(e.target.value) }))
                    }
                    className="mt-1 w-full rounded-xl border border-[var(--border-hairline)] bg-[#080c0a] px-2.5 py-1.5 font-mono text-xs text-[var(--ink-primary)]"
                  />
                </div>

                <div>
                  <label className="font-mono text-[10px] uppercase text-[var(--ink-muted)]">
                    Batch Size
                  </label>
                  <select
                    value={config.batch_size}
                    onChange={(e) =>
                      setConfig((c) => ({ ...c, batch_size: Number(e.target.value) }))
                    }
                    className="mt-1 w-full rounded-xl border border-[var(--border-hairline)] bg-[#080c0a] px-2.5 py-2 font-mono text-xs text-[var(--ink-primary)]"
                  >
                    {[16, 32, 64, 128].map((b) => (
                      <option key={b} value={b}>
                        {b}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="font-mono text-[10px] uppercase text-[var(--ink-muted)]">
                    Learning Rate
                  </label>
                  <input
                    type="number"
                    step="0.001"
                    min="0.0001"
                    max="1"
                    value={config.lr}
                    onChange={(e) =>
                      setConfig((c) => ({ ...c, lr: Number(e.target.value) }))
                    }
                    className="mt-1 w-full rounded-xl border border-[var(--border-hairline)] bg-[#080c0a] px-2.5 py-1.5 font-mono text-xs text-[var(--ink-primary)]"
                  />
                </div>

                <div>
                  <label className="font-mono text-[10px] uppercase text-[var(--ink-muted)]">
                    Optimizer
                  </label>
                  <select
                    value={config.optimizer}
                    onChange={(e) =>
                      setConfig((c) => ({ ...c, optimizer: e.target.value as 'SGD' | 'Adam' }))
                    }
                    className="mt-1 w-full rounded-xl border border-[var(--border-hairline)] bg-[#080c0a] px-2.5 py-2 text-xs text-[var(--ink-primary)]"
                  >
                    <option value="SGD">SGD</option>
                    <option value="Adam">Adam</option>
                  </select>
                </div>

                <div className="col-span-2">
                  <label className="font-mono text-[10px] uppercase text-[var(--ink-muted)]">
                    Random Seed
                  </label>
                  <input
                    type="number"
                    min={0}
                    max={999999}
                    value={config.seed}
                    onChange={(e) =>
                      setConfig((c) => ({ ...c, seed: Number(e.target.value) }))
                    }
                    className="mt-1 w-full rounded-xl border border-[var(--border-hairline)] bg-[#080c0a] px-2.5 py-1.5 font-mono text-xs text-[var(--ink-primary)]"
                  />
                </div>
              </div>

              <label className="flex cursor-pointer items-center justify-between rounded-xl border border-[var(--border-hairline)] bg-[#080c0a] px-3 py-2 text-xs text-[var(--ink-secondary)]">
                <span>Apply Channel-Permuted Domain Shift</span>
                <input
                  type="checkbox"
                  checked={config.use_domain_shift}
                  onChange={(e) =>
                    setConfig((c) => ({ ...c, use_domain_shift: e.target.checked }))
                  }
                  className="accent-[var(--accent)]"
                />
              </label>

              {/* Validation Box */}
              <div className="rounded-2xl border border-[var(--border-hairline)] bg-[#080c0a] p-3 text-[11px]">
                {validation.errors.length > 0 ? (
                  validation.errors.map((e) => (
                    <div key={e} className="flex items-start gap-1.5 text-rose-400">
                      <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                      <span>{e}</span>
                    </div>
                  ))
                ) : (
                  <div className="flex items-center gap-1.5 text-[var(--accent)]">
                    <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
                    <span>Parameters valid ({config.algorithm} · {config.model_name}).</span>
                  </div>
                )}
              </div>
            </div>

            {/* Run / Stop Buttons + Archive Replay Progress Console */}
            <div className="mt-5 space-y-3 border-t border-[var(--border-hairline)] pt-4">
              <div className="flex gap-2">
                <button
                  type="button"
                  disabled={!validation.valid || runState === 'replaying' || runState === 'validating'}
                  onClick={handleRunExperiment}
                  className="glass-button-primary flex-1 disabled:opacity-45"
                >
                  <Play className="h-4 w-4" />
                  {mode === 'recorded'
                    ? 'Load Archive'
                    : runState === 'replaying'
                    ? 'Replaying...'
                    : runState === 'validating'
                    ? 'Matching...'
                    : 'Run Experiment'}
                </button>

                {runState === 'replaying' && (
                  <button
                    type="button"
                    onClick={handleStopExperiment}
                    className="glass-button border-rose-500/40 px-4 text-rose-300"
                    title="Stop replay"
                  >
                    <Square className="h-3.5 w-3.5" /> Stop
                  </button>
                )}
              </div>

              <div className="rounded-xl border border-[var(--border-hairline)] bg-[#080c0a] p-3">
                <div className="flex items-center justify-between font-mono text-[10px]">
                  <span className="flex items-center gap-1.5 uppercase text-[var(--accent)]">
                    <Activity className="h-3 w-3" />
                    {runState} {activeExpId ? `· ${activeExpId}` : ''}
                  </span>
                  <span className="text-[var(--ink-muted)]">{progressPct}%</span>
                </div>
                <div className="mt-1.5 h-1 overflow-hidden rounded-full bg-white/10">
                  <div
                    className="h-full rounded-full bg-[var(--accent)] transition-all duration-300"
                    style={{ width: `${progressPct}%` }}
                  />
                </div>
                <div
                  className={`mt-1.5 font-mono text-[10px] leading-relaxed ${
                    errorMsg ? 'text-rose-400' : 'text-[var(--ink-secondary)]'
                  }`}
                >
                  {errorMsg ?? progressMsg}
                </div>
              </div>
            </div>
          </div>

          {/* RIGHT ANALYTICS: 2D / 3D Charts + KPI Panel */}
          <div className="surface-card flex flex-col justify-between rounded-3xl p-6 lg:col-span-8">
            <div>
              <div className="mb-5 flex flex-wrap items-center justify-between gap-4 border-b border-[var(--border-hairline)] pb-4">
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full border border-[var(--border-hairline)] bg-[var(--accent-champagne-soft)] px-2.5 py-0.5 font-mono text-[10px] uppercase text-[var(--accent-champagne)]">
                      {experiment
                        ? 'Verified Recorded Archive'
                        : runState === 'failed'
                        ? 'No Archive Match'
                        : 'Awaiting Replay'}
                    </span>
                    <span className="font-mono text-xs text-[var(--ink-muted)]">
                      {experiment?.experiment_id ?? (activeExpId ?? '—')}
                    </span>
                  </div>
                  <h3 className="mt-1.5 text-lg font-bold text-[var(--ink-primary)] sm:text-xl">
                    {experiment?.experiment_name ??
                      (runState === 'failed'
                        ? 'No Matching Precomputed Archive'
                        : 'Ready to Replay Archived Experiment')}
                  </h3>
                </div>

                {/* Required [ 2D GRAPH ] [ 3D GRAPH ] Control */}
                <div
                  role="tablist"
                  aria-label="Graph Visualization Dimension"
                  className="inline-flex rounded-full border border-[var(--border-strong)] bg-[#080c0a] p-1"
                >
                  <button
                    type="button"
                    role="tab"
                    aria-selected={graphMode === '2d'}
                    onClick={() => setGraphMode('2d')}
                    className={`inline-flex items-center gap-1.5 rounded-full px-4 py-1.5 font-mono text-xs font-semibold transition ${
                      graphMode === '2d'
                        ? 'bg-[var(--accent)] text-[#04140d]'
                        : 'text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
                    }`}
                  >
                    <Layers className="h-3.5 w-3.5" />
                    2D GRAPH
                  </button>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={graphMode === '3d'}
                    onClick={() => setGraphMode('3d')}
                    className={`inline-flex items-center gap-1.5 rounded-full px-4 py-1.5 font-mono text-xs font-semibold transition ${
                      graphMode === '3d'
                        ? 'bg-[var(--accent)] text-[#04140d]'
                        : 'text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
                    }`}
                  >
                    <Box className="h-3.5 w-3.5" />
                    3D GRAPH
                  </button>
                </div>
              </div>

              {!experiment && (
                <div className="flex min-h-[380px] flex-col items-center justify-center rounded-2xl border border-[var(--border-hairline)] bg-[#080c0a] p-8 text-center">
                  <AlertCircle
                    className={`h-8 w-8 ${
                      runState === 'failed' ? 'text-rose-400' : 'text-[var(--accent)]'
                    }`}
                  />
                  <div className="mt-3 font-mono text-xs uppercase tracking-wider text-[var(--ink-primary)]">
                    {runState === 'failed'
                      ? 'No Matching Recorded Experiment Found'
                      : 'Initializing Archive Replay'}
                  </div>
                  <p className="mt-2 max-w-lg text-xs leading-relaxed text-[var(--ink-secondary)]">
                    {errorMsg ?? progressMsg}
                  </p>
                  {suggestions.length > 0 && (
                    <div className="mt-4 flex flex-wrap justify-center gap-2">
                      {suggestions.map((sug) => (
                        <button
                          key={sug.id}
                          type="button"
                          onClick={() => handleLoadCatalogEntry(sug)}
                          className="rounded-full border border-[var(--border-accent)] bg-[var(--accent-soft)] px-3 py-1 font-mono text-[10px] text-[var(--accent)] hover:bg-[var(--accent)] hover:text-[#04140d]"
                        >
                          {sug.config.algorithm} · {sug.config.model_name} ({sug.config.num_clients}c × {sug.config.rounds}r, {sug.config.partition}
                          {sug.config.use_domain_shift ? ', shift' : ''}, s={sug.config.seed})
                        </button>
                      ))}
                    </div>
                  )}
                  <button
                    type="button"
                    onClick={() => {
                      setMode('recorded');
                      handleLoadRecordedPreset(selectedPresetId);
                    }}
                    className="glass-button mt-5 text-xs"
                  >
                    <Database className="h-3.5 w-3.5 text-[var(--accent)]" />
                    Load Recorded Preset Archive
                  </button>
                </div>
              )}

              {experiment && graphMode === '2d' && <ExperimentChart2D data={experiment} />}

              {experiment && graphMode === '3d' && (
                <Suspense
                  fallback={
                    <div className="flex h-[440px] items-center justify-center rounded-2xl border border-[var(--border-hairline)] bg-[#080c0a] font-mono text-xs text-[var(--accent)]">
                      Initializing Three.js 3D Surface...
                    </div>
                  }
                >
                  <ExperimentChart3D
                    data={experiment}
                    onSwitchToInstrumented={() => handleLoadRecordedPreset('prototype_instrumented')}
                  />
                </Suspense>
              )}
            </div>

            {experiment && (
              <div className="mt-6 border-t border-[var(--border-hairline)] pt-5">
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
                  {[
                    {
                      k: 'Final Accuracy',
                      v:
                        experiment.final_accuracy !== undefined
                          ? `${(experiment.final_accuracy * 100).toFixed(2)}%`
                          : '—',
                    },
                    {
                      k: 'Best Val Acc',
                      v:
                        experiment.best_val_accuracy !== undefined
                          ? `${(experiment.best_val_accuracy * 100).toFixed(2)}%`
                          : '—',
                    },
                    {
                      k: 'Final Loss',
                      v:
                        experiment.final_test_metrics.loss !== undefined
                          ? experiment.final_test_metrics.loss.toFixed(4)
                          : experiment.history[experiment.history.length - 1]?.val_loss?.toFixed(4) ?? '—',
                    },
                    {
                      k: 'Precision / Recall',
                      v:
                        experiment.final_test_metrics.macro_precision !== undefined
                          ? `${experiment.final_test_metrics.macro_precision.toFixed(3)} / ${(
                              experiment.final_test_metrics.macro_recall ?? 0
                            ).toFixed(3)}`
                          : '—',
                    },
                    {
                      k: 'Macro F1',
                      v:
                        experiment.final_test_metrics.macro_f1 !== undefined
                          ? experiment.final_test_metrics.macro_f1.toFixed(4)
                          : '—',
                    },
                    {
                      k: 'Duration',
                      v:
                        experiment.total_time_sec !== undefined
                          ? `${experiment.total_time_sec.toFixed(2)}s`
                          : '—',
                    },
                  ].map((kpi) => (
                    <div key={kpi.k} className="rounded-xl border border-[var(--border-hairline)] bg-[#080c0a] p-3">
                      <div className="font-mono text-[10px] uppercase text-[var(--ink-muted)]">
                        {kpi.k}
                      </div>
                      <div className="mt-1 font-mono text-sm font-bold text-[var(--ink-primary)]">
                        {kpi.v}
                      </div>
                    </div>
                  ))}
                </div>

                <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
                  <div className="flex flex-wrap items-center gap-3 font-mono text-[11px] text-[var(--ink-secondary)]">
                    <span>Algorithm: <strong className="text-[var(--accent)]">{cfgAlgo}</strong></span>
                    <span>· Dataset: <strong className="text-[var(--ink-primary)]">{cfgDataset}</strong></span>
                    <span>· Clients: <strong>{cfgClients}</strong></span>
                    <span>· Rounds: <strong>{cfgRounds}</strong></span>
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      onClick={() => setShowProvenance((s) => !s)}
                      className="inline-flex items-center gap-1 rounded-full border border-[var(--border-hairline)] bg-[#080c0a] px-3 py-1 font-mono text-[11px] text-[var(--ink-secondary)] hover:border-[var(--accent)]"
                    >
                      Provenance
                      <ChevronDown className={`h-3 w-3 transition ${showProvenance ? 'rotate-180' : ''}`} />
                    </button>
                    <button
                      type="button"
                      onClick={exportCsv}
                      disabled={experiment.history.length === 0}
                      className="inline-flex items-center gap-1 rounded-full border border-[var(--border-hairline)] bg-[#080c0a] px-3 py-1 font-mono text-[11px] text-[var(--accent)] hover:border-[var(--accent)] disabled:opacity-40"
                    >
                      <Download className="h-3 w-3" /> CSV
                    </button>
                    <button
                      type="button"
                      onClick={exportJson}
                      className="inline-flex items-center gap-1 rounded-full border border-[var(--border-hairline)] bg-[#080c0a] px-3 py-1 font-mono text-[11px] text-[var(--accent)] hover:border-[var(--accent)]"
                    >
                      <Download className="h-3 w-3" /> JSON
                    </button>
                  </div>
                </div>

                {showProvenance && (
                  <pre className="mt-3 max-h-48 overflow-auto rounded-2xl border border-[var(--border-hairline)] bg-[#050706] p-4 font-mono text-[11px] text-[var(--ink-secondary)]">
                    {JSON.stringify(
                      {
                        sourceMode: experiment.sourceMode,
                        artifactFile: experiment.artifactFile,
                        device: experiment.device,
                        partition_type: experiment.partition_type,
                        timestamp_utc: experiment.timestamp_utc ?? 'Recorded artifact',
                        config: experiment.config,
                      },
                      null,
                      2
                    )}
                  </pre>
                )}
              </div>
            )}
          </div>
        </div>

        {/* EXPERIMENT HISTORY LEDGER (Precomputed Repository Archive) */}
        <div className="surface-card mt-6 rounded-3xl p-6">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <History className="h-4 w-4 text-[var(--accent)]" />
              <h3 className="text-base font-bold text-[var(--ink-primary)]">
                Experiment History Registry
              </h3>
              <span className="font-mono text-[11px] text-[var(--ink-muted)]">
                ({ARCHIVE_CATALOG.length} verified precomputed repository records)
              </span>
            </div>
          </div>

          <div className="mb-5 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {RECORDED_PRESETS.map((p) => (
              <button
                key={p.id}
                type="button"
                onClick={() => handleLoadRecordedPreset(p.id)}
                className={`rounded-2xl border p-3.5 text-left transition ${
                  selectedPresetId === p.id
                    ? 'border-[var(--accent)] bg-[var(--accent-soft)]'
                    : 'border-[var(--border-hairline)] bg-[#080c0a] hover:border-[var(--border-strong)]'
                }`}
              >
                <div className="text-xs font-semibold text-[var(--ink-primary)]">
                  {p.label}
                </div>
                <div className="mt-1 font-mono text-[10px] text-[var(--ink-muted)]">
                  {p.subtitle}
                </div>
              </button>
            ))}
          </div>

          <div className="max-h-80 overflow-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[var(--border-hairline)] font-mono text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
                  <th className="py-2.5 pr-4">Experiment ID</th>
                  <th className="py-2.5 pr-4">Algorithm</th>
                  <th className="py-2.5 pr-4">Model</th>
                  <th className="py-2.5 pr-4">Partition</th>
                  <th className="py-2.5 pr-4">Clients / Rounds</th>
                  <th className="py-2.5 pr-4">Seed</th>
                  <th className="py-2.5 pr-4">Final Acc</th>
                  <th className="py-2.5">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-hairline)]">
                {ARCHIVE_CATALOG.map((row) => (
                  <tr key={row.id} className="hover:bg-white/[0.02]">
                    <td className="py-2.5 pr-4 font-mono text-[11px] text-[var(--ink-primary)]">
                      {row.experiment_name}
                    </td>
                    <td className="py-2.5 pr-4 font-mono text-[var(--accent)]">
                      {row.config.algorithm}
                    </td>
                    <td className="py-2.5 pr-4 font-mono text-[var(--ink-secondary)]">
                      {row.config.model_name}
                    </td>
                    <td className="py-2.5 pr-4 font-mono text-[var(--ink-secondary)]">
                      {row.config.partition}
                      {row.config.use_domain_shift ? ' + shift' : ''}
                    </td>
                    <td className="py-2.5 pr-4 font-mono text-[var(--ink-secondary)]">
                      {row.config.num_clients} × {row.config.rounds}
                    </td>
                    <td className="py-2.5 pr-4 font-mono text-[var(--ink-muted)]">
                      {row.config.seed}
                    </td>
                    <td className="py-2.5 pr-4 font-mono font-bold text-[var(--ink-primary)]">
                      {(row.final_accuracy * 100).toFixed(2)}%
                    </td>
                    <td className="py-2.5">
                      <button
                        type="button"
                        onClick={() => handleLoadCatalogEntry(row)}
                        className="rounded-full border border-[var(--border-accent)] bg-[var(--accent-soft)] px-3 py-1 font-mono text-[10px] text-[var(--accent)] hover:bg-[var(--accent)] hover:text-[#04140d]"
                      >
                        Load Telemetry
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </section>
  );
};
