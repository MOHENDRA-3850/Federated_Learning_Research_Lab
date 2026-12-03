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
  ArchiveCatalogEntry,
  DEFAULT_CONFIG,
  ExperimentConfigState,
  ExperimentPayload,
  findExactCatalogEntry,
  getCompatibleFieldOptions,
  loadArchiveCatalog,
  loadExperimentForCatalogEntry,
  reconcileConfigForChange,
} from '../data/experimentsCatalog';
import { ExperimentChart2D } from './ExperimentChart2D';

const ExperimentChart3D = lazy(() =>
  import('./ExperimentChart3D').then((m) => ({ default: m.ExperimentChart3D }))
);

type StudioMode = 'config' | 'recorded';
type GraphDimension = '2d' | '3d';
type RunState = 'ready' | 'loading' | 'replaying' | 'completed' | 'stopped' | 'failed';

const PARTITION_LABELS: Record<string, string> = {
  dirichlet: 'Dirichlet (Non-IID)',
  iid: 'IID',
  quantity_skew: 'Quantity Skew',
};

export const ExperimentsSection: React.FC = () => {
  const [mode, setMode] = useState<StudioMode>('config');
  const [graphMode, setGraphMode] = useState<GraphDimension>('2d');
  const [catalogEntries, setCatalogEntries] = useState<ArchiveCatalogEntry[]>([]);
  const [config, setConfig] = useState<ExperimentConfigState>(DEFAULT_CONFIG);
  const [selectedArchiveId, setSelectedArchiveId] = useState<string>('prototype_instrumented_run');

  // Replay & loaded experiment state
  const [runState, setRunState] = useState<RunState>('loading');
  const [activeExpId, setActiveExpId] = useState<string | null>(null);
  const [progressMsg, setProgressMsg] = useState<string>(
    'Scanning repository experiment archives...'
  );
  const [progressPct, setProgressPct] = useState<number>(0);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [experiment, setExperiment] = useState<ExperimentPayload | null>(null);
  const [showProvenance, setShowProvenance] = useState<boolean>(false);

  const replayAbortRef = useRef<boolean>(false);

  const fieldOptions = useMemo(
    () => getCompatibleFieldOptions(catalogEntries, config),
    [catalogEntries, config]
  );

  const matchedEntry = useMemo(
    () => findExactCatalogEntry(catalogEntries, config),
    [catalogEntries, config]
  );

  const instrumentedEntry = useMemo(
    () =>
      catalogEntries.find((e) => e.id === 'prototype_instrumented_run') ??
      catalogEntries.find((e) => e.has_client_history) ??
      null,
    [catalogEntries]
  );

  // Load scanned repository archive catalog + initial verified experiment on mount
  useEffect(() => {
    let mounted = true;
    loadArchiveCatalog()
      .then(async (entries) => {
        if (!mounted) return;
        setCatalogEntries(entries);
        const initialEntry =
          entries.find((e) => e.id === 'prototype_instrumented_run') ?? entries[0];
        setConfig(initialEntry.config);
        setSelectedArchiveId(initialEntry.id);
        const payload = await loadExperimentForCatalogEntry(initialEntry);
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
        setErrorMsg('Failed to load repository archive manifest.');
      });

    return () => {
      mounted = false;
      replayAbortRef.current = true;
    };
  }, []);

  const replayExperimentRounds = async (payload: ExperimentPayload) => {
    replayAbortRef.current = false;
    setActiveExpId(payload.experiment_id);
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
    setProgressMsg(`Replaying archived rounds for ${payload.experiment_name} (${totalRounds} rounds)...`);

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

  const handleLoadCatalogEntry = async (entry: ArchiveCatalogEntry) => {
    setConfig(entry.config);
    setSelectedArchiveId(entry.id);
    setErrorMsg(null);
    setRunState('loading');
    setProgressPct(35);
    setProgressMsg(`Loading repository archive ${entry.experiment_name}...`);
    try {
      const payload = await loadExperimentForCatalogEntry(entry);
      await replayExperimentRounds(payload);
    } catch (err) {
      setRunState('failed');
      setProgressPct(0);
      setErrorMsg(err instanceof Error ? err.message : 'Failed to load archived record.');
    }
  };

  const updateConfigField = <K extends keyof ExperimentConfigState>(
    field: K,
    value: ExperimentConfigState[K]
  ) => {
    setErrorMsg(null);
    const updated = reconcileConfigForChange(catalogEntries, config, field, value);
    setConfig(updated);
    const nextMatch = findExactCatalogEntry(catalogEntries, updated);
    if (nextMatch) {
      setSelectedArchiveId(nextMatch.id);
    }
  };

  const handleStopExperiment = () => {
    if (runState !== 'replaying') return;
    replayAbortRef.current = true;
    setRunState('stopped');
    setProgressMsg('Replay stopped by user.');
  };

  const handleRunExperiment = async () => {
    if (runState === 'replaying' || runState === 'loading') {
      return;
    }

    const entryToRun =
      mode === 'recorded'
        ? catalogEntries.find((e) => e.id === selectedArchiveId) ?? matchedEntry
        : matchedEntry;

    if (!entryToRun) return;
    await handleLoadCatalogEntry(entryToRun);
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
  const cfgClients = String(experiment?.config.num_clients ?? config.num_clients);
  const cfgRounds = String(experiment?.history.length || experiment?.config.rounds || config.rounds);

  const minClients = fieldOptions.num_clients.length ? Math.min(...fieldOptions.num_clients) : 2;
  const maxClients = fieldOptions.num_clients.length ? Math.max(...fieldOptions.num_clients) : 12;
  const minRounds = fieldOptions.rounds.length ? Math.min(...fieldOptions.rounds) : 1;
  const maxRounds = fieldOptions.rounds.length ? Math.max(...fieldOptions.rounds) : 25;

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
              Select from verified precomputed Federated Learning configurations committed in the repository archive (<code className="font-mono text-xs text-[var(--accent)]">web/frontend/public/research-experiments/</code>) and replay each experiment in synchronized <strong className="text-[var(--ink-primary)]">2D</strong> and <strong className="text-[var(--ink-primary)]">3D</strong> coordinates.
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
          {/* LEFT CONSOLE: Dynamic Filtered Config + Archive Engine + Execute */}
          <div className="surface-card flex flex-col justify-between rounded-3xl p-6 lg:col-span-4">
            <div className="space-y-4">
              {mode === 'config' ? (
                <div className="space-y-2 rounded-2xl border border-[var(--border-hairline)] bg-[#080c0a] p-3.5">
                  <div className="flex items-center justify-between">
                    <span className="font-mono text-[10px] uppercase tracking-wider text-[var(--accent)]">
                      Repository Archive Engine
                    </span>
                    <span className="font-mono text-[10px] text-[var(--accent)]">
                      ● Ready ({catalogEntries.length} runs)
                    </span>
                  </div>
                  <p className="font-mono text-[11px] leading-relaxed text-[var(--ink-secondary)]">
                    Controls dynamically filter to only compatible combinations backed by recorded repository archives.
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
                    value={selectedArchiveId}
                    onChange={(e) => {
                      const chosen = catalogEntries.find((entry) => entry.id === e.target.value);
                      if (chosen) handleLoadCatalogEntry(chosen);
                    }}
                    className="mt-2 w-full rounded-xl border border-[var(--border-hairline)] bg-[#080c0a] px-3 py-2 text-xs text-[var(--ink-primary)]"
                  >
                    {catalogEntries.map((entry) => (
                      <option key={entry.id} value={entry.id}>
                        {entry.config.algorithm} · {entry.config.model_name} ({entry.config.num_clients}c × {entry.config.rounds}r, {entry.config.partition}
                        {entry.config.use_domain_shift ? ', shift' : ''}, s={entry.config.seed}) — {(entry.final_accuracy * 100).toFixed(1)}%
                      </option>
                    ))}
                  </select>
                </div>
              )}

              {/* Step 1: Config Inputs (Cascading Filtered from Archive Catalog) */}
              <div className="grid grid-cols-2 gap-3">
                <div className="col-span-2">
                  <label className="font-mono text-[10px] uppercase text-[var(--ink-muted)]">
                    Dataset ({fieldOptions.datasets.length} archived)
                  </label>
                  <select
                    value={config.dataset}
                    onChange={(e) => updateConfigField('dataset', e.target.value)}
                    className="mt-1 w-full rounded-xl border border-[var(--border-hairline)] bg-[#080c0a] px-2.5 py-2 text-xs text-[var(--ink-primary)]"
                  >
                    {fieldOptions.datasets.map((ds) => (
                      <option key={ds} value={ds}>
                        {ds}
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
                    onChange={(e) => updateConfigField('algorithm', e.target.value)}
                    className="mt-1 w-full rounded-xl border border-[var(--border-hairline)] bg-[#080c0a] px-2.5 py-2 text-xs text-[var(--ink-primary)]"
                  >
                    {fieldOptions.algorithms.map((algo) => (
                      <option key={algo} value={algo}>
                        {algo}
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
                    onChange={(e) => updateConfigField('model_name', e.target.value)}
                    className="mt-1 w-full rounded-xl border border-[var(--border-hairline)] bg-[#080c0a] px-2.5 py-2 text-xs text-[var(--ink-primary)]"
                  >
                    {fieldOptions.models.map((m) => (
                      <option key={m} value={m}>
                        {m}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="font-mono text-[10px] uppercase text-[var(--ink-muted)]">
                    Clients ({config.num_clients})
                    {fieldOptions.num_clients.length > 1
                      ? ` [${fieldOptions.num_clients.join(',')}]`
                      : ''}
                  </label>
                  <input
                    type="range"
                    min={minClients}
                    max={maxClients}
                    step={1}
                    disabled={fieldOptions.num_clients.length <= 1}
                    value={config.num_clients}
                    onChange={(e) => updateConfigField('num_clients', Number(e.target.value))}
                    className="mt-2 w-full accent-[var(--accent)] disabled:opacity-50"
                  />
                </div>

                <div>
                  <label className="font-mono text-[10px] uppercase text-[var(--ink-muted)]">
                    Rounds ({config.rounds})
                    {fieldOptions.rounds.length > 1 ? ` [${fieldOptions.rounds.join(',')}]` : ''}
                  </label>
                  <input
                    type="range"
                    min={minRounds}
                    max={maxRounds}
                    step={1}
                    disabled={fieldOptions.rounds.length <= 1}
                    value={config.rounds}
                    onChange={(e) => updateConfigField('rounds', Number(e.target.value))}
                    className="mt-2 w-full accent-[var(--accent)] disabled:opacity-50"
                  />
                </div>

                <div>
                  <label className="font-mono text-[10px] uppercase text-[var(--ink-muted)]">
                    Partition
                  </label>
                  <select
                    value={config.partition}
                    onChange={(e) => updateConfigField('partition', e.target.value)}
                    className="mt-1 w-full rounded-xl border border-[var(--border-hairline)] bg-[#080c0a] px-2.5 py-2 text-xs text-[var(--ink-primary)]"
                  >
                    {fieldOptions.partitions.map((part) => (
                      <option key={part} value={part}>
                        {PARTITION_LABELS[part] ?? part}
                      </option>
                    ))}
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
                    <select
                      value={config.dirichlet_alpha}
                      onChange={(e) => updateConfigField('dirichlet_alpha', Number(e.target.value))}
                      className="mt-1 w-full rounded-xl border border-[var(--border-hairline)] bg-[#080c0a] px-2.5 py-2 font-mono text-xs text-[var(--ink-primary)]"
                    >
                      {fieldOptions.dirichlet_alphas.map((a) => (
                        <option key={a} value={a}>
                          {a}
                        </option>
                      ))}
                    </select>
                  ) : config.partition === 'quantity_skew' ? (
                    <select
                      value={config.quantity_beta}
                      onChange={(e) => updateConfigField('quantity_beta', Number(e.target.value))}
                      className="mt-1 w-full rounded-xl border border-[var(--border-hairline)] bg-[#080c0a] px-2.5 py-2 font-mono text-xs text-[var(--ink-primary)]"
                    >
                      {fieldOptions.quantity_betas.map((b) => (
                        <option key={b} value={b}>
                          {b}
                        </option>
                      ))}
                    </select>
                  ) : (
                    <select
                      value={config.local_epochs}
                      onChange={(e) => updateConfigField('local_epochs', Number(e.target.value))}
                      className="mt-1 w-full rounded-xl border border-[var(--border-hairline)] bg-[#080c0a] px-2.5 py-2 font-mono text-xs text-[var(--ink-primary)]"
                    >
                      {fieldOptions.local_epochs.map((ep) => (
                        <option key={ep} value={ep}>
                          {ep}
                        </option>
                      ))}
                    </select>
                  )}
                </div>

                <div>
                  <label className="font-mono text-[10px] uppercase text-[var(--ink-muted)]">
                    Local Epochs
                  </label>
                  <select
                    value={config.local_epochs}
                    onChange={(e) => updateConfigField('local_epochs', Number(e.target.value))}
                    className="mt-1 w-full rounded-xl border border-[var(--border-hairline)] bg-[#080c0a] px-2.5 py-2 font-mono text-xs text-[var(--ink-primary)]"
                  >
                    {fieldOptions.local_epochs.map((ep) => (
                      <option key={ep} value={ep}>
                        {ep}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="font-mono text-[10px] uppercase text-[var(--ink-muted)]">
                    Batch Size
                  </label>
                  <select
                    value={config.batch_size}
                    onChange={(e) => updateConfigField('batch_size', Number(e.target.value))}
                    className="mt-1 w-full rounded-xl border border-[var(--border-hairline)] bg-[#080c0a] px-2.5 py-2 font-mono text-xs text-[var(--ink-primary)]"
                  >
                    {fieldOptions.batch_sizes.map((b) => (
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
                  <select
                    value={config.lr}
                    onChange={(e) => updateConfigField('lr', Number(e.target.value))}
                    className="mt-1 w-full rounded-xl border border-[var(--border-hairline)] bg-[#080c0a] px-2.5 py-2 font-mono text-xs text-[var(--ink-primary)]"
                  >
                    {fieldOptions.lrs.map((lrVal) => (
                      <option key={lrVal} value={lrVal}>
                        {lrVal}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="font-mono text-[10px] uppercase text-[var(--ink-muted)]">
                    Optimizer
                  </label>
                  <select
                    value={config.optimizer}
                    onChange={(e) => updateConfigField('optimizer', e.target.value)}
                    className="mt-1 w-full rounded-xl border border-[var(--border-hairline)] bg-[#080c0a] px-2.5 py-2 text-xs text-[var(--ink-primary)]"
                  >
                    {fieldOptions.optimizers.map((opt) => (
                      <option key={opt} value={opt}>
                        {opt}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="col-span-2">
                  <label className="font-mono text-[10px] uppercase text-[var(--ink-muted)]">
                    Random Seed
                  </label>
                  <select
                    value={config.seed}
                    onChange={(e) => updateConfigField('seed', Number(e.target.value))}
                    className="mt-1 w-full rounded-xl border border-[var(--border-hairline)] bg-[#080c0a] px-2.5 py-2 font-mono text-xs text-[var(--ink-primary)]"
                  >
                    {fieldOptions.seeds.map((sd) => (
                      <option key={sd} value={sd}>
                        {sd}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <label
                className={`flex items-center justify-between rounded-xl border border-[var(--border-hairline)] bg-[#080c0a] px-3 py-2 text-xs text-[var(--ink-secondary)] ${
                  fieldOptions.domain_shifts.length <= 1 ? 'cursor-not-allowed opacity-75' : 'cursor-pointer'
                }`}
              >
                <span>
                  Apply Channel-Permuted Domain Shift
                  {fieldOptions.domain_shifts.length <= 1 ? ' (fixed in archive)' : ''}
                </span>
                <input
                  type="checkbox"
                  disabled={fieldOptions.domain_shifts.length <= 1}
                  checked={config.use_domain_shift}
                  onChange={(e) => updateConfigField('use_domain_shift', e.target.checked)}
                  className="accent-[var(--accent)]"
                />
              </label>

              {/* Validation Box */}
              <div className="rounded-2xl border border-[var(--border-hairline)] bg-[#080c0a] p-3 text-[11px]">
                <div className="flex items-center gap-1.5 text-[var(--accent)]">
                  <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
                  <span>
                    {matchedEntry
                      ? `Archive matched (${config.algorithm} · ${config.model_name} · ${(matchedEntry.final_accuracy * 100).toFixed(2)}% acc).`
                      : `Loading archive catalog (${config.algorithm} · ${config.model_name})...`}
                  </span>
                </div>
              </div>
            </div>

            {/* Run / Stop Buttons + Archive Replay Progress Console */}
            <div className="mt-5 space-y-3 border-t border-[var(--border-hairline)] pt-4">
              <div className="flex gap-2">
                <button
                  type="button"
                  disabled={!matchedEntry || runState === 'replaying' || runState === 'loading'}
                  onClick={handleRunExperiment}
                  className="glass-button-primary flex-1 disabled:opacity-45"
                >
                  <Play className="h-4 w-4" />
                  {mode === 'recorded'
                    ? 'Load Archive'
                    : runState === 'replaying'
                    ? 'Replaying...'
                    : runState === 'loading'
                    ? 'Loading...'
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
                      {experiment ? 'Verified Recorded Archive' : 'Loading Archive'}
                    </span>
                    <span className="font-mono text-xs text-[var(--ink-muted)]">
                      {experiment?.experiment_id ?? (activeExpId ?? '—')}
                    </span>
                  </div>
                  <h3 className="mt-1.5 text-lg font-bold text-[var(--ink-primary)] sm:text-xl">
                    {experiment?.experiment_name ?? 'Loading Precomputed Experiment Archive...'}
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
                      ? 'Archive Load Error'
                      : 'Initializing Archive Replay'}
                  </div>
                  <p className="mt-2 max-w-lg text-xs leading-relaxed text-[var(--ink-secondary)]">
                    {errorMsg ?? progressMsg}
                  </p>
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
                    onSwitchToInstrumented={
                      instrumentedEntry
                        ? () => handleLoadCatalogEntry(instrumentedEntry)
                        : undefined
                    }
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
                ({catalogEntries.length} verified precomputed repository records)
              </span>
            </div>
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
                {catalogEntries.map((row) => (
                  <tr
                    key={row.id}
                    className={`hover:bg-white/[0.02] ${
                      selectedArchiveId === row.id ? 'bg-[var(--accent-soft)]' : ''
                    }`}
                  >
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
