import React, { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Play,
  Square,
  Database,
  CheckCircle2,
  AlertCircle,
  Download,
  ChevronDown,
  Server,
  Layers,
  Box,
  Activity,
  History,
  RefreshCw,
} from 'lucide-react';
import {
  DEFAULT_CONFIG,
  ExperimentConfigState,
  ExperimentPayload,
  RECORDED_PRESETS,
  loadRecordedExperimentForConfig,
  normalizeRawExperiment,
  validateExperimentConfig,
} from '../data/experimentsCatalog';
import { ExperimentChart2D } from './ExperimentChart2D';

const ExperimentChart3D = lazy(() =>
  import('./ExperimentChart3D').then((m) => ({ default: m.ExperimentChart3D }))
);

type BackendMode = 'live' | 'recorded';
type GraphDimension = '2d' | '3d';
type RunState = 'ready' | 'validating' | 'connecting' | 'running' | 'completed' | 'stopped' | 'failed';

interface HistoryRow {
  experiment_id: string;
  experiment_name: string;
  algorithm: string;
  dataset: string;
  model_name: string;
  num_clients: number;
  rounds: number;
  seed: number;
  final_accuracy: number;
  status: string;
}

interface DynamicAlgorithm {
  name: string;
  implemented: boolean;
  status: string;
}

interface DynamicDataset {
  id: string;
  name: string;
  available?: boolean;
  category?: string;
}

const DEFAULT_PRODUCTION_API_URL = 'https://federated-learning-research-api.onrender.com';

export const ExperimentsSection: React.FC = () => {
  const envApiBase = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? '';
  const isLocalBrowser =
    typeof window !== 'undefined' &&
    (window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1');
  const initialApiUrl =
    envApiBase.trim().replace(/\/$/, '') ||
    (isLocalBrowser ? 'http://127.0.0.1:8000' : DEFAULT_PRODUCTION_API_URL);

  const [mode, setMode] = useState<BackendMode>(initialApiUrl ? 'live' : 'recorded');
  const [graphMode, setGraphMode] = useState<GraphDimension>('2d');
  const [config, setConfig] = useState<ExperimentConfigState>(DEFAULT_CONFIG);
  const [selectedPresetId, setSelectedPresetId] = useState<string>('prototype_instrumented');

  // Dynamic Backend Connection (env VITE_API_BASE_URL in production, local :8000 in dev)
  const [apiUrl, setApiUrl] = useState<string>(initialApiUrl);
  const [backendStatus, setBackendStatus] = useState<'unchecked' | 'waking' | 'connected' | 'offline'>('unchecked');

  // Dynamically fetched backend catalog & history
  const [liveAlgorithms, setLiveAlgorithms] = useState<DynamicAlgorithm[]>([]);
  const [liveDatasets, setLiveDatasets] = useState<DynamicDataset[]>([]);
  const [historyList, setHistoryList] = useState<HistoryRow[]>([]);

  // Execution & loaded experiment state
  const [runState, setRunState] = useState<RunState>('ready');
  const [activeExpId, setActiveExpId] = useState<string | null>(null);
  const [progressMsg, setProgressMsg] = useState<string>('Configure parameters or connect to Python backend.');
  const [progressPct, setProgressPct] = useState<number>(0);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [experiment, setExperiment] = useState<ExperimentPayload | null>(null);
  const [showProvenance, setShowProvenance] = useState<boolean>(false);

  const pollAbortRef = useRef<boolean>(false);
  const validation = useMemo(() => validateExperimentConfig(config), [config]);

  const cleanBase = apiUrl.trim().replace(/\/$/, '');

  const fetchBackendMetadata = useCallback(async (base: string) => {
    setBackendStatus('waking');
    try {
      let hRes: Response | null = null;
      const retryDelaysMs = [0, 4000, 8000, 12000];
      for (let attempt = 0; attempt < retryDelaysMs.length; attempt++) {
        if (retryDelaysMs[attempt] > 0) {
          await new Promise((resolve) => setTimeout(resolve, retryDelaysMs[attempt]));
        }
        try {
          hRes = await fetch(`${base}/api/health`);
          if (hRes.ok) break;
        } catch {
          hRes = null;
        }
      }
      if (!hRes || !hRes.ok) {
        throw new Error(`Health check failed (${hRes ? hRes.status : 'network'})`);
      }
      const [aRes, dRes, expRes] = await Promise.all([
        fetch(`${base}/api/algorithms`),
        fetch(`${base}/api/datasets`),
        fetch(`${base}/api/experiments/history?page_size=20`),
      ]);
      setBackendStatus('connected');

      if (aRes.ok) {
        const aj = (await aRes.json()) as { algorithms?: DynamicAlgorithm[] };
        if (aj.algorithms) setLiveAlgorithms(aj.algorithms);
      }
      if (dRes.ok) {
        const dj = (await dRes.json()) as { datasets?: DynamicDataset[] };
        if (dj.datasets) setLiveDatasets(dj.datasets);
      }
      if (expRes.ok) {
        const ej = (await expRes.json()) as { experiments?: HistoryRow[] };
        if (ej.experiments) setHistoryList(ej.experiments);
      }
      setErrorMsg(null);
      return true;
    } catch {
      setBackendStatus('offline');
      return false;
    }
  }, []);

  // Load initial verified recorded artifact on mount & probe envApiBase if configured
  useEffect(() => {
    let mounted = true;
    loadRecordedExperimentForConfig(DEFAULT_CONFIG, 'prototype_instrumented')
      .then((payload) => {
        if (!mounted) return;
        setExperiment(payload);
        setProgressPct(100);
        setProgressMsg(`Loaded initial recorded artifact (${payload.experiment_name}).`);
      })
      .catch(() => {
        if (!mounted) return;
        setErrorMsg('Failed to load initial recorded artifact.');
      });

    if (initialApiUrl) {
      fetchBackendMetadata(initialApiUrl);
    }
    const keepAliveTimer =
      initialApiUrl && initialApiUrl.startsWith('https://')
        ? window.setInterval(() => {
            fetch(`${initialApiUrl}/api/health`).catch(() => {});
          }, 8 * 60 * 1000)
        : null;
    return () => {
      mounted = false;
      pollAbortRef.current = true;
      if (keepAliveTimer !== null) window.clearInterval(keepAliveTimer);
    };
  }, [initialApiUrl, fetchBackendMetadata]);

  const handleLoadRecordedPreset = async (presetId: string) => {
    setSelectedPresetId(presetId);
    const preset = RECORDED_PRESETS.find((p) => p.id === presetId);
    if (!preset) return;
    setConfig(preset.defaultConfig);
    setRunState('connecting');
    setProgressPct(40);
    setProgressMsg(`Fetching recorded archive ${preset.file}...`);
    setErrorMsg(null);
    try {
      const payload = await loadRecordedExperimentForConfig(preset.defaultConfig, preset.id);
      setExperiment(payload);
      setRunState('completed');
      setProgressPct(100);
      setProgressMsg(`Loaded recorded archive: ${payload.experiment_name}.`);
    } catch (err) {
      setRunState('failed');
      setErrorMsg(err instanceof Error ? err.message : 'Failed to fetch recorded artifact.');
    }
  };

  const handleLoadHistoricalExperiment = async (expId: string) => {
    if (!cleanBase) return;
    setRunState('connecting');
    setProgressPct(50);
    setProgressMsg(`Retrieving saved metrics for ${expId}...`);
    setErrorMsg(null);
    try {
      const res = await fetch(`${cleanBase}/api/experiments/${encodeURIComponent(expId)}/metrics`);
      if (!res.ok) throw new Error(`HTTP ${res.status} retrieving ${expId}`);
      const raw = (await res.json()) as Record<string, unknown>;
      const payload = normalizeRawExperiment(
        raw,
        'live',
        `${cleanBase}/api/experiments/${expId}/metrics`,
        `Loaded historical backend record (${expId}).`
      );
      setExperiment(payload);
      setActiveExpId(expId);
      setRunState('completed');
      setProgressPct(100);
      setProgressMsg(`Loaded historical experiment ${expId} (${payload.history.length} rounds).`);
    } catch (err) {
      setRunState('failed');
      setErrorMsg(err instanceof Error ? err.message : 'Failed to load experiment from backend.');
    }
  };

  const handleStopExperiment = async () => {
    if (!cleanBase || runState !== 'running') return;
    try {
      const res = await fetch(`${cleanBase}/api/simulation/stop`, { method: 'POST' });
      if (!res.ok) throw new Error(`Stop request rejected (${res.status})`);
      pollAbortRef.current = true;
      setRunState('stopped');
      setProgressMsg('Stop signal sent to Python simulation service.');
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to stop running simulation.');
    }
  };

  const handleRunExperiment = async () => {
    if (runState === 'running' || runState === 'connecting' || runState === 'validating') {
      return;
    }

    setErrorMsg(null);
    setRunState('validating');
    setProgressPct(5);
    setProgressMsg('Validating configuration constraints...');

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

    // Clear any stale experiment results when starting a new live run so failed runs never display misleading prior metrics
    setExperiment(null);
    setActiveExpId(null);

    // LIVE PYTHON BACKEND EXECUTION WORKFLOW
    if (!cleanBase) {
      setBackendStatus('offline');
      setRunState('failed');
      setProgressPct(0);
      setErrorMsg(
        'Backend URL required for Live Experiment Mode. Set VITE_API_BASE_URL in Netlify or enter your deployed HTTPS FastAPI URL above.'
      );
      return;
    }

    setRunState('connecting');
    setProgressPct(10);
    setProgressMsg(`Connecting to ${cleanBase}/api/health...`);

    const healthy = await fetchBackendMetadata(cleanBase);
    if (!healthy) {
      setRunState('failed');
      setProgressPct(0);
      setErrorMsg(
        cleanBase.startsWith('https://')
          ? `Unable to reach ${cleanBase} from browser (check Render deploy/CORS or wait ~30s if free tier is waking up).`
          : `FastAPI backend unreachable at ${cleanBase}. Start FastAPI locally (uvicorn website.backend.app:app --port 8000) or deploy the backend service.`
      );
      return;
    }

    try {
      const requestBody = {
        ...config,
        experiment_name: `${config.algorithm}_${config.model_name}_${config.partition}_c${config.num_clients}_r${config.rounds}_s${config.seed}`,
        instrument: true,
      };

      const startRes = await fetch(`${cleanBase}/api/simulation/start`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(requestBody),
      });

      if (!startRes.ok) {
        const detail = await startRes.text();
        throw new Error(`Backend rejected start (${startRes.status}): ${detail}`);
      }

      const started = (await startRes.json()) as {
        experiment_id: string;
        status: string;
        message?: string;
      };
      const expId = started.experiment_id;
      setActiveExpId(expId);
      setRunState('running');
      setProgressPct(15);
      setProgressMsg(`Started live run ${expId} (${config.algorithm}, ${config.num_clients} clients, ${config.rounds} rounds)...`);

      // Poll /api/simulation/status until completed, stopped, or error
      pollAbortRef.current = false;
      let finalStatus = 'running';
      let consecutivePollErrors = 0;

      for (let tick = 0; tick < 240; tick++) {
        if (pollAbortRef.current) break;
        await new Promise((resolve) => setTimeout(resolve, 900));
        if (pollAbortRef.current) break;

        let stRes: Response;
        try {
          stRes = await fetch(`${cleanBase}/api/simulation/status`);
        } catch (pollErr) {
          consecutivePollErrors += 1;
          if (consecutivePollErrors >= 4) throw pollErr;
          continue;
        }
        if (!stRes.ok) {
          consecutivePollErrors += 1;
          if (consecutivePollErrors >= 4) throw new Error(`Status poll error (${stRes.status})`);
          continue;
        }
        consecutivePollErrors = 0;
        const st = (await stRes.json()) as {
          status: string;
          experiment_id?: string;
          current_round: number;
          total_rounds: number;
          progress_pct: number;
          message?: string;
          error?: string;
          history?: ExperimentPayload['history'];
        };

        setProgressPct(Math.max(15, Math.round(st.progress_pct ?? 0)));
        if (st.message) setProgressMsg(st.message);

        // Stream live interim round curves to 2D graph while executing
        if (Array.isArray(st.history) && st.history.length > 0) {
          setExperiment({
            sourceMode: 'live',
            artifactFile: `${cleanBase}/api/experiments/${expId}/metrics (in progress)`,
            experiment_id: expId,
            experiment_name: requestBody.experiment_name,
            device: 'running',
            partition_type: config.partition,
            datasetType: 'Synthetic',
            config: requestBody,
            history: st.history,
            client_history: [],
            final_test_metrics: {},
          });
        }

        finalStatus = st.status;
        if (st.status === 'error') {
          throw new Error(st.error || 'Simulation failed on backend.');
        }
        if (st.status === 'completed' || st.status === 'stopped') {
          break;
        }
      }

      if (finalStatus === 'stopped' || pollAbortRef.current) {
        setRunState('stopped');
        await fetchBackendMetadata(cleanBase);
        return;
      }

      if (finalStatus !== 'completed') {
        throw new Error('Polling timed out before simulation reported completion.');
      }

      // Fetch full persisted metrics by unique experiment_id
      const metricsRes = await fetch(`${cleanBase}/api/experiments/${encodeURIComponent(expId)}/metrics`);
      if (!metricsRes.ok) {
        throw new Error(`Completed run ${expId} failed metrics retrieval (HTTP ${metricsRes.status}).`);
      }
      const rawMetrics = (await metricsRes.json()) as Record<string, unknown>;
      const payload = normalizeRawExperiment(
        rawMetrics,
        'live',
        `${cleanBase}/api/experiments/${expId}/metrics`,
        `Executed live by Python backend (${expId}).`
      );
      setExperiment(payload);
      setRunState('completed');
      setProgressPct(100);
      setProgressMsg(`Completed ${expId} · Final Test Accuracy: ${((payload.final_accuracy ?? 0) * 100).toFixed(2)}%`);
      await fetchBackendMetadata(cleanBase);
    } catch (err) {
      setRunState('failed');
      setProgressPct(0);
      setErrorMsg(err instanceof Error ? err.message : 'Live experiment execution failed.');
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

  const selectableAlgorithms =
    liveAlgorithms.length > 0
      ? liveAlgorithms.filter((a) => ['FedAvg', 'FCCL', 'FCCL+', 'FedHARM', 'FedFoA'].includes(a.name))
      : ['FedAvg', 'FCCL', 'FCCL+', 'FedHARM', 'FedFoA'].map((name) => ({
          name,
          implemented: true,
          status: 'SUPPORTED',
        }));

  const runnableDatasets =
    liveDatasets.length > 0
      ? liveDatasets
      : [{ id: 'SyntheticDomainDataset', name: 'SyntheticDomainDataset', available: true }];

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
              Section H · Live Python Experiment Studio
            </span>
            <h2 className="mt-2 text-3xl font-bold tracking-tight text-[var(--ink-primary)] sm:text-4xl">
              Experiment Analytics &amp; Dual-Dimension Telemetry
            </h2>
            <p className="mt-3 text-sm leading-relaxed text-[var(--ink-secondary)] sm:text-base">
              Execute real Federated Learning runs against the FastAPI backend (<code className="font-mono text-xs text-[var(--accent)]">POST /api/simulation/start</code>) or inspect saved archive artifacts, then explore each experiment in synchronized <strong className="text-[var(--ink-primary)]">2D</strong> and <strong className="text-[var(--ink-primary)]">3D</strong> coordinates.
            </p>
          </div>

          <div className="inline-flex rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-1.5">
            <button
              type="button"
              onClick={() => {
                setMode('live');
                setErrorMsg(null);
              }}
              className={`inline-flex items-center gap-2 rounded-xl px-4 py-2 text-xs font-medium transition ${
                mode === 'live'
                  ? 'border border-[var(--border-accent)] bg-[var(--accent-soft)] text-[var(--accent)]'
                  : 'text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
              }`}
            >
              <Server className="h-3.5 w-3.5" />
              Live Backend Mode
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
          {/* LEFT CONSOLE: Config + Backend + Execute */}
          <div className="surface-card flex flex-col justify-between rounded-3xl p-6 lg:col-span-4">
            <div className="space-y-4">
              {mode === 'live' ? (
                <div className="space-y-2.5 rounded-2xl border border-[var(--border-hairline)] bg-[#080c0a] p-3.5">
                  <div className="flex items-center justify-between">
                    <span className="font-mono text-[10px] uppercase tracking-wider text-[var(--accent)]">
                      FastAPI Endpoint
                    </span>
                    <span
                      className={`font-mono text-[10px] ${
                        backendStatus === 'connected'
                          ? 'text-[var(--accent)]'
                          : backendStatus === 'waking'
                          ? 'text-amber-300'
                          : backendStatus === 'offline'
                          ? 'text-rose-400'
                          : 'text-[var(--ink-muted)]'
                      }`}
                    >
                      {backendStatus === 'connected'
                        ? '● Connected'
                        : backendStatus === 'waking'
                        ? '◐ Waking API...'
                        : backendStatus === 'offline'
                        ? '● Offline'
                        : '○ Ready to Connect'}
                    </span>
                  </div>

                  <input
                    type="url"
                    value={apiUrl}
                    onChange={(e) => setApiUrl(e.target.value)}
                    placeholder="https://federated-learning-research-api.onrender.com"
                    className="w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 font-mono text-[11px] text-[var(--ink-primary)]"
                  />

                  <div className="flex gap-2">
                    <button
                      type="button"
                      onClick={() => cleanBase && fetchBackendMetadata(cleanBase)}
                      className="flex-1 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] py-1.5 font-mono text-[11px] text-[var(--ink-secondary)] hover:border-[var(--accent)]"
                    >
                      Connect &amp; Sync
                    </button>
                    {isLocalBrowser && !apiUrl && (
                      <button
                        type="button"
                        onClick={() => {
                          const localUrl = 'http://127.0.0.1:8000';
                          setApiUrl(localUrl);
                          fetchBackendMetadata(localUrl);
                        }}
                        className="rounded-lg border border-[var(--border-accent)] bg-[var(--accent-soft)] px-2.5 py-1.5 font-mono text-[10px] text-[var(--accent)]"
                      >
                        Local :8000
                      </button>
                    )}
                  </div>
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

            {/* Run / Stop Buttons + Live Progress Console */}
            <div className="mt-5 space-y-3 border-t border-[var(--border-hairline)] pt-4">
              <div className="flex gap-2">
                <button
                  type="button"
                  disabled={!validation.valid || runState === 'running' || runState === 'connecting' || runState === 'validating'}
                  onClick={handleRunExperiment}
                  className="glass-button-primary flex-1 disabled:opacity-45"
                >
                  <Play className="h-4 w-4" />
                  {mode === 'recorded'
                    ? 'Load Archive'
                    : runState === 'running'
                    ? 'Running...'
                    : runState === 'connecting'
                    ? 'Connecting...'
                    : 'Run Experiment'}
                </button>

                {runState === 'running' && (
                  <button
                    type="button"
                    onClick={handleStopExperiment}
                    className="glass-button border-rose-500/40 px-4 text-rose-300"
                    title="Stop simulation"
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
                    <span
                      className={`rounded-full border px-2.5 py-0.5 font-mono text-[10px] uppercase ${
                        experiment?.sourceMode === 'live'
                          ? 'border-[var(--border-accent)] bg-[var(--accent-soft)] text-[var(--accent)]'
                          : 'border-[var(--border-hairline)] bg-[var(--accent-champagne-soft)] text-[var(--accent-champagne)]'
                      }`}
                    >
                      {experiment
                        ? experiment.sourceMode === 'live'
                          ? experiment.matchNote?.includes('historical')
                            ? 'Historical Backend Record'
                            : 'Live Python Run'
                          : 'Historical Recorded Archive'
                        : runState === 'failed'
                        ? 'Execution Failed'
                        : 'Awaiting Run'}
                    </span>
                    <span className="font-mono text-xs text-[var(--ink-muted)]">
                      {experiment?.experiment_id ?? (activeExpId ?? '—')}
                    </span>
                  </div>
                  <h3 className="mt-1.5 text-lg font-bold text-[var(--ink-primary)] sm:text-xl">
                    {experiment?.experiment_name ??
                      (runState === 'failed'
                        ? 'Live Experiment Unavailable / Failed'
                        : 'No Active Live Experiment Result')}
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
                <div className="flex h-[380px] flex-col items-center justify-center rounded-2xl border border-[var(--border-hairline)] bg-[#080c0a] p-8 text-center">
                  <AlertCircle
                    className={`h-8 w-8 ${
                      runState === 'failed' ? 'text-rose-400' : 'text-[var(--accent)]'
                    }`}
                  />
                  <div className="mt-3 font-mono text-xs uppercase tracking-wider text-[var(--ink-primary)]">
                    {runState === 'failed'
                      ? 'Backend Connection / Execution Error'
                      : 'Initializing Live Run'}
                  </div>
                  <p className="mt-2 max-w-md text-xs leading-relaxed text-[var(--ink-secondary)]">
                    {errorMsg ?? progressMsg}
                  </p>
                  <button
                    type="button"
                    onClick={() => {
                      setMode('recorded');
                      handleLoadRecordedPreset(selectedPresetId);
                    }}
                    className="glass-button mt-5 text-xs"
                  >
                    <Database className="h-3.5 w-3.5 text-[var(--accent)]" />
                    Explore Recorded Archives Separately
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

        {/* EXPERIMENT HISTORY LEDGER (Backend-synced when connected) */}
        <div className="surface-card mt-6 rounded-3xl p-6">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <History className="h-4 w-4 text-[var(--accent)]" />
              <h3 className="text-base font-bold text-[var(--ink-primary)]">
                Experiment History Registry
              </h3>
              <span className="font-mono text-[11px] text-[var(--ink-muted)]">
                {backendStatus === 'connected'
                  ? `(${historyList.length} live backend records)`
                  : '(Connect FastAPI backend to load live history, or click a Recorded Archive below)'}
              </span>
            </div>
            {cleanBase && (
              <button
                type="button"
                onClick={() => fetchBackendMetadata(cleanBase)}
                className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-hairline)] bg-[#080c0a] px-3 py-1 font-mono text-[11px] text-[var(--ink-secondary)] hover:border-[var(--accent)]"
              >
                <RefreshCw className="h-3 w-3" /> Refresh
              </button>
            )}
          </div>

          {backendStatus === 'connected' && historyList.length > 0 ? (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-[var(--border-hairline)] font-mono text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
                    <th className="py-2.5 pr-4">Experiment ID</th>
                    <th className="py-2.5 pr-4">Algorithm</th>
                    <th className="py-2.5 pr-4">Model</th>
                    <th className="py-2.5 pr-4">Clients / Rounds</th>
                    <th className="py-2.5 pr-4">Seed</th>
                    <th className="py-2.5 pr-4">Final Acc</th>
                    <th className="py-2.5">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-hairline)]">
                  {historyList.map((row) => (
                    <tr key={row.experiment_id} className="hover:bg-white/[0.02]">
                      <td className="py-2.5 pr-4 font-mono text-[11px] text-[var(--ink-primary)]">
                        {row.experiment_name}
                      </td>
                      <td className="py-2.5 pr-4 font-mono text-[var(--accent)]">
                        {row.algorithm}
                      </td>
                      <td className="py-2.5 pr-4 font-mono text-[var(--ink-secondary)]">
                        {row.model_name}
                      </td>
                      <td className="py-2.5 pr-4 font-mono text-[var(--ink-secondary)]">
                        {row.num_clients} × {row.rounds}
                      </td>
                      <td className="py-2.5 pr-4 font-mono text-[var(--ink-muted)]">
                        {row.seed}
                      </td>
                      <td className="py-2.5 pr-4 font-mono font-bold text-[var(--ink-primary)]">
                        {(row.final_accuracy * 100).toFixed(2)}%
                      </td>
                      <td className="py-2.5">
                        <button
                          type="button"
                          onClick={() => handleLoadHistoricalExperiment(row.experiment_id)}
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
          ) : (
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
              {RECORDED_PRESETS.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  onClick={() => handleLoadRecordedPreset(p.id)}
                  className={`rounded-2xl border p-3.5 text-left transition ${
                    selectedPresetId === p.id && experiment?.sourceMode === 'recorded'
                      ? 'border-[var(--accent)] bg-[var(--accent-soft)]'
                      : 'border-[var(--border-hairline)] bg-[#080c0a] hover:border-[var(--border-strong)]'
                  }`}
                >
                  <div className="text-xs font-semibold text-[var(--ink-primary)]">
                    {p.label.split(' · ')[0]}
                  </div>
                  <div className="mt-1 font-mono text-[10px] text-[var(--ink-muted)]">
                    {p.subtitle}
                  </div>
                </button>
              ))}
            </div>
          )}
        </div>
      </div>
    </section>
  );
};
