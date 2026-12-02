export interface RoundHistoryPoint {
  round: number;
  train_loss: number;
  val_accuracy?: number;
  val_loss?: number;
  test_accuracy: number;
  test_loss: number;
  macro_f1?: number;
  upload_mb?: number;
  broadcast_mb?: number;
  round_comm_mb?: number;
  round_time_sec?: number;
}

export interface ClientHistoryPoint {
  round: number;
  client_id: number;
  num_samples: number;
  train_loss: number;
  local_val_accuracy?: number;
  local_val_loss?: number;
  local_test_accuracy?: number;
  local_test_loss?: number;
  intra_domain_accuracy?: number;
  inter_domain_accuracy?: number;
}

export interface FinalTestMetrics {
  accuracy?: number;
  loss?: number;
  balanced_accuracy?: number;
  macro_precision?: number;
  macro_recall?: number;
  macro_f1?: number;
  weighted_f1?: number;
  roc_auc_ovr?: number;
  ece?: number;
  brier_score?: number;
}

export interface ExperimentConfigState {
  dataset: string;
  algorithm: string;
  model_name: string;
  num_clients: number;
  rounds: number;
  partition: string;
  dirichlet_alpha: number;
  quantity_beta: number;
  use_domain_shift: boolean;
  local_epochs: number;
  batch_size: number;
  lr: number;
  optimizer: string;
  seed: number;
}

export interface BenchmarkMethodEntry {
  method: string;
  runs: {
    experiment_id: string;
    seed: number;
    metrics: {
      final_accuracy: number;
      macro_f1: number;
      comm_mb: number;
      runtime_sec: number;
      val_curve?: number[];
      per_client?: {
        per_client: {
          client_id: number;
          accuracy: number;
          macro_f1: number;
          loss: number;
        }[];
      };
    };
  }[];
}

export interface ExperimentPayload {
  sourceMode: 'recorded';
  artifactFile: string;
  matchNote?: string;
  experiment_id: string;
  experiment_name: string;
  device: string;
  partition_type: string;
  timestamp_utc?: string;
  datasetType: 'Synthetic';
  config: Record<string, unknown>;
  history: RoundHistoryPoint[];
  client_history: ClientHistoryPoint[];
  final_test_metrics: FinalTestMetrics;
  final_accuracy?: number;
  best_val_accuracy?: number;
  total_time_sec?: number;
  total_comm_mb?: number;
  benchmarkSeries?: BenchmarkMethodEntry[];
}

export interface ArchiveCatalogEntry {
  id: string;
  experiment_name: string;
  file: string;
  source_type?: string;
  final_accuracy: number;
  has_client_history: boolean;
  rounds_count?: number;
  caseName?: string;
  regimeKey?: 'iid' | 'label_skew' | 'quantity_skew' | 'domain_shift';
  focusAlgo?: string;
  focusSeed?: number;
  config: ExperimentConfigState;
}

export interface CompatibleFieldOptions {
  datasets: string[];
  algorithms: string[];
  models: string[];
  num_clients: number[];
  rounds: number[];
  partitions: string[];
  dirichlet_alphas: number[];
  quantity_betas: number[];
  local_epochs: number[];
  batch_sizes: number[];
  lrs: number[];
  optimizers: string[];
  seeds: number[];
  domain_shifts: boolean[];
}

export const DEFAULT_CONFIG: ExperimentConfigState = {
  dataset: 'SyntheticDomainDataset',
  algorithm: 'FedAvg',
  model_name: 'SimpleCNN',
  num_clients: 4,
  rounds: 5,
  partition: 'dirichlet',
  dirichlet_alpha: 0.5,
  quantity_beta: 0.5,
  use_domain_shift: true,
  local_epochs: 2,
  batch_size: 32,
  lr: 0.01,
  optimizer: 'SGD',
  seed: 42,
};

export const CONFIG_FIELD_ORDER: (keyof ExperimentConfigState)[] = [
  'dataset',
  'algorithm',
  'model_name',
  'num_clients',
  'rounds',
  'partition',
  'dirichlet_alpha',
  'quantity_beta',
  'local_epochs',
  'batch_size',
  'lr',
  'optimizer',
  'seed',
  'use_domain_shift',
];

const ARCHIVE_MANIFEST_URL = '/research-experiments/archive_manifest.json';

const jsonArtifactCache = new Map<string, Promise<Record<string, unknown>>>();

export function fetchCachedArtifactJson(url: string): Promise<Record<string, unknown>> {
  const existing = jsonArtifactCache.get(url);
  if (existing) return existing;
  const req = fetch(url).then(async (res) => {
    if (!res.ok) {
      jsonArtifactCache.delete(url);
      throw new Error(`Failed to load recorded artifact (${res.status}): ${url}`);
    }
    return (await res.json()) as Record<string, unknown>;
  });
  jsonArtifactCache.set(url, req);
  return req;
}

export async function loadArchiveCatalog(): Promise<ArchiveCatalogEntry[]> {
  const manifest = await fetchCachedArtifactJson(ARCHIVE_MANIFEST_URL);
  const entries = Array.isArray(manifest.entries) ? (manifest.entries as ArchiveCatalogEntry[]) : [];
  if (entries.length === 0) {
    throw new Error('Archive manifest contains no recorded experiments.');
  }
  return entries;
}

function valuesEqual(a: string | number | boolean, b: string | number | boolean): boolean {
  if (typeof a === 'number' && typeof b === 'number') {
    return Math.abs(a - b) < 1e-6;
  }
  return a === b;
}

function uniqueSortedStrings(vals: string[]): string[] {
  return Array.from(new Set(vals)).sort((a, b) => a.localeCompare(b));
}

function uniqueSortedNumbers(vals: number[]): number[] {
  return Array.from(new Set(vals)).sort((a, b) => a - b);
}

function uniqueBooleans(vals: boolean[]): boolean[] {
  const hasFalse = vals.includes(false);
  const hasTrue = vals.includes(true);
  const out: boolean[] = [];
  if (hasFalse) out.push(false);
  if (hasTrue) out.push(true);
  return out;
}

export function snapNumberToSupported(target: number, supported: number[]): number {
  if (supported.length === 0) return target;
  let best = supported[0];
  let bestDist = Math.abs(target - best);
  for (let i = 1; i < supported.length; i++) {
    const dist = Math.abs(target - supported[i]);
    if (dist < bestDist) {
      best = supported[i];
      bestDist = dist;
    }
  }
  return best;
}

function filterUpToField(
  entries: ArchiveCatalogEntry[],
  cfg: ExperimentConfigState,
  stopIndex: number
): ArchiveCatalogEntry[] {
  let subset = entries;
  for (let i = 0; i < stopIndex; i++) {
    const field = CONFIG_FIELD_ORDER[i];
    const nextSubset = subset.filter((e) => valuesEqual(e.config[field], cfg[field]));
    if (nextSubset.length > 0) {
      subset = nextSubset;
    }
  }
  return subset;
}

export function getCompatibleFieldOptions(
  entries: ArchiveCatalogEntry[],
  cfg: ExperimentConfigState
): CompatibleFieldOptions {
  if (entries.length === 0) {
    return {
      datasets: [],
      algorithms: [],
      models: [],
      num_clients: [],
      rounds: [],
      partitions: [],
      dirichlet_alphas: [],
      quantity_betas: [],
      local_epochs: [],
      batch_sizes: [],
      lrs: [],
      optimizers: [],
      seeds: [],
      domain_shifts: [],
    };
  }

  const s0 = entries;
  const s1 = filterUpToField(entries, cfg, 1);
  const s2 = filterUpToField(entries, cfg, 2);
  const s3 = filterUpToField(entries, cfg, 3);
  const s4 = filterUpToField(entries, cfg, 4);
  const s5 = filterUpToField(entries, cfg, 5);
  const s6 = filterUpToField(entries, cfg, 6);
  const s7 = filterUpToField(entries, cfg, 7);
  const s8 = filterUpToField(entries, cfg, 8);
  const s9 = filterUpToField(entries, cfg, 9);
  const s10 = filterUpToField(entries, cfg, 10);
  const s11 = filterUpToField(entries, cfg, 11);
  const s12 = filterUpToField(entries, cfg, 12);
  const s13 = filterUpToField(entries, cfg, 13);

  return {
    datasets: uniqueSortedStrings(s0.map((e) => e.config.dataset)),
    algorithms: uniqueSortedStrings(s1.map((e) => e.config.algorithm)),
    models: uniqueSortedStrings(s2.map((e) => e.config.model_name)),
    num_clients: uniqueSortedNumbers(s3.map((e) => e.config.num_clients)),
    rounds: uniqueSortedNumbers(s4.map((e) => e.config.rounds)),
    partitions: uniqueSortedStrings(s5.map((e) => e.config.partition)),
    dirichlet_alphas: uniqueSortedNumbers(s6.map((e) => e.config.dirichlet_alpha)),
    quantity_betas: uniqueSortedNumbers(s7.map((e) => e.config.quantity_beta)),
    local_epochs: uniqueSortedNumbers(s8.map((e) => e.config.local_epochs)),
    batch_sizes: uniqueSortedNumbers(s9.map((e) => e.config.batch_size)),
    lrs: uniqueSortedNumbers(s10.map((e) => e.config.lr)),
    optimizers: uniqueSortedStrings(s11.map((e) => e.config.optimizer)),
    seeds: uniqueSortedNumbers(s12.map((e) => e.config.seed)),
    domain_shifts: uniqueBooleans(s13.map((e) => e.config.use_domain_shift)),
  };
}

export function reconcileConfigForChange<K extends keyof ExperimentConfigState>(
  entries: ArchiveCatalogEntry[],
  prevCfg: ExperimentConfigState,
  changedField: K,
  rawValue: ExperimentConfigState[K]
): ExperimentConfigState {
  if (entries.length === 0) return prevCfg;

  const changedIdx = CONFIG_FIELD_ORDER.indexOf(changedField);
  const preSubset = filterUpToField(entries, prevCfg, Math.max(0, changedIdx));

  let candidateVal: string | number | boolean = rawValue;
  if (typeof rawValue === 'number') {
    const allowedNums = uniqueSortedNumbers(
      preSubset.map((e) => e.config[changedField] as number)
    );
    candidateVal = snapNumberToSupported(rawValue, allowedNums);
  }

  const next: ExperimentConfigState = {
    ...prevCfg,
    [changedField]: candidateVal,
  };

  // Cascade sequentially so every remaining field resolves to a genuine recorded combination
  let subset = entries;
  for (let i = 0; i < CONFIG_FIELD_ORDER.length; i++) {
    const field = CONFIG_FIELD_ORDER[i];
    const currentVal = next[field];
    const matching = subset.filter((e) => valuesEqual(e.config[field], currentVal));
    if (matching.length > 0) {
      subset = matching;
      continue;
    }

    if (typeof currentVal === 'number') {
      const allowed = uniqueSortedNumbers(subset.map((e) => e.config[field] as number));
      const picked = snapNumberToSupported(currentVal, allowed);
      (next[field] as number) = picked;
      subset = subset.filter((e) => valuesEqual(e.config[field], picked));
    } else if (typeof currentVal === 'boolean') {
      const picked = Boolean(subset[0].config[field]);
      (next[field] as boolean) = picked;
      subset = subset.filter((e) => valuesEqual(e.config[field], picked));
    } else {
      const picked = String(subset[0].config[field]);
      (next[field] as string) = picked;
      subset = subset.filter((e) => valuesEqual(e.config[field], picked));
    }
  }

  return next;
}

export function findExactCatalogEntry(
  entries: ArchiveCatalogEntry[],
  cfg: ExperimentConfigState
): ArchiveCatalogEntry | null {
  if (entries.length === 0) return null;
  const exact = entries.find((entry) =>
    CONFIG_FIELD_ORDER.every((field) => valuesEqual(entry.config[field], cfg[field]))
  );
  return exact ?? null;
}

export async function loadExperimentForCatalogEntry(
  entry: ArchiveCatalogEntry
): Promise<ExperimentPayload> {
  return fetchAndNormalizeArtifact(
    entry.file,
    `Verified repository archive (${entry.id}).`,
    {
      focusAlgo: entry.focusAlgo,
      focusSeed: entry.focusSeed,
      caseName: entry.caseName,
      regimeKey: entry.regimeKey,
    }
  );
}

export interface ArtifactNormalizeOptions {
  focusAlgo?: string;
  focusSeed?: number;
  caseName?: string;
  regimeKey?: 'iid' | 'label_skew' | 'quantity_skew' | 'domain_shift';
}

export async function fetchAndNormalizeArtifact(
  url: string,
  matchNote: string,
  optsOrAlgo?: string | ArtifactNormalizeOptions
): Promise<ExperimentPayload> {
  const raw = await fetchCachedArtifactJson(url);
  const opts: ArtifactNormalizeOptions =
    typeof optsOrAlgo === 'string' ? { focusAlgo: optsOrAlgo } : optsOrAlgo ?? {};
  return normalizeRawExperiment(raw, 'recorded', url, matchNote, opts);
}

export function normalizeRawExperiment(
  raw: Record<string, unknown>,
  sourceMode: 'recorded',
  artifactFile: string,
  matchNote?: string,
  opts: ArtifactNormalizeOptions = {}
): ExperimentPayload {
  // Handle benchmark_suite.json shape
  if (raw.suite === 'fair_baseline_comparison' && Array.isArray(raw.runs)) {
    const runs = raw.runs as Array<{
      experiment_id: string;
      method: string;
      seed: number;
      status: string;
      metrics: {
        final_accuracy: number;
        macro_f1: number;
        comm_mb: number;
        runtime_sec: number;
        val_curve?: number[];
        per_client?: {
          per_client: {
            client_id: number;
            accuracy: number;
            macro_f1: number;
            loss: number;
          }[];
        };
      };
    }>;

    const grouped = new Map<string, BenchmarkMethodEntry>();
    runs.forEach((r) => {
      if (r.status !== 'completed') return;
      if (!grouped.has(r.method)) {
        grouped.set(r.method, { method: r.method, runs: [] });
      }
      grouped.get(r.method)!.runs.push({
        experiment_id: r.experiment_id,
        seed: r.seed,
        metrics: r.metrics,
      });
    });

    const benchmarkSeries = Array.from(grouped.values());
    const targetMethod =
      benchmarkSeries.find((b) => b.method === opts.focusAlgo) ?? benchmarkSeries[0];
    const primaryRun =
      (opts.focusSeed !== undefined
        ? targetMethod?.runs.find((r) => r.seed === opts.focusSeed)
        : undefined) ?? targetMethod?.runs[0];
    const clientHistory: ClientHistoryPoint[] = [];

    targetMethod?.runs.forEach((sr, sIdx) => {
      sr.metrics.per_client?.per_client.forEach((pc) => {
        clientHistory.push({
          round: sIdx + 1,
          client_id: pc.client_id,
          num_samples: 48,
          train_loss: pc.loss,
          local_test_accuracy: pc.accuracy,
          local_val_accuracy: pc.accuracy,
        });
      });
    });

    const valCurve = primaryRun?.metrics.val_curve ?? [];
    const perClient0Loss = primaryRun?.metrics.per_client?.per_client[0]?.loss ?? 2.3;
    const history: RoundHistoryPoint[] = valCurve.map((acc, idx) => ({
      round: idx + 1,
      train_loss: perClient0Loss,
      val_accuracy: acc,
      val_loss: perClient0Loss,
      test_accuracy: idx === valCurve.length - 1 ? primaryRun?.metrics.final_accuracy ?? acc : acc,
      test_loss: perClient0Loss,
      round_comm_mb:
        valCurve.length > 0 && primaryRun?.metrics.comm_mb !== undefined
          ? primaryRun.metrics.comm_mb / valCurve.length
          : undefined,
      round_time_sec:
        valCurve.length > 0 && primaryRun?.metrics.runtime_sec !== undefined
          ? primaryRun.metrics.runtime_sec / valCurve.length
          : undefined,
    }));

    return {
      sourceMode,
      artifactFile,
      matchNote,
      experiment_id: primaryRun?.experiment_id ?? 'benchmark_suite',
      experiment_name: `fair_baseline_comparison (${targetMethod?.method ?? 'Multi-Method'}, seed=${primaryRun?.seed ?? 42})`,
      device: 'cpu',
      partition_type: 'dirichlet (alpha=0.5, heterogeneous 4-arch)',
      timestamp_utc: '2026-11-28',
      datasetType: 'Synthetic',
      config: {
        suite: 'fair_baseline_comparison',
        algorithm: targetMethod?.method ?? 'FCCL+',
        dataset: 'SyntheticDomainDataset',
        model_name: 'HeterogeneousMix (SimpleCNN, ResNetMini, MobileNetMini, EfficientNetMini)',
        seed: primaryRun?.seed ?? 42,
        num_clients: 4,
        rounds: 2,
      },
      history,
      client_history: clientHistory,
      final_test_metrics: {
        accuracy: primaryRun?.metrics.final_accuracy,
        macro_f1: primaryRun?.metrics.macro_f1,
      },
      final_accuracy: primaryRun?.metrics.final_accuracy,
      best_val_accuracy: valCurve.length > 0 ? Math.max(...valCurve) : undefined,
      total_comm_mb: primaryRun?.metrics.comm_mb,
      total_time_sec: primaryRun?.metrics.runtime_sec,
      benchmarkSeries,
    };
  }

  // Handle non_iid_suite.json shape
  if (raw.suite === 'controlled_non_iid' && raw.regimes && typeof raw.regimes === 'object') {
    const regimes = raw.regimes as Record<
      string,
      {
        partition: string;
        use_domain_shift: boolean;
        runs: Array<{
          experiment_id: string;
          method: string;
          seed: number;
          metrics: {
            final_accuracy: number;
            macro_f1: number;
            comm_mb: number;
            runtime_sec: number;
            val_curve?: number[];
            per_client?: {
              per_client: {
                client_id: number;
                accuracy: number;
                macro_f1: number;
                loss: number;
              }[];
            };
          };
        }>;
      }
    >;
    const key = opts.regimeKey && regimes[opts.regimeKey] ? opts.regimeKey : 'iid';
    const regime = regimes[key] ?? Object.values(regimes)[0];
    const run =
      (opts.focusSeed !== undefined
        ? regime.runs.find((r) => r.seed === opts.focusSeed)
        : undefined) ?? regime.runs[0];
    const valCurve = run?.metrics.val_curve ?? [];
    const loss0 = run?.metrics.per_client?.per_client[0]?.loss ?? 2.3;
    const history: RoundHistoryPoint[] = valCurve.map((acc, idx) => ({
      round: idx + 1,
      train_loss: loss0,
      val_accuracy: acc,
      val_loss: loss0,
      test_accuracy: idx === valCurve.length - 1 ? run.metrics.final_accuracy : acc,
      test_loss: loss0,
      round_comm_mb: run.metrics.comm_mb / Math.max(1, valCurve.length),
      round_time_sec: run.metrics.runtime_sec / Math.max(1, valCurve.length),
    }));
    const clientHistory: ClientHistoryPoint[] = [];
    regime.runs.forEach((sr, sIdx) => {
      sr.metrics.per_client?.per_client.forEach((pc) => {
        clientHistory.push({
          round: sIdx + 1,
          client_id: pc.client_id,
          num_samples: 48,
          train_loss: pc.loss,
          local_test_accuracy: pc.accuracy,
          local_val_accuracy: pc.accuracy,
        });
      });
    });

    return {
      sourceMode,
      artifactFile,
      matchNote,
      experiment_id: run.experiment_id,
      experiment_name: `controlled_non_iid (${key}, seed=${run.seed})`,
      device: 'cpu',
      partition_type: `${regime.partition}${regime.use_domain_shift ? ' + domain_shift' : ''}`,
      timestamp_utc: '2026-11-28',
      datasetType: 'Synthetic',
      config: {
        suite: 'controlled_non_iid',
        algorithm: run.method,
        dataset: 'SyntheticDomainDataset',
        model_name: 'HeterogeneousMix',
        partition: regime.partition,
        use_domain_shift: regime.use_domain_shift,
        seed: run.seed,
        num_clients: 4,
        rounds: valCurve.length || 2,
      },
      history,
      client_history: clientHistory,
      final_test_metrics: {
        accuracy: run.metrics.final_accuracy,
        macro_f1: run.metrics.macro_f1,
      },
      final_accuracy: run.metrics.final_accuracy,
      best_val_accuracy: valCurve.length > 0 ? Math.max(...valCurve) : undefined,
      total_comm_mb: run.metrics.comm_mb,
      total_time_sec: run.metrics.runtime_sec,
    };
  }

  // Handle domain_shift_investigation.json shape
  if (Array.isArray(raw.cases)) {
    const cases = raw.cases as Array<{
      name: string;
      config: {
        partition: string;
        alpha: number;
        permute_channels: boolean;
        rounds: number;
        local_epochs: number;
        lr: number;
      };
      round_val_accs: number[];
      round_val_losses: number[];
      final_test_accuracy: number;
      final_test_loss: number;
      final_macro_f1: number;
      per_client_final?: Array<{
        client_id: number;
        train_loss: number;
        intra_domain_acc: number;
        inter_domain_acc: number;
        unshifted_test_acc: number;
      }>;
    }>;
    const chosen = (opts.caseName ? cases.find((c) => c.name === opts.caseName) : undefined) ?? cases[0];
    const history: RoundHistoryPoint[] = chosen.round_val_accs.map((acc, idx) => ({
      round: idx + 1,
      train_loss: chosen.round_val_losses[idx] ?? chosen.final_test_loss,
      val_accuracy: acc,
      val_loss: chosen.round_val_losses[idx] ?? chosen.final_test_loss,
      test_accuracy: idx === chosen.round_val_accs.length - 1 ? chosen.final_test_accuracy : acc,
      test_loss: chosen.round_val_losses[idx] ?? chosen.final_test_loss,
    }));
    const clientHistory: ClientHistoryPoint[] = (chosen.per_client_final ?? []).map((pc) => ({
      round: chosen.round_val_accs.length,
      client_id: pc.client_id,
      num_samples: 200,
      train_loss: pc.train_loss,
      local_val_accuracy: pc.intra_domain_acc,
      local_test_accuracy: pc.unshifted_test_acc,
      intra_domain_accuracy: pc.intra_domain_acc,
      inter_domain_accuracy: pc.inter_domain_acc,
    }));

    return {
      sourceMode,
      artifactFile,
      matchNote,
      experiment_id: chosen.name,
      experiment_name: `domain_shift_investigation (${chosen.name})`,
      device: 'cpu',
      partition_type: `${chosen.config.partition}${chosen.config.permute_channels ? ' + channel_perm' : ''}`,
      datasetType: 'Synthetic',
      config: {
        algorithm: 'FedAvg',
        dataset: 'SyntheticDomainDataset',
        model_name: 'SimpleCNN',
        num_clients: (chosen.per_client_final ?? []).length || 4,
        rounds: chosen.config.rounds,
        partition: chosen.config.partition,
        use_domain_shift: chosen.config.permute_channels,
        local_epochs: chosen.config.local_epochs,
        lr: chosen.config.lr,
        seed: 42,
      },
      history,
      client_history: clientHistory,
      final_test_metrics: {
        accuracy: chosen.final_test_accuracy,
        loss: chosen.final_test_loss,
        macro_f1: chosen.final_macro_f1,
      },
      final_accuracy: chosen.final_test_accuracy,
      best_val_accuracy:
        chosen.round_val_accs.length > 0 ? Math.max(...chosen.round_val_accs) : undefined,
    };
  }

  const config = (raw.config as Record<string, unknown>) ?? {};
  const meta = (raw.metadata as Record<string, unknown>) ?? {};
  const ftm = (raw.final_test_metrics as FinalTestMetrics) ?? {};
  const history = Array.isArray(raw.history) ? (raw.history as RoundHistoryPoint[]) : [];
  const clientHistory = Array.isArray(raw.client_history)
    ? (raw.client_history as ClientHistoryPoint[])
    : [];

  return {
    sourceMode,
    artifactFile,
    matchNote,
    experiment_id: String(raw.experiment_id ?? raw.experiment_name ?? 'exp_recorded'),
    experiment_name: String(raw.experiment_name ?? config.experiment_name ?? 'Recorded Experiment'),
    device: String(raw.device ?? 'cpu'),
    partition_type: String(raw.partition_type ?? config.partition ?? 'dirichlet'),
    timestamp_utc: meta.timestamp_utc ? String(meta.timestamp_utc) : undefined,
    datasetType: 'Synthetic',
    config: { algorithm: 'FedAvg', ...config },
    history,
    client_history: clientHistory,
    final_test_metrics: ftm,
    final_accuracy: typeof raw.final_accuracy === 'number' ? raw.final_accuracy : ftm.accuracy,
    best_val_accuracy: typeof raw.best_val_accuracy === 'number' ? raw.best_val_accuracy : undefined,
    total_time_sec: typeof raw.total_time_sec === 'number' ? raw.total_time_sec : undefined,
    total_comm_mb: typeof raw.total_comm_mb === 'number' ? raw.total_comm_mb : undefined,
  };
}
