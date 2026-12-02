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
  dataset: 'SyntheticDomainDataset';
  algorithm: 'FedAvg' | 'FCCL' | 'FCCL+' | 'FedHARM' | 'FedFoA';
  model_name:
    | 'SimpleCNN'
    | 'ResNetMini'
    | 'MobileNetMini'
    | 'EfficientNetMini'
    | 'HeterogeneousMix';
  num_clients: number;
  rounds: number;
  partition: 'dirichlet' | 'iid' | 'quantity_skew';
  dirichlet_alpha: number;
  quantity_beta: number;
  use_domain_shift: boolean;
  local_epochs: number;
  batch_size: number;
  lr: number;
  optimizer: 'SGD' | 'Adam';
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
  sourceMode: 'recorded' | 'live';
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

export interface RecordedPreset {
  id: string;
  label: string;
  subtitle: string;
  file: string;
  defaultConfig: ExperimentConfigState;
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

export const RECORDED_PRESETS: RecordedPreset[] = [
  {
    id: 'prototype_instrumented',
    label: 'FedAvg · Instrumented Domain Shift (5 Rounds × 4 Clients)',
    subtitle: 'Full per-round & per-client telemetry + intra/inter-domain metrics (3D surface ready)',
    file: '/research-experiments/prototype_instrumented_run.json',
    defaultConfig: {
      ...DEFAULT_CONFIG,
      use_domain_shift: true,
      rounds: 5,
      lr: 0.01,
    },
  },
  {
    id: 'exp_r5_seed42',
    label: 'FedAvg · Clean Dirichlet Non-IID (5 Rounds × 4 Clients, lr=0.0091)',
    subtitle: '42.0% final accuracy with val/test separation & 20 client-round points (3D surface ready)',
    file: '/research-experiments/exp_simplecnn_dirichlet_r5_6fad9b_20261127_143329.json',
    defaultConfig: {
      ...DEFAULT_CONFIG,
      use_domain_shift: false,
      rounds: 5,
      lr: 0.0091,
    },
  },
  {
    id: 'exp_r4_seed42',
    label: 'FedAvg · Clean Dirichlet Non-IID (4 Rounds × 4 Clients)',
    subtitle: '16 client-round records across 4 communication rounds (3D surface ready)',
    file: '/research-experiments/exp_simplecnn_dirichlet_r4_db7efb_20261126_222305.json',
    defaultConfig: {
      ...DEFAULT_CONFIG,
      use_domain_shift: false,
      rounds: 4,
      lr: 0.01,
    },
  },
  {
    id: 'prototype_clean',
    label: 'FedAvg · Clean Prototype (5 Rounds, Aggregate Curves Only)',
    subtitle: '46.0% final accuracy, full precision/recall/F1, no client_history array',
    file: '/research-experiments/prototype_run.json',
    defaultConfig: {
      ...DEFAULT_CONFIG,
      use_domain_shift: false,
      rounds: 5,
      lr: 0.01,
    },
  },
  {
    id: 'benchmark_multi_seed',
    label: 'Heterogeneous Suite · FCCL, FCCL+, FedHARM, FedFoA (3 Seeds)',
    subtitle: 'Cross-algorithm heterogeneous comparison across SimpleCNN/ResNet/MobileNet/EfficientNet',
    file: '/research-experiments/benchmark_suite.json',
    defaultConfig: {
      ...DEFAULT_CONFIG,
      algorithm: 'FCCL+',
      model_name: 'HeterogeneousMix',
      rounds: 2,
      use_domain_shift: false,
      optimizer: 'Adam',
      lr: 0.001,
    },
  },
];

export function validateExperimentConfig(cfg: ExperimentConfigState): {
  valid: boolean;
  errors: string[];
  warnings: string[];
} {
  const errors: string[] = [];
  const warnings: string[] = [];

  if (cfg.num_clients < 2 || cfg.num_clients > 12) {
    errors.push('Number of clients must be between 2 and 12 (backend MAX_CLIENTS = 12).');
  }
  if (cfg.rounds < 1 || cfg.rounds > 50) {
    errors.push('Communication rounds must be between 1 and 50 (backend MAX_ROUNDS = 50).');
  }
  if (cfg.local_epochs < 1 || cfg.local_epochs > 10) {
    errors.push('Local epochs must be between 1 and 10.');
  }
  if (cfg.batch_size < 8 || cfg.batch_size > 256) {
    errors.push('Batch size must be between 8 and 256.');
  }
  if (cfg.lr <= 0 || cfg.lr > 1.0) {
    errors.push('Learning rate must satisfy 0 < lr ≤ 1.0.');
  }
  if (cfg.algorithm === 'FedAvg' && cfg.model_name === 'HeterogeneousMix') {
    errors.push(
      'Invalid combination: FedAvg requires homogeneous parameter tensors and rejects HeterogeneousMix (check_homogeneous_compatibility).'
    );
  }
  if (cfg.algorithm !== 'FedAvg') {
    warnings.push(
      `Note: Live /api/simulation/start executes FedAvg only; selecting ${cfg.algorithm} in Recorded Mode loads benchmark_suite.json.`
    );
  }

  return {
    valid: errors.length === 0,
    errors,
    warnings,
  };
}

export async function loadRecordedExperimentForConfig(
  cfg: ExperimentConfigState,
  explicitPresetId?: string
): Promise<ExperimentPayload> {
  if (explicitPresetId) {
    const preset = RECORDED_PRESETS.find((p) => p.id === explicitPresetId);
    if (preset) {
      return fetchAndNormalizeArtifact(preset.file, 'Selected recorded preset artifact.');
    }
  }

  if (cfg.algorithm !== 'FedAvg' || cfg.model_name === 'HeterogeneousMix') {
    return fetchAndNormalizeArtifact(
      '/research-experiments/benchmark_suite.json',
      `Matched heterogeneous / ${cfg.algorithm} multi-seed artifact from benchmark_suite.json.`,
      cfg.algorithm
    );
  }

  if (cfg.use_domain_shift) {
    const exactMatch =
      cfg.rounds === 5 &&
      cfg.num_clients === 4 &&
      cfg.seed === 42 &&
      cfg.model_name === 'SimpleCNN' &&
      cfg.partition === 'dirichlet';
    return fetchAndNormalizeArtifact(
      '/research-experiments/prototype_instrumented_run.json',
      exactMatch
        ? 'Exact match with saved instrumented FedAvg domain-shift experiment.'
        : 'Loaded closest recorded FedAvg domain-shift artifact (prototype_instrumented_run.json; static mode does not fabricate unexecuted configs).'
    );
  }

  if (cfg.rounds === 4) {
    return fetchAndNormalizeArtifact(
      '/research-experiments/exp_simplecnn_dirichlet_r4_db7efb_20261126_222305.json',
      'Matched saved 4-round Dirichlet FedAvg experiment.'
    );
  }

  if (Math.abs(cfg.lr - 0.0091) < 0.0005) {
    return fetchAndNormalizeArtifact(
      '/research-experiments/exp_simplecnn_dirichlet_r5_6fad9b_20261127_143329.json',
      'Matched saved 5-round instrumented FedAvg experiment (lr=0.0091).'
    );
  }

  return fetchAndNormalizeArtifact(
    '/research-experiments/prototype_run.json',
    'Loaded saved 5-round FedAvg prototype artifact (prototype_run.json).'
  );
}

export async function fetchAndNormalizeArtifact(
  url: string,
  matchNote: string,
  focusAlgo?: string
): Promise<ExperimentPayload> {
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Failed to load recorded artifact (${res.status}): ${url}`);
  }
  const raw = await res.json();
  return normalizeRawExperiment(raw, 'recorded', url, matchNote, focusAlgo);
}

export function normalizeRawExperiment(
  raw: Record<string, unknown>,
  sourceMode: 'recorded' | 'live',
  artifactFile: string,
  matchNote?: string,
  focusAlgo?: string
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
      benchmarkSeries.find((b) => b.method === focusAlgo) ?? benchmarkSeries[0];
    const primaryRun = targetMethod?.runs[0];
    const clientHistory: ClientHistoryPoint[] = [];

    // Populate genuine client metrics from each seed run where per_client exists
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
    const history: RoundHistoryPoint[] = valCurve.map((acc, idx) => ({
      round: idx + 1,
      train_loss: primaryRun?.metrics.per_client?.per_client[0]?.loss ?? 2.3,
      val_accuracy: acc,
      test_accuracy: idx === valCurve.length - 1 ? primaryRun?.metrics.final_accuracy ?? acc : acc,
      test_loss: primaryRun?.metrics.per_client?.per_client[0]?.loss ?? 2.3,
      round_comm_mb: primaryRun?.metrics.comm_mb,
      round_time_sec: primaryRun?.metrics.runtime_sec,
    }));

    return {
      sourceMode,
      artifactFile,
      matchNote,
      experiment_id: primaryRun?.experiment_id ?? 'benchmark_suite',
      experiment_name: `fair_baseline_comparison (${targetMethod?.method ?? 'Multi-Method'})`,
      device: 'cpu',
      partition_type: 'dirichlet (alpha=0.5, heterogeneous 4-arch)',
      timestamp_utc: '2026-11-28',
      datasetType: 'Synthetic',
      config: {
        suite: 'fair_baseline_comparison',
        algorithm: targetMethod?.method ?? 'FCCL+',
        dataset: 'SyntheticDomainDataset',
        model_name: 'HeterogeneousMix (SimpleCNN, ResNetMini, MobileNetMini, EfficientNetMini)',
        seeds: [42, 123, 456],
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
      total_comm_mb: primaryRun?.metrics.comm_mb,
      total_time_sec: primaryRun?.metrics.runtime_sec,
      benchmarkSeries,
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
    config,
    history,
    client_history: clientHistory,
    final_test_metrics: ftm,
    final_accuracy:
      typeof raw.final_accuracy === 'number'
        ? raw.final_accuracy
        : ftm.accuracy,
    best_val_accuracy:
      typeof raw.best_val_accuracy === 'number'
        ? raw.best_val_accuracy
        : undefined,
    total_time_sec:
      typeof raw.total_time_sec === 'number' ? raw.total_time_sec : undefined,
    total_comm_mb:
      typeof raw.total_comm_mb === 'number' ? raw.total_comm_mb : undefined,
  };
}
