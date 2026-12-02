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

export interface RecordedPreset {
  id: string;
  label: string;
  subtitle: string;
  file: string;
  caseName?: string;
  regimeKey?: 'iid' | 'label_skew' | 'quantity_skew' | 'domain_shift';
  focusAlgo?: string;
  focusSeed?: number;
  defaultConfig: ExperimentConfigState;
}

export interface ArchiveCatalogEntry {
  id: string;
  experiment_name: string;
  file: string;
  final_accuracy: number;
  has_client_history: boolean;
  strictHyperparams: boolean;
  caseName?: string;
  regimeKey?: 'iid' | 'label_skew' | 'quantity_skew' | 'domain_shift';
  focusAlgo?: string;
  focusSeed?: number;
  config: ExperimentConfigState;
}

export type ArchiveResolutionResult =
  | {
      matched: true;
      entry: ArchiveCatalogEntry;
      payload: ExperimentPayload;
    }
  | {
      matched: false;
      reason: string;
      suggestions: ArchiveCatalogEntry[];
    };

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
    subtitle: '46.0% final accuracy, full precision/recall/F1, aggregate convergence telemetry',
    file: '/research-experiments/prototype_run.json',
    defaultConfig: {
      ...DEFAULT_CONFIG,
      use_domain_shift: false,
      rounds: 5,
      lr: 0.01,
    },
  },
  {
    id: 'exp_r5_c12_shift',
    label: 'FedAvg · Large Fleet Domain Shift (5 Rounds × 12 Clients)',
    subtitle: '60 client-round records across 12 clients under channel permutation (3D surface ready)',
    file: '/research-experiments/exp_fedavg_simplecnn_dirichlet_r5_b7a42e_20261202_040130.json',
    defaultConfig: {
      ...DEFAULT_CONFIG,
      num_clients: 12,
      rounds: 5,
      use_domain_shift: true,
      lr: 0.01,
    },
  },
  {
    id: 'exp_r9_c9_shift',
    label: 'FedAvg · Scaled Trajectory (9 Rounds × 9 Clients, lr=0.0121)',
    subtitle: '81 client-round records across 9 clients and 9 rounds (3D surface ready)',
    file: '/research-experiments/exp_fedavg_simplecnn_dirichlet_r9_90be47_20261202_034659.json',
    defaultConfig: {
      ...DEFAULT_CONFIG,
      num_clients: 9,
      rounds: 9,
      use_domain_shift: true,
      lr: 0.0121,
    },
  },
  {
    id: 'exp_r2_c3_clean',
    label: 'FedAvg · Compact Run (2 Rounds × 3 Clients)',
    subtitle: '6 client-round records under Dirichlet non-IID split (3D surface ready)',
    file: '/research-experiments/exp_fedavg_simplecnn_dirichlet_r2_d3a7b0_20261202_034340.json',
    defaultConfig: {
      ...DEFAULT_CONFIG,
      num_clients: 3,
      rounds: 2,
      use_domain_shift: false,
      lr: 0.01,
    },
  },
  {
    id: 'domain_shift_iid_12r',
    label: 'FedAvg · Diagnostic Clean IID Convergence (12 Rounds × 4 Clients)',
    subtitle: '91.0% held-out accuracy across 12 IID rounds (domain_shift_investigation.json)',
    file: '/research-experiments/domain_shift_investigation.json',
    caseName: '8_diag_no_shift_12rounds',
    defaultConfig: {
      ...DEFAULT_CONFIG,
      partition: 'iid',
      use_domain_shift: false,
      rounds: 12,
      num_clients: 4,
      lr: 0.01,
    },
  },
  {
    id: 'benchmark_multi_seed',
    label: 'Heterogeneous Suite · FCCL, FCCL+, FedHARM, FedFoA (3 Seeds)',
    subtitle: 'Cross-algorithm heterogeneous comparison across SimpleCNN/ResNet/MobileNet/EfficientNet',
    file: '/research-experiments/benchmark_suite.json',
    focusAlgo: 'FCCL+',
    focusSeed: 42,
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

export const ARCHIVE_CATALOG: ArchiveCatalogEntry[] = [
  {
    id: 'prototype_instrumented_run',
    experiment_name: 'prototype_instrumented_run',
    file: '/research-experiments/prototype_instrumented_run.json',
    final_accuracy: 0.075,
    has_client_history: true,
    strictHyperparams: true,
    config: { ...DEFAULT_CONFIG, use_domain_shift: true, rounds: 5, lr: 0.01 },
  },
  {
    id: 'prototype_run',
    experiment_name: 'prototype_run',
    file: '/research-experiments/prototype_run.json',
    final_accuracy: 0.46,
    has_client_history: false,
    strictHyperparams: true,
    config: { ...DEFAULT_CONFIG, use_domain_shift: false, rounds: 5, lr: 0.01 },
  },
  {
    id: 'exp_simplecnn_dirichlet_r5_6fad9b_20261127_143329',
    experiment_name: 'exp_simplecnn_dirichlet_r5_6fad9b_20261127_143329',
    file: '/research-experiments/exp_simplecnn_dirichlet_r5_6fad9b_20261127_143329.json',
    final_accuracy: 0.42,
    has_client_history: true,
    strictHyperparams: true,
    config: { ...DEFAULT_CONFIG, use_domain_shift: false, rounds: 5, lr: 0.0091 },
  },
  {
    id: 'exp_simplecnn_dirichlet_r4_db7efb_20261126_222305',
    experiment_name: 'exp_simplecnn_dirichlet_r4_db7efb_20261126_222305',
    file: '/research-experiments/exp_simplecnn_dirichlet_r4_db7efb_20261126_222305.json',
    final_accuracy: 0.275,
    has_client_history: true,
    strictHyperparams: true,
    config: { ...DEFAULT_CONFIG, use_domain_shift: false, rounds: 4, lr: 0.01 },
  },
  {
    id: 'exp_fedavg_simplecnn_dirichlet_r5_b7a42e_20261202_040130',
    experiment_name: 'exp_fedavg_simplecnn_dirichlet_r5_b7a42e_20261202_040130',
    file: '/research-experiments/exp_fedavg_simplecnn_dirichlet_r5_b7a42e_20261202_040130.json',
    final_accuracy: 0.135,
    has_client_history: true,
    strictHyperparams: true,
    config: { ...DEFAULT_CONFIG, num_clients: 12, rounds: 5, use_domain_shift: true, lr: 0.01 },
  },
  {
    id: 'exp_fedavg_simplecnn_dirichlet_r9_90be47_20261202_034659',
    experiment_name: 'exp_fedavg_simplecnn_dirichlet_r9_90be47_20261202_034659',
    file: '/research-experiments/exp_fedavg_simplecnn_dirichlet_r9_90be47_20261202_034659.json',
    final_accuracy: 0.105,
    has_client_history: true,
    strictHyperparams: true,
    config: { ...DEFAULT_CONFIG, num_clients: 9, rounds: 9, use_domain_shift: true, lr: 0.0121 },
  },
  {
    id: 'exp_fedavg_simplecnn_dirichlet_r2_d3a7b0_20261202_034340',
    experiment_name: 'exp_fedavg_simplecnn_dirichlet_r2_d3a7b0_20261202_034340',
    file: '/research-experiments/exp_fedavg_simplecnn_dirichlet_r2_d3a7b0_20261202_034340.json',
    final_accuracy: 0.105,
    has_client_history: true,
    strictHyperparams: true,
    config: { ...DEFAULT_CONFIG, num_clients: 3, rounds: 2, use_domain_shift: false, lr: 0.01 },
  },
  {
    id: '1_no_shift_iid',
    experiment_name: 'domain_shift_study_no_shift_iid',
    file: '/research-experiments/domain_shift_investigation.json',
    caseName: '1_no_shift_iid',
    final_accuracy: 0.565,
    has_client_history: true,
    strictHyperparams: true,
    config: { ...DEFAULT_CONFIG, partition: 'iid', use_domain_shift: false, rounds: 5, num_clients: 4 },
  },
  {
    id: '4_strong_shift_perm_iid',
    experiment_name: 'domain_shift_study_channel_perm_iid',
    file: '/research-experiments/domain_shift_investigation.json',
    caseName: '4_strong_shift_perm_iid',
    final_accuracy: 0.12,
    has_client_history: true,
    strictHyperparams: true,
    config: { ...DEFAULT_CONFIG, partition: 'iid', use_domain_shift: true, rounds: 5, num_clients: 4 },
  },
  {
    id: '8_diag_no_shift_12rounds',
    experiment_name: 'domain_shift_study_12r_iid',
    file: '/research-experiments/domain_shift_investigation.json',
    caseName: '8_diag_no_shift_12rounds',
    final_accuracy: 0.91,
    has_client_history: true,
    strictHyperparams: true,
    config: { ...DEFAULT_CONFIG, partition: 'iid', use_domain_shift: false, rounds: 12, num_clients: 4 },
  },
  // Heterogeneous benchmark suite (FCCL, FCCL+, FedHARM, FedFoA × 3 seeds)
  ...(
    [
      { algo: 'FCCL', seed: 42, acc: 0.1, id: 'bench_fccl_s42_5056e9' },
      { algo: 'FCCL', seed: 123, acc: 0.1375, id: 'bench_fccl_s123_6679d2' },
      { algo: 'FCCL', seed: 456, acc: 0.121875, id: 'bench_fccl_s456_00f3f7' },
      { algo: 'FCCL+', seed: 42, acc: 0.103125, id: 'bench_fcclplus_s42_4f478e' },
      { algo: 'FCCL+', seed: 123, acc: 0.103125, id: 'bench_fcclplus_s123_c5f8d6' },
      { algo: 'FCCL+', seed: 456, acc: 0.103125, id: 'bench_fcclplus_s456_a70698' },
      { algo: 'FedHARM', seed: 42, acc: 0.128125, id: 'bench_fedharm_s42_97b04c' },
      { algo: 'FedHARM', seed: 123, acc: 0.134375, id: 'bench_fedharm_s123_9b8a1f' },
      { algo: 'FedHARM', seed: 456, acc: 0.11875, id: 'bench_fedharm_s456_ef63c0' },
      { algo: 'FedFoA', seed: 42, acc: 0.115625, id: 'bench_fedfoa_s42_a27de0' },
      { algo: 'FedFoA', seed: 123, acc: 0.10625, id: 'bench_fedfoa_s123_9eb5cf' },
      { algo: 'FedFoA', seed: 456, acc: 0.08125, id: 'bench_fedfoa_s456_1337a0' },
    ] as const
  ).map((b) => ({
    id: b.id,
    experiment_name: `${b.algo}_HeterogeneousMix_dirichlet_s${b.seed}`,
    file: '/research-experiments/benchmark_suite.json',
    final_accuracy: b.acc,
    has_client_history: true,
    strictHyperparams: false,
    focusAlgo: b.algo,
    focusSeed: b.seed,
    config: {
      ...DEFAULT_CONFIG,
      algorithm: b.algo,
      model_name: 'HeterogeneousMix' as const,
      num_clients: 4,
      rounds: 2,
      partition: 'dirichlet' as const,
      use_domain_shift: false,
      optimizer: 'Adam' as const,
      lr: 0.001,
      seed: b.seed,
    },
  })),
  // Controlled Non-IID suite (FCCL+ across iid, quantity_skew, and iid + domain_shift × 3 seeds)
  ...(
    [
      { regime: 'iid' as const, part: 'iid' as const, shift: false, seed: 42, acc: 0.115625, id: 'bench_fcclplus_iid_s42' },
      { regime: 'iid' as const, part: 'iid' as const, shift: false, seed: 123, acc: 0.109375, id: 'bench_fcclplus_iid_s123' },
      { regime: 'iid' as const, part: 'iid' as const, shift: false, seed: 456, acc: 0.140625, id: 'bench_fcclplus_iid_s456' },
      { regime: 'quantity_skew' as const, part: 'quantity_skew' as const, shift: false, seed: 42, acc: 0.1125, id: 'bench_fcclplus_qty_s42' },
      { regime: 'quantity_skew' as const, part: 'quantity_skew' as const, shift: false, seed: 123, acc: 0.1125, id: 'bench_fcclplus_qty_s123' },
      { regime: 'quantity_skew' as const, part: 'quantity_skew' as const, shift: false, seed: 456, acc: 0.10625, id: 'bench_fcclplus_qty_s456' },
      { regime: 'domain_shift' as const, part: 'iid' as const, shift: true, seed: 42, acc: 0.11875, id: 'bench_fcclplus_shift_s42' },
      { regime: 'domain_shift' as const, part: 'iid' as const, shift: true, seed: 123, acc: 0.103125, id: 'bench_fcclplus_shift_s123' },
      { regime: 'domain_shift' as const, part: 'iid' as const, shift: true, seed: 456, acc: 0.109375, id: 'bench_fcclplus_shift_s456' },
    ]
  ).map((n) => ({
    id: n.id,
    experiment_name: `FCCL+_HeterogeneousMix_${n.regime}_s${n.seed}`,
    file: '/research-experiments/non_iid_suite.json',
    final_accuracy: n.acc,
    has_client_history: true,
    strictHyperparams: false,
    regimeKey: n.regime,
    focusAlgo: 'FCCL+',
    focusSeed: n.seed,
    config: {
      ...DEFAULT_CONFIG,
      algorithm: 'FCCL+' as const,
      model_name: 'HeterogeneousMix' as const,
      num_clients: 4,
      rounds: 2,
      partition: n.part,
      use_domain_shift: n.shift,
      optimizer: 'Adam' as const,
      lr: 0.001,
      seed: n.seed,
    },
  })),
];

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

export function validateExperimentConfig(cfg: ExperimentConfigState): {
  valid: boolean;
  errors: string[];
  warnings: string[];
} {
  const errors: string[] = [];
  const warnings: string[] = [];

  if (cfg.num_clients < 2 || cfg.num_clients > 12) {
    errors.push('Number of clients must be between 2 and 12 (archive MAX_CLIENTS = 12).');
  }
  if (cfg.rounds < 1 || cfg.rounds > 50) {
    errors.push('Communication rounds must be between 1 and 50 (archive MAX_ROUNDS = 50).');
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
      `Archive notice: recorded ${cfg.algorithm} benchmarks are available with HeterogeneousMix (4 clients, 2 rounds, seeds 42 / 123 / 456).`
    );
  }

  return {
    valid: errors.length === 0,
    errors,
    warnings,
  };
}

function entryMatchesConfig(entry: ArchiveCatalogEntry, cfg: ExperimentConfigState): boolean {
  const c = entry.config;
  if (
    c.dataset !== cfg.dataset ||
    c.algorithm !== cfg.algorithm ||
    c.model_name !== cfg.model_name ||
    c.num_clients !== cfg.num_clients ||
    c.rounds !== cfg.rounds ||
    c.partition !== cfg.partition ||
    c.use_domain_shift !== cfg.use_domain_shift ||
    c.seed !== cfg.seed
  ) {
    return false;
  }
  if (cfg.partition === 'dirichlet' && Math.abs(c.dirichlet_alpha - cfg.dirichlet_alpha) > 0.05) {
    return false;
  }
  if (cfg.partition === 'quantity_skew' && entry.strictHyperparams && Math.abs(c.quantity_beta - cfg.quantity_beta) > 0.05) {
    return false;
  }
  if (entry.strictHyperparams) {
    if (
      c.local_epochs !== cfg.local_epochs ||
      c.batch_size !== cfg.batch_size ||
      c.optimizer !== cfg.optimizer ||
      Math.abs(c.lr - cfg.lr) > 0.00025
    ) {
      return false;
    }
  }
  return true;
}

export async function resolveRecordedExperimentForConfig(
  cfg: ExperimentConfigState
): Promise<ArchiveResolutionResult> {
  const match = ARCHIVE_CATALOG.find((entry) => entryMatchesConfig(entry, cfg));
  if (!match) {
    const sameAlgo = ARCHIVE_CATALOG.filter((e) => e.config.algorithm === cfg.algorithm);
    const suggestions = (sameAlgo.length > 0 ? sameAlgo : ARCHIVE_CATALOG).slice(0, 4);
    const detail = [
      `${cfg.algorithm}`,
      cfg.model_name,
      `${cfg.num_clients} clients`,
      `${cfg.rounds} rounds`,
      cfg.partition,
      `shift=${cfg.use_domain_shift ? 'on' : 'off'}`,
      `lr=${cfg.lr}`,
      `seed=${cfg.seed}`,
    ].join(' · ');
    return {
      matched: false,
      reason: `No precomputed archive exists in the repository for (${detail}). Select a recorded preset or click "Load & Apply" in the Experiment History Registry below.`,
      suggestions,
    };
  }

  const payload = await fetchAndNormalizeArtifact(
    match.file,
    `Exact match with precomputed repository archive (${match.id}).`,
    {
      focusAlgo: match.focusAlgo,
      focusSeed: match.focusSeed,
      caseName: match.caseName,
      regimeKey: match.regimeKey,
    }
  );
  return { matched: true, entry: match, payload };
}

export async function loadRecordedExperimentForConfig(
  cfg: ExperimentConfigState,
  explicitPresetId?: string
): Promise<ExperimentPayload> {
  if (explicitPresetId) {
    const preset = RECORDED_PRESETS.find((p) => p.id === explicitPresetId);
    if (preset) {
      return fetchAndNormalizeArtifact(preset.file, `Loaded recorded preset: ${preset.label}`, {
        focusAlgo: preset.focusAlgo,
        focusSeed: preset.focusSeed,
        caseName: preset.caseName,
        regimeKey: preset.regimeKey,
      });
    }
  }

  const resolved = await resolveRecordedExperimentForConfig(cfg);
  if (!resolved.matched) {
    throw new Error(resolved.reason);
  }
  return resolved.payload;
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
