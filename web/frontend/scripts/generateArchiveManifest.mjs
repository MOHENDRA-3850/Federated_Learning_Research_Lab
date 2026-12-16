import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const ARCHIVE_DIR = path.resolve(SCRIPT_DIR, '..', 'public', 'research-experiments');
const OUT_FILE = path.join(ARCHIVE_DIR, 'archive_manifest.json');

function configKey(c) {
  return JSON.stringify([
    c.dataset,
    c.algorithm,
    c.model_name,
    Number(c.num_clients),
    Number(c.rounds),
    c.partition,
    Number(c.dirichlet_alpha),
    Number(c.quantity_beta),
    Number(c.local_epochs),
    Number(c.batch_size),
    Number(c.lr),
    c.optimizer,
    Number(c.seed),
    Boolean(c.use_domain_shift),
  ]);
}

function scanArchives() {
  const files = fs
    .readdirSync(ARCHIVE_DIR)
    .filter((f) => f.endsWith('.json') && f !== 'archive_manifest.json')
    .sort();

  const candidates = [];

  for (const fname of files) {
    const fullPath = path.join(ARCHIVE_DIR, fname);
    const raw = JSON.parse(fs.readFileSync(fullPath, 'utf8'));
    const publicUrl = `/research-experiments/${fname}`;

    // 1. Individual experiment run files (history + config)
    if (Array.isArray(raw.history) && raw.config) {
      const c = raw.config;
      const partRaw = String(c.partition ?? raw.partition_type ?? 'dirichlet');
      const partition =
        partRaw.includes('iid') && !partRaw.includes('non_iid')
          ? 'iid'
          : partRaw.includes('quantity')
          ? 'quantity_skew'
          : 'dirichlet';
      const rounds = raw.history.length || Number(c.rounds ?? 5);
      const entry = {
        id: String(raw.experiment_id ?? path.basename(fname, '.json')),
        experiment_name: String(raw.experiment_name ?? c.experiment_name ?? path.basename(fname, '.json')),
        file: publicUrl,
        source_type: 'individual_run',
        priority: 100 + (Array.isArray(raw.client_history) && raw.client_history.length > 0 ? 10 : 0),
        final_accuracy: Number(raw.final_accuracy ?? raw.final_test_metrics?.accuracy ?? 0),
        has_client_history: Array.isArray(raw.client_history) && raw.client_history.length > 0,
        rounds_count: rounds,
        config: {
          dataset: String(c.dataset ?? 'SyntheticDomainDataset'),
          algorithm: String(c.algorithm ?? 'FedAvg'),
          model_name: String(c.model_name ?? 'SimpleCNN'),
          num_clients: Number(c.num_clients ?? 4),
          rounds,
          partition,
          dirichlet_alpha: Number(c.dirichlet_alpha ?? 0.5),
          quantity_beta: Number(c.quantity_beta ?? 0.5),
          local_epochs: Number(c.local_epochs ?? 2),
          batch_size: Number(c.batch_size ?? 32),
          lr: Number(c.lr ?? 0.01),
          optimizer: String(c.optimizer ?? 'SGD'),
          seed: Number(c.seed ?? 42),
          use_domain_shift: Boolean(c.use_domain_shift ?? false),
        },
      };
      candidates.push(entry);
      continue;
    }

    // 2. Fair heterogeneous benchmark suite
    if (raw.suite === 'fair_baseline_comparison' && Array.isArray(raw.runs)) {
      for (const run of raw.runs) {
        if (run.status !== 'completed' || !run.metrics) continue;
        const c = run.config ?? {};
        candidates.push({
          id: String(run.experiment_id),
          experiment_name: `${run.method}_HeterogeneousMix_${c.partition ?? 'dirichlet'}_s${run.seed}`,
          file: publicUrl,
          source_type: 'benchmark_suite',
          priority: 80,
          focusAlgo: String(run.method),
          focusSeed: Number(run.seed),
          final_accuracy: Number(run.metrics.final_accuracy ?? 0),
          has_client_history: Boolean(run.metrics.per_client?.per_client?.length),
          rounds_count: Number(c.rounds ?? 2),
          config: {
            dataset: 'SyntheticDomainDataset',
            algorithm: String(run.method),
            model_name: c.heterogeneous ? 'HeterogeneousMix' : 'SimpleCNN',
            num_clients: Number(c.num_clients ?? 4),
            rounds: Number(c.rounds ?? 2),
            partition: String(c.partition ?? 'dirichlet'),
            dirichlet_alpha: 0.5,
            quantity_beta: 0.5,
            local_epochs: 1,
            batch_size: 32,
            lr: 0.001,
            optimizer: 'Adam',
            seed: Number(run.seed),
            use_domain_shift: Boolean(c.use_domain_shift ?? false),
          },
        });
      }
      continue;
    }

    // 3. Controlled Non-IID suite
    if (raw.suite === 'controlled_non_iid' && raw.regimes && typeof raw.regimes === 'object') {
      for (const [regimeKey, regime] of Object.entries(raw.regimes)) {
        for (const run of regime.runs ?? []) {
          if (run.status !== 'completed' || !run.metrics) continue;
          const c = run.config ?? {};
          candidates.push({
            id: String(run.experiment_id),
            experiment_name: `${run.method}_HeterogeneousMix_${regimeKey}_s${run.seed}`,
            file: publicUrl,
            source_type: 'non_iid_suite',
            priority: 70,
            regimeKey,
            focusAlgo: String(run.method),
            focusSeed: Number(run.seed),
            final_accuracy: Number(run.metrics.final_accuracy ?? 0),
            has_client_history: Boolean(run.metrics.per_client?.per_client?.length),
            rounds_count: Number(c.rounds ?? 2),
            config: {
              dataset: 'SyntheticDomainDataset',
              algorithm: String(run.method),
              model_name: c.heterogeneous ? 'HeterogeneousMix' : 'SimpleCNN',
              num_clients: Number(c.num_clients ?? 4),
              rounds: Number(c.rounds ?? 2),
              partition: String(regime.partition ?? c.partition ?? 'iid'),
              dirichlet_alpha: 0.5,
              quantity_beta: 0.5,
              local_epochs: 1,
              batch_size: 32,
              lr: 0.001,
              optimizer: 'Adam',
              seed: Number(run.seed),
              use_domain_shift: Boolean(regime.use_domain_shift ?? false),
            },
          });
        }
      }
      continue;
    }

    // 4. Domain shift investigation cases (standard synthetic defaults: signal_amp=0.65, noise_scale=1.0)
    if (Array.isArray(raw.cases)) {
      for (const item of raw.cases) {
        const c = item.config ?? {};
        // Skip synthetic ablation-SNR cases with different signal_amp or mild contrast-only variants
        if (Number(c.signal_amp ?? 0.65) !== 0.65) continue;
        if (!c.permute_channels && Number(c.contrast_scale ?? 0) > 0) continue;
        candidates.push({
          id: String(item.name),
          experiment_name: `domain_shift_investigation (${item.name})`,
          file: publicUrl,
          source_type: 'domain_shift_investigation',
          priority: 50,
          caseName: String(item.name),
          final_accuracy: Number(item.final_test_accuracy ?? 0),
          has_client_history: Boolean(item.per_client_final?.length),
          rounds_count: Number(c.rounds ?? item.round_val_accs?.length ?? 5),
          config: {
            dataset: 'SyntheticDomainDataset',
            algorithm: 'FedAvg',
            model_name: 'SimpleCNN',
            num_clients: Number(item.per_client_final?.length || 4),
            rounds: Number(c.rounds ?? item.round_val_accs?.length ?? 5),
            partition: String(c.partition ?? 'iid'),
            dirichlet_alpha: Number(c.alpha ?? 0.5),
            quantity_beta: 0.5,
            local_epochs: Number(c.local_epochs ?? 2),
            batch_size: 32,
            lr: Number(c.lr ?? 0.01),
            optimizer: 'SGD',
            seed: 42,
            use_domain_shift: Boolean(c.permute_channels ?? false),
          },
        });
      }
    }
  }

  // Deduplicate exact parameter tuples keeping highest priority source
  const byKey = new Map();
  for (const cand of candidates) {
    const key = configKey(cand.config);
    const existing = byKey.get(key);
    if (!existing || cand.priority > existing.priority) {
      byKey.set(key, cand);
    }
  }

  const entries = Array.from(byKey.values()).map(({ priority, ...rest }) => rest);
  entries.sort((a, b) => {
    if (a.config.algorithm !== b.config.algorithm) {
      return a.config.algorithm.localeCompare(b.config.algorithm);
    }
    if (a.config.num_clients !== b.config.num_clients) {
      return a.config.num_clients - b.config.num_clients;
    }
    if (a.config.rounds !== b.config.rounds) {
      return a.config.rounds - b.config.rounds;
    }
    return a.config.seed - b.config.seed;
  });

  const manifest = {
    generated_from: 'public/research-experiments/*.json',
    total_archives: entries.length,
    entries,
  };

  fs.writeFileSync(OUT_FILE, JSON.stringify(manifest, null, 2) + '\n', 'utf8');
  console.log(`Generated ${OUT_FILE} with ${entries.length} verified precomputed entries.`);
}

scanArchives();
