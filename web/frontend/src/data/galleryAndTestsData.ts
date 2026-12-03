export interface ResearchFigure {
  id: string;
  title: string;
  category: 'Benchmarks & Ablations' | 'Training & Loss' | 'Similarity Matrices' | 'Domain Shift';
  src: string;
  reference: string;
  explanation: string;
  caption: string;
}

export interface TestCategoryReport {
  id: string;
  name: string;
  passed: number;
  total: number;
  failed: number;
  skipped: number;
  status: 'PASS';
  modules: { name: string; count: number; description: string }[];
}

export const RESEARCH_FIGURES: ResearchFigure[] = [
  {
    id: 'benchmark-comparison',
    title: 'Multi-Method Heterogeneous Benchmark Comparison',
    category: 'Benchmarks & Ablations',
    src: '/research-figures/benchmark_comparison.png',
    reference: 'results/benchmarks/benchmark_suite.json · FCCL, FCCL+, FedHARM, FedFoA',
    explanation:
      'Compares 3-seed mean accuracy (with 95% CI), communication cost (MB), and runtime across four heterogeneous architectures (SimpleCNN, ResNetMini, MobileNetMini, EfficientNetMini). FedAvg is explicitly excluded as incompatible.',
    caption: 'Fig 1. Fair heterogeneous baseline comparison on SyntheticDomainDataset (seeds 42, 123, 456).',
  },
  {
    id: 'ablation-fccl-plus',
    title: 'FCCL+ Component Ablation Study',
    category: 'Benchmarks & Ablations',
    src: '/research-figures/ablation_fccl_plus.png',
    reference: 'results/benchmarks/ablation_studies.json · FCCL+ (TPAMI 2024)',
    explanation:
      'Evaluates full FCCL+ against variants removing FCCM, FISL, FNTD, and private cross-entropy supervision on a controlled 2-round heterogeneous split.',
    caption: 'Fig 2. Ablation of FCCL+ loss components at seed 42.',
  },
  {
    id: 'domain-shift-investigation',
    title: 'Domain Shift Failure Investigation (FedAvg Collapse)',
    category: 'Domain Shift',
    src: '/research-figures/domain_shift_failure_investigation.png',
    reference: 'docs/analysis/DOMAIN_SHIFT_FAILURE_INVESTIGATION.md · FedAvg',
    explanation:
      'Documents why standard FedAvg collapses from 46.0% to 7.5% test accuracy when clients experience channel-permuted domain shift alongside Dirichlet (α=0.5) label skew.',
    caption: 'Fig 3. Empirical demonstration of FedAvg accuracy collapse under feature-space domain shift.',
  },
  {
    id: 'intra-vs-inter-domain',
    title: 'Intra-Domain vs Inter-Domain Client Accuracy',
    category: 'Domain Shift',
    src: '/research-figures/prototype_instrumented_run_intra_vs_inter_domain.png',
    reference: 'results/prototype_instrumented_run.json · FedAvg Instrumented',
    explanation:
      'Contrasts each client’s accuracy on its own local domain distribution versus cross-client generalization across shifted domains over 5 federated rounds.',
    caption: 'Fig 4. Intra-domain vs inter-domain generalization gap per communication round.',
  },
  {
    id: 'linear-cka-matrix',
    title: 'Client Linear CKA Similarity Matrix',
    category: 'Similarity Matrices',
    src: '/research-figures/client_linear_cka_matrix.png',
    reference: 'results/csv/client_linear_cka_matrix.csv · Linear CKA',
    explanation:
      'Centered Kernel Alignment heatmap quantifying pairwise representation similarity across the 4 instrumented clients after training.',
    caption: 'Fig 5. 4×4 Client Linear CKA matrix (diagonal = 1.0, off-diagonal range 0.670–0.892).',
  },
  {
    id: 'cosine-similarity-matrix',
    title: 'Client Cosine Similarity Matrix',
    category: 'Similarity Matrices',
    src: '/research-figures/client_cosine_similarity_matrix.png',
    reference: 'results/csv/client_cosine_similarity_matrix.csv · Cosine Similarity',
    explanation:
      'Directional alignment of mean client feature centroids, highlighting divergence introduced by channel-permuted domain shifts.',
    caption: 'Fig 6. 4×4 Client Cosine Similarity matrix.',
  },
  {
    id: 'feature-correlation-matrix',
    title: 'Client Feature Correlation Matrix',
    category: 'Similarity Matrices',
    src: '/research-figures/client_feature_correlation_matrix.png',
    reference: 'results/csv/client_feature_correlation_matrix.csv · Pearson',
    explanation:
      'Pearson correlation between client representation distributions with explicit NaN masking on zero-variance dimensions.',
    caption: 'Fig 7. 4×4 Client Feature Correlation matrix.',
  },
  {
    id: 'feature-correlation-heatmap',
    title: '128-D Feature Dimension Correlation Heatmap',
    category: 'Similarity Matrices',
    src: '/research-figures/feature_correlation_heatmap.png',
    reference: 'results/csv/feature_dimension_correlation_matrix.csv · SimpleCNN',
    explanation:
      'High-resolution correlation structure across latent feature dimensions extracted from SimpleCNN (128-D head).',
    caption: 'Fig 8. Latent feature dimension correlation heatmap.',
  },
  {
    id: 'accuracy-curve',
    title: 'Federated Test Accuracy Curve (Prototype FedAvg)',
    category: 'Training & Loss',
    src: '/research-figures/accuracy_curve.png',
    reference: 'results/prototype_run.json · FedAvg (No Domain Shift)',
    explanation:
      'Shows test accuracy progression from 8.0% (Round 1) to 46.0% final test / 47.0% best validation accuracy under Dirichlet (α=0.5) label skew.',
    caption: 'Fig 9. Prototype FedAvg accuracy curve across 5 communication rounds.',
  },
  {
    id: 'train-test-loss',
    title: 'Training vs Test Loss Trajectory',
    category: 'Training & Loss',
    src: '/research-figures/train_test_loss_curve.png',
    reference: 'results/prototype_run.json · FedAvg',
    explanation:
      'Compares client-averaged local training loss against global held-out test loss with zero validation-to-test metric contamination.',
    caption: 'Fig 10. Train vs test cross-entropy loss across rounds 1–5.',
  },
  {
    id: 'confusion-matrix',
    title: 'Global Model 10-Class Confusion Matrix',
    category: 'Training & Loss',
    src: '/research-figures/confusion_matrix.png',
    reference: 'results/prototype_run.json · SyntheticDomainDataset',
    explanation:
      'Per-class prediction distribution on the held-out 200-sample test split (Macro Precision 0.6385, Macro Recall 0.4817, Macro F1 0.4010).',
    caption: 'Fig 11. 10-class confusion matrix for prototype FedAvg.',
  },
  {
    id: 'client-class-dist',
    title: 'Dirichlet (α=0.5) Client Class Distribution',
    category: 'Training & Loss',
    src: '/research-figures/client_class_distribution.png',
    reference: 'results/prototype_run.json · Non-IID Partitioning',
    explanation:
      'Visualizes sample counts per class across Clients 0–3, verifying disjoint partitioning and realistic Non-IID label skew.',
    caption: 'Fig 12. Per-client class histogram under Dirichlet α=0.5.',
  },
  {
    id: 'client-wise-accuracy',
    title: 'Client-Wise Local Accuracy Under Domain Shift',
    category: 'Domain Shift',
    src: '/research-figures/prototype_instrumented_run_client_wise_accuracy.png',
    reference: 'results/prototype_instrumented_run.json · Instrumented FedAvg',
    explanation:
      'Tracks individual client validation and local test accuracies across 5 rounds when channel-permuted domain shift is active.',
    caption: 'Fig 13. Client-wise accuracy trajectories under domain shift.',
  },
  {
    id: 'communication-cost',
    title: 'Per-Round Communication Bandwidth (Upload + Broadcast)',
    category: 'Training & Loss',
    src: '/research-figures/communication_cost.png',
    reference: 'results/csv/prototype_round_metrics.csv · FedAvg',
    explanation:
      'Measures exact tensor payload size including floating-point parameters and BatchNorm buffers (2.3235 MB upload + 2.3235 MB broadcast per round).',
    caption: 'Fig 14. Federated communication cost per round (4.6469 MB total/round).',
  },
  {
    id: 'round-execution-time',
    title: 'Wall-Clock Execution Time per Round',
    category: 'Training & Loss',
    src: '/research-figures/round_execution_time.png',
    reference: 'results/csv/prototype_round_metrics.csv · CPU Execution',
    explanation:
      'Documents per-round wall-clock duration on PyTorch 2.9.1+cpu (11.72s warm-up round 1 settling to 4.07s–4.97s in rounds 2–5).',
    caption: 'Fig 15. Per-round CPU execution latency for FedAvg prototype.',
  },
  {
    id: 'instrumented-comm-cost',
    title: 'Instrumented Domain-Shift Bandwidth Profile',
    category: 'Domain Shift',
    src: '/research-figures/prototype_instrumented_run_communication_cost.png',
    reference: 'results/csv/prototype_instrumented_round_metrics.csv · SimpleCNN',
    explanation:
      'Verifies identical parameter transfer volume (4.6469 MB/round) between clean and channel-shifted SimpleCNN runs, isolating domain shift as the accuracy bottleneck.',
    caption: 'Fig 16. Communication cost profile during domain-shift run.',
  },
];

export const TEST_SUITE_SUMMARY = {
  label: 'Recorded Test Report',
  command: 'python -m unittest discover -s tests -v',
  totalTests: 63,
  passedTests: 63,
  failedTests: 0,
  skippedTests: 0,
  durationSeconds: 99.927,
  lastRecordedDate: '2026-11-28',
  environment: 'Windows · Python 3.14.0 · PyTorch 2.9.1+cpu',
  coverageStatus: 'Not measured',
  discrepancyNote:
    'reports/SCIENTIFIC_TEST_REPORT.md recorded 60/60 passing tests (83.665s) prior to adding tests/reproducibility/test_full_reproducibility.py (3 tests). The latest verified unittest execution passed 63/63 tests in 99.927s.',
};

export const TEST_CATEGORIES: TestCategoryReport[] = [
  {
    id: 'unit',
    name: '1. Unit Tests',
    passed: 5,
    total: 5,
    failed: 0,
    skipped: 0,
    status: 'PASS',
    modules: [
      {
        name: 'unit.test_datasets_and_eval',
        count: 3,
        description: 'Disjoint train/val/test splits, strict partition modes, and evaluation metrics.',
      },
      {
        name: 'unit.test_heterogeneous_registry',
        count: 2,
        description: 'Architectural profiles (64-D to 256-D), forward/backward passes, and feature extraction.',
      },
    ],
  },
  {
    id: 'integration',
    name: '2. Integration Tests',
    passed: 2,
    total: 2,
    failed: 0,
    skipped: 0,
    status: 'PASS',
    modules: [
      {
        name: 'integration.test_api_and_db_lifecycle',
        count: 2,
        description: 'FastAPI routes, SQLite experiment registry lifecycle, and security validation.',
      },
    ],
  },
  {
    id: 'mathematical',
    name: '3. Mathematical Invariant Tests',
    passed: 27,
    total: 27,
    failed: 0,
    skipped: 0,
    status: 'PASS',
    modules: [
      { name: 'mathematical.test_scientific_matrices', count: 6, description: 'Linear CKA, Cosine, Pearson NaN masking & symmetry.' },
      { name: 'mathematical.test_algorithm_negative_cases', count: 4, description: 'Invalid input shape, underdetermined QR, and bad payload rejections.' },
      { name: 'mathematical.test_fccl_fccl_plus_audit', count: 4, description: 'FCCM target matrix, FISL temperature scaling, FNTD separation.' },
      { name: 'mathematical.test_fedavg_and_cka_math', count: 4, description: 'Sample-weighted averaging, integer buffer policy, CKA invariances.' },
      { name: 'mathematical.test_fedfoa_audit', count: 3, description: 'QR orthogonality, upper-triangular R, SVD Procrustes optimality.' },
      { name: 'mathematical.test_fedharm_audit', count: 3, description: 'Top-k saliency extraction, 1920-D consistency, dual-loss refinement.' },
      { name: 'mathematical.test_mapseg_audit', count: 3, description: 'GLC cosine normalization, 3D Dice/IoU/HD95/ASSD, EMA teacher updates.' },
    ],
  },
  {
    id: 'algorithms',
    name: '4. Research Algorithm Tests',
    passed: 6,
    total: 6,
    failed: 0,
    skipped: 0,
    status: 'PASS',
    modules: [
      { name: 'mathematical.test_fccl_and_fccl_plus', count: 2, description: 'FCCL & FCCL+ heterogeneous step execution.' },
      { name: 'mathematical.test_fedharm_and_fedfoa', count: 2, description: 'FedHARM descriptor alignment & FedFoA Lemma-1 orthogonality.' },
      { name: 'mathematical.test_mapseg_3d', count: 2, description: '3D MAE + GLC shapes and gated external dataset catalog.' },
    ],
  },
  {
    id: 'data_integrity',
    name: '5. Data Integrity Tests',
    passed: 6,
    total: 6,
    failed: 0,
    skipped: 0,
    status: 'PASS',
    modules: [
      { name: 'test_data_leakage', count: 3, description: 'Zero train/val/test overlap, client disjointness, zero test-time gradient updates.' },
      { name: 'test_evaluation_integrity', count: 3, description: 'Zero val-to-test metric contamination, non-finite loss & NaN weight guards.' },
    ],
  },
  {
    id: 'reproducibility',
    name: '6. Reproducibility Tests',
    passed: 6,
    total: 6,
    failed: 0,
    skipped: 0,
    status: 'PASS',
    modules: [
      { name: 'reproducibility.test_determinism', count: 1, description: 'Seeded PyTorch/NumPy/Python determinism.' },
      { name: 'reproducibility.test_full_reproducibility', count: 3, description: 'Checkpoint save/resume, optimizer state restoration, config hashing.' },
      { name: 'test_federated_metrics', count: 2, description: '5-seed reliability runner and 95% confidence interval math.' },
    ],
  },
  {
    id: 'e2e',
    name: '7. End-to-End Tests',
    passed: 11,
    total: 11,
    failed: 0,
    skipped: 0,
    status: 'PASS',
    modules: [
      { name: 'test_prototype', count: 6, description: 'End-to-end FedAvg prototype simulation, byte accounting, heterogeneous shapes.' },
      { name: 'test_visualization_and_api', count: 3, description: 'CSV/PNG export validation and path traversal security.' },
      { name: 'test_benchmark_and_ablation', count: 2, description: 'Multi-method benchmark & ablation suite execution.' },
    ],
  },
];
