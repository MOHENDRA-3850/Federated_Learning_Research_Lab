export interface ResearchFigure {
  id: string;
  title: string;
  category:
    | 'MNIST Real-Data Pilot'
    | 'Architecture Diagrams'
    | 'Model Architectures'
    | 'Algorithms'
    | 'Advanced Analysis';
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
    id: 'fig-r01-mnist-perf',
    title: 'FIG-R01 · MNIST Real-Data Pilot Performance & Calibration',
    category: 'MNIST Real-Data Pilot',
    src: '/research-atlas/fig_res_02_mnist_grouped_performance.png',
    reference: 'results/real_data_pilot_mnist_v1/mnist_pilot_results.json · Seed 42 (N=1)',
    explanation:
      'Programmatically plotted Test Accuracy, Macro F1, Balanced Accuracy, ROC-AUC OvR, ECE, and Brier Score separated strictly across Supervision Groups A–D (FedFoA explicitly marked NOT RUN).',
    caption: 'MNIST Seed 42 results grouped by supervision protocol (FedAvg 97.36%, FedHARM 97.24%, FCCL+ 83.93%, FCCL 81.27%).',
  },
  {
    id: 'fig-d01-mnist-splits',
    title: 'FIG-D01 · Official MNIST 4-Way Splits & Dirichlet Class Heatmaps',
    category: 'MNIST Real-Data Pilot',
    src: '/research-atlas/fig_res_01_mnist_partition_and_dirichlet.png',
    reference: 'results/real_data_pilot_mnist_v1/mnist_preflight_report.json · alpha=0.5',
    explanation:
      'Visualizes exact 4×10 digit counts across all heterogeneous (42k) and homogeneous (48k) client partitions loaded straight from preflight JSON records.',
    caption: 'Exact MNIST client digit histograms under Dirichlet alpha=0.5 with SHA-256 disjoint verification.',
  },
  {
    id: 'fig-r02-mnist-val-clients',
    title: 'FIG-R02 · Recorded 3-Round Validation & Client Macro F1',
    category: 'MNIST Real-Data Pilot',
    src: '/research-atlas/fig_res_03_mnist_per_client_and_val.png',
    reference: 'results/real_data_pilot_mnist_v1/mnist_pilot_results.json',
    explanation:
      'Plots only recorded validation curves (Rounds 1–3, N=12,000) without interpolation alongside per-client accuracy vs Macro F1, exposing compact MobileNetMini vulnerability in Group B.',
    caption: 'MNIST 3-round validation curves and per-client capacity sensitivity (Acc vs Macro F1).',
  },
  {
    id: 'fig-r03-mnist-cm',
    title: 'FIG-R03 · Official MNIST Test Confusion Matrices',
    category: 'MNIST Real-Data Pilot',
    src: '/research-atlas/fig_res_04_mnist_confusion_matrices.png',
    reference: 'results/real_data_pilot_mnist_v1/mnist_pilot_results.json · primary_metrics',
    explanation:
      'Standardized 2×2 confusion matrices generated directly from JSON predictions: FedAvg global SimpleCNN (10k test) vs heterogeneous 4-client pooled predictions (40k).',
    caption: 'MNIST digit confusion matrices across FedAvg, FedHARM, FCCL, and FCCL+ (FedFoA NOT RUN).',
  },
  {
    id: 'fig-r04-mnist-comm-res',
    title: 'FIG-R04 · Upload/Download Comm, Provisioning, Time & RAM',
    category: 'MNIST Real-Data Pilot',
    src: '/research-atlas/fig_res_05_mnist_comm_and_resources.png',
    reference: 'results/real_data_pilot_mnist_v1/mnist_pilot_results.json',
    explanation:
      'Separates algorithmic upload/download bytes on log scale (0.0293 MiB FCCL to 878.91 MiB FedHARM) from 1-time provisioning and CPU runtime decomposition.',
    caption: 'Communication volume, transfer counts, CPU runtime breakdown, and RSS memory on MNIST.',
  },
  {
    id: 'fig-s01-lab-arch',
    title: 'FIG-S01 · Master Research Lab System Architecture',
    category: 'Architecture Diagrams',
    src: '/research-atlas/fig_sys_01_lab_architecture.png',
    reference: 'src/ + src/datasets/ + src/experiments/ + web/frontend/',
    explanation:
      'Four-layer system blueprint linking PyTorch modules, 4-way split guards, offline runners, static JSON manifest publishing, and permanently retired backend boundaries.',
    caption: 'End-to-end verified system architecture (pure Python engine + static showcase).',
  },
  {
    id: 'fig-s02-fl-paradigms',
    title: 'FIG-S02 · Homogeneous vs. Heterogeneous FL & Non-IID Exchange',
    category: 'Architecture Diagrams',
    src: '/research-atlas/fig_sys_02_fl_paradigms.png',
    reference: 'src/simulation/simulator.py · src/implementation/*',
    explanation:
      'Contrasts conceptual standard FL and homogeneous parameter averaging against the three heterogeneous knowledge-transfer channels and exact Dirichlet skew counts.',
    caption: 'Standard FL vs Homogeneous Group A vs Heterogeneous Groups B, C, and D.',
  },
  {
    id: 'fig-s03-exp-workflow',
    title: 'FIG-S03 · End-to-End Experimental Pipeline Workflow',
    category: 'Architecture Diagrams',
    src: '/research-atlas/fig_sys_03_experimental_workflow.png',
    reference: 'src/experiments/real_2d/runner.py · scratch/run_mnist_pilot.py',
    explanation:
      'Traces execution stages from official MNIST IDX parsing through 4-way splitting, method-specific synchronization, single-pass test evaluation, and atomic JSON storage.',
    caption: 'End-to-end experimental workflow with method-applicable supervision guards.',
  },
  {
    id: 'fig-s04-repro',
    title: 'FIG-S04 · Six-Gate Reproducibility & Integrity Pipeline',
    category: 'Architecture Diagrams',
    src: '/research-atlas/fig_sys_04_reproducibility_pipeline.png',
    reference: 'src/datasets/validation.py · results/rebaseline_proxy_v2/',
    explanation:
      'Documents config SHA-256 fingerprinting, disjoint image checks, single-pass test isolation, atomic os.replace writes, frozen hashes, and offline manifest generation.',
    caption: 'Six cryptographic and procedural reproducibility gates.',
  },
  {
    id: 'fig-m01-simplecnn',
    title: 'FIG-M01 · Actual SimpleCNN Layer Graph (151,498 Params)',
    category: 'Model Architectures',
    src: '/research-atlas/fig_mod_01_simplecnn.png',
    reference: 'src/implementation/common/models.py:L9-38',
    explanation:
      'Exact verified layer specifications, kernel sizes, pooling stages, projector dimensionality (1024->128-D), and FedHARM [b0, b1, b1, b1] block extraction.',
    caption: 'Exact PyTorch SimpleCNN architecture used on Client 0 and homogeneous FedAvg.',
  },
  {
    id: 'fig-m02-resnetmini',
    title: 'FIG-M02 · Actual ResNetMini Layer Graph (834,874 Params)',
    category: 'Model Architectures',
    src: '/research-atlas/fig_mod_02_resnetmini.png',
    reference: 'src/implementation/common/models.py:L41-99',
    explanation:
      'Exact 3×3 stem and four _BasicBlock stages (16->16->32->64->256 channels) with 1×1 stride-2 projection shortcuts and 256-D latent output.',
    caption: 'Exact PyTorch ResNetMini architecture assigned to Client 1.',
  },
  {
    id: 'fig-m03-mobilenetmini',
    title: 'FIG-M03 · Actual MobileNetMini Layer Graph (9,034 Params)',
    category: 'Model Architectures',
    src: '/research-atlas/fig_mod_03_mobilenetmini.png',
    reference: 'src/implementation/common/models.py:L102-136',
    explanation:
      'Exact 3×3 stem plus three depthwise-separable blocks (3×3 groups=c_in + 1×1 pointwise) outputting a 64-D bottleneck embedding.',
    caption: 'Exact PyTorch MobileNetMini lightweight architecture assigned to Client 2.',
  },
  {
    id: 'fig-m04-efficientnetmini',
    title: 'FIG-M04 · Actual EfficientNetMini Layer Graph (47,554 Params)',
    category: 'Model Architectures',
    src: '/research-atlas/fig_mod_04_efficientnetmini.png',
    reference: 'src/implementation/common/models.py:L139-186',
    explanation:
      'Exact SiLU stem and four _mbconv (expand=2, no SE gates) blocks mapping 24->24->48->72->96 channels cleanly.',
    caption: 'Exact PyTorch EfficientNetMini architecture assigned to Client 3.',
  },
  {
    id: 'fig-m05-fleet-comp',
    title: 'FIG-M05 · 4-Client Fleet Span (92.4×) & FedHARM Stage Targets',
    category: 'Model Architectures',
    src: '/research-atlas/fig_mod_05_fleet_comparison.png',
    reference: 'src/implementation/common/models.py · fedharm.py',
    explanation:
      'Compares trainable parameter ratios, latent dimensions (64–256), and spatial map sizes across all four models vs FedHARM Top-(128,256,512,1024) descriptor sizes.',
    caption: 'Heterogeneous 4-client architectural span and 1,920-D FedHARM stage projections.',
  },
  {
    id: 'fig-a01-fedavg',
    title: 'FIG-A01 · FedAvg Algorithm Architecture (Group A)',
    category: 'Algorithms',
    src: '/research-atlas/fig_alg_01_fedavg.png',
    reference: 'src/simulation/simulator.py · McMahan et al., AISTATS 2017',
    explanation:
      'Size-weighted parameter averaging across 4 homogeneous SimpleCNN clients on 48,000 private MNIST digits with heterogeneous mismatch fail-safes.',
    caption: 'FedAvg operational flow and verified MNIST Seed 42 ceiling (97.36%).',
  },
  {
    id: 'fig-a02-fccl',
    title: 'FIG-A02 · FCCL Algorithm Architecture (Group B Unlabeled)',
    category: 'Algorithms',
    src: '/research-atlas/fig_alg_02_fccl.png',
    reference: 'src/implementation/fccl/fccl.py · Huang et al., CVPR 2022',
    explanation:
      'Pretrained local intra-teachers, unlabeled proxy cross-correlation matrix alignment, and dual intra/inter KL continual updates across diverse CNNs.',
    caption: 'FCCL heterogeneous workflow (81.27% MNIST acc, 0.0293 MiB algorithmic transfer).',
  },
  {
    id: 'fig-a03-fccl-plus',
    title: 'FIG-A03 · FCCL+ Algorithm Architecture (Group B Unlabeled)',
    category: 'Algorithms',
    src: '/research-atlas/fig_alg_03_fccl_plus.png',
    reference: 'src/implementation/fccl_plus/fccl_plus.py · Huang et al., TPAMI 2024',
    explanation:
      'Dual weak->strong proxy views, FCCM + FISL row-softmax cosine affinity matrices, and FNTD non-target distillation achieving +2.66% over FCCL.',
    caption: 'FCCL+ workflow detailing real_2d dual-view variation and 83.93% MNIST result.',
  },
  {
    id: 'fig-a04-fedharm',
    title: 'FIG-A04 · FedHARM Reduced Labeled Variant (Group C)',
    category: 'Algorithms',
    src: '/research-atlas/fig_alg_04_fedharm.png',
    reference: 'src/implementation/fedharm/fedharm.py · Kastellos et al., ECCV 2024',
    explanation:
      'Task-26 single connected autograd saliency Top-k descriptors over 5,000 labeled shared samples × 3 rounds (explicitly marked reduced_scale_full_shared_coverage_variant).',
    caption: 'FedHARM connected gradient-saliency architecture (97.235% acc, 878.91 MiB comm).',
  },
  {
    id: 'fig-a05-fedfoa',
    title: 'FIG-A05 · FedFoA Public-Free QR + SVD Procrustes (Group D)',
    category: 'Algorithms',
    src: '/research-atlas/fig_alg_05_fedfoa.png',
    reference: 'src/implementation/fedfoa/fedfoa.py · Liu et al., TNNLS 2025',
    explanation:
      'Public-data-free NT-Xent contrastive training, QR upper-triangular transmission, server Procrustes rotation, and offline linear probe (MNIST NOT RUN).',
    caption: 'FedFoA workflow validated on synthetic v2 (14.50%); MNIST pilot NOT RUN.',
  },
  {
    id: 'fig-a06-mapseg',
    title: 'FIG-A06 · MAPSeg 3D MAE + MPL + GLC (3D MedSeg UDA)',
    category: 'Algorithms',
    src: '/research-atlas/fig_alg_06_mapseg.png',
    reference: 'src/implementation/mapseg/mapseg.py · Zhang et al., CVPR 2024',
    explanation:
      'Dual-scale 3D 70% patch masking, Task-13 fixed masked-only MSE reconstruction, EMA teacher pseudo-labeling, and GLC fusion (Clinical NOT RUN).',
    caption: 'MAPSeg 3D UDA architecture unit-tested on 32³ phantoms; real MMWHS NOT RUN.',
  },
  {
    id: 'fig-x01-digit-bias',
    title: 'FIG-X01 · MNIST Digit Prediction Skew & Per-Class F1 Heatmap',
    category: 'Advanced Analysis',
    src: '/research-atlas/fig_adv_01_class_prediction_bias.png',
    reference: 'results/real_data_pilot_mnist_v1/mnist_pilot_results.json',
    explanation:
      'Quantifies pred_hist/true_hist class ratios and per-class F1 scores across digits 0–9, pinpointing Digit-9 under-recall (0.630 F1) in FCCL and mitigation in FCCL+/FedHARM.',
    caption: 'Class prediction bias and digit-wise F1 heatmap across executed MNIST methods.',
  },
  {
    id: 'fig-x02-pareto',
    title: 'FIG-X02 · Communication–Accuracy–Compute Pareto Frontier',
    category: 'Advanced Analysis',
    src: '/research-atlas/fig_adv_02_comm_perf_pareto.png',
    reference: 'results/real_data_pilot_mnist_v1/mnist_pilot_results.json',
    explanation:
      'Contrasts algorithmic bytes vs total wire bytes (including provisioning) against test accuracy and CPU runtime on log scale across Groups A–C.',
    caption: 'MNIST communication-efficiency vs accuracy trade-off plane.',
  },
  {
    id: 'fig-x03-5seed-ci',
    title: 'FIG-X03 · Frozen 5-Seed Synthetic Benchmark (Student-t 95% CI)',
    category: 'Advanced Analysis',
    src: '/research-atlas/fig_adv_03_synthetic_benchmark_ci.png',
    reference: 'results/rebaseline_proxy_v2/confirmatory_benchmark_5seed.json',
    explanation:
      'Replaces stale pre-fix synthetic charts: plots 5-seed Student-t confidence intervals (df=4, t=2.776) for all 5 methods alongside CentralizedSanityBaseline (88.75%).',
    caption: 'Frozen Task 11 5-seed synthetic baseline with Student-t CIs and group shading.',
  },
  {
    id: 'fig-x04-domain-shift',
    title: 'FIG-X04 · Controlled Domain-Shift Collapse & SNR Ablation',
    category: 'Advanced Analysis',
    src: '/research-atlas/fig_adv_04_domain_shift_recreated.png',
    reference: 'results/domain_shift_investigation.json',
    explanation:
      'Standardized Task 33 regeneration directly from domain_shift_investigation.json showing collapse from 56.5% to 7.5% under channel permutation + label skew.',
    caption: 'Recreated synthetic domain-shift and SNR ablation diagnostic from verified JSON.',
  },
  {
    id: 'fig-x05-forensic-ledger',
    title: 'FIG-X05 · Excluded Prototype Figures & Unavailable Tensor Audit',
    category: 'Advanced Analysis',
    src: '/research-atlas/fig_adv_05_unavailable_tensors_ledger.png',
    reference: 'Task 32 + Task 33 Forensic Audit · prototype_run.json & .npz',
    explanation:
      'Explains why prototype_run.json accuracy curve (val==test synthetic run) and prototype_instrumented_matrices.npz CKA table (mismatched timestamp/missing activations) are excluded, alongside unavailable MNIST CKA/saliency items.',
    caption: 'Forensic provenance verdict plate and unavailable advanced-tensor registry.',
  },
];

export const TEST_SUITE_SUMMARY = {
  label: 'Recorded Test Report',
  command: 'python -m unittest discover -s tests -v',
  totalTests: 135,
  passedTests: 135,
  failedTests: 0,
  skippedTests: 0,
  durationSeconds: 308.87,
  lastRecordedDate: '2026-12-16',
  environment: 'Windows · Python 3.14.0 · PyTorch 2.9.1+cpu',
  coverageStatus: 'Not measured',
  discrepancyNote:
    'All 135 pure scientific tests across 30 modules pass in 308.87s after Tasks 6–33: enforcing 4-way split isolation, Student-t CIs, QR validation, connected FedHARM Eq. (1) saliency gradients, masked-only 3D MAE loss, offline real-2D adapters, and zero legacy API/SQLite imports.',
};

export const TEST_CATEGORIES: TestCategoryReport[] = [
  {
    id: 'unit',
    name: '1. Unit, Adapters & Archive Tests',
    passed: 39,
    total: 39,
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
        count: 3,
        description: 'Architectural profiles (64-D to 256-D), leaf-layer profiling, forward/backward passes, and feature extraction.',
      },
      {
        name: 'unit.test_publish_archives',
        count: 1,
        description: 'Offline JSON archive validation, SHA-256 deduplication, conflict protection, and dry-run safety.',
      },
      {
        name: 'unit.test_real_dataset_adapters',
        count: 7,
        description: 'Offline-first MNIST, USPS, SVHN, and CIFAR-10 parsers, shapes, and dtype checks.',
      },
      {
        name: 'unit.test_proxy_normalization_and_memory',
        count: 12,
        description: 'Explicit external proxy normalization policies, memory bounds, and index-backed scheduling.',
      },
      {
        name: 'unit.test_real_2d_runner',
        count: 13,
        description: 'End-to-end real-2D runner orchestration, A_Intra/A_Inter metrics, and checkpoint/artifact safety.',
      },
    ],
  },
  {
    id: 'mathematical',
    name: '2. Mathematical Invariants & Paper Audits',
    passed: 50,
    total: 50,
    failed: 0,
    skipped: 0,
    status: 'PASS',
    modules: [
      { name: 'mathematical.test_scientific_matrices', count: 6, description: 'Linear CKA, Cosine, Pearson NaN masking & symmetry.' },
      { name: 'mathematical.test_algorithm_negative_cases', count: 4, description: 'Invalid input shape, underdetermined QR, and bad payload rejections.' },
      { name: 'mathematical.test_fccl_fccl_plus_audit', count: 4, description: 'FCCM target matrix, FISL temperature scaling, FNTD separation.' },
      { name: 'mathematical.test_fedavg_and_cka_math', count: 4, description: 'Sample-weighted averaging, integer buffer policy, CKA invariances.' },
      { name: 'mathematical.test_fedfoa_audit', count: 3, description: 'QR orthogonality, upper-triangular R, SVD Procrustes optimality.' },
      { name: 'mathematical.test_fedfoa_qr_validation_and_determinism', count: 5, description: 'QR structure validation and deterministic probe reproducibility.' },
      { name: 'mathematical.test_fedharm_audit', count: 6, description: 'Repaired Eq. (1) connected-graph softmax saliency, 1920-D descriptors, dual loss.' },
      { name: 'mathematical.test_mapseg_audit', count: 3, description: 'GLC cosine normalization, 3D Dice/IoU/HD95/ASSD, EMA teacher updates.' },
      { name: 'mathematical.test_mapseg_mae_and_optimizers', count: 4, description: 'Masked-voxel-only 3D MAE loss and persistent MAPSeg optimizer checks.' },
      { name: 'mathematical.test_optimizer_gradient_audit', count: 5, description: 'Gradient flow and parameter update checks across heterogeneous learners.' },
      { name: 'mathematical.test_optimizer_lifecycle', count: 6, description: 'ManagedOptimizer state retention across rounds and clients.' },
    ],
  },
  {
    id: 'algorithms',
    name: '3. Research Algorithm Tests',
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
    name: '4. Data Leakage, Proxy & Metrics Integrity',
    passed: 22,
    total: 22,
    failed: 0,
    skipped: 0,
    status: 'PASS',
    modules: [
      { name: 'test_data_leakage', count: 3, description: 'Zero train/val/test overlap, client disjointness, zero test-time gradient updates.' },
      { name: 'test_evaluation_integrity', count: 4, description: 'Zero val-to-test contamination, eval_events==1 guard, and heterogeneous FedAvg rejection.' },
      { name: 'test_proxy_data_integrity', count: 5, description: 'Strict 4-way split isolation and UnlabeledProxyDataset label stripping.' },
      { name: 'test_scientific_metrics_and_fedfoa', count: 10, description: 'Zero-division macro F1 policy, Student-t CIs, communication accounting, FedFoA batch safety.' },
    ],
  },
  {
    id: 'reproducibility',
    name: '5. Reproducibility & Statistical Tests',
    passed: 6,
    total: 6,
    failed: 0,
    skipped: 0,
    status: 'PASS',
    modules: [
      { name: 'reproducibility.test_determinism', count: 1, description: 'Seeded PyTorch/NumPy/Python determinism.' },
      { name: 'reproducibility.test_full_reproducibility', count: 3, description: 'Checkpoint save/resume, optimizer state restoration, config hashing.' },
      { name: 'test_federated_metrics', count: 2, description: '5-seed reliability runner and Student-t 95% confidence interval math.' },
    ],
  },
  {
    id: 'e2e',
    name: '6. End-to-End, Benchmark & Visualization Tests',
    passed: 12,
    total: 12,
    failed: 0,
    skipped: 0,
    status: 'PASS',
    modules: [
      { name: 'test_prototype', count: 6, description: 'End-to-end FedAvg prototype simulation, byte accounting, heterogeneous shapes.' },
      { name: 'test_visualization', count: 4, description: '300-DPI PNG/CSV validation, Markdown report generation, and isolated figure export.' },
      { name: 'test_benchmark_and_ablation', count: 2, description: 'Multi-method benchmark & ablation suite execution.' },
    ],
  },
];
