export interface AlgorithmSpec {
  id: string;
  num: string;
  name: string;
  reference: string;
  purpose: string;
  mathSummary: string;
  texEquation: string;
  workflowSteps: string[];
  codeStatus: 'Implemented' | 'Partially Implemented' | 'Not Implemented';
  validationStatus: 'Experimentally Validated (Synthetic)' | 'Unit Tested' | 'Not Externally Benchmarked';
  externalBenchmarkStatus: 'Not Externally Benchmarked' | 'Synthetic Validated';
  sourcePath: string;
  settings: string;
  technicalExplanation: string;
  paperDifferences: string;
  limitations: string;
}

export interface RoundMetric {
  round: number;
  trainLoss: number;
  testAccuracy: number;
  testLoss: number;
  uploadMb: number;
  broadcastMb: number;
  roundCommMb: number;
  roundTimeSec: number;
}

export interface BenchmarkMethodRow {
  method: string;
  status: 'completed' | 'skipped_incompatible';
  accuracyMean?: number;
  accuracyStd?: number;
  accuracyCi95?: number;
  commMb?: number;
  runtimeSec?: number;
  reason?: string;
}

export interface AblationVariantRow {
  method: string;
  variant: string;
  metricName: string;
  metricValue: number;
  configSummary: string;
}

export interface HeterogeneousModelSpec {
  name: string;
  family: string;
  featureDim: number;
  params: number;
  macs: number;
  memoryMb: number;
  blocks: string;
  activation: string;
  roleNote: string;
}

export interface DomainShiftCase {
  id: string;
  label: string;
  partition: string;
  contrastBias: string;
  channelPerm: boolean;
  rounds: number;
  testAccuracy: number;
  macroF1: number;
  testLoss: number;
  outcome: string;
}

export const GITHUB_REPO_URL =
  'https://github.com/MOHENDRA-3850/Federated_Learning_Research_Lab';

export const RESEARCHER_PROFILE = {
  name: 'Mohendra Dey',
  role: 'Independent Researcher',
  interests: [
    'Federated Learning',
    'Heterogeneous Neural Networks',
    'Collaborative Machine Learning',
    'Scientific Computing',
    'AI Systems',
  ],
};

export const WORKFLOW_STAGES = [
  {
    step: '01',
    title: 'Central Server Initialization',
    actor: 'Server Coordinator',
    detail:
      'Initializes global state or shared coordination protocol (uniform public dataset batch, representation anchors, or source 3D segmentation backbone).',
  },
  {
    step: '02',
    title: 'Distributed Client Selection',
    actor: 'Participating Clients',
    detail:
      'Selects active edge nodes—potentially carrying incompatible CNN, ResNet, MobileNet, or EfficientNet architectures.',
  },
  {
    step: '03',
    title: 'Local Non-IID Datasets',
    actor: 'Private Device Storage',
    detail:
      'Each client holds disjoint local data shards (IID, Dirichlet label skew, quantity skew, or shifted domain contrasts). Raw samples stay on device.',
  },
  {
    step: '04',
    title: 'Local Model Training',
    actor: 'Client Optimizer',
    detail:
      'Clients optimize supervised cross-entropy, self-supervised InfoNCE, or dual representation alignment losses across local epochs.',
  },
  {
    step: '05',
    title: 'Compact Model Updates',
    actor: 'Upload Channel',
    detail:
      'Instead of raw images, clients transmit updated parameters (FedAvg), public-batch logits (FCCL+), Top-k descriptors (FedHARM), or upper-triangular R factors (FedFoA).',
  },
  {
    step: '06',
    title: 'Server-Side Aggregation',
    actor: 'Consensus Aggregator',
    detail:
      'Computes sample-weighted averages, logit consensus, Top-k average representations, or trace-sorted R matrices with numerical stability checks.',
  },
  {
    step: '07',
    title: 'Global Model Distribution',
    actor: 'Broadcast Channel',
    detail:
      'Distributes updated global weights, consensus targets, or selected R̂ matrices back to clients for the next round.',
  },
  {
    step: '08',
    title: 'Iterative Refinement Rounds',
    actor: 'Multi-Round Convergence',
    detail:
      'Repeats steps 3–7 across communication rounds while tracking held-out validation curves, test metrics, and CKA representation drift.',
  },
];

export const HETEROGENEOUS_MODELS: HeterogeneousModelSpec[] = [
  {
    name: 'SimpleCNN',
    family: 'Planar Convolutional',
    featureDim: 128,
    params: 152074,
    macs: 5735680,
    memoryMb: 0.5809,
    blocks: '2× Conv-BN-ReLU + AdaptiveAvgPool(4×4) + 1024→128 Linear',
    activation: 'ReLU',
    roleNote: 'Baseline homogeneous prototype backbone (`128-D` latent head).',
  },
  {
    name: 'ResNetMini',
    family: 'Residual Identity Network',
    featureDim: 256,
    params: 835162,
    macs: 24562176,
    memoryMb: 3.1944,
    blocks: 'Stem + 4 BasicBlocks (16→16→32→64→256) + Global AvgPool',
    activation: 'ReLU',
    roleNote: 'Highest-capacity client (`89.6×` larger than MobileNetMini) with block hooks for FedHARM.',
  },
  {
    name: 'MobileNetMini',
    family: 'Depthwise Separable CNN',
    featureDim: 64,
    params: 9322,
    macs: 835200,
    memoryMb: 0.0378,
    blocks: 'Stem + 3 Depthwise-Pointwise Blocks (16→32→64→64)',
    activation: 'ReLU',
    roleNote: 'Ultra-compact edge node (`9.3K` params, `64-D` latent representation).',
  },
  {
    name: 'EfficientNetMini',
    family: 'Inverted Bottleneck (MBConv)',
    featureDim: 96,
    params: 47986,
    macs: 7929024,
    memoryMb: 0.1903,
    blocks: 'Stem + 4 MBConv Blocks (2× expand, 24→48→72→96)',
    activation: 'SiLU',
    roleNote: 'Compound-scaled intermediate edge architecture with 4 extractable blocks.',
  },
];

export const DOMAIN_SHIFT_CASES: DomainShiftCase[] = [
  {
    id: '1_no_shift_iid',
    label: 'Case 1 · Clean IID Baseline (5 rounds)',
    partition: 'IID',
    contrastBias: '0.00 / 0.00',
    channelPerm: false,
    rounds: 5,
    testAccuracy: 0.565,
    macroF1: 0.522,
    testLoss: 1.8305,
    outcome: 'Mid-convergence baseline without skew or shift.',
  },
  {
    id: '3_moderate_shift_iid',
    label: 'Case 3 · Moderate Contrast & Bias Only',
    partition: 'IID',
    contrastBias: '0.15 / 0.25',
    channelPerm: false,
    rounds: 5,
    testAccuracy: 0.6,
    macroF1: 0.5123,
    testLoss: 1.9486,
    outcome: 'Affine contrast/bias perturbations alone remain learnable.',
  },
  {
    id: '4_strong_shift_perm_iid',
    label: 'Case 4 · Channel Permutation Only (IID)',
    partition: 'IID',
    contrastBias: '0.15 / 0.25',
    channelPerm: true,
    rounds: 5,
    testAccuracy: 0.12,
    macroF1: 0.0503,
    testLoss: 2.2683,
    outcome: 'RGB np.roll conflicts cancel conv weights; collapses to 2 classes.',
  },
  {
    id: '5_label_skew_only',
    label: 'Case 5 · Dirichlet Label Skew Only (α=0.5)',
    partition: 'Dirichlet (α=0.5)',
    contrastBias: '0.00 / 0.00',
    channelPerm: false,
    rounds: 5,
    testAccuracy: 0.46,
    macroF1: 0.401,
    testLoss: 1.7852,
    outcome: 'Label skew slows FedAvg convergence relative to IID.',
  },
  {
    id: '7_combined_skew_and_shift',
    label: 'Case 7 · Combined Label Skew + Channel Perm',
    partition: 'Dirichlet (α=0.5)',
    contrastBias: '0.15 / 0.25',
    channelPerm: true,
    rounds: 5,
    testAccuracy: 0.075,
    macroF1: 0.014,
    testLoss: 2.3574,
    outcome: 'Total mode collapse: predicts Class 4 for 200/200 test samples.',
  },
  {
    id: '8_diag_no_shift_12rounds',
    label: 'Case 8 · Extended Clean Horizon (12 rounds)',
    partition: 'IID',
    contrastBias: '0.00 / 0.00',
    channelPerm: false,
    rounds: 12,
    testAccuracy: 0.91,
    macroF1: 0.907,
    testLoss: 0.5292,
    outcome: 'Verifies model capacity & training pipeline converge to 91.0%.',
  },
];

export const ALGORITHMS: AlgorithmSpec[] = [
  {
    id: 'fedavg',
    num: '01',
    name: 'FedAvg',
    reference: 'McMahan et al., AISTATS 2017',
    purpose:
      'Sample-weighted parameter averaging across homogeneous client neural networks without sharing raw local datasets.',
    mathSummary: 'w_global = Σ (n_k / N) w_k',
    texEquation: String.raw`w^{(t+1)} = \sum_{k=1}^{K} \frac{n_k}{N}\, w_k^{(t+1)}`,
    workflowSteps: [
      'Broadcast identical global weights w^(t) to K selected clients.',
      'Each client k trains locally with SGD/Cross-Entropy on private partition D_k.',
      'Server checks strict key & tensor shape compatibility (raises ValueError on heterogeneous mismatch).',
      'Aggregates float parameters by n_k / N and integer buffers by elementwise max.',
    ],
    codeStatus: 'Implemented',
    validationStatus: 'Experimentally Validated (Synthetic)',
    externalBenchmarkStatus: 'Not Externally Benchmarked',
    sourcePath: 'src/simulation/aggregation.py & src/simulation/simulator.py',
    settings: 'SyntheticDomainDataset, 4 clients, 5 rounds, 2 local epochs, SGD lr=0.01',
    technicalExplanation:
      'Clients optimize local cross-entropy on disjoint Dirichlet (α=0.5) splits and upload state_dicts. The server computes sample-weighted averages for floating-point parameters and takes the elementwise maximum for integer buffers (such as BatchNorm num_batches_tracked).',
    paperDifferences:
      'Standard sample-weighted FedAvg; verified on SyntheticDomainDataset (46.0% test accuracy without domain shift, collapsing to 7.5% under channel-permuted domain shift).',
    limitations:
      'Strictly requires homogeneous model architectures; collapses when clients hold conflicting channel-permuted representations or severe Non-IID BatchNorm shifts.',
  },
  {
    id: 'fccl',
    num: '02',
    name: 'FCCL',
    reference: 'Huang et al., CVPR 2022',
    purpose:
      'Heterogeneous model collaboration via Federated Cross-Correlation Matrix (FCCM) on a shared unlabeled public dataset plus local dual-distillation.',
    mathSummary: 'L_Col = Σ_u (1 - M_uu)^2 + λ Σ_{u≠v} (1 + M_uv)^2',
    texEquation: String.raw`\mathcal{L}_{\mathrm{Col}} = \sum_{u}(1 - M_{uu})^2 + \lambda \sum_{u \neq v}(1 + M_{uv})^2,\quad \mathcal{L}_{\mathrm{loc}} = \mathcal{L}_{\mathrm{CE}} + \lambda_{\mathrm{Loc}}(\mathcal{L}_{\mathrm{Inter}} + \mathcal{L}_{\mathrm{Intra}})`,
    workflowSteps: [
      'Each heterogeneous client evaluates a shared unlabeled public batch to produce logits.',
      'Server aggregates public-batch logits across clients without averaging parameter tensors.',
      'Clients minimize Cross-Correlation divergence against consensus matrix M.',
      'Local update balances private supervised CE with inter- and intra-domain KL distillation.',
    ],
    codeStatus: 'Implemented',
    validationStatus: 'Unit Tested',
    externalBenchmarkStatus: 'Not Externally Benchmarked',
    sourcePath: 'src/implementation/fccl/fccl.py',
    settings: 'Adam lr=0.001, λ_col=0.0051, λ_loc=1.0, public unlabeled batch',
    technicalExplanation:
      'Enables SimpleCNN (128-D), ResNetMini (256-D), MobileNetMini (64-D), and EfficientNetMini (96-D) to collaborate purely in output logit space on a shared unlabeled public dataset while preserving private supervised classification.',
    paperDifferences:
      'Re-instantiates Adam optimizer per step in the prototype trainer; external Digits and Office-Home benchmarks are marked NOT RUN.',
    limitations:
      'Requires availability of an unlabeled public dataset aligned in task dimensionality; external Digits/Office-Home benchmarks remain unexecuted.',
  },
  {
    id: 'fccl_plus',
    num: '03',
    name: 'FCCL+',
    reference: 'Huang et al., IEEE TPAMI 2024',
    purpose:
      'Generalizable heterogeneous federated learning combining Cross-Correlation (FCCM), Federated Instance Similarity Learning (FISL), and Non-Target Distillation (FNTD).',
    mathSummary: 'L = L_FCCM + ω L_FISL + L_CE + L_FNTD',
    texEquation: String.raw`\mathcal{L}_{\mathrm{FCCL+}} = \mathcal{L}_{\mathrm{FCCM}} + \omega\,\mathcal{L}_{\mathrm{FISL}} + \mathcal{L}_{\mathrm{CE}} + \mathcal{L}_{\mathrm{FNTD}}`,
    workflowSteps: [
      'Compute FCCM cross-correlation matrix on public-batch logits.',
      'Normalize pairwise instance similarity distributions (FISL) with diagonal masking across differing feature dims.',
      'Apply Federated Non-Target Distillation (FNTD) separating non-target logits during private training.',
      'Evaluate 3-seed heterogeneous benchmark and ablation variants.',
    ],
    codeStatus: 'Implemented',
    validationStatus: 'Unit Tested',
    externalBenchmarkStatus: 'Not Externally Benchmarked',
    sourcePath: 'src/implementation/fccl_plus/fccl_plus.py',
    settings: 'ω=3.0, μ=0.02, τ=3.0, λ=0.0051, 3-seed synthetic benchmark',
    technicalExplanation:
      'Extends FCCL by aligning temperature-scaled inter-instance similarity distributions across heterogeneous feature dimensions (64-D to 256-D) and decoupling non-target probability mass to stabilize under domain shift.',
    paperDifferences:
      'Server averages scaled similarity logits S̄ rather than post-softmax probabilities P̄; lacks explicit pretrain_intra_teacher; external Digits/Office31/Office-Home benchmarks are NOT RUN.',
    limitations:
      'Synthetic 2-round benchmark accuracies reflect under-trained CPU constraints (~10.3% 3-seed mean); external vision domain benchmarks not yet run.',
  },
  {
    id: 'fedharm',
    num: '04',
    name: 'FedHARM',
    reference: 'Kastellos et al., ECCV 2024',
    purpose:
      'Harmonizing architectural diversity across ResNet, MobileNet, and EfficientNet variants via gradient-saliency Top-k representation alignment.',
    mathSummary: 'Top-k |∂p_j^c / ∂F_j^b| (1920-D), L = α L_CE + (1 - α) L_COS',
    texEquation: String.raw`s_b = \left|\frac{\partial p_j^c}{\partial F_j^b}\right|,\quad \mathbf{d}_j \in \mathbb{R}^{1920},\quad \mathcal{L} = \alpha\,\mathcal{L}_{\mathrm{CE}} + (1 - \alpha)\,\mathcal{L}_{\mathrm{COS}}(f_k, \bar{f})`,
    workflowSteps: [
      'Extract intermediate block feature maps from heterogeneous backbones.',
      'Rank spatial/channel activations via softmax-output gradient saliency Top-k (k = 128, 256, 512, 1024).',
      'Concatenate selected descriptors into a uniform 1920-D representation vector.',
      'Server averages 1920-D representations; clients refine iteratively via cosine + CE dual loss.',
    ],
    codeStatus: 'Partially Implemented',
    validationStatus: 'Unit Tested',
    externalBenchmarkStatus: 'Not Externally Benchmarked',
    sourcePath: 'src/implementation/fedharm/fedharm.py',
    settings: 'k=(128,256,512,1024) → 1920-D descriptor, α=0.5',
    technicalExplanation:
      'Solves heterogeneous dimension mismatch without averaging incompatible parameters by projecting salient multi-block activations into a shared 1920-D descriptor space and aligning them via cosine similarity.',
    paperDifferences:
      'Zero-pads small Mini feature maps when channels < k; uses Adam instead of SGD with One-Cycle LR; external CIFAR-10/100 benchmarks are NOT RUN.',
    limitations:
      'Higher communication overhead in synthetic suite (3.75 MB across rounds); Mini models require zero-padding when intermediate channels are below k.',
  },
  {
    id: 'fedfoa',
    num: '05',
    name: 'FedFoA',
    reference: 'Liu et al., IEEE TNNLS 2025',
    purpose:
      'Federated self-supervised representation alignment using QR decomposition, server-side trace sorting, and SVD-optimal orthogonal calibration.',
    mathSummary: 'Z = QR, Q* = V U^T via SVD(R̂ Z^T), L = L_C + λ ||Z - Q* R̂||_F',
    texEquation: String.raw`Z = QR,\quad \hat{R}Z^\top = U\Sigma V^\top \implies Q^* = V U^\top,\quad \mathcal{L} = \mathcal{L}_C + \lambda\,\|Z - Q^*\hat{R}\|_F`,
    workflowSteps: [
      'Extract self-supervised normalized representations Z (B ≥ proj_dim).',
      'Compute thin QR factorization Z = QR and upload only compact upper-triangular R.',
      'Server sorts client matrices by Tr(|R|) and redistributes higher-trace R̂ matrices.',
      'Clients solve exact orthogonal Procrustes calibration Q* = V U^T via SVD and optimize L_C + λ L_A.',
    ],
    codeStatus: 'Partially Implemented',
    validationStatus: 'Unit Tested',
    externalBenchmarkStatus: 'Not Externally Benchmarked',
    sourcePath: 'src/implementation/fedfoa/fedfoa.py',
    settings: 'τ=0.2, λ=0.01, batch_size ≥ proj_dim (64-D)',
    technicalExplanation:
      'Audited across all 7 stages including rank-deficient QR stability, independently measurable contrastive loss L_C and calibration loss L_A, and exact Procrustes SVD gradient propagation.',
    paperDifferences:
      'Uses noise+flip augmentations with NT-Xent instead of BYOL momentum encoders; client filters Tr(|R|) locally; external CIFAR-10/100 benchmarks are NOT RUN.',
    limitations:
      'Requires batch_size ≥ feature projection dimension to maintain non-degenerate thin QR; trusts the server during trace sorting.',
  },
  {
    id: 'mapseg',
    num: '06',
    name: 'MAPSeg',
    reference: 'Zhang et al., CVPR 2024',
    purpose:
      'Unified 3D medical image segmentation and federated unsupervised domain adaptation via 3D Masked Autoencoding (MAE), Masked Pseudo-Labeling (MPL), and Global-Local Collaboration (GLC).',
    mathSummary: 'L_seg = L_CE+Dice + δ L_GLC, θ_teacher ← β θ_teacher + (1-β) θ_student',
    texEquation: String.raw`\mathcal{L}_{\mathrm{seg}} = \mathcal{L}_{\mathrm{CE+Dice}} + \delta\,\mathcal{L}_{\mathrm{GLC}},\quad \theta_{\mathrm{teacher}} \leftarrow \beta\,\theta_{\mathrm{teacher}} + (1 - \beta)\,\theta_{\mathrm{student}}`,
    workflowSteps: [
      'Pretrain 3D encoder-decoder via 70% random 3D patch Masked Autoencoding (MAE).',
      'Server performs supervised 3D segmentation on labeled source volumes.',
      'Target clients generate masked pseudo-labels from an EMA teacher (β=0.5).',
      'Align local patch embeddings with global scan context via normalized GLC cosine loss + chunked HD95/ASSD evaluation.',
    ],
    codeStatus: 'Partially Implemented',
    validationStatus: 'Unit Tested',
    externalBenchmarkStatus: 'Not Externally Benchmarked',
    sourcePath: 'src/implementation/mapseg/mapseg.py',
    settings: '32³ synthetic 3D volumes, 70% 3D masking, β=0.5 EMA, δ=0.025',
    technicalExplanation:
      'Implements 3D volumetric segmentation rather than 2D classification. Verified with unit & invariant tests for 3D MAE shapes, EMA teacher updates, normalized GLC loss bounds, Dice/IoU, and memory-chunked HD95/ASSD.',
    paperDifferences:
      'Validated on 32³ synthetic 3D volumes due to CPU-only PyTorch; real clinical datasets (MMWHS_CT_MRI) require manual licensed download & GPU.',
    limitations:
      'Real 3D clinical segmentation benchmarks remain NOT RUN; synthetic 32³ Dice scores (~0.036) verify pipeline mechanics only.',
  },
];

export const PROTOTYPE_FEDAVG_ROUNDS: RoundMetric[] = [
  { round: 1, trainLoss: 2.0849, testAccuracy: 0.08, testLoss: 2.3314, uploadMb: 2.3235, broadcastMb: 2.3235, roundCommMb: 4.6469, roundTimeSec: 11.7195 },
  { round: 2, trainLoss: 2.0461, testAccuracy: 0.145, testLoss: 2.3048, uploadMb: 2.3235, broadcastMb: 2.3235, roundCommMb: 4.6469, roundTimeSec: 4.9658 },
  { round: 3, trainLoss: 1.9823, testAccuracy: 0.25, testLoss: 2.2677, uploadMb: 2.3235, broadcastMb: 2.3235, roundCommMb: 4.6469, roundTimeSec: 4.1432 },
  { round: 4, trainLoss: 1.8735, testAccuracy: 0.31, testLoss: 2.0899, uploadMb: 2.3235, broadcastMb: 2.3235, roundCommMb: 4.6469, roundTimeSec: 4.3051 },
  { round: 5, trainLoss: 1.6373, testAccuracy: 0.47, testLoss: 1.7912, uploadMb: 2.3235, broadcastMb: 2.3235, roundCommMb: 4.6469, roundTimeSec: 4.0673 },
];

export const INSTRUMENTED_DOMAIN_SHIFT_ROUNDS: RoundMetric[] = [
  { round: 1, trainLoss: 2.0875, testAccuracy: 0.08, testLoss: 2.3493, uploadMb: 2.3235, broadcastMb: 2.3235, roundCommMb: 4.6469, roundTimeSec: 13.5553 },
  { round: 2, trainLoss: 2.064, testAccuracy: 0.08, testLoss: 2.3585, uploadMb: 2.3235, broadcastMb: 2.3235, roundCommMb: 4.6469, roundTimeSec: 7.9958 },
  { round: 3, trainLoss: 2.0271, testAccuracy: 0.08, testLoss: 2.3997, uploadMb: 2.3235, broadcastMb: 2.3235, roundCommMb: 4.6469, roundTimeSec: 8.1063 },
  { round: 4, trainLoss: 1.9859, testAccuracy: 0.08, testLoss: 2.3781, uploadMb: 2.3235, broadcastMb: 2.3235, roundCommMb: 4.6469, roundTimeSec: 8.3467 },
  { round: 5, trainLoss: 1.9072, testAccuracy: 0.08, testLoss: 2.3828, uploadMb: 2.3235, broadcastMb: 2.3235, roundCommMb: 4.6469, roundTimeSec: 8.8681 },
];

export const PROTOTYPE_SUMMARY = {
  noShift: {
    experimentName: 'prototype_fedavg_non_iid',
    dataset: 'SyntheticDomainDataset (32×32 RGB, 10 classes, Dirichlet α=0.5)',
    model: 'SimpleCNN (128-D feature head)',
    bestValAccuracy: 0.47,
    finalTestAccuracy: 0.46,
    finalTestLoss: 1.785204,
    macroPrecision: 0.638484,
    macroRecall: 0.481659,
    macroF1: 0.401002,
    configHash: 'e142c0b0',
  },
  domainShift: {
    experimentName: 'prototype_fedavg_non_iid_instrumented',
    dataset: 'SyntheticDomainDataset + Channel-Permuted Domain Shift (Dirichlet α=0.5)',
    model: 'SimpleCNN (128-D feature head)',
    bestValAccuracy: 0.08,
    finalTestAccuracy: 0.075,
    finalTestLoss: 2.324666,
    macroPrecision: 0.0075,
    macroRecall: 0.1,
    macroF1: 0.013953,
    configHash: 'e22a1535',
  },
};

export const BENCHMARK_SUITE_ROWS: BenchmarkMethodRow[] = [
  {
    method: 'FedAvg',
    status: 'skipped_incompatible',
    reason:
      'Requires homogeneous state_dict structures; incompatible with mixed SimpleCNN + ResNetMini + MobileNetMini + EfficientNetMini clients.',
  },
  {
    method: 'FCCL',
    status: 'completed',
    accuracyMean: 0.119792,
    accuracyStd: 0.018837,
    accuracyCi95: 0.021316,
    commMb: 0.019531,
    runtimeSec: 5.0473,
  },
  {
    method: 'FCCL+',
    status: 'completed',
    accuracyMean: 0.103125,
    accuracyStd: 0.0,
    accuracyCi95: 0.0,
    commMb: 0.080078,
    runtimeSec: 2.642933,
  },
  {
    method: 'FedHARM',
    status: 'completed',
    accuracyMean: 0.127083,
    accuracyStd: 0.007864,
    accuracyCi95: 0.008899,
    commMb: 3.75,
    runtimeSec: 2.9378,
  },
  {
    method: 'FedFoA',
    status: 'completed',
    accuracyMean: 0.101042,
    accuracyStd: 0.01777,
    accuracyCi95: 0.020108,
    commMb: 0.05599,
    runtimeSec: 2.4129,
  },
];

export const ABLATION_ROWS: AblationVariantRow[] = [
  { method: 'FCCL+', variant: 'full_fccl_plus', metricName: 'accuracy', metricValue: 0.1125, configSummary: 'rounds=2, seed=42' },
  { method: 'FCCL+', variant: 'without_fccm', metricName: 'accuracy', metricValue: 0.125, configSummary: 'rounds=2, seed=42' },
  { method: 'FCCL+', variant: 'without_fisl', metricName: 'accuracy', metricValue: 0.1125, configSummary: 'rounds=2, seed=42' },
  { method: 'FCCL+', variant: 'without_fntd', metricName: 'accuracy', metricValue: 0.1125, configSummary: 'rounds=2, seed=42' },
  { method: 'FCCL+', variant: 'without_private_ce', metricName: 'accuracy', metricValue: 0.1125, configSummary: 'rounds=2, seed=42' },

  { method: 'FedFoA', variant: 'contrastive_only', metricName: 'linear_probe_accuracy', metricValue: 0.1125, configSummary: 'λ=0.01, clients=2' },
  { method: 'FedFoA', variant: 'calibration_only', metricName: 'linear_probe_accuracy', metricValue: 0.1375, configSummary: 'λ=0.01, clients=2' },
  { method: 'FedFoA', variant: 'full_fedfoa', metricName: 'linear_probe_accuracy', metricValue: 0.1125, configSummary: 'λ=0.01, clients=2' },
  { method: 'FedFoA', variant: 'lambda_0.1', metricName: 'linear_probe_accuracy', metricValue: 0.1, configSummary: 'λ=0.1, clients=2' },
  { method: 'FedFoA', variant: 'clients_3', metricName: 'linear_probe_accuracy', metricValue: 0.116667, configSummary: 'λ=0.01, clients=3' },

  { method: 'FedHARM', variant: 'without_alignment', metricName: 'accuracy', metricValue: 0.1125, configSummary: 'rounds=2, seed=42' },
  { method: 'FedHARM', variant: 'without_iterative_refinement', metricName: 'accuracy', metricValue: 0.1125, configSummary: 'rounds=1, seed=42' },
  { method: 'FedHARM', variant: 'cosine_only', metricName: 'accuracy', metricValue: 0.1, configSummary: 'rounds=2, seed=42' },
  { method: 'FedHARM', variant: 'full_fedharm', metricName: 'accuracy', metricValue: 0.0875, configSummary: 'rounds=2, seed=42' },

  { method: 'MAPSeg', variant: 'without_mae', metricName: 'dice_mean', metricValue: 0.035663, configSummary: '32³ synthetic volume' },
  { method: 'MAPSeg', variant: 'without_mpl', metricName: 'dice_mean', metricValue: 0.035663, configSummary: '32³ synthetic volume' },
  { method: 'MAPSeg', variant: 'without_glc', metricName: 'dice_mean', metricValue: 0.035663, configSummary: '32³ synthetic volume' },
  { method: 'MAPSeg', variant: 'full_mapseg', metricName: 'dice_mean', metricValue: 0.035663, configSummary: '32³ synthetic volume' },
];

export const SIMILARITY_MATRICES = {
  linearCka: {
    label: 'Client Linear CKA',
    source: 'results/csv/client_linear_cka_matrix.csv',
    description:
      'Centered Kernel Alignment across 4 heterogeneous-domain clients after instrumented FedAvg training.',
    values: [
      [1.0, 0.774636, 0.892143, 0.744571],
      [0.774636, 1.0, 0.793094, 0.669613],
      [0.892143, 0.793094, 1.0, 0.706865],
      [0.744571, 0.669613, 0.706865, 1.0],
    ],
  },
  cosineSimilarity: {
    label: 'Client Cosine Similarity',
    source: 'results/csv/client_cosine_similarity_matrix.csv',
    description:
      'Mean normalized feature-vector cosine similarity between client representation centroids.',
    values: [
      [1.0, 0.407149, 0.736367, 0.435981],
      [0.407149, 1.0, 0.533799, 0.373174],
      [0.736367, 0.533799, 1.0, 0.384931],
      [0.435981, 0.373174, 0.384931, 1.0],
    ],
  },
  featureCorrelation: {
    label: 'Client Feature Correlation',
    source: 'results/csv/client_feature_correlation_matrix.csv',
    description:
      'Pearson correlation matrix across client feature distributions with NaN masking for zero-variance dims.',
    values: [
      [1.0, 0.719979, 0.848619, 0.681429],
      [0.719979, 1.0, 0.713835, 0.578153],
      [0.848619, 0.713835, 1.0, 0.606374],
      [0.681429, 0.578153, 0.606374, 1.0],
    ],
  },
};

export const CLIENT_CLASS_HISTOGRAMS = [
  { client: 'Client 0', counts: [1, 8, 1, 11, 4, 2, 26, 44, 1, 7] },
  { client: 'Client 1', counts: [23, 64, 20, 33, 44, 46, 1, 0, 36, 1] },
  { client: 'Client 2', counts: [38, 17, 1, 14, 34, 37, 2, 44, 13, 36] },
  { client: 'Client 3', counts: [15, 4, 53, 4, 15, 0, 35, 3, 22, 40] },
];

export const REPRODUCIBILITY_AUDIT = {
  totalUnitTests: 135,
  passedTests: 135,
  failedTests: 0,
  skippedTests: 0,
  runtimeSeconds: 308.87,
  pythonVersion: '3.14.0',
  torchVersion: '2.9.1+cpu',
  numpyVersion: '2.3.5',
  externalBenchmarksNotRun: [
    'FedFoA on real MNIST; multi-seed USPS, SVHN, CIFAR-10/100, Office31, Office-Home (cross-domain A_Inter NOT RUN)',
    'MMWHS_CT_MRI & 3D Brain MRI clinical segmentation (requires licensed download & GPU)',
  ],
};

export const LIMITATIONS_AND_FUTURE = [
  {
    title: 'Incomplete & Placeholder Algorithms',
    body: 'src/implementation/proposed/ remains a placeholder (NOT IMPLEMENTED). FedHARM, FedFoA, and MAPSeg are PARTIALLY IMPLEMENTED and UNIT TESTED with documented adaptations (e.g., Mini feature zero-padding, NT-Xent proxy augmentations, and 32³ synthetic 3D volumes).',
    direction: 'Complete full BYOL momentum encoders in FedFoA and native One-Cycle SGD schedules in FedHARM before proposing a novel hybrid method.',
  },
  {
    title: 'Unexecuted External Vision & Medical Benchmarks',
    body: 'Standard vision benchmarks (MNIST, USPS, SVHN, CIFAR-10/100, Office31, Office-Home) and clinical 3D volumetric datasets (MMWHS_CT_MRI) remain NOT RUN because dataset downloads are explicitly gated behind user confirmation.',
    direction: 'Execute multi-seed comparative runs on Digits and Office-Home once GPU compute and confirmed dataset mirrors are attached.',
  },
  {
    title: 'CPU-Only PyTorch Constraint',
    body: 'Current local verification ran on PyTorch 2.9.1+cpu, constraining 3D volumes to 32³ voxels rather than full 96³ clinical crops and keeping smoke benchmarks to 2–5 communication rounds.',
    direction: 'Scale benchmark horizons to 20–50 rounds on CUDA accelerators while preserving deterministic seed manifests.',
  },
  {
    title: 'Privacy & Cryptographic Assumptions',
    body: 'Basic federated learning keeps raw samples localized, yet exchanged gradients, logits, and R factors do not automatically enforce (ε, δ)-differential privacy or secure aggregation.',
    direction: 'Integrate gradient clipping, Gaussian DP accounting, and verifiable secure aggregation prior to clinical deployment.',
  },
];

export const ARCHITECTURE_NODES = [
  {
    id: 'server',
    label: 'Central Federated Server',
    role: 'Aggregator & Consensus Coordinator',
    featDim: 'Global State / Consensus / Sorted R̂',
    description:
      'Coordinates communication rounds, aggregates homogeneous weights (FedAvg), averages public-batch logits (FCCL/FCCL+), harmonizes 1920-D descriptors (FedHARM), or trace-sorts R matrices (FedFoA). Never receives raw client datasets.',
    color: '#3cb388',
    position: [0, 1.5, 0] as [number, number, number],
  },
  {
    id: 'client-0',
    label: 'Client 0 · SimpleCNN',
    role: 'Planar Conv Node (128-D)',
    featDim: '128-D · 152K params',
    description:
      'Lightweight convolutional client operating on private Non-IID local partitions. Exchanges model updates or compact representation descriptors with the server while keeping local images on-device.',
    color: '#58cfa3',
    position: [-3.1, -0.75, 1.4] as [number, number, number],
  },
  {
    id: 'client-1',
    label: 'Client 1 · ResNetMini',
    role: 'Residual Edge Node (256-D)',
    featDim: '256-D · 835K params',
    description:
      'Residual block architecture with higher-dimensional feature space (256-D). Cannot be averaged directly via FedAvg with 64-D or 96-D clients; requires representation or logit alignment.',
    color: '#d4b475',
    position: [3.1, -0.75, 1.4] as [number, number, number],
  },
  {
    id: 'client-2',
    label: 'Client 2 · MobileNetMini',
    role: 'Depthwise Separable Node (64-D)',
    featDim: '64-D · 9.3K params',
    description:
      'Resource-constrained depthwise separable architecture producing compact 64-D representations. Demonstrates genuine 89.6× parameter heterogeneity.',
    color: '#3cb388',
    position: [-2.4, -1.0, -2.3] as [number, number, number],
  },
  {
    id: 'client-3',
    label: 'Client 3 · EfficientNetMini',
    role: 'MBConv Edge Node (96-D)',
    featDim: '96-D · 48K params',
    description:
      'Inverted bottleneck node with SiLU activations producing 96-D embeddings. Participates in heterogeneous collaboration via FCCL+, FedHARM, or FedFoA.',
    color: '#58cfa3',
    position: [2.4, -1.0, -2.3] as [number, number, number],
  },
];

export const TECH_STACK = [
  { category: 'Core ML & Scientific Computing', items: ['Python 3.14', 'PyTorch 2.9.1', 'TorchVision 0.17+', 'NumPy 2.3.5', 'SciPy 1.11+', 'scikit-learn 1.4+'] },
  { category: 'Visualization & Mathematics', items: ['Matplotlib 3.8+', 'Linear CKA Engine', 'QR / SVD Calibration', 'KaTeX Typography', 'SVG Scientific Plots'] },
  { category: 'Archive & Reproducibility Tooling', items: ['PyTorch Research Engine', 'JSON Archive Publisher', 'Archive Manifest Builder', 'SHA-256 Integrity Checks', 'Reproducibility Bundles', 'Mathematical Validation', 'Scientific Visualization'] },
  { category: '3D WebGL & Frontend Architecture', items: ['React 18', 'TypeScript 5.7', 'Three.js & R3F', '@react-three/drei', 'Framer Motion', 'Tailwind CSS & Vite'] },
];
