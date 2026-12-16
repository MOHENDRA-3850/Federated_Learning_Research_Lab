import React, { useMemo } from 'react';
import katex from 'katex';

const KatexBlock: React.FC<{ tex: string; displayMode?: boolean }> = ({
  tex,
  displayMode = true,
}) => {
  const html = useMemo(
    () =>
      katex.renderToString(tex, {
        displayMode,
        throwOnError: false,
        strict: false,
      }),
    [tex, displayMode]
  );

  return (
    <div
      className="overflow-x-auto"
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
};

const FORMULATIONS = [
  {
    title: 'Sample-Weighted Federated Averaging (FedAvg)',
    tex: String.raw`w_{\mathrm{global}} = \sum_{k=1}^{K} \frac{n_k}{N}\, w_k,\quad N = \sum_{k=1}^{K} n_k`,
    role: 'Standard consensus weighting across homogeneous parameter tensors; integer buffers (BatchNorm counters) use elementwise maximum.',
  },
  {
    title: 'Federated Cross-Correlation Matrix (FCCM)',
    tex: String.raw`M_{uv} = \frac{\sum_{i=1}^{B} \tilde{z}_{i,u}^{(k)} \tilde{z}_{i,v}^{(s)}}{\sqrt{\sum_i (\tilde{z}_{i,u}^{(k)})^2}\sqrt{\sum_i (\tilde{z}_{i,v}^{(s)})^2}},\quad \mathcal{L}_{\mathrm{Col}} = \sum_{u}(1 - M_{uu})^2 + \lambda \sum_{u \neq v}(1 + M_{uv})^2`,
    role: 'Enforces feature-dimension invariance along diagonal elements while decorrelating off-diagonal output dimensions.',
  },
  {
    title: 'Linear Centered Kernel Alignment (CKA)',
    tex: String.raw`\mathrm{CKA}(X, Y) = \frac{\| Y^\top H X \|_F^2}{\| X^\top H X \|_F \| Y^\top H Y \|_F},\quad H = I_n - \frac{1}{n}\mathbf{1}\mathbf{1}^\top`,
    role: 'Orthogonally invariant metric enabling representation geometry comparison across differing latent widths (e.g., 64-D vs 256-D).',
  },
  {
    title: 'Cosine Similarity Alignment (FedHARM / MAPSeg)',
    tex: String.raw`\mathcal{L}_{\mathrm{COS}}(f_k, \bar{f}) = 1 - \frac{\langle f_k, \bar{f} \rangle}{\|f_k\|_2 \|\bar{f}\|_2}`,
    role: 'Aligns normalized orientation of 1920-D gradient saliency descriptors and 3D global-local segmentation embeddings.',
  },
  {
    title: 'Pearson Correlation with Zero-Variance Guard',
    tex: String.raw`\rho_{xy} = \frac{\sum_{i=1}^n (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_{i=1}^n (x_i - \bar{x})^2}\sqrt{\sum_{i=1}^n (y_i - \bar{y})^2}}`,
    role: 'Quantifies linear statistical dependency across client representations while masking constant columns to NaN.',
  },
  {
    title: 'Thin QR Factorization (FedFoA Communication)',
    tex: String.raw`Z = Q R,\quad Q \in \mathbb{R}^{B \times d},\ Q^\top Q = I_d,\ R \in \mathbb{R}^{d \times d}\text{ (upper triangular)}`,
    role: 'Decouples orthogonal basis Q from compact correlation summary R; clients upload only R sorted by Tr(|R|).',
  },
  {
    title: 'SVD Orthogonal Procrustes Calibration (FedFoA)',
    tex: String.raw`\hat{R} Z^\top = U \Sigma V^\top \implies Q^* = V U^\top = \arg\min_{Q^\top Q = I} \| Z - Q \hat{R} \|_F`,
    role: 'Computes closed-form optimal orthogonal basis alignment prior to optimizing L = L_C + λ ||Z - Q* R̂||_F.',
  },
  {
    title: 'Gradient-Saliency Feature Alignment (FedHARM)',
    tex: String.raw`s_b = \left|\frac{\partial p_j^c}{\partial F_j^b}\right|,\quad \mathcal{L}_{\mathrm{FedHARM}} = \alpha\,\mathcal{L}_{\mathrm{CE}} + (1 - \alpha)\,\mathcal{L}_{\mathrm{COS}}`,
    role: 'Harmonizes heterogeneous ResNet, MobileNet, and EfficientNet blocks into a unified 1920-D space.',
  },
];

export const MathSection: React.FC = () => {
  return (
    <section
      id="mathematics"
      className="border-t border-[var(--border-hairline)] py-24 sm:py-28"
    >
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-10">
        <div className="mb-12 max-w-3xl">
          <span className="font-mono text-[11px] uppercase tracking-[0.2em] text-[var(--accent)]">
            Section G · Mathematical Framework
          </span>
          <h2 className="mt-2 text-3xl font-bold tracking-tight text-[var(--ink-primary)] sm:text-4xl">
            Equations, Factorizations &amp; Representation Geometry
          </h2>
          <p className="mt-3 text-sm leading-relaxed text-[var(--ink-secondary)] sm:text-base">
            Every operator below corresponds directly to unit-tested invariants inside <code className="font-mono text-xs text-[var(--accent)]">tests/mathematical/</code>.
          </p>
        </div>

        <div className="grid grid-cols-1 gap-8 lg:grid-cols-12">
          {/* Left: Clean Editorial Equation List */}
          <div className="space-y-4 lg:col-span-7">
            {FORMULATIONS.map((item) => (
              <div key={item.title} className="surface-card rounded-2xl p-5">
                <h3 className="text-sm font-bold text-[var(--ink-primary)]">
                  {item.title}
                </h3>
                <div className="mt-2.5 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-well)] px-3.5 py-2">
                  <KatexBlock tex={item.tex} />
                </div>
                <p className="mt-2.5 text-xs leading-relaxed text-[var(--ink-secondary)]">
                  {item.role}
                </p>
              </div>
            ))}
          </div>

          {/* Right: Representation Analysis & Unverified Matrix Audit Notice */}
          <div className="lg:col-span-5">
            <div className="surface-card lg:sticky lg:top-24 rounded-3xl p-6">
              <span className="font-mono text-[10px] uppercase tracking-wider text-rose-400">
                Representation Similarity · Forensic Audit Notice
              </span>
              <h3 className="mt-1 text-base font-bold text-[var(--ink-primary)]">
                MNIST Heterogeneous CKA: Data Unavailable
              </h3>
              <p className="mt-2.5 text-xs leading-relaxed text-[var(--ink-secondary)]">
                <strong className="text-[var(--ink-primary)]">Linear CKA</strong> is implemented and mathematically unit-tested inside{' '}
                <code className="font-mono text-[11px] text-[var(--accent)]">src/visualization/matrices.py</code>. However, raw per-client probe activation tensors{' '}
                <code className="font-mono text-[11px]">(K, N, D)</code> were not persisted in{' '}
                <code className="font-mono text-[11px]">mnist_pilot_results.json</code>.
              </p>
              <p className="mt-2 text-xs leading-relaxed text-[var(--ink-secondary)]">
                The legacy <code className="font-mono text-[11px]">prototype_instrumented_matrices.npz</code> CKA table was audited and{' '}
                <strong className="text-rose-300">removed from active showcase display</strong> because its matrix values disagree with{' '}
                <code className="font-mono text-[11px]">prototype_instrumented_run.json</code> and reflect earlier homogeneous synthetic runs rather than heterogeneous MNIST clients.
              </p>

              <div className="mt-4 overflow-hidden rounded-2xl border border-[var(--border-hairline)] bg-[#f8fafc] p-2">
                <a
                  href="/research-atlas/fig_adv_05_unavailable_tensors_ledger.png"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="block"
                >
                  <img
                    src="/research-atlas/fig_adv_05_unavailable_tensors_ledger.png"
                    alt="Forensic Audit of Excluded Prototype Figures and Unavailable CKA Tensors"
                    loading="lazy"
                    className="w-full rounded-xl object-contain"
                  />
                </a>
              </div>

              <div className="mt-4 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-well)] px-3.5 py-2.5 font-mono text-[11px] text-[var(--ink-secondary)]">
                Requirement for Valid CKA: Save heterogeneous MNIST client checkpoints &rarr; pass shared unlabeled probe batch &rarr; run <code className="text-[var(--accent)]">compute_scientific_matrices()</code>.
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
