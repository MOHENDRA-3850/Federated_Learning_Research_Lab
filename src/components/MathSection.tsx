import React, { useMemo, useState } from 'react';
import katex from 'katex';
import { SIMILARITY_MATRICES } from '../data/researchData';

type MatrixKey = keyof typeof SIMILARITY_MATRICES;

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
  const [matrixKey, setMatrixKey] = useState<MatrixKey>('linearCka');
  const [hovered, setHovered] = useState<{ r: number; c: number; val: number } | null>(null);
  const activeMatrix = SIMILARITY_MATRICES[matrixKey];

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

          {/* Right: Sticky Interactive Matrix Explorer */}
          <div className="lg:col-span-5">
            <div className="surface-card lg:sticky lg:top-24 rounded-3xl p-6">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <span className="font-mono text-[10px] uppercase tracking-wider text-[var(--accent)]">
                    Interactive Saved Matrix Explorer
                  </span>
                  <h3 className="mt-0.5 text-base font-bold text-[var(--ink-primary)]">
                    {activeMatrix.label}
                  </h3>
                </div>
              </div>

              <div className="mt-3 flex flex-wrap gap-1.5">
                {(
                  [
                    { id: 'linearCka', label: 'Linear CKA' },
                    { id: 'cosineSimilarity', label: 'Cosine' },
                    { id: 'featureCorrelation', label: 'Pearson' },
                  ] as const
                ).map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => setMatrixKey(m.id)}
                    className={`rounded-full border px-3 py-1 text-xs font-medium transition ${
                      matrixKey === m.id
                        ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]'
                        : 'border-[var(--border-hairline)] text-[var(--ink-secondary)]'
                    }`}
                  >
                    {m.label}
                  </button>
                ))}
              </div>

              <p className="mt-3 text-xs leading-relaxed text-[var(--ink-secondary)]">
                {activeMatrix.description}
              </p>

              <div className="mt-5 grid grid-cols-5 gap-2 font-mono text-xs">
                <div />
                {[0, 1, 2, 3].map((c) => (
                  <div
                    key={c}
                    className="text-center text-[11px] text-[var(--ink-muted)]"
                  >
                    C{c}
                  </div>
                ))}
                {activeMatrix.values.map((row, r) => (
                  <React.Fragment key={r}>
                    <div className="flex items-center justify-end pr-2 text-[11px] text-[var(--ink-muted)]">
                      C{r}
                    </div>
                    {row.map((val, c) => {
                      const intensity = Math.max(0.14, val * 0.65);
                      return (
                        <div
                          key={c}
                          onMouseEnter={() => setHovered({ r, c, val })}
                          onMouseLeave={() => setHovered(null)}
                          className="flex h-12 items-center justify-center rounded-xl border border-[var(--border-hairline)] font-mono text-xs font-medium text-[var(--ink-primary)] transition hover:border-[var(--accent)]"
                          style={{
                            backgroundColor: `rgba(60, 179, 136, ${intensity})`,
                          }}
                        >
                          {val.toFixed(3)}
                        </div>
                      );
                    })}
                  </React.Fragment>
                ))}
              </div>

              <div className="mt-4 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-well)] px-3.5 py-2 font-mono text-[11px] text-[var(--ink-primary)]">
                {hovered
                  ? `Cell (Client ${hovered.r}, Client ${hovered.c}) = ${hovered.val.toFixed(6)}`
                  : `Source: ${activeMatrix.source}`}
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
