import React, { useState } from 'react';
import { DOMAIN_SHIFT_CASES } from '../data/researchData';
import { Maximize2, X } from 'lucide-react';

const DIST_TAXONOMY = [
  {
    name: 'IID Partitioning',
    tag: 'Uniform',
    desc: 'Samples are shuffled and split evenly across clients; all local label priors match the global distribution.',
  },
  {
    name: 'Dirichlet Label Skew (α=0.5)',
    tag: 'Label Skew',
    desc: 'Class proportions per client follow Dir(0.5), producing strong class specialization without silent fallback to IID.',
  },
  {
    name: 'Quantity Skew (β=0.5)',
    tag: 'Volume Skew',
    desc: 'Dataset sample counts per client follow Dir(0.5), modeling unequal edge collection capacities.',
  },
  {
    name: 'Domain Shift (Contrast / Bias / Perm)',
    tag: 'Feature Shift',
    desc: 'Applies affine contrast perturbation (1±0.15), intensity bias (0.25·domain_id), and cyclic RGB channel permutation (np.roll).',
  },
];

export const DomainShiftSection: React.FC = () => {
  const [selectedId, setSelectedId] = useState<string>('7_combined_skew_and_shift');
  const [zoomed, setZoomed] = useState(false);

  const activeCase =
    DOMAIN_SHIFT_CASES.find((c) => c.id === selectedId) ?? DOMAIN_SHIFT_CASES[4];

  return (
    <section
      id="domain-shift"
      className="border-t border-[var(--border-hairline)] py-24 sm:py-28"
    >
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-10">
        <div className="mb-12 max-w-3xl">
          <span className="font-mono text-[11px] uppercase tracking-[0.2em] text-[var(--accent)]">
            Section E · Statistical Heterogeneity &amp; Covariate Shift
          </span>
          <h2 className="mt-2 text-3xl font-bold tracking-tight text-[var(--ink-primary)] sm:text-4xl">
            Non-IID Data &amp; Domain Shift Failure Analysis
          </h2>
          <p className="mt-3 text-sm leading-relaxed text-[var(--ink-secondary)] sm:text-base">
            When Dirichlet label skew combines with channel-permuted domain shifts, client convolutional filters learn contradictory class mappings—collapsing naive <code className="font-mono text-xs text-[var(--accent)]">FedAvg</code> to <strong className="text-[var(--ink-primary)]">7.5%</strong> accuracy on a 10-class task.
          </p>
        </div>

        {/* 4-Column Partition & Perturbation Taxonomy */}
        <div className="mb-10 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {DIST_TAXONOMY.map((item) => (
            <div key={item.name} className="surface-card rounded-2xl p-5">
              <span className="font-mono text-[10px] uppercase tracking-wider text-[var(--accent)]">
                {item.tag}
              </span>
              <h3 className="mt-1.5 text-sm font-bold text-[var(--ink-primary)]">
                {item.name}
              </h3>
              <p className="mt-2 text-xs leading-relaxed text-[var(--ink-secondary)]">
                {item.desc}
              </p>
            </div>
          ))}
        </div>

        {/* Controlled Diagnostic Study + Authentic Repository Plot */}
        <div className="grid grid-cols-1 gap-8 lg:grid-cols-12">
          <div className="surface-card rounded-3xl p-6 lg:col-span-6">
            <div className="flex items-center justify-between">
              <h3 className="text-base font-bold text-[var(--ink-primary)]">
                Controlled Diagnostic Cases (Actual Data)
              </h3>
              <span className="font-mono text-[10px] text-[var(--ink-muted)]">
                results/domain_shift_investigation.json
              </span>
            </div>

            <div className="mt-4 space-y-2">
              {DOMAIN_SHIFT_CASES.map((c) => {
                const isSelected = c.id === selectedId;
                return (
                  <button
                    key={c.id}
                    type="button"
                    onClick={() => setSelectedId(c.id)}
                    className={`flex w-full items-center justify-between gap-3 rounded-xl border px-3.5 py-2.5 text-left transition ${
                      isSelected
                        ? 'border-[var(--accent)] bg-[var(--accent-soft)]'
                        : 'border-[var(--border-hairline)] bg-[var(--bg-well)] hover:border-[var(--border-strong)]'
                    }`}
                  >
                    <div>
                      <div className="text-xs font-semibold text-[var(--ink-primary)]">
                        {c.label}
                      </div>
                      <div className="font-mono text-[10px] text-[var(--ink-muted)]">
                        {c.partition} · Perm: {c.channelPerm ? 'Yes' : 'No'} · Rounds: {c.rounds}
                      </div>
                    </div>
                    <div className="font-mono text-sm font-bold text-[var(--accent)]">
                      {(c.testAccuracy * 100).toFixed(1)}%
                    </div>
                  </button>
                );
              })}
            </div>

            <div className="mt-4 rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-well)] p-4 text-xs">
              <div className="font-mono text-[11px] font-semibold text-[var(--ink-primary)]">
                Finding: {activeCase.outcome}
              </div>
              <div className="mt-1.5 flex flex-wrap gap-4 font-mono text-[11px] text-[var(--ink-secondary)]">
                <span>Acc: {(activeCase.testAccuracy * 100).toFixed(1)}%</span>
                <span>Macro F1: {activeCase.macroF1.toFixed(4)}</span>
                <span>Test Loss: {activeCase.testLoss.toFixed(4)}</span>
                <span>Contrast/Bias: {activeCase.contrastBias}</span>
              </div>
            </div>
          </div>

          {/* Genuine Repository Figure */}
          <div className="surface-card flex flex-col justify-between overflow-hidden rounded-3xl lg:col-span-6">
            <div className="relative bg-[#090d0b] p-3">
              <img
                src="/research-atlas/fig_adv_04_domain_shift_recreated.png"
                alt="Controlled Domain Shift Failure Investigation Plot"
                loading="lazy"
                className="h-72 w-full rounded-xl bg-[#f8fafc] object-contain sm:h-80"
              />
              <button
                type="button"
                onClick={() => setZoomed(true)}
                className="absolute bottom-4 right-4 inline-flex items-center gap-1.5 rounded-full bg-black/80 px-3 py-1.5 font-mono text-[11px] text-white backdrop-blur-md transition hover:bg-black"
              >
                <Maximize2 className="h-3.5 w-3.5 text-emerald-300" />
                Enlarge Figure
              </button>
            </div>
            <div className="p-6">
              <div className="font-mono text-[10px] uppercase tracking-wider text-[var(--accent)]">
                FIG-X04 · results/domain_shift_investigation.json (Task 33 Standardized Plot)
              </div>
              <p className="mt-2 text-xs leading-relaxed text-[var(--ink-secondary)]">
                Retained without artificial score inflation: isolates conflicting RGB channel permutations (`np.roll`) combined with Dirichlet (`α=0.5`) skew as the primary cause of Case 7’s 7.5% mode collapse—motivating representation-alignment algorithms such as FCCL+ and FedFoA.
              </p>
            </div>
          </div>
        </div>
      </div>

      {zoomed && (
        <div
          onClick={() => setZoomed(false)}
          className="fixed inset-0 z-[100] flex items-center justify-center bg-black/85 p-4 backdrop-blur-md"
          role="dialog"
          aria-modal="true"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="glass-material max-w-4xl rounded-3xl p-5"
          >
            <div className="mb-3 flex items-center justify-between">
              <span className="font-mono text-xs text-[var(--ink-primary)]">
                fig_adv_04_domain_shift_recreated.png
              </span>
              <button
                type="button"
                onClick={() => setZoomed(false)}
                className="glass-button p-2"
                aria-label="Close zoomed figure"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <img
              src="/research-atlas/fig_adv_04_domain_shift_recreated.png"
              alt="Domain Shift Failure Investigation Enlarged"
              className="max-h-[72vh] w-auto rounded-xl bg-[#f8fafc] p-2 object-contain"
            />
          </div>
        </div>
      )}
    </section>
  );
};
