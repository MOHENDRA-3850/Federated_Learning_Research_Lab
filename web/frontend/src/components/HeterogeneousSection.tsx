import React, { useState } from 'react';
import { HETEROGENEOUS_MODELS } from '../data/researchData';
import { AlertTriangle, Cpu } from 'lucide-react';

const MODEL_DIAGRAMS: Record<string, string> = {
  SimpleCNN: '/research-atlas/fig_mod_01_simplecnn.png',
  ResNetMini: '/research-atlas/fig_mod_02_resnetmini.png',
  MobileNetMini: '/research-atlas/fig_mod_03_mobilenetmini.png',
  EfficientNetMini: '/research-atlas/fig_mod_04_efficientnetmini.png',
};

export const HeterogeneousSection: React.FC = () => {
  const [selectedName, setSelectedName] = useState<string>('ResNetMini');
  const active =
    HETEROGENEOUS_MODELS.find((m) => m.name === selectedName) ??
    HETEROGENEOUS_MODELS[0];

  const maxParams = 835162;

  return (
    <section
      id="heterogeneity"
      className="border-t border-[var(--border-hairline)] bg-[var(--bg-band)] py-24 sm:py-28"
    >
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-10">
        <div className="mb-12 grid grid-cols-1 gap-8 lg:grid-cols-12 lg:items-end">
          <div className="lg:col-span-7">
            <span className="font-mono text-[11px] uppercase tracking-[0.2em] text-[var(--accent)]">
              Section D · Architectural Diversity
            </span>
            <h2 className="mt-2 text-3xl font-bold tracking-tight text-[var(--ink-primary)] sm:text-4xl">
              Heterogeneous Neural Architectures
            </h2>
            <p className="mt-3 text-sm leading-relaxed text-[var(--ink-secondary)] sm:text-base">
              Clients in realistic federated deployments differ in memory, FLOPs, and representation dimensions. Measured directly via <code className="font-mono text-xs text-[var(--accent)]">src/implementation/common/model_registry.py</code>, our four client backbones span an <strong className="text-[var(--ink-primary)]">89.6× parameter ratio</strong> and distinct latent spaces (<code className="font-mono text-xs">64-D</code> to <code className="font-mono text-xs">256-D</code>).
            </p>
          </div>

          <div className="surface-card rounded-2xl p-4 lg:col-span-5">
            <div className="flex items-start gap-3">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[var(--accent-champagne)]" />
              <div className="text-xs leading-relaxed text-[var(--ink-secondary)]">
                <strong className="text-[var(--ink-primary)]">Direct Parameter Aggregation Guard:</strong>{' '}
                <code className="font-mono text-[11px]">check_homogeneous_compatibility()</code> rejects mixed architectures with <code className="font-mono text-[11px]">ValueError</code> because weight keys and tensor shapes are incompatible.
              </div>
            </div>
          </div>
        </div>

        {/* Comparative Spec Matrix + Interactive Inspector */}
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* Interactive Table / Scale Bars */}
          <div className="surface-card overflow-hidden rounded-3xl lg:col-span-7">
            <div className="border-b border-[var(--border-hairline)] px-6 py-4 font-mono text-[11px] uppercase tracking-wider text-[var(--ink-muted)]">
              Verified Client Profiles (`input = 1×3×32×32`) · Click to inspect
            </div>
            <div className="divide-y divide-[var(--border-hairline)]">
              {HETEROGENEOUS_MODELS.map((m) => {
                const isSelected = m.name === selectedName;
                const paramPct = Math.max(4, (m.params / maxParams) * 100);
                return (
                  <button
                    key={m.name}
                    type="button"
                    onClick={() => setSelectedName(m.name)}
                    className={`w-full px-6 py-4 text-left transition ${
                      isSelected
                        ? 'bg-[var(--accent-soft)]'
                        : 'hover:bg-[var(--bg-well)]'
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-3">
                        <span className="text-sm font-bold text-[var(--ink-primary)]">
                          {m.name}
                        </span>
                        <span className="font-mono text-[11px] text-[var(--ink-muted)]">
                          {m.family}
                        </span>
                      </div>
                      <div className="flex items-center gap-3 font-mono text-xs">
                        <span className="rounded-full border border-[var(--border-accent)] bg-[var(--bg-surface)] px-2.5 py-0.5 text-[var(--accent)]">
                          {m.featureDim}-D
                        </span>
                        <span className="text-[var(--ink-primary)]">
                          {m.params.toLocaleString()} params
                        </span>
                      </div>
                    </div>

                    <div className="mt-3 flex items-center gap-3">
                      <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-[var(--bg-well)]">
                        <div
                          className="h-full rounded-full bg-[var(--accent)] transition-all duration-300"
                          style={{ width: `${paramPct}%` }}
                        />
                      </div>
                      <span className="w-24 text-right font-mono text-[10px] text-[var(--ink-muted)]">
                        {(m.macs / 1e6).toFixed(2)}M MACs
                      </span>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Selected Backbone Dossier */}
          <div className="glass-material flex flex-col justify-between rounded-3xl p-6 sm:p-7 lg:col-span-5">
            <div>
              <div className="flex items-center justify-between">
                <span className="inline-flex items-center gap-1.5 font-mono text-xs uppercase tracking-wider text-[var(--accent)]">
                  <Cpu className="h-4 w-4" />
                  {active.family}
                </span>
                <span className="font-mono text-xs text-[var(--ink-muted)]">
                  {active.activation}
                </span>
              </div>

              <h3 className="mt-3 text-2xl font-bold text-[var(--ink-primary)]">
                {active.name}
              </h3>
              <p className="mt-2 text-sm leading-relaxed text-[var(--ink-secondary)]">
                {active.roleNote}
              </p>

              <div className="mt-6 grid grid-cols-2 gap-3">
                <div className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-well)] p-3.5">
                  <div className="font-mono text-[10px] uppercase text-[var(--ink-muted)]">
                    Feature Dimension
                  </div>
                  <div className="mt-1 font-mono text-lg font-bold text-[var(--accent)]">
                    {active.featureDim}-D
                  </div>
                </div>
                <div className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-well)] p-3.5">
                  <div className="font-mono text-[10px] uppercase text-[var(--ink-muted)]">
                    Model Memory
                  </div>
                  <div className="mt-1 font-mono text-lg font-bold text-[var(--ink-primary)]">
                    {active.memoryMb.toFixed(4)} MB
                  </div>
                </div>
                <div className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-well)] p-3.5">
                  <div className="font-mono text-[10px] uppercase text-[var(--ink-muted)]">
                    Parameters
                  </div>
                  <div className="mt-1 font-mono text-base font-bold text-[var(--ink-primary)]">
                    {active.params.toLocaleString()}
                  </div>
                </div>
                <div className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-well)] p-3.5">
                  <div className="font-mono text-[10px] uppercase text-[var(--ink-muted)]">
                    Analytical MACs
                  </div>
                  <div className="mt-1 font-mono text-base font-bold text-[var(--ink-primary)]">
                    {(active.macs / 1e6).toFixed(2)}M
                  </div>
                </div>
              </div>
            </div>

            <div className="mt-5 rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-4">
              <div className="font-mono text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
                Layer Topology (src/implementation/common/models.py)
              </div>
              <div className="mt-1 font-mono text-xs text-[var(--ink-primary)]">
                {active.blocks}
              </div>
            </div>

            {MODEL_DIAGRAMS[active.name] && (
              <div className="mt-4 overflow-hidden rounded-2xl border border-[var(--border-hairline)] bg-[#f8fafc] p-2">
                <a href={MODEL_DIAGRAMS[active.name]} target="_blank" rel="noopener noreferrer" className="block">
                  <img
                    src={MODEL_DIAGRAMS[active.name]}
                    alt={`${active.name} Verified Layer Architecture`}
                    loading="lazy"
                    className="max-h-52 w-full rounded-xl object-contain transition hover:scale-[1.01]"
                  />
                </a>
              </div>
            )}
          </div>
        </div>

        <div className="surface-card mt-8 overflow-hidden rounded-3xl border border-[var(--border-hairline)]">
          <div className="bg-[#f8fafc] p-3">
            <a href="/research-atlas/fig_mod_05_fleet_comparison.png" target="_blank" rel="noopener noreferrer" className="block">
              <img
                src="/research-atlas/fig_mod_05_fleet_comparison.png"
                alt="Heterogeneous 4-Client Fleet Span & FedHARM Top-k Projection"
                loading="lazy"
                className="mx-auto max-h-[380px] w-full rounded-xl object-contain"
              />
            </a>
          </div>
          <div className="border-t border-[var(--border-hairline)] px-6 py-4 text-xs text-[var(--ink-secondary)]">
            <strong className="font-mono text-[var(--accent)]">FIG-M05 ·</strong> Parameter span (9,034 to 834,874 = 92.4× on 1-ch MNIST) and spatial map alignments into FedHARM&apos;s canonical Top-(128, 256, 512, 1024) stages.
          </div>
        </div>
      </div>
    </section>
  );
};
