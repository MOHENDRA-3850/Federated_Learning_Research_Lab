import React from 'react';
import { motion } from 'framer-motion';

export const PhilosophySection: React.FC = () => {
  return (
    <section
      id="philosophy"
      className="border-t border-[var(--border-hairline)] bg-[var(--bg-band)] py-24 sm:py-28"
    >
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-10">
        {/* Pull Quote Header */}
        <motion.div
          initial={{ opacity: 0, y: 16 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, amount: 0.15 }}
          transition={{ duration: 0.55 }}
          className="grid grid-cols-1 gap-8 border-b border-[var(--border-hairline)] pb-14 lg:grid-cols-12"
        >
          <div className="lg:col-span-4">
            <span className="font-mono text-[11px] uppercase tracking-[0.2em] text-[var(--accent)]">
              Section B · Research Philosophy
            </span>
            <h2 className="mt-3 text-3xl font-bold tracking-tight text-[var(--ink-primary)] sm:text-4xl">
              Why Decentralized &amp; Heterogeneous Learning?
            </h2>
          </div>

          <div className="lg:col-span-8 lg:pl-8">
            <blockquote className="font-serif text-2xl italic leading-relaxed text-[var(--ink-primary)] sm:text-3xl">
              “Real-world scientific institutions cannot always centralize sensitive data, nor can resource-constrained edge devices share identical neural network architectures.”
            </blockquote>
            <p className="mt-4 max-w-2xl text-sm leading-relaxed text-[var(--ink-secondary)] sm:text-base">
              Conventional deep learning assumes data sits in one warehouse and models share identical parameter tensors. This lab systematically tests where those assumptions break—and evaluates mathematically grounded alternatives.
            </p>
          </div>
        </motion.div>

        {/* Asymmetric Thesis + Architectural Schematic */}
        <div className="mt-14 grid grid-cols-1 gap-10 lg:grid-cols-12">
          <div className="space-y-8 lg:col-span-6">
            {[
              {
                num: 'I',
                title: 'Limits of Centralized Machine Learning',
                body: 'Aggregating clinical imaging, edge telemetry, or proprietary institutional corpora into a central server introduces regulatory barriers, bandwidth bottlenecks, and single-point custody risks.',
              },
              {
                num: 'II',
                title: 'Why Heterogeneous Architectures Matter',
                body: 'One hospital or laboratory may run ResNetMini (835K parameters, 256-D), while a lightweight node runs MobileNetMini (9.3K parameters, 64-D). Naive parameter averaging fails with strict shape mismatches.',
              },
              {
                num: 'III',
                title: 'Non-IID Skew & Feature Domain Shift',
                body: 'Even homogeneous clients suffer when local label priors follow Dirichlet skew or local sensors alter image contrast, bias, and channel ordering—causing FedAvg to collapse to 7.5% on our controlled diagnostic suite.',
              },
            ].map((item) => (
              <div
                key={item.num}
                className="flex gap-5 border-b border-[var(--border-hairline)] pb-6 last:border-b-0 last:pb-0"
              >
                <span className="font-serif text-2xl italic text-[var(--accent-champagne)]">
                  {item.num}.
                </span>
                <div>
                  <h3 className="text-base font-semibold text-[var(--ink-primary)]">
                    {item.title}
                  </h3>
                  <p className="mt-1.5 text-sm leading-relaxed text-[var(--ink-secondary)]">
                    {item.body}
                  </p>
                </div>
              </div>
            ))}
          </div>

          {/* Crisp Paradigm Shift Diagram (Illustrative Schematic) */}
          <div className="surface-card flex flex-col justify-between rounded-3xl p-6 sm:p-8 lg:col-span-6">
            <div>
              <div className="flex items-center justify-between font-mono text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
                <span>Paradigm Schematic (Conceptual Comparison)</span>
                <span className="text-[var(--accent)]">3 Training Regimes</span>
              </div>

              <svg
                viewBox="0 0 540 290"
                className="mt-5 w-full"
                role="img"
                aria-label="Comparison of Centralized, Homogeneous FedAvg, and Heterogeneous Federated Learning"
              >
                {/* Row 1: Centralized */}
                <rect x="8" y="10" width="524" height="76" rx="14" fill="none" stroke="var(--border-hairline)" />
                <text x="24" y="34" fill="var(--ink-primary)" fontSize="12" fontWeight="600">
                  1. Centralized ML
                </text>
                <text x="24" y="52" fill="var(--ink-muted)" fontSize="10">
                  Raw data copied to central pool
                </text>
                <rect x="255" y="28" width="90" height="40" rx="8" fill="var(--bg-band)" stroke="var(--border-strong)" />
                <text x="300" y="52" textAnchor="middle" fill="var(--ink-secondary)" fontSize="10" fontFamily="JetBrains Mono, monospace">
                  Raw Data
                </text>
                <line x1="350" y1="48" x2="395" y2="48" stroke="var(--ink-muted)" strokeWidth="1.5" strokeDasharray="3 3" />
                <rect x="400" y="26" width="116" height="44" rx="10" fill="var(--bg-surface-alt)" stroke="var(--border-strong)" />
                <text x="458" y="52" textAnchor="middle" fill="var(--ink-primary)" fontSize="10" fontFamily="JetBrains Mono, monospace">
                  Single Server
                </text>

                {/* Row 2: Homogeneous FedAvg */}
                <rect x="8" y="104" width="524" height="76" rx="14" fill="none" stroke="var(--border-hairline)" />
                <text x="24" y="128" fill="var(--ink-primary)" fontSize="12" fontWeight="600">
                  2. Homogeneous FL (FedAvg)
                </text>
                <text x="24" y="146" fill="var(--ink-muted)" fontSize="10">
                  Identical w_k shapes averaged
                </text>
                <rect x="255" y="122" width="90" height="40" rx="8" fill="var(--accent-champagne-soft)" stroke="var(--accent-champagne)" />
                <text x="300" y="146" textAnchor="middle" fill="var(--ink-primary)" fontSize="10" fontFamily="JetBrains Mono, monospace">
                  ΔWeights w_k
                </text>
                <line x1="350" y1="142" x2="395" y2="142" stroke="var(--accent-champagne)" strokeWidth="1.5" />
                <rect x="400" y="120" width="116" height="44" rx="10" fill="var(--accent-champagne-soft)" stroke="var(--accent-champagne)" />
                <text x="458" y="146" textAnchor="middle" fill="var(--ink-primary)" fontSize="10" fontFamily="JetBrains Mono, monospace">
                  Σ (n_k/N) w_k
                </text>

                {/* Row 3: Heterogeneous FL */}
                <rect x="8" y="198" width="524" height="82" rx="14" fill="var(--accent-soft)" stroke="var(--border-accent)" />
                <text x="24" y="222" fill="var(--ink-primary)" fontSize="12" fontWeight="600">
                  3. Heterogeneous Lab Focus
                </text>
                <text x="24" y="240" fill="var(--ink-secondary)" fontSize="10">
                  FCCL+ · FedHARM · FedFoA · MAPSeg
                </text>
                <rect x="255" y="216" width="100" height="46" rx="8" fill="var(--bg-surface)" stroke="var(--accent)" />
                <text x="305" y="236" textAnchor="middle" fill="var(--ink-primary)" fontSize="9.5" fontFamily="JetBrains Mono, monospace">
                  Logits / Top-k
                </text>
                <text x="305" y="250" textAnchor="middle" fill="var(--accent)" fontSize="9.5" fontFamily="JetBrains Mono, monospace">
                  / QR Factors R
                </text>
                <line x1="360" y1="239" x2="395" y2="239" stroke="var(--accent)" strokeWidth="2" />
                <rect x="400" y="216" width="116" height="46" rx="10" fill="var(--bg-surface)" stroke="var(--accent)" />
                <text x="458" y="236" textAnchor="middle" fill="var(--ink-primary)" fontSize="9.5" fontFamily="JetBrains Mono, monospace">
                  Cross-Arch
                </text>
                <text x="458" y="250" textAnchor="middle" fill="var(--accent)" fontSize="9.5" fontFamily="JetBrains Mono, monospace">
                  Alignment
                </text>
              </svg>
            </div>

            <p className="mt-4 border-t border-[var(--border-hairline)] pt-3 text-xs text-[var(--ink-muted)]">
              Illustrative conceptual summary contrasting centralized storage, same-architecture weight averaging, and architecture-agnostic knowledge transfer.
            </p>
          </div>
        </div>
      </div>
    </section>
  );
};
