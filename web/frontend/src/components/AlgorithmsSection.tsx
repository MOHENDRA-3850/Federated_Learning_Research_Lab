import React, { useMemo, useState } from 'react';
import katex from 'katex';
import {
  CheckCircle2,
  AlertCircle,
  FileCode2,
  ChevronRight,
} from 'lucide-react';
import { ALGORITHMS } from '../data/researchData';

const METHOD_DIAGRAMS: Record<string, { src: string; caption: string }> = {
  fedavg: {
    src: '/research-atlas/fig_alg_01_fedavg.png',
    caption: 'FIG-A01 · FedAvg Architecture · Group A Homogeneous Baseline (MNIST Pilot: 97.36%)',
  },
  fccl: {
    src: '/research-atlas/fig_alg_02_fccl.png',
    caption: 'FIG-A02 · FCCL Architecture · Group B Unlabeled Proxy (MNIST Pilot: 81.27%, 0.0293 MiB)',
  },
  fccl_plus: {
    src: '/research-atlas/fig_alg_03_fccl_plus.png',
    caption: 'FIG-A03 · FCCL+ Architecture · Group B Dual-View FISL + FNTD (MNIST Pilot: 83.93%)',
  },
  fedharm: {
    src: '/research-atlas/fig_alg_04_fedharm.png',
    caption: 'FIG-A04 · FedHARM Reduced Labeled Variant · Task 26 Connected Graph (MNIST Pilot: 97.235%)',
  },
  fedfoa: {
    src: '/research-atlas/fig_alg_05_fedfoa.png',
    caption: 'FIG-A05 · FedFoA Architecture · Group D Public-Free QR + Procrustes (MNIST: NOT RUN)',
  },
  mapseg: {
    src: '/research-atlas/fig_alg_06_mapseg.png',
    caption: 'FIG-A06 · MAPSeg Architecture · 3D MAE + MPL + GLC (Synthetic 32³ Unit-Tested; Clinical: NOT RUN)',
  },
};

export const AlgorithmsSection: React.FC = () => {
  const [activeId, setActiveId] = useState<string>('fccl_plus');

  const active = ALGORITHMS.find((a) => a.id === activeId) ?? ALGORITHMS[0];

  const equationHtml = useMemo(
    () =>
      katex.renderToString(active.texEquation, {
        displayMode: true,
        throwOnError: false,
        strict: false,
      }),
    [active.texEquation]
  );

  return (
    <section
      id="algorithms"
      className="border-t border-[var(--border-hairline)] bg-[var(--bg-band)] py-24 sm:py-28"
    >
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-10">
        <div className="mb-12 max-w-3xl">
          <span className="font-mono text-[11px] uppercase tracking-[0.2em] text-[var(--accent)]">
            Section F · Algorithm Research Dossiers
          </span>
          <h2 className="mt-2 text-3xl font-bold tracking-tight text-[var(--ink-primary)] sm:text-4xl">
            Implemented Methodologies &amp; Paper Audits
          </h2>
          <p className="mt-3 text-sm leading-relaxed text-[var(--ink-secondary)] sm:text-base">
            Select any implemented algorithm to inspect its research objective, mathematical formulation, operational workflow, source path, and documented paper deviations.
          </p>
        </div>

        {/* Two-Pane Index + Dossier Reader */}
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* Left Index */}
          <div className="space-y-2.5 lg:col-span-4">
            {ALGORITHMS.map((algo) => {
              const isSelected = algo.id === activeId;
              return (
                <button
                  key={algo.id}
                  type="button"
                  onClick={() => setActiveId(algo.id)}
                  className={`flex w-full items-center justify-between rounded-2xl border px-5 py-4 text-left transition ${
                    isSelected
                      ? 'border-[var(--accent)] bg-[var(--bg-surface)] shadow-md'
                      : 'border-[var(--border-hairline)] bg-[var(--bg-well)] hover:border-[var(--border-strong)]'
                  }`}
                >
                  <div>
                    <div className="flex items-center gap-2.5">
                      <span className="font-mono text-xs text-[var(--accent)]">
                        {algo.num}
                      </span>
                      <span className="text-base font-bold text-[var(--ink-primary)]">
                        {algo.name}
                      </span>
                    </div>
                    <div className="mt-0.5 font-mono text-[11px] text-[var(--ink-muted)]">
                      {algo.reference}
                    </div>
                  </div>
                  <div className="flex items-center gap-2">
                    <span
                      className={`rounded-full border px-2.5 py-0.5 font-mono text-[10px] ${
                        algo.codeStatus === 'Implemented'
                          ? 'border-[var(--border-accent)] bg-[var(--accent-soft)] text-[var(--accent)]'
                          : 'border-[var(--border-hairline)] bg-[var(--accent-champagne-soft)] text-[var(--accent-champagne)]'
                      }`}
                    >
                      {algo.codeStatus === 'Implemented' ? 'Full Code' : 'Partial'}
                    </span>
                    <ChevronRight
                      className={`h-4 w-4 transition ${
                        isSelected
                          ? 'text-[var(--accent)]'
                          : 'text-[var(--ink-muted)]'
                      }`}
                    />
                  </div>
                </button>
              );
            })}
          </div>

          {/* Right Detailed Technical Profile */}
          <article className="surface-card rounded-3xl p-6 sm:p-8 lg:col-span-8">
            <div className="flex flex-wrap items-start justify-between gap-4 border-b border-[var(--border-hairline)] pb-6">
              <div>
                <div className="font-mono text-xs text-[var(--accent)]">
                  DOSSIER {active.num} · {active.reference}
                </div>
                <h3 className="mt-1 text-2xl font-bold text-[var(--ink-primary)] sm:text-3xl">
                  {active.name}
                </h3>
              </div>

              <div className="flex flex-wrap gap-2">
                <span className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-accent)] bg-[var(--accent-soft)] px-3 py-1 font-mono text-[11px] text-[var(--accent)]">
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  {active.codeStatus}
                </span>
                <span className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-hairline)] bg-[var(--bg-well)] px-3 py-1 font-mono text-[11px] text-[var(--ink-secondary)]">
                  {active.validationStatus}
                </span>
                <span className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-hairline)] bg-[var(--accent-champagne-soft)] px-3 py-1 font-mono text-[11px] text-[var(--accent-champagne)]">
                  <AlertCircle className="h-3.5 w-3.5" />
                  {active.externalBenchmarkStatus}
                </span>
              </div>
            </div>

            <div className="mt-6 space-y-6">
              <div>
                <div className="font-mono text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
                  Overview &amp; Research Objective
                </div>
                <p className="mt-1.5 text-sm leading-relaxed text-[var(--ink-primary)]">
                  {active.purpose}
                </p>
                <p className="mt-2 text-xs leading-relaxed text-[var(--ink-secondary)]">
                  {active.technicalExplanation}
                </p>
              </div>

              {/* KaTeX Equation */}
              <div className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-well)] px-4 py-3">
                <div className="font-mono text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
                  Mathematical Foundation
                </div>
                <div dangerouslySetInnerHTML={{ __html: equationHtml }} />
              </div>

              {/* Operational Workflow */}
              <div>
                <div className="font-mono text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
                  Operational Workflow
                </div>
                <ol className="mt-2.5 grid grid-cols-1 gap-2.5 sm:grid-cols-2">
                  {active.workflowSteps.map((step, i) => (
                    <li
                      key={i}
                      className="flex gap-3 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-well)] p-3 text-xs text-[var(--ink-secondary)]"
                    >
                      <span className="font-mono font-bold text-[var(--accent)]">
                        0{i + 1}
                      </span>
                      <span>{step}</span>
                    </li>
                  ))}
                </ol>
              </div>

              {/* Architectural Flow Diagram */}
              {METHOD_DIAGRAMS[active.id] && (
                <div>
                  <div className="font-mono text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
                    Verified Architectural Diagram
                  </div>
                  <div className="mt-2 overflow-hidden rounded-2xl border border-[var(--border-hairline)] bg-[#f8fafc] p-2">
                    <a
                      href={METHOD_DIAGRAMS[active.id].src}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="block"
                      title="Open high-resolution PNG in new tab"
                    >
                      <img
                        src={METHOD_DIAGRAMS[active.id].src}
                        alt={METHOD_DIAGRAMS[active.id].caption}
                        loading="lazy"
                        className="max-h-[340px] w-full rounded-xl object-contain transition duration-300 hover:scale-[1.01]"
                      />
                    </a>
                  </div>
                  <p className="mt-1.5 font-mono text-[11px] text-[var(--ink-muted)]">
                    {METHOD_DIAGRAMS[active.id].caption} (click image for full resolution)
                  </p>
                </div>
              )}

              {/* Source, Deviations & Limitations */}
              <div className="grid grid-cols-1 gap-4 border-t border-[var(--border-hairline)] pt-5 md:grid-cols-2">
                <div>
                  <div className="flex items-center gap-1.5 font-mono text-[11px] text-[var(--ink-primary)]">
                    <FileCode2 className="h-3.5 w-3.5 text-[var(--accent)]" />
                    {active.sourcePath}
                  </div>
                  <p className="mt-1.5 font-mono text-[11px] text-[var(--ink-muted)]">
                    Settings: {active.settings}
                  </p>
                </div>
                <div className="space-y-2 text-xs leading-relaxed text-[var(--ink-secondary)]">
                  <p>
                    <strong className="text-[var(--ink-primary)]">Paper Differences:</strong>{' '}
                    {active.paperDifferences}
                  </p>
                  <p>
                    <strong className="text-[var(--accent-champagne)]">Known Limitations:</strong>{' '}
                    {active.limitations}
                  </p>
                </div>
              </div>
            </div>
          </article>
        </div>
      </div>
    </section>
  );
};
