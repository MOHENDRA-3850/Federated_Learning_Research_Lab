import React, { Suspense, lazy, useState } from 'react';
import { Server, Cpu, Lock, ArrowLeftRight } from 'lucide-react';
import { ARCHITECTURE_NODES, WORKFLOW_STAGES } from '../data/researchData';
import { WebGLCanvasBoundary } from './WebGLCanvasBoundary';

const FederatedArchitecture3D = lazy(() =>
  import('./FederatedArchitecture3D').then((m) => ({
    default: m.FederatedArchitecture3D,
  }))
);

export const ArchitectureSection: React.FC = () => {
  const [selectedNodeId, setSelectedNodeId] = useState<string>('server');
  const [selectedStageIdx, setSelectedStageIdx] = useState<number>(4);

  const activeNode =
    ARCHITECTURE_NODES.find((n) => n.id === selectedNodeId) ?? ARCHITECTURE_NODES[0];
  const activeStage = WORKFLOW_STAGES[selectedStageIdx] ?? WORKFLOW_STAGES[0];

  return (
    <section
      id="architecture"
      className="border-t border-[var(--border-hairline)] py-24 sm:py-28"
    >
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-10">
        <div className="mb-12 flex flex-col justify-between gap-6 lg:flex-row lg:items-end">
          <div className="max-w-2xl">
            <span className="font-mono text-[11px] uppercase tracking-[0.2em] text-[var(--accent)]">
              Section C · The Science of Federated Learning
            </span>
            <h2 className="mt-2 text-3xl font-bold tracking-tight text-[var(--ink-primary)] sm:text-4xl">
              8-Stage Protocol &amp; Interactive 3D Topology
            </h2>
            <p className="mt-3 text-sm leading-relaxed text-[var(--ink-secondary)] sm:text-base">
              Inspect every stage of the federated lifecycle alongside an interactive 3D server-client network. Click any node or protocol stage to examine what stays on device versus what crosses the wire.
            </p>
          </div>

          <div className="inline-flex items-center gap-2 rounded-full border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-4 py-2 text-xs text-[var(--ink-secondary)]">
            <Lock className="h-3.5 w-3.5 text-[var(--accent)]" />
            Raw data remains local · Updates do not guarantee full DP privacy
          </div>
        </div>

        {/* 8-Stage Interactive Workflow Strip */}
        <div className="mb-8 grid grid-cols-2 gap-2.5 sm:grid-cols-4 lg:grid-cols-8">
          {WORKFLOW_STAGES.map((stage, idx) => {
            const active = idx === selectedStageIdx;
            return (
              <button
                key={stage.step}
                type="button"
                onClick={() => setSelectedStageIdx(idx)}
                className={`rounded-2xl border p-3 text-left transition ${
                  active
                    ? 'border-[var(--accent)] bg-[var(--accent-soft)]'
                    : 'border-[var(--border-hairline)] bg-[var(--bg-surface)] hover:border-[var(--border-strong)]'
                }`}
              >
                <div className="font-mono text-[10px] text-[var(--accent)]">
                  STAGE {stage.step}
                </div>
                <div className="mt-1 text-xs font-semibold leading-snug text-[var(--ink-primary)]">
                  {stage.title}
                </div>
              </button>
            );
          })}
        </div>

        {/* Main 3D Stage + Client/Stage Inspector */}
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <div className="glass-material relative h-[430px] overflow-hidden rounded-3xl sm:h-[490px] lg:col-span-7">
            <WebGLCanvasBoundary fallbackTitle="3D Federated Architecture">
              <Suspense
                fallback={
                  <div className="flex h-full items-center justify-center font-mono text-xs text-[var(--accent)]">
                    Loading 3D Topology...
                  </div>
                }
              >
                <FederatedArchitecture3D
                  selectedId={selectedNodeId}
                  onSelect={setSelectedNodeId}
                />
              </Suspense>
            </WebGLCanvasBoundary>
            <div className="pointer-events-none absolute left-4 top-4 rounded-full border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-1 font-mono text-[10px] text-[var(--ink-secondary)]">
              Click server or client nodes to inspect
            </div>
          </div>

          <div className="flex flex-col gap-5 lg:col-span-5">
            {/* Selected Stage Detail */}
            <div className="surface-card rounded-3xl p-6">
              <div className="flex items-center justify-between font-mono text-[11px] uppercase tracking-wider text-[var(--accent)]">
                <span>Selected Protocol Stage · {activeStage.step}</span>
                <span className="text-[var(--ink-muted)]">{activeStage.actor}</span>
              </div>
              <h3 className="mt-2 text-lg font-bold text-[var(--ink-primary)]">
                {activeStage.title}
              </h3>
              <p className="mt-2 text-sm leading-relaxed text-[var(--ink-secondary)]">
                {activeStage.detail}
              </p>
            </div>

            {/* Selected Node Inspector */}
            <div className="surface-card flex-1 rounded-3xl p-6">
              <div className="flex items-center justify-between">
                <span className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-accent)] bg-[var(--accent-soft)] px-3 py-1 font-mono text-[11px] text-[var(--accent)]">
                  {activeNode.id === 'server' ? (
                    <Server className="h-3.5 w-3.5" />
                  ) : (
                    <Cpu className="h-3.5 w-3.5" />
                  )}
                  {activeNode.featDim}
                </span>
                <span className="font-mono text-[11px] text-[var(--ink-muted)]">
                  Node Inspector
                </span>
              </div>

              <h3 className="mt-3 text-lg font-bold text-[var(--ink-primary)]">
                {activeNode.label}
              </h3>
              <p className="text-xs font-medium text-[var(--accent)]">
                {activeNode.role}
              </p>
              <p className="mt-3 text-xs leading-relaxed text-[var(--ink-secondary)]">
                {activeNode.description}
              </p>

              <div className="mt-5 grid grid-cols-2 gap-2">
                {ARCHITECTURE_NODES.map((node) => (
                  <button
                    key={node.id}
                    type="button"
                    onClick={() => setSelectedNodeId(node.id)}
                    className={`rounded-xl border px-3 py-2 text-left text-xs transition ${
                      node.id === selectedNodeId
                        ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--ink-primary)]'
                        : 'border-[var(--border-hairline)] bg-[var(--bg-well)] text-[var(--ink-secondary)]'
                    }`}
                  >
                    <div className="truncate font-medium">{node.label}</div>
                    <div className="font-mono text-[10px] text-[var(--ink-muted)]">
                      {node.featDim}
                    </div>
                  </button>
                ))}
              </div>

              <div className="mt-4 flex items-start gap-2 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-well)] p-3 text-[11px] leading-relaxed text-[var(--ink-muted)]">
                <ArrowLeftRight className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--accent-champagne)]" />
                <span>
                  Basic federated learning avoids centralizing raw samples, but gradients and representations can still leak sensitive statistics without differential privacy or secure aggregation.
                </span>
              </div>
            </div>
          </div>
        </div>

        {/* Verified Static System Blueprints */}
        <div className="mt-8 grid grid-cols-1 gap-6 lg:grid-cols-2">
          {[
            {
              title: 'FIG-S01 · Master Research Lab Pipeline',
              src: '/research-atlas/fig_sys_01_lab_architecture.png',
              caption:
                'Pure Python engine, 4-way SHA-256 split guard, atomic experiment runners, and offline static showcase publisher (FastAPI/SQLite permanently retired).',
            },
            {
              title: 'FIG-S02 · Homogeneous vs. Heterogeneous FL Foundations',
              src: '/research-atlas/fig_sys_02_fl_paradigms.png',
              caption:
                'Contrasts FedAvg coordinate weight averaging (Group A) against non-parameter bridges used across incompatible client architectures (Groups B, C, D).',
            },
          ].map((plate) => (
            <figure
              key={plate.src}
              className="surface-card overflow-hidden rounded-2xl border border-[var(--border-hairline)]"
            >
              <div className="bg-[#f8fafc] p-2">
                <a href={plate.src} target="_blank" rel="noopener noreferrer" className="block">
                  <img
                    src={plate.src}
                    alt={plate.title}
                    loading="lazy"
                    className="h-64 w-full rounded-xl object-contain transition duration-300 hover:scale-[1.01] sm:h-72"
                  />
                </a>
              </div>
              <figcaption className="border-t border-[var(--border-hairline)] px-4 py-3">
                <div className="font-mono text-[11px] font-semibold uppercase tracking-wider text-[var(--accent)]">
                  {plate.title}
                </div>
                <p className="mt-1 text-xs leading-relaxed text-[var(--ink-secondary)]">
                  {plate.caption}
                </p>
              </figcaption>
            </figure>
          ))}
        </div>
      </div>
    </section>
  );
};
