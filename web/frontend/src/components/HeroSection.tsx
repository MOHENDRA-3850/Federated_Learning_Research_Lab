import React, { Suspense, lazy } from 'react';
import { motion } from 'framer-motion';
import { ArrowDownRight, Code2 } from 'lucide-react';
import { GITHUB_REPO_URL } from '../data/researchData';
import { WebGLCanvasBoundary } from './WebGLCanvasBoundary';

const NeuralGlobeCanvas = lazy(() =>
  import('./NeuralGlobeCanvas').then((m) => ({ default: m.NeuralGlobeCanvas }))
);

export const HeroSection: React.FC = () => {
  return (
    <section
      id="overview"
      className="relative flex min-h-screen flex-col justify-between overflow-hidden pt-28 pb-10 sm:pt-32"
    >
      <div className="relative z-10 mx-auto my-auto grid w-full max-w-7xl grid-cols-1 items-center gap-10 px-4 sm:px-6 lg:grid-cols-12 lg:px-10">
        {/* Left: Editorial Monograph Title */}
        <motion.div
          initial={{ opacity: 0, y: 18 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.7, ease: [0.22, 1, 0.36, 1] }}
          className="lg:col-span-6"
        >
          <div className="mb-6 flex items-center gap-3 font-mono text-[11px] uppercase tracking-[0.22em] text-[var(--accent)]">
            <span className="h-px w-8 bg-[var(--accent)]" />
            <span>Scientific Monograph · Mohendra Dey</span>
          </div>

          <h1 className="text-4xl font-bold leading-[1.03] tracking-tight text-[var(--ink-primary)] sm:text-5xl lg:text-6xl xl:text-[4.25rem]">
            Beyond{' '}
            <span className="font-serif font-normal italic text-[var(--accent)]">
              Centralized
            </span>{' '}
            Intelligence.
          </h1>

          <p className="mt-4 font-serif text-xl italic leading-snug text-[var(--ink-secondary)] sm:text-2xl">
            Engineering the future of collaborative machine learning.
          </p>

          <p className="mt-5 max-w-xl text-sm leading-relaxed text-[var(--ink-secondary)] sm:text-base">
            An independent research initiative exploring heterogeneous federated learning, decentralized model collaboration, domain adaptation, and scientific machine learning systems.
          </p>

          <div className="mt-8 flex flex-wrap items-center gap-3.5">
            <a href="#philosophy" className="glass-button-primary">
              Explore the Research
              <ArrowDownRight className="h-4 w-4" />
            </a>
            <a
              href={GITHUB_REPO_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="glass-button"
            >
              <Code2 className="h-4 w-4 text-[var(--accent)]" />
              Explore the Repository
            </a>
          </div>
        </motion.div>

        {/* Right: Interactive 3D Neural Network Structure */}
        <motion.div
          initial={{ opacity: 0, scale: 0.97 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={{ duration: 0.85, delay: 0.08, ease: [0.22, 1, 0.36, 1] }}
          className="relative h-[380px] w-full sm:h-[460px] lg:col-span-6 lg:h-[560px]"
        >
          <WebGLCanvasBoundary fallbackTitle="3D Neural Network Topology">
            <Suspense
              fallback={
                <div className="glass-material flex h-full w-full items-center justify-center rounded-3xl font-mono text-xs text-[var(--accent)]">
                  Initializing Neural Structure...
                </div>
              }
            >
              <NeuralGlobeCanvas />
            </Suspense>
          </WebGLCanvasBoundary>
          <div className="pointer-events-none absolute bottom-3 right-3 rounded-full border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-1 font-mono text-[10px] tracking-wider text-[var(--ink-muted)]">
            INTERACTIVE WEBGL · 260 DISTRIBUTED NODES
          </div>
        </motion.div>
      </div>

      {/* Restrained Editorial Index Bar */}
      <div className="relative z-10 mx-auto mt-10 w-full max-w-7xl px-4 sm:px-6 lg:px-10">
        <div className="grid grid-cols-2 gap-4 border-t border-[var(--border-hairline)] pt-5 sm:grid-cols-4">
          {[
            { k: 'Implemented Methods', v: '06 Paradigms' },
            { k: 'Architectural Span', v: '64-D to 256-D (89.6×)' },
            { k: 'Verified Invariants', v: '135 / 135 Pure Scientific Tests' },
            { k: 'Visual Atlas', v: '25 Source-Verified Atlas Plates' },
          ].map((stat) => (
            <div key={stat.k}>
              <div className="font-mono text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
                {stat.k}
              </div>
              <div className="mt-0.5 text-sm font-semibold text-[var(--ink-primary)]">
                {stat.v}
              </div>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
};
