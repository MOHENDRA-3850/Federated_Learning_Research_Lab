import React, { useState } from 'react';
import {
  CheckCircle2,
  ChevronDown,
  Clock,
  Terminal,
  ShieldCheck,
  Info,
} from 'lucide-react';
import {
  TEST_CATEGORIES,
  TEST_SUITE_SUMMARY,
} from '../data/galleryAndTestsData';

export const ValidationTestingSection: React.FC = () => {
  const [expandedCat, setExpandedCat] = useState<string>('mathematical');

  return (
    <section
      id="validation"
      className="border-t border-[var(--border-hairline)] bg-[var(--bg-band)] py-24 sm:py-28"
    >
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-10">
        <div className="mb-10 flex flex-col justify-between gap-4 lg:flex-row lg:items-end">
          <div className="max-w-2xl">
            <span className="font-mono text-[11px] uppercase tracking-[0.2em] text-[var(--accent)]">
              Section J · Scientific Validation Ledger
            </span>
            <h2 className="mt-2 text-3xl font-bold tracking-tight text-[var(--ink-primary)] sm:text-4xl">
              Scientific Validation &amp; Testing
            </h2>
            <p className="mt-3 text-sm leading-relaxed text-[var(--ink-secondary)] sm:text-base">
              Deterministic breakdown across all 6 pure scientific test categories. Every metric is sourced strictly from verified <code className="font-mono text-xs text-[var(--accent)]">unittest</code> execution logs.
            </p>
          </div>

          <div className="inline-flex items-center gap-2 rounded-full border border-[var(--border-accent)] bg-[var(--accent-soft)] px-4 py-2 font-mono text-xs text-[var(--accent)]">
            <ShieldCheck className="h-4 w-4" />
            {TEST_SUITE_SUMMARY.label} (Static Archive)
          </div>
        </div>

        {/* Summary KPIs */}
        <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-6">
          {[
            { label: 'Total Tests', value: String(TEST_SUITE_SUMMARY.totalTests), accent: false },
            { label: 'Passed', value: String(TEST_SUITE_SUMMARY.passedTests), accent: true },
            { label: 'Failed', value: String(TEST_SUITE_SUMMARY.failedTests), accent: false },
            { label: 'Skipped', value: String(TEST_SUITE_SUMMARY.skippedTests), accent: false },
            { label: 'Duration', value: `${TEST_SUITE_SUMMARY.durationSeconds}s`, accent: false },
            { label: 'Coverage', value: TEST_SUITE_SUMMARY.coverageStatus, accent: false },
          ].map((card) => (
            <div key={card.label} className="surface-card rounded-2xl p-4">
              <div className="font-mono text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
                {card.label}
              </div>
              <div
                className={`mt-1.5 font-mono text-xl font-bold ${
                  card.accent ? 'text-[var(--accent)]' : 'text-[var(--ink-primary)]'
                }`}
              >
                {card.value}
              </div>
            </div>
          ))}
        </div>

        {/* Discrepancy & Provenance Ledger */}
        <div className="surface-card mt-5 flex flex-col justify-between gap-4 rounded-2xl p-5 lg:flex-row lg:items-center">
          <div className="flex items-start gap-3">
            <Info className="mt-0.5 h-4 w-4 shrink-0 text-[var(--accent)]" />
            <div className="text-xs leading-relaxed text-[var(--ink-secondary)]">
              <strong className="text-[var(--ink-primary)]">Historical vs Latest Audit:</strong>{' '}
              {TEST_SUITE_SUMMARY.discrepancyNote}
            </div>
          </div>
          <div className="flex shrink-0 flex-wrap items-center gap-2.5 font-mono text-[11px] text-[var(--ink-muted)]">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-hairline)] bg-[var(--bg-well)] px-3 py-1">
              <Clock className="h-3.5 w-3.5 text-[var(--accent)]" />
              {TEST_SUITE_SUMMARY.lastRecordedDate}
            </span>
            <span className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-hairline)] bg-[var(--bg-well)] px-3 py-1">
              <Terminal className="h-3.5 w-3.5 text-[var(--accent)]" />
              {TEST_SUITE_SUMMARY.environment}
            </span>
          </div>
        </div>

        {/* 6-Category Timeline & Expandable Module Logs */}
        <div className="mt-6 space-y-3">
          {TEST_CATEGORIES.map((cat) => {
            const isOpen = expandedCat === cat.id;
            const pct = (cat.passed / cat.total) * 100;
            return (
              <div key={cat.id} className="surface-card overflow-hidden rounded-2xl">
                <button
                  type="button"
                  onClick={() => setExpandedCat(isOpen ? '' : cat.id)}
                  className="flex w-full flex-col gap-3 p-5 text-left sm:flex-row sm:items-center sm:justify-between"
                >
                  <div className="flex items-center gap-3">
                    <CheckCircle2 className="h-4 w-4 shrink-0 text-[var(--accent)]" />
                    <div>
                      <div className="text-sm font-bold text-[var(--ink-primary)]">
                        {cat.name}
                      </div>
                      <div className="font-mono text-[11px] text-[var(--ink-muted)]">
                        {cat.modules.length} module{cat.modules.length > 1 ? 's' : ''}
                      </div>
                    </div>
                  </div>

                  <div className="flex items-center gap-4">
                    <div className="w-36 sm:w-48">
                      <div className="mb-1 flex justify-between font-mono text-[10px] text-[var(--ink-secondary)]">
                        <span>{cat.passed}/{cat.total} passed</span>
                        <span className="text-[var(--accent)]">{pct.toFixed(0)}%</span>
                      </div>
                      <div className="h-1.5 overflow-hidden rounded-full bg-[var(--bg-well)]">
                        <div
                          className="h-full rounded-full bg-[var(--accent)]"
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                    </div>
                    <span className="rounded-full border border-[var(--border-accent)] bg-[var(--accent-soft)] px-2.5 py-0.5 font-mono text-[10px] font-semibold text-[var(--accent)]">
                      {cat.status}
                    </span>
                    <ChevronDown
                      className={`h-4 w-4 text-[var(--ink-muted)] transition-transform ${
                        isOpen ? 'rotate-180' : ''
                      }`}
                    />
                  </div>
                </button>

                {isOpen && (
                  <div className="border-t border-[var(--border-hairline)] bg-[var(--bg-well)] px-5 py-4">
                    <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2">
                      {cat.modules.map((mod) => (
                        <div
                          key={mod.name}
                          className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3.5"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="font-mono text-xs font-medium text-[var(--accent)]">
                              {mod.name}
                            </span>
                            <span className="font-mono text-[11px] text-[var(--ink-secondary)]">
                              {mod.count} {mod.count === 1 ? 'case' : 'cases'}
                            </span>
                          </div>
                          <p className="mt-1 text-xs text-[var(--ink-secondary)]">
                            {mod.description}
                          </p>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>
    </section>
  );
};
