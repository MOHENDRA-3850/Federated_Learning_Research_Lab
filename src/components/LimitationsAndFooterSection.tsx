import React from 'react';
import {
  Github,
  BookOpen,
  Code2,
  User,
  ExternalLink,
} from 'lucide-react';
import {
  GITHUB_REPO_URL,
  LIMITATIONS_AND_FUTURE,
  RESEARCHER_PROFILE,
  TECH_STACK,
} from '../data/researchData';

export const LimitationsAndFooterSection: React.FC = () => {
  const apiBase = import.meta.env.VITE_API_BASE_URL as string | undefined;

  return (
    <>
      {/* Section K — Limitations and Future Directions */}
      <section
        id="limitations"
        className="border-t border-[var(--border-hairline)] py-24 sm:py-28"
      >
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-10">
          <div className="mb-12 max-w-3xl">
            <span className="font-mono text-[11px] uppercase tracking-[0.2em] text-[var(--accent)]">
              Section K · Methodological Candor &amp; Roadmap
            </span>
            <h2 className="mt-2 text-3xl font-bold tracking-tight text-[var(--ink-primary)] sm:text-4xl">
              Known Limitations &amp; Future Research Directions
            </h2>
            <p className="mt-3 text-sm leading-relaxed text-[var(--ink-secondary)] sm:text-base">
              Documented directly from <code className="font-mono text-xs text-[var(--accent)]">docs/LIMITATIONS.md</code> to delineate current prototype boundaries from future empirical milestones.
            </p>
          </div>

          <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
            {LIMITATIONS_AND_FUTURE.map((item, idx) => (
              <div key={item.title} className="surface-card rounded-3xl p-6 sm:p-7">
                <div className="font-mono text-xs text-[var(--accent-champagne)]">
                  LIMITATION 0{idx + 1}
                </div>
                <h3 className="mt-1.5 text-lg font-bold text-[var(--ink-primary)]">
                  {item.title}
                </h3>
                <p className="mt-2.5 text-xs leading-relaxed text-[var(--ink-secondary)] sm:text-sm">
                  {item.body}
                </p>
                <div className="mt-4 border-t border-[var(--border-hairline)] pt-3 text-xs leading-relaxed text-[var(--ink-primary)]">
                  <span className="font-mono text-[10px] uppercase tracking-wider text-[var(--accent)]">
                    Future Direction:{' '}
                  </span>
                  {item.direction}
                </div>
              </div>
            ))}
          </div>

          {/* Verified Technology Stack Strip */}
          <div className="mt-14 border-t border-[var(--border-hairline)] pt-10">
            <div className="mb-5 font-mono text-[11px] uppercase tracking-[0.2em] text-[var(--ink-muted)]">
              Verified Software &amp; Scientific Computing Stack
            </div>
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
              {TECH_STACK.map((group) => (
                <div key={group.category} className="surface-card rounded-2xl p-4">
                  <div className="text-xs font-bold text-[var(--ink-primary)]">
                    {group.category}
                  </div>
                  <div className="mt-2.5 flex flex-wrap gap-1.5">
                    {group.items.map((item) => (
                      <span
                        key={item}
                        className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-well)] px-2 py-1 font-mono text-[10px] text-[var(--ink-secondary)]"
                      >
                        {item}
                      </span>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* Sections L & M — Researcher Profile + Source Code & Documentation */}
      <section
        id="researcher"
        className="border-t border-[var(--border-hairline)] bg-[var(--bg-band)] py-20 sm:py-24"
      >
        <div className="mx-auto grid max-w-7xl grid-cols-1 gap-6 px-4 sm:px-6 lg:grid-cols-12 lg:px-10">
          {/* Section L: Researcher Profile */}
          <div className="surface-card rounded-3xl p-7 lg:col-span-5">
            <div className="flex items-center gap-3.5">
              <div className="flex h-12 w-12 items-center justify-center rounded-2xl border border-[var(--border-accent)] bg-[var(--accent-soft)] text-[var(--accent)]">
                <User className="h-5 w-5" />
              </div>
              <div>
                <h3 className="text-xl font-bold text-[var(--ink-primary)]">
                  {RESEARCHER_PROFILE.name}
                </h3>
                <p className="font-serif text-base italic text-[var(--accent)]">
                  {RESEARCHER_PROFILE.role}
                </p>
              </div>
            </div>

            <div className="mt-6">
              <div className="font-mono text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
                Research Interests
              </div>
              <div className="mt-3 flex flex-wrap gap-2">
                {RESEARCHER_PROFILE.interests.map((interest) => (
                  <span
                    key={interest}
                    className="rounded-full border border-[var(--border-hairline)] bg-[var(--bg-well)] px-3 py-1 text-xs text-[var(--ink-secondary)]"
                  >
                    {interest}
                  </span>
                ))}
              </div>
            </div>
          </div>

          {/* Section M: Source Code & Documentation */}
          <div className="glass-material flex flex-col justify-between rounded-3xl p-7 lg:col-span-7">
            <div>
              <div className="inline-flex items-center gap-2 font-mono text-[11px] uppercase tracking-wider text-[var(--accent)]">
                <Github className="h-3.5 w-3.5" />
                Section M · Open Source Code &amp; Documentation
              </div>
              <h3 className="mt-3 text-2xl font-bold text-[var(--ink-primary)]">
                Federated_Learning_Research_Lab
              </h3>
              <p className="mt-2 text-sm leading-relaxed text-[var(--ink-secondary)]">
                Inspect all Python algorithm modules, mathematical invariant suites, reproducibility CLI tooling, and full Markdown audit documents on GitHub.
              </p>
            </div>

            <div className="mt-7 flex flex-wrap gap-3">
              <a
                href={GITHUB_REPO_URL}
                target="_blank"
                rel="noopener noreferrer"
                className="glass-button-primary"
              >
                <Github className="h-4 w-4" />
                Explore Repository
                <ExternalLink className="h-3.5 w-3.5" />
              </a>
              <a
                href={`${GITHUB_REPO_URL}/tree/main/implementation`}
                target="_blank"
                rel="noopener noreferrer"
                className="glass-button"
              >
                <Code2 className="h-4 w-4 text-[var(--accent)]" />
                View Source Code
              </a>
              <a
                href={`${GITHUB_REPO_URL}/tree/main/docs`}
                target="_blank"
                rel="noopener noreferrer"
                className="glass-button"
              >
                <BookOpen className="h-4 w-4 text-[var(--accent)]" />
                Research Documentation
              </a>
            </div>
          </div>
        </div>
      </section>

      {/* Section N — Editorial Footer */}
      <footer className="border-t border-[var(--border-hairline)] bg-[var(--bg-canvas)] py-14">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-10">
          <div className="grid grid-cols-1 gap-10 border-b border-[var(--border-hairline)] pb-10 md:grid-cols-12">
            <div className="md:col-span-5">
              <div className="text-base font-bold text-[var(--ink-primary)]">
                Federated Learning Research Lab
              </div>
              <div className="mt-1 font-serif text-base italic text-[var(--accent)]">
                Mohendra Dey — Independent Researcher
              </div>
              <p className="mt-3 max-w-sm text-xs leading-relaxed text-[var(--ink-muted)]">
                Heterogeneous Federated Learning, Collaborative Machine Learning Systems, Domain Adaptation, and Scientific Computing.
              </p>
            </div>

            <div className="md:col-span-4">
              <div className="font-mono text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
                Navigation
              </div>
              <div className="mt-3 grid grid-cols-2 gap-2 text-xs text-[var(--ink-secondary)]">
                <a href="#overview" className="hover:text-[var(--accent)]">Overview</a>
                <a href="#philosophy" className="hover:text-[var(--accent)]">Philosophy</a>
                <a href="#architecture" className="hover:text-[var(--accent)]">Architecture</a>
                <a href="#heterogeneity" className="hover:text-[var(--accent)]">Heterogeneity</a>
                <a href="#algorithms" className="hover:text-[var(--accent)]">Algorithms</a>
                <a href="#mathematics" className="hover:text-[var(--accent)]">Mathematics</a>
                <a href="#experiments" className="hover:text-[var(--accent)]">Experiments</a>
                <a href="#gallery" className="hover:text-[var(--accent)]">Visual Atlas</a>
                <a href="#validation" className="hover:text-[var(--accent)]">Validation</a>
                <a href="#limitations" className="hover:text-[var(--accent)]">Limitations</a>
              </div>
            </div>

            <div className="flex flex-col justify-between md:col-span-3 md:items-end">
              <div className="font-mono text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
                Open Scientific Archive
              </div>

              <a
                href={GITHUB_REPO_URL}
                target="_blank"
                rel="noopener noreferrer"
                className="mt-4 inline-flex items-center gap-1.5 font-mono text-xs text-[var(--accent)] hover:underline"
              >
                GitHub Repository <ExternalLink className="h-3 w-3" />
              </a>
            </div>
          </div>

          <div className="mt-6 flex flex-col items-center justify-between gap-3 text-xs text-[var(--ink-muted)] sm:flex-row">
            <span>© 2026 Mohendra Dey · MIT License</span>
            <span className="font-mono text-[11px]">
              {apiBase
                ? `API Endpoint: ${apiBase}`
                : 'Static Publication Build · Netlify Ready'}
            </span>
          </div>
        </div>
      </footer>
    </>
  );
};
