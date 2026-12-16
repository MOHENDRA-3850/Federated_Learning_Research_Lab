import React, { useEffect, useState } from 'react';
import { Menu, X, ExternalLink } from 'lucide-react';
import { GITHUB_REPO_URL } from '../data/researchData';

const NAV_ITEMS = [
  { label: 'Philosophy', href: '#philosophy', id: 'philosophy' },
  { label: 'Architecture', href: '#architecture', id: 'architecture' },
  { label: 'Heterogeneity', href: '#heterogeneity', id: 'heterogeneity' },
  { label: 'Algorithms', href: '#algorithms', id: 'algorithms' },
  { label: 'Experiments', href: '#experiments', id: 'experiments' },
  { label: 'Atlas', href: '#gallery', id: 'gallery' },
  { label: 'Validation', href: '#validation', id: 'validation' },
];

export const Navbar: React.FC = () => {
  const [scrolled, setScrolled] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [activeId, setActiveId] = useState<string>('overview');

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 32);
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  useEffect(() => {
    const ids = ['overview', ...NAV_ITEMS.map((i) => i.id)];
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) setActiveId(entry.target.id);
        });
      },
      { rootMargin: '-32% 0px -56% 0px', threshold: 0.02 }
    );
    ids.forEach((id) => {
      const el = document.getElementById(id);
      if (el) observer.observe(el);
    });
    return () => observer.disconnect();
  }, []);

  return (
    <header className="fixed inset-x-0 top-0 z-50 px-4 pt-3.5 sm:px-6 lg:px-10">
      <nav
        aria-label="Primary Navigation"
        className={`mx-auto flex max-w-7xl items-center justify-between rounded-2xl px-4 py-2.5 transition-all duration-300 sm:px-6 ${
          scrolled ? 'glass-nav' : 'bg-transparent border border-transparent'
        }`}
      >
        <a href="#overview" className="group flex items-baseline gap-2.5">
          <span className="h-2 w-2 self-center rounded-full bg-[var(--accent)]" />
          <span className="text-sm font-semibold tracking-tight text-[var(--ink-primary)] sm:text-[15px]">
            Federated Learning Research Lab
          </span>
          <span className="hidden font-serif text-sm italic text-[var(--ink-muted)] sm:inline">
            / Mohendra Dey
          </span>
        </a>

        <div className="hidden items-center gap-0.5 lg:flex">
          {NAV_ITEMS.map((item) => {
            const isActive = activeId === item.id;
            return (
              <a
                key={item.label}
                href={item.href}
                className={`rounded-full px-3 py-1.5 text-xs font-medium transition ${
                  isActive
                    ? 'bg-[var(--accent-soft)] text-[var(--accent)]'
                    : 'text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
                }`}
              >
                {item.label}
              </a>
            );
          })}

          <a
            href={GITHUB_REPO_URL}
            target="_blank"
            rel="noopener noreferrer"
            className="ml-2 inline-flex items-center gap-1.5 rounded-full border border-[var(--border-accent)] bg-[var(--accent-soft)] px-3.5 py-1 text-xs font-medium text-[var(--accent)] transition hover:bg-[var(--accent)] hover:text-[var(--btn-primary-ink)]"
          >
            GitHub
            <ExternalLink className="h-3 w-3" />
          </a>
        </div>

        <button
          type="button"
          onClick={() => setMobileOpen((p) => !p)}
          aria-label="Toggle navigation menu"
          className="rounded-full border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2 text-[var(--ink-primary)] lg:hidden"
        >
          {mobileOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
        </button>
      </nav>

      {mobileOpen && (
        <div className="glass-material mx-auto mt-2 max-w-7xl rounded-2xl p-4 lg:hidden">
          <div className="mb-2 px-3 font-serif text-sm italic text-[var(--ink-muted)]">
            Researcher: Mohendra Dey
          </div>
          <div className="flex flex-col gap-1">
            {NAV_ITEMS.map((item) => (
              <a
                key={item.label}
                href={item.href}
                onClick={() => setMobileOpen(false)}
                className={`rounded-xl px-3 py-2 text-sm font-medium ${
                  activeId === item.id
                    ? 'bg-[var(--accent-soft)] text-[var(--accent)]'
                    : 'text-[var(--ink-secondary)]'
                }`}
              >
                {item.label}
              </a>
            ))}
            <a
              href={GITHUB_REPO_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="glass-button-primary mt-2 text-sm"
            >
              GitHub Repository
              <ExternalLink className="h-3.5 w-3.5" />
            </a>
          </div>
        </div>
      )}
    </header>
  );
};
