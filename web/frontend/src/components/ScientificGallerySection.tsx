import React, { useEffect, useState } from 'react';
import { Maximize2, X, ZoomIn, ZoomOut } from 'lucide-react';
import { RESEARCH_FIGURES, ResearchFigure } from '../data/galleryAndTestsData';

const CATEGORIES = [
  'All',
  'MNIST Real-Data Pilot',
  'Architecture Diagrams',
  'Model Architectures',
  'Algorithms',
  'Advanced Analysis',
] as const;

export const ScientificGallerySection: React.FC = () => {
  const [category, setCategory] = useState<(typeof CATEGORIES)[number]>('All');
  const [featured, setFeatured] = useState<ResearchFigure>(RESEARCH_FIGURES[0]);
  const [lightbox, setLightbox] = useState<ResearchFigure | null>(null);
  const [zoom, setZoom] = useState<number>(1);

  const visibleFigures =
    category === 'All'
      ? RESEARCH_FIGURES
      : RESEARCH_FIGURES.filter((f) => f.category === category);

  useEffect(() => {
    if (!lightbox) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setLightbox(null);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [lightbox]);

  return (
    <section
      id="gallery"
      className="border-t border-[var(--border-hairline)] py-24 sm:py-28"
    >
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-10">
        <div className="mb-10 flex flex-col justify-between gap-6 lg:flex-row lg:items-end">
          <div className="max-w-2xl">
            <span className="font-mono text-[11px] uppercase tracking-[0.2em] text-[var(--accent)]">
              Section I · Scientific Visual Atlas
            </span>
            <h2 className="mt-2 text-3xl font-bold tracking-tight text-[var(--ink-primary)] sm:text-4xl">
              Standardized Research Visual Atlas (25 Verified Plates)
            </h2>
            <p className="mt-3 text-sm leading-relaxed text-[var(--ink-secondary)] sm:text-base">
              Source-verified system blueprints, exact PyTorch model topologies, algorithm flows, and programmatically plotted MNIST pilot &amp; 5-seed benchmark figures from <code className="font-mono text-xs text-[var(--accent)]">results/visual_documentation/</code>. Outdated prototype and pre-fix visuals are archived cleanly on disk and excluded from active views.
            </p>
          </div>

          <div className="inline-flex flex-wrap gap-1.5 rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-1.5">
            {CATEGORIES.map((cat) => (
              <button
                key={cat}
                type="button"
                onClick={() => setCategory(cat)}
                className={`rounded-xl px-3 py-1.5 text-xs font-medium transition ${
                  category === cat
                    ? 'border border-[var(--border-accent)] bg-[var(--accent-soft)] text-[var(--accent)]'
                    : 'text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
                }`}
              >
                {cat}
              </button>
            ))}
          </div>
        </div>

        {/* Featured Large Plate Spread */}
        <div className="surface-card mb-10 grid grid-cols-1 overflow-hidden rounded-3xl lg:grid-cols-12">
          <div className="relative bg-[#090d0b] p-4 lg:col-span-7">
            <img
              src={featured.src}
              alt={featured.title}
              className="mx-auto h-72 w-full object-contain sm:h-96"
            />
            <button
              type="button"
              onClick={() => {
                setZoom(1);
                setLightbox(featured);
              }}
              className="absolute bottom-4 right-4 inline-flex items-center gap-1.5 rounded-full bg-black/80 px-3.5 py-1.5 font-mono text-[11px] text-white backdrop-blur-md transition hover:bg-black"
            >
              <Maximize2 className="h-3.5 w-3.5 text-emerald-300" />
              Inspect Full Resolution
            </button>
          </div>

          <div className="flex flex-col justify-between p-6 sm:p-8 lg:col-span-5">
            <div>
              <span className="font-mono text-[11px] uppercase tracking-wider text-[var(--accent)]">
                Featured Plate · {featured.category}
              </span>
              <h3 className="mt-2 text-2xl font-bold text-[var(--ink-primary)]">
                {featured.title}
              </h3>
              <p className="mt-3 text-sm leading-relaxed text-[var(--ink-secondary)]">
                {featured.explanation}
              </p>
            </div>
            <div className="mt-6 border-t border-[var(--border-hairline)] pt-4">
              <div className="text-xs font-semibold text-[var(--ink-primary)]">
                {featured.caption}
              </div>
              <div className="mt-1 font-mono text-[11px] text-[var(--ink-muted)]">
                {featured.reference}
              </div>
            </div>
          </div>
        </div>

        {/* Thumbnail Atlas Grid */}
        <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-4">
          {visibleFigures.map((fig) => {
            const isSelected = fig.id === featured.id;
            return (
              <figure
                key={fig.id}
                className={`surface-card group flex flex-col justify-between overflow-hidden rounded-2xl ${
                  isSelected ? 'ring-1 ring-[var(--accent)]' : ''
                }`}
              >
                <div className="relative bg-[#090d0b] p-2">
                  <button
                    type="button"
                    onClick={() => setFeatured(fig)}
                    className="block w-full"
                    aria-label={`Select ${fig.title}`}
                  >
                    <img
                      src={fig.src}
                      alt={fig.title}
                      loading="lazy"
                      className="h-40 w-full object-contain transition duration-300 group-hover:scale-[1.02]"
                    />
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setZoom(1);
                      setLightbox(fig);
                    }}
                    aria-label={`Zoom ${fig.title}`}
                    className="absolute bottom-2.5 right-2.5 rounded-full bg-black/75 p-1.5 text-white opacity-90 transition hover:bg-black"
                  >
                    <Maximize2 className="h-3.5 w-3.5 text-emerald-300" />
                  </button>
                </div>

                <figcaption className="p-4">
                  <div className="font-mono text-[10px] uppercase tracking-wider text-[var(--accent)]">
                    {fig.category}
                  </div>
                  <h4 className="mt-1 text-sm font-semibold text-[var(--ink-primary)]">
                    {fig.title}
                  </h4>
                  <p className="mt-1 text-[11px] text-[var(--ink-muted)]">
                    {fig.caption}
                  </p>
                </figcaption>
              </figure>
            );
          })}
        </div>
      </div>

      {/* Fullscreen Lightbox with Zoom */}
      {lightbox && (
        <div
          onClick={() => setLightbox(null)}
          className="fixed inset-0 z-[100] flex items-center justify-center bg-black/85 p-4 backdrop-blur-md sm:p-8"
          role="dialog"
          aria-modal="true"
          aria-label={lightbox.title}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="glass-material max-h-[92vh] w-full max-w-5xl overflow-y-auto rounded-3xl p-5 sm:p-7"
          >
            <div className="mb-4 flex flex-wrap items-start justify-between gap-4">
              <div>
                <span className="font-mono text-[11px] uppercase tracking-wider text-[var(--accent)]">
                  {lightbox.category}
                </span>
                <h3 className="mt-1 text-xl font-bold text-[var(--ink-primary)]">
                  {lightbox.title}
                </h3>
              </div>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setZoom((z) => Math.max(1, Number((z - 0.5).toFixed(1))))}
                  className="glass-button p-2"
                  aria-label="Zoom out"
                >
                  <ZoomOut className="h-4 w-4" />
                </button>
                <span className="font-mono text-xs text-[var(--ink-primary)]">
                  {zoom}×
                </span>
                <button
                  type="button"
                  onClick={() => setZoom((z) => Math.min(2.5, Number((z + 0.5).toFixed(1))))}
                  className="glass-button p-2"
                  aria-label="Zoom in"
                >
                  <ZoomIn className="h-4 w-4" />
                </button>
                <button
                  type="button"
                  onClick={() => setLightbox(null)}
                  className="glass-button p-2"
                  aria-label="Close figure"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
            </div>

            <div className="overflow-auto rounded-2xl border border-[var(--border-hairline)] bg-[#090d0b] p-4">
              <img
                src={lightbox.src}
                alt={lightbox.title}
                style={{ transform: `scale(${zoom})`, transformOrigin: 'center center' }}
                className="mx-auto max-h-[60vh] w-auto object-contain transition-transform duration-200"
              />
            </div>

            <div className="mt-4 space-y-1">
              <p className="text-sm text-[var(--ink-primary)]">{lightbox.explanation}</p>
              <p className="font-mono text-xs text-[var(--ink-muted)]">
                {lightbox.caption} · {lightbox.reference}
              </p>
            </div>
          </div>
        </div>
      )}
    </section>
  );
};
