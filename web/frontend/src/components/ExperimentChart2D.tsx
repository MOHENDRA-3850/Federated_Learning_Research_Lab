import React, { useMemo, useRef, useState } from 'react';
import { Download, ZoomIn, ZoomOut } from 'lucide-react';
import { ExperimentPayload } from '../data/experimentsCatalog';

type View2D = 'accuracy' | 'loss' | 'clients' | 'comm' | 'classification' | 'algorithms';

const CLIENT_COLORS = [
  '#3cb388',
  '#d4b475',
  '#6ee7b7',
  '#94a3b8',
  '#60a5fa',
  '#f472b6',
  '#a78bfa',
  '#fb923c',
];

export const ExperimentChart2D: React.FC<{ data: ExperimentPayload }> = ({ data }) => {
  const svgRef = useRef<SVGSVGElement>(null);
  const [hoverIndex, setHoverIndex] = useState<number | null>(null);
  const [roundWindow, setRoundWindow] = useState<[number, number]>([1, 99]);

  const hasClientHistory = data.client_history.length > 0;
  const hasComm = data.history.some((h) => h.round_comm_mb !== undefined);
  const hasClassification =
    data.final_test_metrics.macro_precision !== undefined ||
    data.final_test_metrics.macro_recall !== undefined ||
    data.final_test_metrics.macro_f1 !== undefined;
  const hasBenchmarks = (data.benchmarkSeries?.length ?? 0) > 0;

  const availableViews: { id: View2D; label: string }[] = useMemo(() => {
    const views: { id: View2D; label: string }[] = [];
    if (data.history.length > 0) {
      views.push({ id: 'accuracy', label: 'Accuracy & Convergence' });
      views.push({ id: 'loss', label: 'Train / Val / Test Loss' });
    }
    if (hasClientHistory) {
      views.push({ id: 'clients', label: 'Client-Wise Accuracy' });
    }
    if (hasComm) {
      views.push({ id: 'comm', label: 'Communication (MB)' });
    }
    if (hasClassification) {
      views.push({ id: 'classification', label: 'Precision / Recall / F1' });
    }
    if (hasBenchmarks) {
      views.push({ id: 'algorithms', label: 'Algorithm Comparison' });
    }
    return views;
  }, [data.history.length, hasClientHistory, hasComm, hasClassification, hasBenchmarks]);

  const [activeView, setActiveView] = useState<View2D>(
    availableViews[0]?.id ?? 'accuracy'
  );

  React.useEffect(() => {
    if (!availableViews.some((v) => v.id === activeView) && availableViews[0]) {
      setActiveView(availableViews[0].id);
    }
    const maxR = Math.max(1, ...data.history.map((h) => h.round));
    setRoundWindow([1, maxR]);
    setHoverIndex(null);
  }, [data.experiment_id, data.history, availableViews, activeView]);

  const filteredHistory = useMemo(
    () =>
      data.history.filter(
        (h) => h.round >= roundWindow[0] && h.round <= roundWindow[1]
      ),
    [data.history, roundWindow]
  );

  const clientSeries = useMemo(() => {
    const map = new Map<number, { round: number; val: number }[]>();
    data.client_history.forEach((ch) => {
      if (ch.round < roundWindow[0] || ch.round > roundWindow[1]) return;
      const metric = ch.local_val_accuracy ?? ch.local_test_accuracy;
      if (metric === undefined || metric === null) return;
      if (!map.has(ch.client_id)) map.set(ch.client_id, []);
      map.get(ch.client_id)!.push({ round: ch.round, val: metric });
    });
    return Array.from(map.entries()).sort((a, b) => a[0] - b[0]);
  }, [data.client_history, roundWindow]);

  const downloadSvg = () => {
    if (!svgRef.current) return;
    const serialized = new XMLSerializer().serializeToString(svgRef.current);
    const blob = new Blob([serialized], { type: 'image/svg+xml;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${data.experiment_id}_${activeView}.svg`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const downloadPng = () => {
    if (!svgRef.current) return;
    const serialized = new XMLSerializer().serializeToString(svgRef.current);
    const img = new Image();
    const blob = new Blob([serialized], { type: 'image/svg+xml;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    img.onload = () => {
      const canvas = document.createElement('canvas');
      canvas.width = 1440;
      canvas.height = 680;
      const ctx = canvas.getContext('2d');
      if (ctx) {
        ctx.fillStyle = '#0a0f0c';
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
        const a = document.createElement('a');
        a.href = canvas.toDataURL('image/png');
        a.download = `${data.experiment_id}_${activeView}.png`;
        a.click();
      }
      URL.revokeObjectURL(url);
    };
    img.src = url;
  };

  if (availableViews.length === 0) {
    return (
      <div className="flex h-80 items-center justify-center rounded-2xl border border-[var(--border-hairline)] bg-[#080c0a] font-mono text-xs text-[var(--ink-muted)]">
        No round history recorded yet. Start or load an experiment to plot metrics.
      </div>
    );
  }

  const maxRoundAll = Math.max(1, ...data.history.map((h) => h.round));

  return (
    <div className="flex flex-col">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap gap-1.5">
          {availableViews.map((v) => (
            <button
              key={v.id}
              type="button"
              onClick={() => {
                setActiveView(v.id);
                setHoverIndex(null);
              }}
              className={`rounded-full border px-3 py-1 text-xs font-medium transition ${
                activeView === v.id
                  ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]'
                  : 'border-[var(--border-hairline)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
              }`}
            >
              {v.label}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-2">
          {data.history.length > 2 && (
            <div className="hidden items-center gap-1 rounded-full border border-[var(--border-hairline)] bg-[var(--bg-well)] px-2.5 py-1 sm:inline-flex">
              <button
                type="button"
                onClick={() =>
                  setRoundWindow(([s, e]) =>
                    e - s > 1 ? [s + 1, e] : [s, e]
                  )
                }
                aria-label="Zoom in rounds"
                className="p-0.5 text-[var(--ink-secondary)] hover:text-[var(--accent)]"
              >
                <ZoomIn className="h-3.5 w-3.5" />
              </button>
              <span className="font-mono text-[10px] text-[var(--ink-muted)]">
                R{roundWindow[0]}–R{roundWindow[1]}
              </span>
              <button
                type="button"
                onClick={() => setRoundWindow([1, maxRoundAll])}
                aria-label="Reset round zoom"
                className="p-0.5 text-[var(--ink-secondary)] hover:text-[var(--accent)]"
              >
                <ZoomOut className="h-3.5 w-3.5" />
              </button>
            </div>
          )}

          <button
            type="button"
            onClick={downloadSvg}
            className="inline-flex items-center gap-1 rounded-full border border-[var(--border-hairline)] bg-[var(--bg-well)] px-3 py-1 font-mono text-[11px] text-[var(--ink-secondary)] hover:border-[var(--accent)] hover:text-[var(--ink-primary)]"
          >
            <Download className="h-3 w-3" /> SVG
          </button>
          <button
            type="button"
            onClick={downloadPng}
            className="inline-flex items-center gap-1 rounded-full border border-[var(--border-hairline)] bg-[var(--bg-well)] px-3 py-1 font-mono text-[11px] text-[var(--ink-secondary)] hover:border-[var(--accent)] hover:text-[var(--ink-primary)]"
          >
            <Download className="h-3 w-3" /> PNG
          </button>
        </div>
      </div>

      <div className="relative rounded-2xl border border-[var(--border-hairline)] bg-[#080c0a] p-4 sm:p-6">
        {(activeView === 'accuracy' || activeView === 'loss' || activeView === 'comm') && (
          <RoundLineSVG
            ref={svgRef}
            points={filteredHistory}
            mode={activeView}
            finalTestAcc={data.final_test_metrics.accuracy ?? data.final_accuracy}
            hoverIndex={hoverIndex}
            onHover={setHoverIndex}
          />
        )}

        {activeView === 'clients' && (
          <ClientLinesSVG
            ref={svgRef}
            series={clientSeries}
            hoverIndex={hoverIndex}
            onHover={setHoverIndex}
          />
        )}

        {activeView === 'classification' && (
          <BarMetricsSVG
            ref={svgRef}
            title="Held-Out Classification Metrics"
            bars={[
              { label: 'Test Acc', value: data.final_test_metrics.accuracy ?? 0 },
              { label: 'Balanced Acc', value: data.final_test_metrics.balanced_accuracy ?? 0 },
              { label: 'Macro Prec', value: data.final_test_metrics.macro_precision ?? 0 },
              { label: 'Macro Recall', value: data.final_test_metrics.macro_recall ?? 0 },
              { label: 'Macro F1', value: data.final_test_metrics.macro_f1 ?? 0 },
            ]}
          />
        )}

        {activeView === 'algorithms' && data.benchmarkSeries && (
          <BarMetricsSVG
            ref={svgRef}
            title="Heterogeneous Algorithm Mean Final Accuracy (3 Seeds)"
            bars={data.benchmarkSeries.map((b) => {
              const mean =
                b.runs.reduce((s, r) => s + r.metrics.final_accuracy, 0) /
                Math.max(1, b.runs.length);
              return { label: b.method, value: mean };
            })}
          />
        )}
      </div>
    </div>
  );
};

const RoundLineSVG = React.forwardRef<
  SVGSVGElement,
  {
    points: ExperimentPayload['history'];
    mode: 'accuracy' | 'loss' | 'comm';
    finalTestAcc?: number;
    hoverIndex: number | null;
    onHover: (idx: number | null) => void;
  }
>(({ points, mode, finalTestAcc, hoverIndex, onHover }, ref) => {
  const w = 720;
  const h = 320;
  const padL = 56;
  const padR = 24;
  const padT = 24;
  const padB = 42;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const getPrimary = (p: ExperimentPayload['history'][number]) => {
    if (mode === 'accuracy') return p.val_accuracy ?? p.test_accuracy ?? 0;
    if (mode === 'comm') return p.round_comm_mb ?? 0;
    return p.val_loss ?? p.test_loss ?? p.train_loss ?? 0;
  };

  const getSecondary = (p: ExperimentPayload['history'][number]) => {
    if (mode === 'accuracy') return p.test_accuracy;
    if (mode === 'comm') return p.upload_mb ?? 0;
    return p.train_loss;
  };

  const yValues = points.flatMap((p) => {
    const a = getPrimary(p);
    const b = getSecondary(p);
    return b !== null && b !== undefined ? [a, b] : [a];
  });

  const yMin =
    mode === 'accuracy' || mode === 'comm'
      ? 0
      : Math.max(0, Math.floor(Math.min(...yValues) * 4) / 4);
  const yMax =
    mode === 'accuracy'
      ? Math.min(1, Math.max(0.4, Math.ceil(Math.max(...yValues, 0.2) * 5) / 5))
      : Math.max(0.5, Math.ceil(Math.max(...yValues, 1) * 4) / 4);

  const getX = (i: number) =>
    points.length <= 1 ? padL + plotW / 2 : padL + (i / (points.length - 1)) * plotW;
  const getY = (val: number) =>
    padT + plotH - ((val - yMin) / Math.max(1e-6, yMax - yMin)) * plotH;

  const hovered = hoverIndex !== null ? points[hoverIndex] : null;
  const secondaryPts = points
    .map((p, i) => ({ i, val: getSecondary(p) }))
    .filter((item): item is { i: number; val: number } => item.val !== null && item.val !== undefined);

  return (
    <div>
      <svg ref={ref} viewBox={`0 0 ${w} ${h}`} className="w-full overflow-visible">
        {[0, 0.25, 0.5, 0.75, 1].map((t) => {
          const val = yMin + t * (yMax - yMin);
          const y = getY(val);
          return (
            <g key={t}>
              <line x1={padL} x2={w - padR} y1={y} y2={y} stroke="rgba(242,245,243,0.08)" strokeDasharray="4 4" />
              <text x={padL - 8} y={y + 4} textAnchor="end" fill="#7c8c83" fontSize="11" fontFamily="JetBrains Mono, monospace">
                {mode === 'accuracy' ? `${(val * 100).toFixed(0)}%` : val.toFixed(2)}
              </text>
            </g>
          );
        })}

        <line x1={padL} x2={padL} y1={padT} y2={h - padB} stroke="#334139" />
        <line x1={padL} x2={w - padR} y1={h - padB} y2={h - padB} stroke="#334139" />

        {/* Final Held-out Test reference line in live runs where round test_accuracy is null */}
        {mode === 'accuracy' && finalTestAcc !== undefined && secondaryPts.length === 0 && (
          <g>
            <line
              x1={padL}
              x2={w - padR}
              y1={getY(finalTestAcc)}
              y2={getY(finalTestAcc)}
              stroke="#d4b475"
              strokeDasharray="5 4"
              strokeWidth="1.6"
            />
            <text x={w - padR - 4} y={getY(finalTestAcc) - 6} textAnchor="end" fill="#d4b475" fontSize="10" fontFamily="JetBrains Mono, monospace">
              Final Test: {(finalTestAcc * 100).toFixed(1)}%
            </text>
          </g>
        )}

        <polyline
          fill="none"
          stroke="#3cb388"
          strokeWidth="3"
          points={points.map((p, i) => `${getX(i)},${getY(getPrimary(p))}`).join(' ')}
        />

        {secondaryPts.length > 1 && (
          <polyline
            fill="none"
            stroke="#d4b475"
            strokeWidth="2.4"
            strokeDasharray="6 4"
            points={secondaryPts.map((s) => `${getX(s.i)},${getY(s.val)}`).join(' ')}
          />
        )}

        {hoverIndex !== null && points[hoverIndex] && (
          <line
            x1={getX(hoverIndex)}
            x2={getX(hoverIndex)}
            y1={padT}
            y2={h - padB}
            stroke="rgba(212,180,117,0.45)"
            strokeWidth="1.5"
          />
        )}

        {points.map((p, i) => {
          const x = getX(i);
          const y1 = getY(getPrimary(p));
          const sec = getSecondary(p);
          return (
            <g
              key={p.round}
              onMouseEnter={() => onHover(i)}
              onMouseLeave={() => onHover(null)}
              className="cursor-pointer"
            >
              <rect x={x - 18} y={padT} width={36} height={plotH} fill="transparent" />
              <circle cx={x} cy={y1} r={hoverIndex === i ? 6 : 4.5} fill="#3cb388" stroke="#060807" strokeWidth="2" />
              {sec !== null && sec !== undefined && (
                <circle cx={x} cy={getY(sec)} r={hoverIndex === i ? 5.5 : 4} fill="#d4b475" stroke="#060807" strokeWidth="1.5" />
              )}
              <text x={x} y={h - padB + 18} textAnchor="middle" fill="#bcc8c1" fontSize="11" fontFamily="JetBrains Mono, monospace">
                R{p.round}
              </text>
            </g>
          );
        })}

        <text x={padL + plotW / 2} y={h - 4} textAnchor="middle" fill="#7c8c83" fontSize="11" fontFamily="Space Grotesk, sans-serif">
          Federated Communication Round
        </text>
      </svg>

      <div className="mt-3 flex flex-wrap items-center justify-between gap-3 border-t border-[var(--border-hairline)] pt-3 text-xs">
        <div className="flex items-center gap-5 font-mono">
          <span className="flex items-center gap-2 text-[#58cfa3]">
            <span className="h-2.5 w-2.5 rounded-full bg-[#3cb388]" />
            {mode === 'accuracy'
              ? 'Validation Accuracy'
              : mode === 'comm'
              ? 'Total Round Comm (MB)'
              : 'Val / Test Loss'}
          </span>
          <span className="flex items-center gap-2 text-[#d4b475]">
            <span className="h-2.5 w-2.5 rounded-full bg-[#d4b475]" />
            {mode === 'accuracy'
              ? 'Test Accuracy'
              : mode === 'comm'
              ? 'Upload Bandwidth (MB)'
              : 'Local Train Loss'}
          </span>
        </div>
        <div className="font-mono text-[11px] text-[#f2f5f3]">
          {hovered
            ? `R${hovered.round} · Val Acc ${((hovered.val_accuracy ?? hovered.test_accuracy ?? 0) * 100).toFixed(2)}% · Train Loss ${hovered.train_loss.toFixed(4)}${hovered.round_comm_mb !== undefined ? ` · Comm ${hovered.round_comm_mb.toFixed(3)} MB` : ''}`
            : 'Hover any round to inspect exact telemetry'}
        </div>
      </div>
    </div>
  );
});

const ClientLinesSVG = React.forwardRef<
  SVGSVGElement,
  {
    series: [number, { round: number; val: number }[]][];
    hoverIndex: number | null;
    onHover: (idx: number | null) => void;
  }
>(({ series, hoverIndex, onHover }, ref) => {
  const w = 720;
  const h = 320;
  const padL = 56;
  const padR = 24;
  const padT = 24;
  const padB = 42;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const rounds = series[0]?.[1].map((p) => p.round) ?? [1];
  const allVals = series.flatMap(([, pts]) => pts.map((p) => p.val));
  const yMax = Math.min(1, Math.max(0.3, Math.ceil(Math.max(...allVals, 0.25) * 5) / 5));

  const getX = (idx: number) =>
    rounds.length <= 1 ? padL + plotW / 2 : padL + (idx / (rounds.length - 1)) * plotW;
  const getY = (val: number) => padT + plotH - (val / yMax) * plotH;

  return (
    <div>
      <svg ref={ref} viewBox={`0 0 ${w} ${h}`} className="w-full overflow-visible">
        {[0, 0.25, 0.5, 0.75, 1].map((t) => {
          const val = t * yMax;
          const y = getY(val);
          return (
            <g key={t}>
              <line x1={padL} x2={w - padR} y1={y} y2={y} stroke="rgba(242,245,243,0.08)" strokeDasharray="4 4" />
              <text x={padL - 8} y={y + 4} textAnchor="end" fill="#7c8c83" fontSize="11" fontFamily="JetBrains Mono, monospace">
                {(val * 100).toFixed(0)}%
              </text>
            </g>
          );
        })}

        {series.map(([cid, pts], sIdx) => {
          const color = CLIENT_COLORS[sIdx % CLIENT_COLORS.length];
          return (
            <g key={cid}>
              <polyline
                fill="none"
                stroke={color}
                strokeWidth="2.5"
                points={pts.map((p, i) => `${getX(i)},${getY(p.val)}`).join(' ')}
              />
              {pts.map((p, i) => (
                <circle
                  key={`${cid}-${p.round}`}
                  cx={getX(i)}
                  cy={getY(p.val)}
                  r={hoverIndex === i ? 5.5 : 4}
                  fill={color}
                  stroke="#060807"
                  strokeWidth="1.5"
                  onMouseEnter={() => onHover(i)}
                  onMouseLeave={() => onHover(null)}
                />
              ))}
            </g>
          );
        })}

        {rounds.map((r, i) => (
          <text key={r} x={getX(i)} y={h - padB + 18} textAnchor="middle" fill="#bcc8c1" fontSize="11" fontFamily="JetBrains Mono, monospace">
            R{r}
          </text>
        ))}
      </svg>

      <div className="mt-3 flex flex-wrap items-center justify-between gap-3 border-t border-[var(--border-hairline)] pt-3 text-xs">
        <div className="flex flex-wrap gap-4 font-mono">
          {series.map(([cid], i) => (
            <span key={cid} className="flex items-center gap-1.5 text-[#bcc8c1]">
              <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: CLIENT_COLORS[i % CLIENT_COLORS.length] }} />
              Client {cid}
            </span>
          ))}
        </div>
        {hoverIndex !== null && (
          <div className="font-mono text-[11px] text-[#58cfa3]">
            Round {rounds[hoverIndex]}:{' '}
            {series
              .map(([cid, pts]) => `C${cid}=${((pts[hoverIndex]?.val ?? 0) * 100).toFixed(1)}%`)
              .join(' · ')}
          </div>
        )}
      </div>
    </div>
  );
});

const BarMetricsSVG = React.forwardRef<
  SVGSVGElement,
  { title: string; bars: { label: string; value: number }[] }
>(({ title, bars }, ref) => {
  const w = 720;
  const h = 300;
  const padL = 56;
  const padB = 46;
  const padT = 30;
  const maxVal = Math.max(0.2, Math.ceil(Math.max(...bars.map((b) => b.value)) * 5) / 5);
  const colW = (w - padL - 30) / Math.max(1, bars.length);

  return (
    <div>
      <svg ref={ref} viewBox={`0 0 ${w} ${h}`} className="w-full overflow-visible">
        <text x={padL} y={16} fill="#bcc8c1" fontSize="12" fontWeight="600">
          {title}
        </text>
        {[0, 0.25, 0.5, 0.75, 1].map((t) => {
          const val = t * maxVal;
          const y = h - padB - t * (h - padT - padB);
          return (
            <g key={t}>
              <line x1={padL} x2={w - 20} y1={y} y2={y} stroke="rgba(242,245,243,0.08)" strokeDasharray="4 4" />
              <text x={padL - 8} y={y + 4} textAnchor="end" fill="#7c8c83" fontSize="11" fontFamily="JetBrains Mono, monospace">
                {(val * 100).toFixed(0)}%
              </text>
            </g>
          );
        })}
        {bars.map((b, i) => {
          const bh = (b.value / maxVal) * (h - padT - padB);
          const x = padL + i * colW + colW * 0.2;
          const bw = colW * 0.6;
          const y = h - padB - bh;
          return (
            <g key={b.label}>
              <rect x={x} y={y} width={bw} height={Math.max(2, bh)} rx={6} fill={i % 2 === 0 ? '#3cb388' : '#d4b475'} />
              <text x={x + bw / 2} y={y - 8} textAnchor="middle" fill="#f2f5f3" fontSize="11" fontFamily="JetBrains Mono, monospace">
                {(b.value * 100).toFixed(2)}%
              </text>
              <text x={x + bw / 2} y={h - padB + 18} textAnchor="middle" fill="#bcc8c1" fontSize="11" fontFamily="JetBrains Mono, monospace">
                {b.label}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
});
