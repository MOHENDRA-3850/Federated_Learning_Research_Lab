import React, { useEffect, useMemo, useState } from 'react';
import { Canvas } from '@react-three/fiber';
import { Html, Line, OrbitControls } from '@react-three/drei';
import * as THREE from 'three';
import { ExperimentPayload } from '../data/experimentsCatalog';
import { WebGLCanvasBoundary } from './WebGLCanvasBoundary';

type SurfaceMetric = 'accuracy' | 'loss';

interface HoverPoint {
  xLabel: string;
  yLabel: string;
  zValue: string;
  extra?: string;
}

const SurfaceMesh: React.FC<{
  rounds: number[];
  clients: number[];
  gridValues: number[][];
  maxVal: number;
  minVal: number;
  metric: SurfaceMetric;
  onHover: (pt: HoverPoint | null) => void;
}> = ({ rounds, clients, gridValues, maxVal, minVal, metric, onHover }) => {
  const nR = rounds.length;
  const nC = clients.length;
  const spanX = 4.6;
  const spanZ = 3.2;
  const heightScale = 2.4;

  const { geometry, wireGeo, vertices } = useMemo(() => {
    const pos: number[] = [];
    const colors: number[] = [];
    const indices: number[] = [];
    const pts: { x: number; y: number; z: number; r: number; c: number; raw: number }[] = [];

    const lowColor = new THREE.Color(metric === 'accuracy' ? '#1b4332' : '#3cb388');
    const highColor = new THREE.Color(metric === 'accuracy' ? '#58cfa3' : '#d4b475');

    for (let r = 0; r < nR; r++) {
      for (let c = 0; c < nC; c++) {
        const raw = gridValues[r][c];
        const norm = (raw - minVal) / Math.max(1e-6, maxVal - minVal);
        const x = nR === 1 ? 0 : -spanX / 2 + (r / (nR - 1)) * spanX;
        const z = nC === 1 ? 0 : -spanZ / 2 + (c / (nC - 1)) * spanZ;
        const y = norm * heightScale + 0.12;

        pos.push(x, y, z);
        pts.push({ x, y, z, r: rounds[r], c: clients[c], raw });

        const col = lowColor.clone().lerp(highColor, norm);
        colors.push(col.r, col.g, col.b);
      }
    }

    for (let r = 0; r < nR - 1; r++) {
      for (let c = 0; c < nC - 1; c++) {
        const a = r * nC + c;
        const b = r * nC + (c + 1);
        const d = (r + 1) * nC + c;
        const e = (r + 1) * nC + (c + 1);
        indices.push(a, b, d, b, e, d);
      }
    }

    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    g.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
    g.setIndex(indices);
    g.computeVertexNormals();

    const wg = new THREE.WireframeGeometry(g);
    return { geometry: g, wireGeo: wg, vertices: pts };
  }, [nR, nC, gridValues, maxVal, minVal, metric, rounds, clients]);

  useEffect(() => {
    return () => {
      geometry.dispose();
      wireGeo.dispose();
    };
  }, [geometry, wireGeo]);

  return (
    <>
      <ambientLight intensity={0.65} />
      <directionalLight position={[4, 7, 5]} intensity={1.3} color="#ecfdf5" />
      <pointLight position={[-4, 3, -3]} intensity={0.9} color="#3cb388" />

      {/* Floor Reference Grid */}
      <gridHelper args={[6.4, 12, '#2d4a3e', '#16241d']} position={[0, 0, 0]} />

      {/* Coordinate Axes */}
      <Line points={[[-2.5, 0, -1.9], [2.7, 0, -1.9]]} color="#58cfa3" lineWidth={1.5} />
      <Line points={[[-2.5, 0, -1.9], [-2.5, 0, 2.0]]} color="#d4b475" lineWidth={1.5} />
      <Line points={[[-2.5, 0, -1.9], [-2.5, 2.8, -1.9]]} color="#f2f5f3" lineWidth={1.5} />

      <Html position={[2.8, 0.05, -1.9]} center distanceFactor={9}>
        <span className="whitespace-nowrap rounded bg-black/80 px-1.5 py-0.5 font-mono text-[10px] text-[#58cfa3]">
          X: Round
        </span>
      </Html>
      <Html position={[-2.5, 0.05, 2.15]} center distanceFactor={9}>
        <span className="whitespace-nowrap rounded bg-black/80 px-1.5 py-0.5 font-mono text-[10px] text-[#d4b475]">
          Z: Client ID
        </span>
      </Html>
      <Html position={[-2.5, 2.95, -1.9]} center distanceFactor={9}>
        <span className="whitespace-nowrap rounded bg-black/80 px-1.5 py-0.5 font-mono text-[10px] text-white">
          Y: {metric === 'accuracy' ? 'Accuracy' : 'Loss'}
        </span>
      </Html>

      {/* Smooth Continuous 3D Surface */}
      {nR > 1 && nC > 1 && (
        <>
          <mesh geometry={geometry}>
            <meshPhysicalMaterial
              vertexColors
              side={THREE.DoubleSide}
              transparent
              opacity={0.78}
              roughness={0.28}
              metalness={0.12}
            />
          </mesh>
          <lineSegments geometry={wireGeo}>
            <lineBasicMaterial color="#e2ece7" transparent opacity={0.22} />
          </lineSegments>
        </>
      )}

      {/* Interactive Vertex Markers */}
      {vertices.map((v) => (
        <mesh
          key={`${v.r}-${v.c}`}
          position={[v.x, v.y, v.z]}
          onPointerOver={(e) => {
            e.stopPropagation();
            onHover({
              xLabel: `Round ${v.r}`,
              yLabel: `Client ${v.c}`,
              zValue:
                metric === 'accuracy'
                  ? `${(v.raw * 100).toFixed(2)}%`
                  : v.raw.toFixed(4),
            });
          }}
          onPointerOut={() => onHover(null)}
        >
          <sphereGeometry args={[0.075, 16, 16]} />
          <meshStandardMaterial
            color="#f2f5f3"
            emissive="#3cb388"
            emissiveIntensity={0.85}
          />
        </mesh>
      ))}

      <OrbitControls enableDamping dampingFactor={0.08} minDistance={3.5} maxDistance={11} />
    </>
  );
};

export const ExperimentChart3D: React.FC<{
  data: ExperimentPayload;
  onSwitchToInstrumented?: () => void;
}> = ({ data, onSwitchToInstrumented }) => {
  const [metric, setMetric] = useState<SurfaceMetric>('accuracy');
  const [hovered, setHovered] = useState<HoverPoint | null>(null);

  const surfaceData = useMemo(() => {
    if (data.client_history.length === 0) return null;
    const rounds = Array.from(new Set(data.client_history.map((c) => c.round))).sort((a, b) => a - b);
    const clients = Array.from(new Set(data.client_history.map((c) => c.client_id))).sort((a, b) => a - b);
    if (rounds.length < 1 || clients.length < 2) return null;

    const lookup = new Map<string, number>();
    data.client_history.forEach((ch) => {
      const val =
        metric === 'accuracy'
          ? ch.local_val_accuracy ?? ch.local_test_accuracy ?? 0
          : ch.train_loss ?? ch.local_val_loss ?? ch.local_test_loss ?? 0;
      lookup.set(`${ch.round}-${ch.client_id}`, val);
    });

    const gridValues = rounds.map((r) =>
      clients.map((c) => lookup.get(`${r}-${c}`) ?? 0)
    );
    const flat = gridValues.flat();
    return {
      rounds,
      clients,
      gridValues,
      minVal: Math.min(...flat),
      maxVal: Math.max(...flat),
    };
  }, [data.client_history, metric]);

  const benchmark3DBars = useMemo(() => {
    if (!data.benchmarkSeries || data.benchmarkSeries.length === 0) return null;
    return data.benchmarkSeries;
  }, [data.benchmarkSeries]);

  if (!surfaceData && !benchmark3DBars) {
    return (
      <div className="flex h-[420px] flex-col items-center justify-center rounded-2xl border border-[var(--border-hairline)] bg-[#080c0a] p-8 text-center">
        <div className="font-mono text-xs uppercase tracking-wider text-[var(--accent-champagne)]">
          Insufficient 3D Dimensionality in Selected Artifact
        </div>
        <p className="mt-2 max-w-lg text-xs leading-relaxed text-[var(--ink-secondary)]">
          <strong className="text-[var(--ink-primary)]">{data.experiment_name}</strong> records aggregate round scalars without per-client history arrays, so a genuine <code className="font-mono">Round × Client × Metric</code> 3D surface cannot be derived without inventing synthetic per-client points.
        </p>
        {onSwitchToInstrumented && (
          <button
            type="button"
            onClick={onSwitchToInstrumented}
            className="glass-button-primary mt-5 text-xs"
          >
            Load Instrumented 20-Point Client Telemetry (prototype_instrumented_run.json)
          </button>
        )}
      </div>
    );
  }

  return (
    <div className="flex flex-col">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          {surfaceData && (
            <>
              <button
                type="button"
                onClick={() => setMetric('accuracy')}
                className={`rounded-full border px-3 py-1 text-xs font-medium transition ${
                  metric === 'accuracy'
                    ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]'
                    : 'border-[var(--border-hairline)] text-[var(--ink-secondary)]'
                }`}
              >
                Z = Client Accuracy
              </button>
              <button
                type="button"
                onClick={() => setMetric('loss')}
                className={`rounded-full border px-3 py-1 text-xs font-medium transition ${
                  metric === 'loss'
                    ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]'
                    : 'border-[var(--border-hairline)] text-[var(--ink-secondary)]'
                }`}
              >
                Z = Local Train Loss
              </button>
            </>
          )}
          {!surfaceData && benchmark3DBars && (
            <span className="font-mono text-xs text-[var(--accent)]">
              3D Coordinate Space: Algorithm × Seed × Final Accuracy
            </span>
          )}
        </div>

        <div className="font-mono text-[11px] text-[var(--ink-muted)]">
          Drag to Rotate · Scroll to Zoom · Right-Drag to Pan
        </div>
      </div>

      <div className="relative h-[440px] w-full overflow-hidden rounded-2xl border border-[var(--border-hairline)] bg-[#070b09]">
        <WebGLCanvasBoundary fallbackTitle="3D Federated Performance Surface">
          <Canvas
            dpr={[1, 1.75]}
            camera={{ position: [4.8, 3.6, 4.9], fov: 42 }}
            gl={{ antialias: true }}
            className="h-full w-full"
          >
            {surfaceData ? (
              <SurfaceMesh
                rounds={surfaceData.rounds}
                clients={surfaceData.clients}
                gridValues={surfaceData.gridValues}
                maxVal={surfaceData.maxVal}
                minVal={surfaceData.minVal}
                metric={metric}
                onHover={setHovered}
              />
            ) : benchmark3DBars ? (
              <Benchmark3DScene series={benchmark3DBars} onHover={setHovered} />
            ) : null}
          </Canvas>
        </WebGLCanvasBoundary>

        {/* Live 3D Hover Tooltip Overlay */}
        <div className="pointer-events-none absolute bottom-3 left-3 rounded-xl border border-[var(--border-hairline)] bg-black/80 px-3.5 py-2 font-mono text-xs text-[#f2f5f3] backdrop-blur-md">
          {hovered ? (
            <span>
              <strong className="text-[#58cfa3]">{hovered.xLabel}</strong> ·{' '}
              <span className="text-[#d4b475]">{hovered.yLabel}</span> · Value:{' '}
              <strong>{hovered.zValue}</strong>
            </span>
          ) : (
            <span className="text-[#7c8c83]">
              Hover any 3D data node to inspect exact coordinates
            </span>
          )}
        </div>
      </div>
    </div>
  );
};

const Benchmark3DScene: React.FC<{
  series: NonNullable<ExperimentPayload['benchmarkSeries']>;
  onHover: (pt: HoverPoint | null) => void;
}> = ({ series, onHover }) => {
  const maxAcc = Math.max(
    0.16,
    ...series.flatMap((m) => m.runs.map((r) => r.metrics.final_accuracy))
  );

  return (
    <>
      <ambientLight intensity={0.65} />
      <directionalLight position={[5, 6, 4]} intensity={1.2} color="#ecfdf5" />
      <gridHelper args={[6, 10, '#2d4a3e', '#16241d']} position={[0, 0, 0]} />

      <Html position={[2.6, 0.1, -1.6]} center distanceFactor={9}>
        <span className="whitespace-nowrap rounded bg-black/80 px-1.5 py-0.5 font-mono text-[10px] text-[#58cfa3]">
          X: Method
        </span>
      </Html>
      <Html position={[-2.2, 0.1, 1.8]} center distanceFactor={9}>
        <span className="whitespace-nowrap rounded bg-black/80 px-1.5 py-0.5 font-mono text-[10px] text-[#d4b475]">
          Z: Seed (42, 123, 456)
        </span>
      </Html>

      {series.map((algo, mIdx) => {
        const x = (mIdx - (series.length - 1) / 2) * 1.25;
        return algo.runs.map((run, sIdx) => {
          const z = (sIdx - 1) * 1.1;
          const h = (run.metrics.final_accuracy / maxAcc) * 2.1 + 0.15;
          return (
            <mesh
              key={run.experiment_id}
              position={[x, h / 2, z]}
              onPointerOver={(e) => {
                e.stopPropagation();
                onHover({
                  xLabel: algo.method,
                  yLabel: `Seed ${run.seed}`,
                  zValue: `${(run.metrics.final_accuracy * 100).toFixed(2)}% Acc`,
                });
              }}
              onPointerOut={() => onHover(null)}
            >
              <boxGeometry args={[0.42, h, 0.42]} />
              <meshPhysicalMaterial
                color={sIdx === 0 ? '#3cb388' : sIdx === 1 ? '#58cfa3' : '#d4b475'}
                roughness={0.25}
                metalness={0.15}
              />
            </mesh>
          );
        });
      })}

      <OrbitControls enableDamping dampingFactor={0.08} />
    </>
  );
};
