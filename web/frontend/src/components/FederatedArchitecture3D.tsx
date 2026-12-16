import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import { Html, Line, OrbitControls } from '@react-three/drei';
import * as THREE from 'three';
import { ARCHITECTURE_NODES } from '../data/researchData';
import { usePrefersReducedMotion } from './WebGLCanvasBoundary';

interface Architecture3DProps {
  selectedId: string;
  onSelect: (id: string) => void;
  reducedMotion: boolean;
}

const DataPacket: React.FC<{
  start: [number, number, number];
  end: [number, number, number];
  phase: number;
  color: string;
  reducedMotion: boolean;
}> = ({ start, end, phase, color, reducedMotion }) => {
  const meshRef = useRef<THREE.Mesh>(null);

  const curve = useMemo(() => {
    const s = new THREE.Vector3(...start);
    const e = new THREE.Vector3(...end);
    const mid = s.clone().lerp(e, 0.5);
    mid.y += 0.65;
    return new THREE.QuadraticBezierCurve3(s, mid, e);
  }, [start, end]);

  useFrame(({ clock }) => {
    if (!meshRef.current) return;
    if (reducedMotion) {
      meshRef.current.position.copy(curve.getPoint(0.5));
      return;
    }
    const raw = (clock.getElapsedTime() * 0.36 + phase) % 2;
    const t = raw <= 1 ? raw : 2 - raw;
    meshRef.current.position.copy(curve.getPoint(t));
  });

  return (
    <mesh ref={meshRef}>
      <sphereGeometry args={[0.085, 16, 16]} />
      <meshStandardMaterial
        color={color}
        emissive={color}
        emissiveIntensity={1.4}
        roughness={0.2}
      />
    </mesh>
  );
};

const SceneContent: React.FC<Architecture3DProps> = ({
  selectedId,
  onSelect,
  reducedMotion,
}) => {
  const serverNode = ARCHITECTURE_NODES[0];
  const clientNodes = ARCHITECTURE_NODES.slice(1);

  return (
    <>
      <ambientLight intensity={0.45} />
      <directionalLight position={[4, 6, 4]} intensity={1.15} color="#d8f3e8" />
      <pointLight position={[0, 2, 0]} intensity={1.1} color="#3cb388" />

      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -1.55, 0]}>
        <ringGeometry args={[2.2, 3.8, 64]} />
        <meshBasicMaterial
          color="#3cb388"
          transparent
          opacity={0.1}
          side={THREE.DoubleSide}
        />
      </mesh>

      <group
        position={serverNode.position}
        onClick={(e) => {
          e.stopPropagation();
          onSelect(serverNode.id);
        }}
      >
        <mesh>
          <octahedronGeometry args={[0.56, 1]} />
          <meshPhysicalMaterial
            color={selectedId === serverNode.id ? '#58cfa3' : '#3cb388'}
            emissive="#146c4b"
            emissiveIntensity={selectedId === serverNode.id ? 0.7 : 0.35}
            roughness={0.18}
            metalness={0.25}
            clearcoat={0.8}
          />
        </mesh>
        <mesh rotation={[Math.PI / 2, 0, 0]}>
          <torusGeometry args={[0.85, 0.015, 12, 64]} />
          <meshBasicMaterial color="#d4b475" transparent opacity={0.55} />
        </mesh>
        <Html position={[0, 0.88, 0]} center distanceFactor={8}>
          <button
            type="button"
            onClick={() => onSelect(serverNode.id)}
            className={`whitespace-nowrap rounded-lg px-2.5 py-1 font-mono text-[10px] backdrop-blur-md transition ${
              selectedId === serverNode.id
                ? 'border border-emerald-400 bg-emerald-600/80 text-white'
                : 'border border-white/15 bg-black/75 text-emerald-200'
            }`}
          >
            Central Server
          </button>
        </Html>
      </group>

      {clientNodes.map((client, idx) => {
        const isSelected = selectedId === client.id;
        const curvePoints = (() => {
          const s = new THREE.Vector3(...client.position);
          const e = new THREE.Vector3(...serverNode.position);
          const mid = s.clone().lerp(e, 0.5);
          mid.y += 0.65;
          return new THREE.QuadraticBezierCurve3(s, mid, e)
            .getPoints(28)
            .map((p) => [p.x, p.y, p.z] as [number, number, number]);
        })();

        return (
          <React.Fragment key={client.id}>
            <Line
              points={curvePoints}
              color={isSelected ? '#d4b475' : '#3cb388'}
              transparent
              opacity={isSelected ? 0.85 : 0.38}
              lineWidth={isSelected ? 2 : 1.2}
            />
            <DataPacket
              start={client.position}
              end={serverNode.position}
              phase={idx * 0.45}
              color={client.color}
              reducedMotion={reducedMotion}
            />
            <group
              position={client.position}
              onClick={(e) => {
                e.stopPropagation();
                onSelect(client.id);
              }}
            >
              <mesh>
                <dodecahedronGeometry args={[0.36, 0]} />
                <meshPhysicalMaterial
                  color={client.color}
                  emissive={client.color}
                  emissiveIntensity={isSelected ? 0.7 : 0.28}
                  roughness={0.22}
                  metalness={0.2}
                />
              </mesh>
              <Html position={[0, -0.58, 0]} center distanceFactor={8}>
                <button
                  type="button"
                  onClick={() => onSelect(client.id)}
                  className={`whitespace-nowrap rounded-lg px-2 py-0.5 font-mono text-[10px] backdrop-blur-md transition ${
                    isSelected
                      ? 'border border-emerald-400 bg-emerald-600/80 text-white'
                      : 'border border-white/15 bg-black/75 text-slate-200'
                  }`}
                >
                  {client.label.replace('Client ', 'C')}
                </button>
              </Html>
            </group>
          </React.Fragment>
        );
      })}

      <OrbitControls
        enableZoom={false}
        enablePan={false}
        autoRotate={!reducedMotion}
        autoRotateSpeed={0.3}
        maxPolarAngle={Math.PI * 0.48}
        minPolarAngle={Math.PI * 0.2}
      />
    </>
  );
};

export const FederatedArchitecture3D: React.FC<{
  selectedId: string;
  onSelect: (id: string) => void;
}> = ({ selectedId, onSelect }) => {
  const reducedMotion = usePrefersReducedMotion();
  const containerRef = useRef<HTMLDivElement>(null);
  const [inView, setInView] = useState(true);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const obs = new IntersectionObserver(
      ([entry]) => setInView(entry.isIntersecting),
      { threshold: 0.05 }
    );
    obs.observe(el);
    return () => obs.disconnect();
  }, []);

  return (
    <div ref={containerRef} className="h-full w-full">
      <Canvas
        dpr={[1, 1.75]}
        frameloop={inView ? 'always' : 'demand'}
        camera={{ position: [0, 2.2, 7.2], fov: 42 }}
        gl={{ antialias: true, alpha: true }}
        className="h-full w-full"
      >
        <SceneContent
          selectedId={selectedId}
          onSelect={onSelect}
          reducedMotion={reducedMotion}
        />
      </Canvas>
    </div>
  );
};
