import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import { Float, OrbitControls } from '@react-three/drei';
import * as THREE from 'three';
import { usePrefersReducedMotion } from './WebGLCanvasBoundary';

const NeuralNetworkCore: React.FC<{ reducedMotion: boolean }> = ({
  reducedMotion,
}) => {
  const groupRef = useRef<THREE.Group>(null);
  const ringARef = useRef<THREE.Mesh>(null);
  const ringBRef = useRef<THREE.Mesh>(null);
  const particlesRef = useRef<THREE.Points>(null);

  const { nodeGeo, edgeGeo, particleGeo } = useMemo(() => {
    const nodeCount = 260;
    const radius = 2.35;
    const nodes: THREE.Vector3[] = [];
    const goldenAngle = Math.PI * (3 - Math.sqrt(5));

    for (let i = 0; i < nodeCount; i++) {
      const y = 1 - (i / (nodeCount - 1)) * 2;
      const r = Math.sqrt(Math.max(0, 1 - y * y));
      const theta = goldenAngle * i;
      const shellOffset = i % 5 === 0 ? 1.09 : i % 3 === 0 ? 0.88 : 1.0;
      nodes.push(
        new THREE.Vector3(
          Math.cos(theta) * r * radius * shellOffset,
          y * radius * shellOffset,
          Math.sin(theta) * r * radius * shellOffset
        )
      );
    }

    const nodeFlat = new Float32Array(nodeCount * 3);
    nodes.forEach((v, idx) => {
      nodeFlat[idx * 3] = v.x;
      nodeFlat[idx * 3 + 1] = v.y;
      nodeFlat[idx * 3 + 2] = v.z;
    });

    const edges: number[] = [];
    const maxDist = 0.92;
    for (let i = 0; i < nodeCount; i++) {
      let connections = 0;
      for (let j = i + 1; j < nodeCount; j++) {
        if (nodes[i].distanceTo(nodes[j]) < maxDist && connections < 4) {
          edges.push(
            nodes[i].x,
            nodes[i].y,
            nodes[i].z,
            nodes[j].x,
            nodes[j].y,
            nodes[j].z
          );
          connections++;
        }
      }
    }

    const particleCount = 340;
    const pFlat = new Float32Array(particleCount * 3);
    for (let i = 0; i < particleCount; i++) {
      const pr = 3.15 + ((i * 73) % 100) * 0.03;
      const phi = Math.acos(1 - 2 * ((i + 0.5) / particleCount));
      const theta = Math.PI * (1 + Math.sqrt(5)) * i;
      pFlat[i * 3] = pr * Math.sin(phi) * Math.cos(theta);
      pFlat[i * 3 + 1] = pr * Math.cos(phi);
      pFlat[i * 3 + 2] = pr * Math.sin(phi) * Math.sin(theta);
    }

    const nG = new THREE.BufferGeometry();
    nG.setAttribute('position', new THREE.BufferAttribute(nodeFlat, 3));

    const eG = new THREE.BufferGeometry();
    eG.setAttribute('position', new THREE.BufferAttribute(new Float32Array(edges), 3));

    const pG = new THREE.BufferGeometry();
    pG.setAttribute('position', new THREE.BufferAttribute(pFlat, 3));

    return { nodeGeo: nG, edgeGeo: eG, particleGeo: pG };
  }, []);

  useEffect(() => {
    return () => {
      nodeGeo.dispose();
      edgeGeo.dispose();
      particleGeo.dispose();
    };
  }, [nodeGeo, edgeGeo, particleGeo]);

  useFrame(({ clock, pointer }) => {
    const t = clock.getElapsedTime();
    if (!reducedMotion && groupRef.current) {
      groupRef.current.rotation.y = t * 0.08 + pointer.x * 0.2;
      groupRef.current.rotation.x = Math.sin(t * 0.14) * 0.07 - pointer.y * 0.14;
    }
    if (!reducedMotion && ringARef.current) {
      ringARef.current.rotation.z = t * 0.12;
    }
    if (!reducedMotion && ringBRef.current) {
      ringBRef.current.rotation.z = -t * 0.09;
    }
    if (!reducedMotion && particlesRef.current) {
      particlesRef.current.rotation.y = -t * 0.03;
    }
  });

  return (
    <>
      <ambientLight intensity={0.45} />
      <directionalLight position={[5, 5, 5]} intensity={1.25} color="#d8f3e8" />
      <pointLight position={[-4, -3, -4]} intensity={0.9} color="#3cb388" />

      <Float
        speed={reducedMotion ? 0 : 1.0}
        rotationIntensity={0.06}
        floatIntensity={0.18}
      >
        <group ref={groupRef}>
          <mesh>
            <icosahedronGeometry args={[1.25, 2]} />
            <meshPhysicalMaterial
              color="#1b4332"
              emissive="#2d6a4f"
              emissiveIntensity={0.22}
              roughness={0.25}
              metalness={0.15}
              transparent
              opacity={0.28}
              wireframe
            />
          </mesh>

          <points geometry={nodeGeo}>
            <pointsMaterial
              size={0.07}
              color="#58cfa3"
              transparent
              opacity={0.92}
              sizeAttenuation
            />
          </points>

          <lineSegments geometry={edgeGeo}>
            <lineBasicMaterial color="#3cb388" transparent opacity={0.3} />
          </lineSegments>

          <mesh ref={ringARef} rotation={[Math.PI / 3, 0.25, 0]}>
            <torusGeometry args={[2.85, 0.012, 12, 120]} />
            <meshBasicMaterial color="#d4b475" transparent opacity={0.44} />
          </mesh>

          <mesh ref={ringBRef} rotation={[-Math.PI / 2.6, -0.35, 0]}>
            <torusGeometry args={[3.18, 0.008, 12, 120]} />
            <meshBasicMaterial color="#bcc8c1" transparent opacity={0.2} />
          </mesh>
        </group>
      </Float>

      <points ref={particlesRef} geometry={particleGeo}>
        <pointsMaterial
          size={0.028}
          color="#d8ece2"
          transparent
          opacity={0.35}
          sizeAttenuation
        />
      </points>

      <OrbitControls
        enableZoom={false}
        enablePan={false}
        autoRotate={!reducedMotion}
        autoRotateSpeed={0.28}
        maxPolarAngle={Math.PI * 0.72}
        minPolarAngle={Math.PI * 0.28}
      />
    </>
  );
};

export const NeuralGlobeCanvas: React.FC = () => {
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
        camera={{ position: [0, 0.2, 6.8], fov: 44 }}
        gl={{ antialias: true, alpha: true, powerPreference: 'high-performance' }}
        className="h-full w-full"
      >
        <NeuralNetworkCore reducedMotion={reducedMotion} />
      </Canvas>
    </div>
  );
};
