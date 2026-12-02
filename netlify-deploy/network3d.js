/**
 * Advanced Three.js 3D Visualization Suite for FL_RESEARCH_LAB
 * 1. Hero 3D Neural Core + Orbiting Client Satellites + Synaptic Particles
 * 2. 3D Model Architecture Layer Stack (built from real PyTorch forward-hook layers)
 * 3. Interactive 3D Federated Learning Network (drag orbit, scroll zoom, raycast click, curved packet arcs)
 * Strict 3-color palette: #10182B, #35D6E8, #E99572
 */
window.FLNetworkViz = (() => {
  let playing = true;
  let force2D = false;
  let numClients = 4;
  let roundHistory = [];
  let flAnimId = null;
  let modelAnimId = null;

  // Lightweight spherical orbit helper (zero external OrbitControls dependency)
  function attachOrbit(domEl, camState, onClickMesh, getPickables) {
    let dragging = false, moved = false, px = 0, py = 0;
    domEl.addEventListener("pointerdown", (e) => {
      dragging = true; moved = false; px = e.clientX; py = e.clientY;
    });
    window.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      const dx = e.clientX - px, dy = e.clientY - py;
      if (Math.abs(dx) > 3 || Math.abs(dy) > 3) moved = true;
      camState.theta -= dx * 0.008;
      camState.phi = Math.max(0.25, Math.min(Math.PI - 0.25, camState.phi - dy * 0.008));
      px = e.clientX; py = e.clientY;
    });
    window.addEventListener("pointerup", (e) => {
      if (dragging && !moved && onClickMesh && getPickables && typeof THREE !== "undefined") {
        const rect = domEl.getBoundingClientRect();
        const mouse = new THREE.Vector2(
          ((e.clientX - rect.left) / rect.width) * 2 - 1,
          -((e.clientY - rect.top) / rect.height) * 2 + 1
        );
        const ray = new THREE.Raycaster();
        ray.setFromCamera(mouse, camState.camera);
        const hits = ray.intersectObjects(getPickables(), false);
        if (hits.length > 0) onClickMesh(hits[0].object);
      }
      dragging = false;
    });
    domEl.addEventListener("wheel", (e) => {
      e.preventDefault();
      camState.radius = Math.max(4.0, Math.min(18.0, camState.radius + e.deltaY * 0.006));
    }, { passive: false });
  }

  function applyOrbit(camState) {
    const { camera, radius, theta, phi, target } = camState;
    camera.position.x = target.x + radius * Math.sin(phi) * Math.sin(theta);
    camera.position.y = target.y + radius * Math.cos(phi);
    camera.position.z = target.z + radius * Math.sin(phi) * Math.cos(theta);
    camera.lookAt(target);
  }

  // -------------------------------------------------------------------------
  // 1. HERO 3D NEURAL CORE
  // -------------------------------------------------------------------------
  function initHero(clientsCount = 4) {
    const container = document.getElementById("hero-3d-stage");
    if (!container || typeof THREE === "undefined") return;
    container.innerHTML = "";

    const w = container.clientWidth || 440;
    const h = container.clientHeight || 310;
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(45, w / h, 0.1, 100);
    camera.position.set(0, 2.2, 7.6);
    camera.lookAt(0, 0, 0);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setSize(w, h);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.appendChild(renderer.domElement);

    scene.add(new THREE.AmbientLight(0xf4f7fb, 0.7));
    const l1 = new THREE.PointLight(0x35d6e8, 2.6, 30); l1.position.set(4, 5, 5);
    const l2 = new THREE.PointLight(0xe99572, 1.8, 30); l2.position.set(-4, -3, 4);
    scene.add(l1, l2);

    // Central glowing server core + outer wireframe cage
    const core = new THREE.Mesh(
      new THREE.IcosahedronGeometry(0.95, 2),
      new THREE.MeshStandardMaterial({ color: 0x35d6e8, emissive: 0x0b2a36, roughness: 0.2, metalness: 0.7 })
    );
    const cage = new THREE.Mesh(
      new THREE.IcosahedronGeometry(1.35, 1),
      new THREE.MeshBasicMaterial({ color: 0x35d6e8, wireframe: true, transparent: true, opacity: 0.35 })
    );
    const ring = new THREE.Mesh(
      new THREE.TorusGeometry(2.65, 0.025, 16, 96),
      new THREE.MeshBasicMaterial({ color: 0xe99572, transparent: true, opacity: 0.55 })
    );
    ring.rotation.x = Math.PI / 2.2;
    scene.add(core, cage, ring);

    // Orbiting client nodes & curved synaptic arcs
    const nodes = [], packets = [];
    for (let i = 0; i < clientsCount; i++) {
      const a = (i / clientsCount) * Math.PI * 2;
      const pos = new THREE.Vector3(Math.cos(a) * 2.65, Math.sin(a * 2) * 0.35, Math.sin(a) * 2.65);
      const nMesh = new THREE.Mesh(
        new THREE.SphereGeometry(0.28, 24, 24),
        new THREE.MeshStandardMaterial({ color: 0xe99572, emissive: 0x2b150e, roughness: 0.25, metalness: 0.5 })
      );
      nMesh.position.copy(pos);
      scene.add(nMesh);
      nodes.push(nMesh);

      const curve = new THREE.QuadraticBezierCurve3(
        new THREE.Vector3(0, 0, 0),
        new THREE.Vector3(pos.x * 0.5, 1.15, pos.z * 0.5),
        pos
      );
      const arcGeo = new THREE.BufferGeometry().setFromPoints(curve.getPoints(32));
      scene.add(new THREE.Line(arcGeo, new THREE.LineBasicMaterial({ color: 0x35d6e8, transparent: true, opacity: 0.45 })));

      const pkt = new THREE.Mesh(
        new THREE.SphereGeometry(0.08, 12, 12),
        new THREE.MeshBasicMaterial({ color: 0xf4f7fb })
      );
      scene.add(pkt);
      packets.push({ mesh: pkt, curve, offset: i * 0.25 });
    }

    // Subtle floating synaptic particles
    const pCount = 90;
    const pPos = new Float32Array(pCount * 3);
    for (let i = 0; i < pCount * 3; i++) pPos[i] = (Math.random() - 0.5) * 9.5;
    const pGeo = new THREE.BufferGeometry();
    pGeo.setAttribute("position", new THREE.BufferAttribute(pPos, 3));
    const stars = new THREE.Points(pGeo, new THREE.PointsMaterial({ color: 0x35d6e8, size: 0.045, transparent: true, opacity: 0.6 }));
    scene.add(stars);

    let mx = 0, my = 0;
    container.addEventListener("pointermove", (e) => {
      const r = container.getBoundingClientRect();
      mx = ((e.clientX - r.left) / r.width - 0.5) * 0.9;
      my = ((e.clientY - r.top) / r.height - 0.5) * 0.5;
    });

    let t = 0;
    const animate = () => {
      requestAnimationFrame(animate);
      t += 0.014;
      core.rotation.y += 0.01;
      cage.rotation.y -= 0.006;
      cage.rotation.x += 0.004;
      stars.rotation.y += 0.0015;
      scene.rotation.y += (mx - scene.rotation.y) * 0.04;
      scene.rotation.x += (my - scene.rotation.x) * 0.04;
      packets.forEach((p) => {
        const u = (Math.sin(t * 1.8 + p.offset * Math.PI * 2) + 1) / 2;
        p.mesh.position.copy(p.curve.getPoint(u));
      });
      renderer.render(scene, camera);
    };
    animate();
  }

  // -------------------------------------------------------------------------
  // 2. 3D MODEL ARCHITECTURE LAYER STACK (Real PyTorch Layers)
  // -------------------------------------------------------------------------
  function renderModel3D(arch, onSelectLayer) {
    const box = document.getElementById("model-3d-box");
    if (!box || typeof THREE === "undefined" || !arch?.layers?.length) return;
    if (modelAnimId) cancelAnimationFrame(modelAnimId);
    box.innerHTML = "";

    const w = box.clientWidth || 640, h = box.clientHeight || 430;
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(46, w / h, 0.1, 100);
    const camState = { camera, radius: 10.5, theta: 0.55, phi: 1.25, target: new THREE.Vector3(0, 0, 0) };
    applyOrbit(camState);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setSize(w, h);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    box.appendChild(renderer.domElement);

    scene.add(new THREE.AmbientLight(0xf4f7fb, 0.8));
    const dl = new THREE.DirectionalLight(0x35d6e8, 1.5); dl.position.set(5, 8, 6);
    const dl2 = new THREE.DirectionalLight(0xe99572, 1.0); dl2.position.set(-5, -4, -4);
    scene.add(dl, dl2);

    const layers = arch.layers;
    const span = 7.6;
    const step = span / Math.max(1, layers.length - 1);
    const pickables = [];

    layers.forEach((l, idx) => {
      const x = -span / 2 + idx * step;
      const outCh = l.output_shape[1] || 16;
      const spatial = l.output_shape[2] || 1;
      const height = Math.max(0.55, Math.min(2.6, Math.log2(outCh + 2) * 0.36));
      const depth = Math.max(0.45, Math.min(2.0, Math.log2(spatial + 2) * 0.35));
      const isParam = l.params > 0;

      const geo = new THREE.BoxGeometry(0.28, height, depth);
      const mat = new THREE.MeshStandardMaterial({
        color: isParam ? 0x35d6e8 : 0xe99572,
        emissive: 0x10182b,
        transparent: true,
        opacity: 0.88,
        roughness: 0.25,
        metalness: 0.45,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.set(x, 0, 0);
      mesh.userData = { layerIdx: idx };
      scene.add(mesh);
      pickables.push(mesh);

      if (idx > 0) {
        const prevX = -span / 2 + (idx - 1) * step;
        const lineGeo = new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(prevX + 0.14, 0, 0),
          new THREE.Vector3(x - 0.14, 0, 0),
        ]);
        scene.add(new THREE.Line(lineGeo, new THREE.LineBasicMaterial({ color: 0x9aa6bc, transparent: true, opacity: 0.5 })));
      }
    });

    attachOrbit(
      renderer.domElement,
      camState,
      (hit) => {
        pickables.forEach((m) => m.scale.set(1, 1, 1));
        hit.scale.set(1.25, 1.12, 1.12);
        if (onSelectLayer) onSelectLayer(hit.userData.layerIdx);
      },
      () => pickables
    );

    const animate = () => {
      modelAnimId = requestAnimationFrame(animate);
      applyOrbit(camState);
      renderer.render(scene, camera);
    };
    animate();
  }

  // -------------------------------------------------------------------------
  // 3. INTERACTIVE 3D FEDERATED LEARNING NETWORK
  // -------------------------------------------------------------------------
  function setupMain(historyData, clientsCount = 4, onSelectClient = null) {
    roundHistory = historyData || [];
    numClients = clientsCount;
    const slider = document.getElementById("fl-round-slider");
    if (slider && roundHistory.length) {
      slider.max = roundHistory.length;
      slider.value = roundHistory.length;
      updateRoundHud(roundHistory.length);
    }
    if (!force2D && typeof THREE !== "undefined") {
      try {
        initThreeFL(onSelectClient);
        return;
      } catch (e) {
        console.warn("WebGL unavailable, falling back to 2D:", e);
      }
    }
    init2D();
  }

  function initThreeFL(onSelectClient) {
    const box = document.getElementById("fl-3d-box");
    const c2d = document.getElementById("fl-2d-box");
    box.classList.remove("hidden");
    c2d.classList.add("hidden");
    document.getElementById("fl-renderer").textContent = "Three.js 3D (Drag Orbit + Scroll Zoom)";

    if (flAnimId) cancelAnimationFrame(flAnimId);
    box.innerHTML = "";
    const w = box.clientWidth || 720, h = box.clientHeight || 420;
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(48, w / h, 0.1, 100);
    const camState = { camera, radius: 8.6, theta: 0.4, phi: 1.05, target: new THREE.Vector3(0, 0, 0) };
    applyOrbit(camState);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setSize(w, h);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    box.appendChild(renderer.domElement);

    scene.add(new THREE.AmbientLight(0xf4f7fb, 0.75));
    const pt = new THREE.PointLight(0x35d6e8, 2.5, 30); pt.position.set(0, 5, 4);
    scene.add(pt);

    // Subtle ground grid ring
    const gridRing = new THREE.Mesh(
      new THREE.RingGeometry(3.35, 3.42, 64),
      new THREE.MeshBasicMaterial({ color: 0x35d6e8, side: THREE.DoubleSide, transparent: true, opacity: 0.35 })
    );
    gridRing.rotation.x = Math.PI / 2;
    scene.add(gridRing);

    const srv = new THREE.Mesh(
      new THREE.IcosahedronGeometry(0.85, 1),
      new THREE.MeshStandardMaterial({ color: 0x35d6e8, emissive: 0x0b2a36, roughness: 0.2, metalness: 0.65 })
    );
    const srvCage = new THREE.Mesh(
      new THREE.IcosahedronGeometry(1.15, 0),
      new THREE.MeshBasicMaterial({ color: 0x35d6e8, wireframe: true, transparent: true, opacity: 0.35 })
    );
    scene.add(srv, srvCage);

    const pickables = [], packets = [];
    const radius = 3.4;
    for (let i = 0; i < numClients; i++) {
      const a = (i / numClients) * Math.PI * 2;
      const cx = Math.cos(a) * radius, cz = Math.sin(a) * radius;
      const cMesh = new THREE.Mesh(
        new THREE.SphereGeometry(0.45, 24, 24),
        new THREE.MeshStandardMaterial({ color: 0xe99572, emissive: 0x24120c, roughness: 0.25, metalness: 0.45 })
      );
      cMesh.position.set(cx, 0, cz);
      cMesh.userData = { clientId: i };
      scene.add(cMesh);
      pickables.push(cMesh);

      const halo = new THREE.Mesh(
        new THREE.TorusGeometry(0.62, 0.02, 12, 48),
        new THREE.MeshBasicMaterial({ color: 0xe99572, transparent: true, opacity: 0.45 })
      );
      halo.position.set(cx, 0, cz);
      halo.rotation.x = Math.PI / 2;
      scene.add(halo);

      const curve = new THREE.QuadraticBezierCurve3(
        new THREE.Vector3(0, 0, 0),
        new THREE.Vector3(cx * 0.5, 1.35, cz * 0.5),
        new THREE.Vector3(cx, 0, cz)
      );
      scene.add(new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(curve.getPoints(32)),
        new THREE.LineBasicMaterial({ color: 0x35d6e8, transparent: true, opacity: 0.45 })
      ));

      const pMesh = new THREE.Mesh(new THREE.SphereGeometry(0.11, 12, 12), new THREE.MeshBasicMaterial({ color: 0xf4f7fb }));
      scene.add(pMesh);
      packets.push({ mesh: pMesh, curve, offset: i * 0.25 });
    }

    attachOrbit(
      renderer.domElement,
      camState,
      (hit) => {
        pickables.forEach((m) => m.scale.set(1, 1, 1));
        hit.scale.set(1.28, 1.28, 1.28);
        if (onSelectClient) onSelectClient(hit.userData.clientId);
      },
      () => pickables
    );

    let clk = 0;
    const animate = () => {
      flAnimId = requestAnimationFrame(animate);
      if (playing) {
        clk += 0.015;
        srv.rotation.y += 0.012;
        srvCage.rotation.y -= 0.008;
        camState.theta += 0.0022;
        packets.forEach((p) => {
          const t = (Math.sin(clk * 2.0 + p.offset * Math.PI * 2) + 1) / 2;
          p.mesh.position.copy(p.curve.getPoint(t));
        });
      }
      applyOrbit(camState);
      renderer.render(scene, camera);
    };
    animate();
  }

  function init2D() {
    const box = document.getElementById("fl-3d-box");
    const c2d = document.getElementById("fl-2d-box");
    box.classList.add("hidden");
    c2d.classList.remove("hidden");
    document.getElementById("fl-renderer").textContent = "2D Canvas Fallback";

    if (flAnimId) cancelAnimationFrame(flAnimId);
    c2d.width = c2d.parentElement.clientWidth || 720;
    c2d.height = c2d.parentElement.clientHeight || 420;
    const ctx = c2d.getContext("2d");
    let t = 0;
    const draw = () => {
      flAnimId = requestAnimationFrame(draw);
      if (playing) t += 0.03;
      const w = c2d.width, h = c2d.height, cx = w / 2, cy = h / 2, rad = Math.min(w, h) * 0.33;
      ctx.clearRect(0, 0, w, h);
      for (let i = 0; i < numClients; i++) {
        const a = (i / numClients) * Math.PI * 2 - Math.PI / 2;
        const x = cx + Math.cos(a) * rad, y = cy + Math.sin(a) * rad;
        ctx.strokeStyle = "rgba(53, 214, 232, 0.35)";
        ctx.lineWidth = 2;
        ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(x, y); ctx.stroke();
        const p = (Math.sin(t + i) + 1) / 2;
        ctx.fillStyle = "#F4F7FB";
        ctx.beginPath(); ctx.arc(cx + (x - cx) * p, cy + (y - cy) * p, 5, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = "#10182B"; ctx.strokeStyle = "#E99572"; ctx.lineWidth = 2.5;
        ctx.beginPath(); ctx.arc(x, y, 22, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        ctx.fillStyle = "#F4F7FB"; ctx.font = "600 11px Inter, sans-serif"; ctx.textAlign = "center";
        ctx.fillText(`C0${i + 1}`, x, y + 4);
      }
      ctx.fillStyle = "#10182B"; ctx.strokeStyle = "#35D6E8"; ctx.lineWidth = 3.5;
      ctx.beginPath(); ctx.arc(cx, cy, 34, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.fillStyle = "#35D6E8"; ctx.font = "700 11px Space Grotesk, sans-serif"; ctx.textAlign = "center";
      ctx.fillText("SERVER", cx, cy + 4);
    };
    draw();
  }

  function updateRoundHud(r) {
    const total = roundHistory.length || 5;
    const row = roundHistory.find((x) => x.round === Number(r)) || roundHistory[roundHistory.length - 1];
    document.getElementById("fl-round-txt").textContent = `${r} / ${total} (Acc: ${row ? (row.test_accuracy * 100).toFixed(1) + "%" : "--"})`;
    document.getElementById("fl-step-txt").textContent = Number(r) === total ? "Aggregated Global Model" : "Local Train -> Weighted Avg";
  }

  function togglePlay() { playing = !playing; return playing; }
  function toggleMode() { force2D = !force2D; setupMain(roundHistory, numClients); }

  return { initHero, renderModel3D, setupMain, updateRoundHud, togglePlay, toggleMode };
})();
