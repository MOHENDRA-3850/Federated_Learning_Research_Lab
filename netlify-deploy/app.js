/* FL Research Lab v4.1 — 11-Page Scientific Research Dashboard */

const PAGE_TITLES = {
  p01: "01 — Overview",
  p02: "02 — Experiment Studio",
  p03: "03 — Federated Client Network",
  p04: "04 — Research Algorithms",
  p05: "05 — Scientific Analytics",
  p06: "06 — Model Comparison",
  p07: "07 — Ablation Studies",
  p08: "08 — Experiment History",
  p09: "09 — Reproducibility Center",
  p10: "10 — Research Reports",
  p11: "11 — System Settings",
};

const API_BASE = "https://federated-learning-research-api.onrender.com";

function apiUrl(path) {
  if (!path) return API_BASE;
  if (/^https?:\/\//i.test(path)) return path;
  return `${API_BASE}${path.startsWith("/") ? "" : "/"}${path}`;
}

function getSessionApiKey() {
  try {
    return (sessionStorage.getItem("fl_lab_api_key") || "").trim();
  } catch (_) {
    return "";
  }
}

let pollTimer = null;

async function apiGet(url) {
  let res;
  try {
    res = await fetch(apiUrl(url));
  } catch (_) {
    throw new Error(`Unable to reach backend (${API_BASE}). Verify Render service status and CORS configuration.`);
  }
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

async function apiSend(url, method = "POST", body = null) {
  const headers = { "Content-Type": "application/json" };
  const apiKey = getSessionApiKey();
  if (apiKey) headers["X-API-Key"] = apiKey;

  let res;
  try {
    res = await fetch(apiUrl(url), {
      method,
      headers,
      body: body ? JSON.stringify(body) : null,
    });
  } catch (_) {
    throw new Error(`Unable to reach backend (${API_BASE}). Verify Render service status and CORS configuration.`);
  }
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    if (res.status === 401) {
      throw new Error(err.detail || "Authorization required (401). Enter your operator X-API-Key in System Settings.");
    }
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

function showToast(msg, isError = false) {
  const box = document.getElementById("toast-container");
  const el = document.createElement("div");
  el.className = "toast";
  if (isError) el.style.borderLeftColor = "var(--danger)";
  el.textContent = msg;
  box.appendChild(el);
  setTimeout(() => el.remove(), 4200);
}

function plotThemeLayout(extra = {}) {
  const dark = document.documentElement.getAttribute("data-theme") === "dark";
  return {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: { family: "Inter, sans-serif", color: dark ? "#E2E8F0" : "#172B4D", size: 12 },
    margin: { t: 28, r: 22, b: 48, l: 54 },
    xaxis: { gridcolor: dark ? "#334155" : "#E2E8F0", zeroline: false },
    yaxis: { gridcolor: dark ? "#334155" : "#E2E8F0", zeroline: false },
    ...extra,
  };
}

function renderKatexInElement(el) {
  if (!window.katex) return;
  el.querySelectorAll("[data-tex]").forEach((node) => {
    try {
      window.katex.render(node.getAttribute("data-tex"), node, { throwOnError: false, displayMode: true });
    } catch (_) {}
  });
}

function switchPage(pageId) {
  document.querySelectorAll(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.page === pageId));
  document.querySelectorAll(".page").forEach((p) => p.classList.toggle("active", p.id === `page-${pageId}`));
  document.getElementById("page-title").textContent = PAGE_TITLES[pageId] || pageId;
  document.getElementById("sidebar").classList.remove("open");

  if (pageId === "p01") loadOverview();
  if (pageId === "p02") { syncSimulatorButtons(); startPolling(); }
  if (pageId === "p03") loadClientNetwork();
  if (pageId === "p04") loadAlgorithms();
  if (pageId === "p05") loadAnalytics();
  if (pageId === "p06") loadModelComparison();
  if (pageId === "p07") loadAblations();
  if (pageId === "p08") loadHistory();
  if (pageId === "p09") loadReproducibilityCenter();
  if (pageId === "p10") loadReportsAndFigures();
  if (pageId === "p11") loadSystemSettings();
}

/* -------------------- 01. OVERVIEW -------------------- */
async function loadOverview() {
  try {
    const [ov, hist, ds] = await Promise.all([
      apiGet("/api/overview"),
      apiGet("/api/experiments?page_size=6"),
      apiGet("/api/analysis/domain-shift").catch(() => null),
    ]);

    document.getElementById("overview-kpis").innerHTML = `
      <div class="kpi-card"><div class="kpi-label">Registered Algorithms</div><div class="kpi-value">${ov.registered_algorithms}</div><div class="kpi-meta">${ov.implemented_algorithms} implemented modules</div></div>
      <div class="kpi-card"><div class="kpi-label">Experiments Recorded</div><div class="kpi-value">${ov.total_experiments}</div><div class="kpi-meta">${ov.completed_experiments} completed • ${ov.active_experiments} running</div></div>
      <div class="kpi-card"><div class="kpi-label">Cataloged Datasets</div><div class="kpi-value">${ov.available_datasets}</div><div class="kpi-meta">Strict train/val/test split</div></div>
      <div class="kpi-card"><div class="kpi-label">Held-Out Test Acc</div><div class="kpi-value">${(ov.global_accuracy * 100).toFixed(1)}%</div><div class="kpi-meta">${ov.active_clients} clients • Round ${ov.current_round}</div></div>
      <div class="kpi-card"><div class="kpi-label">Total Comm Cost</div><div class="kpi-value">${ov.comm_overhead_mb.toFixed(2)} MB</div><div class="kpi-meta">${ov.execution_time_sec.toFixed(2)}s runtime</div></div>
    `;
    document.getElementById("ov-latest-label").textContent = `Source: ${ov.latest_experiment}`;
    document.getElementById("ov-device-badge").textContent = `Device: ${String(ov.device).toUpperCase()}`;

    const proto = await apiGet("/api/experiments/prototype").catch(() => null);
    if (proto && proto.history && proto.history.length) {
      const r = proto.history.map((h) => h.round);
      const valAcc = proto.history.map((h) => ((h.val_accuracy ?? h.test_accuracy ?? 0) * 100).toFixed(2));
      const tLoss = proto.history.map((h) => h.train_loss);
      Plotly.react("ov-conv-plot", [
        { x: r, y: valAcc, name: "Validation Accuracy (%)", type: "scatter", mode: "lines+markers", line: { color: "#356AE6", width: 2.2 } },
        { x: r, y: tLoss, name: "Train Loss", yaxis: "y2", type: "scatter", mode: "lines+markers", line: { color: "#159D9A", dash: "dash", width: 2 } },
      ], plotThemeLayout({
        yaxis: { title: "Accuracy (%)" },
        yaxis2: { title: "Loss", overlaying: "y", side: "right" },
        legend: { orientation: "h", y: 1.15 },
      }), { responsive: true });
    } else {
      document.getElementById("ov-conv-plot").innerHTML = `<div class="empty-state">No baseline experiment found. Run an experiment in Experiment Studio.</div>`;
    }

    if (ds && ds.cases && ds.cases.length) {
      const core = ds.cases.slice(0, 7);
      Plotly.react("ov-domain-plot", [{
        x: core.map((c) => c.name.replace(/^\d+_/, "")),
        y: core.map((c) => c.final_test_accuracy * 100),
        type: "bar",
        marker: { color: core.map((c) => c.final_test_accuracy < 0.15 ? "#B45309" : "#356AE6") },
      }], plotThemeLayout({ yaxis: { title: "Test Accuracy (%)", range: [0, 100] } }), { responsive: true });
    } else {
      document.getElementById("ov-domain-plot").innerHTML = `<div class="empty-state">Domain-shift investigation JSON unavailable.</div>`;
    }

    const rows = hist.experiments || [];
    document.getElementById("ov-recent-table").innerHTML = rows.length ? `
      <table class="sci-table">
        <thead><tr><th>Experiment</th><th>Algorithm</th><th>Model</th><th>Partition</th><th>Test Acc</th><th>Comm (MB)</th><th>Status</th></tr></thead>
        <tbody>${rows.map((e) => `
          <tr>
            <td class="mono">${e.experiment_name}</td><td>${e.algorithm}</td><td>${e.model_name}</td>
            <td>${e.partition}</td><td><strong>${(e.final_accuracy * 100).toFixed(1)}%</strong></td>
            <td>${e.total_comm_mb}</td><td><span class="badge badge-teal">${e.status}</span></td>
          </tr>`).join("")}
        </tbody>
      </table>` : `<div class="empty-state">No experiments recorded yet.</div>`;
  } catch (err) {
    showToast(`Overview error: ${err.message}`, true);
  }
}

/* -------------------- 02. EXPERIMENT STUDIO -------------------- */
async function stopRunningSimulation() {
  try {
    await apiSend("/api/simulation/stop", "POST");
    showToast("Stop signal sent.");
    pollLiveStatus();
  } catch (err) {
    showToast(err.message, true);
  }
}

async function syncSimulatorButtons() {
  try {
    const st = await apiGet("/api/simulation/status");
    const running = st.status === "running";
    document.getElementById("btn-stop-sim").disabled = !running;
    document.getElementById("btn-start-sim").disabled = running;
  } catch (_) {}
}

document.getElementById("sim-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const payload = {
    experiment_name: document.getElementById("sim-name").value.trim() || null,
    algorithm: document.getElementById("sim-algo").value,
    dataset: document.getElementById("sim-dataset").value,
    model_name: document.getElementById("sim-model").value,
    num_clients: Number(document.getElementById("sim-clients").value),
    partition: document.getElementById("sim-partition").value,
    dirichlet_alpha: Number(document.getElementById("sim-alpha").value),
    rounds: Number(document.getElementById("sim-rounds").value),
    local_epochs: Number(document.getElementById("sim-epochs").value),
    batch_size: Number(document.getElementById("sim-batch").value),
    lr: Number(document.getElementById("sim-lr").value),
    seed: Number(document.getElementById("sim-seed").value),
    use_domain_shift: document.getElementById("sim-shift").value === "true",
    instrument: true,
  };
  try {
    await apiSend("/api/simulation/start", "POST", payload);
    showToast("Experiment started.");
    startPolling();
  } catch (err) {
    showToast(err.message, true);
  }
});

document.getElementById("btn-stop-sim").addEventListener("click", stopRunningSimulation);

function startPolling() {
  if (pollTimer) clearInterval(pollTimer);
  pollLiveStatus();
  pollTimer = setInterval(pollLiveStatus, 1500);
}

async function pollLiveStatus() {
  try {
    const st = await apiGet("/api/simulation/status");
    const running = st.status === "running";
    document.getElementById("live-status-msg").textContent = st.message || "Idle";
    document.getElementById("live-status-badge").textContent = st.status;
    document.getElementById("live-progress-bar").style.width = `${st.progress_pct || 0}%`;
    document.getElementById("btn-stop-sim").disabled = !running;
    document.getElementById("btn-start-sim").disabled = running;

    const last = (st.history && st.history.length) ? st.history[st.history.length - 1] : null;
    document.getElementById("live-kpis").innerHTML = `
      <div class="kpi-card"><div class="kpi-label">Round</div><div class="kpi-value">${st.current_round} / ${st.total_rounds}</div></div>
      <div class="kpi-card"><div class="kpi-label">Val Accuracy</div><div class="kpi-value">${last && last.val_accuracy != null ? (last.val_accuracy * 100).toFixed(1) + "%" : "Unavailable"}</div></div>
      <div class="kpi-card"><div class="kpi-label">Train Loss</div><div class="kpi-value">${last ? last.train_loss : "Unavailable"}</div></div>
      <div class="kpi-card"><div class="kpi-label">Comm Cost</div><div class="kpi-value">${last ? last.round_comm_mb + " MB" : "Unavailable"}</div></div>
    `;

    if (st.history && st.history.length) {
      Plotly.react("live-plot", [
        { x: st.history.map((h) => h.round), y: st.history.map((h) => (h.val_accuracy ?? 0) * 100), name: "Val Accuracy (%)", mode: "lines+markers", line: { color: "#356AE6" } },
        { x: st.history.map((h) => h.round), y: st.history.map((h) => h.train_loss), name: "Train Loss", yaxis: "y2", mode: "lines+markers", line: { color: "#159D9A" } },
      ], plotThemeLayout({ yaxis: { title: "Val Accuracy (%)" }, yaxis2: { title: "Loss", overlaying: "y", side: "right" } }), { responsive: true });
    } else {
      document.getElementById("live-plot").innerHTML = `<div class="empty-state">No live round metrics yet. Launch an experiment above.</div>`;
    }

    if (st.experiment_id) {
      const logs = await apiGet(`/api/experiments/${st.experiment_id}/logs`).catch(() => ({ logs: [] }));
      document.getElementById("live-logs").innerHTML = logs.logs.length
        ? logs.logs.map((l) => `<div>[${l.ts.slice(11, 19)}] ${l.message}</div>`).join("")
        : "Waiting for logs...";
    }

    if (!running && pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
  } catch (_) {
    if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
  }
}

/* -------------------- 03. FEDERATED CLIENT NETWORK -------------------- */
async function loadClientNetwork() {
  try {
    const [modelsRes, inst] = await Promise.all([
      apiGet("/api/models"),
      apiGet("/api/experiments/instrumented").catch(() => null),
    ]);

    document.getElementById("arch-flow-diagram").innerHTML = [
      { title: "1. Heterogeneous Clients", desc: "SimpleCNN (128-D), ResNetMini (256-D), MobileNetMini (64-D), EfficientNetMini (96-D) train on local private splits." },
      { title: "2. Knowledge Transfer Payloads", desc: "FedAvg shares weights; FCCL shares logits; FCCL+ adds instance similarity; FedHARM shares 1920-D saliency; FedFoA shares QR R-factors." },
      { title: "3. Server Aggregation & Validation", desc: "Server checks shape compatibility, tracks upload/broadcast bytes, and checkpoints solely on validation accuracy." },
    ].map((s) => `<div class="sci-card" style="background:var(--surface-alt);"><div class="card-title" style="margin-bottom:6px;">${s.title}</div><p style="font-size:0.83rem; color:var(--text-muted);">${s.desc}</p></div>`).join("");

    if (inst && inst.client_history && inst.client_history.length) {
      document.getElementById("client-perf-source").textContent = inst.experiment_name || "instrumented";
      const cids = [...new Set(inst.client_history.map((c) => c.client_id))].sort((a, b) => a - b);
      const traces = cids.map((cid) => {
        const rows = inst.client_history.filter((c) => c.client_id === cid);
        return {
          x: rows.map((r) => r.round),
          y: rows.map((r) => ((r.local_val_accuracy ?? r.local_test_accuracy ?? 0) * 100)),
          name: `Client ${cid + 1}`,
          mode: "lines+markers",
        };
      });
      Plotly.react("client-perf-plot", traces, plotThemeLayout({ xaxis: { title: "Round" }, yaxis: { title: "Client Val Accuracy (%)" } }), { responsive: true });
    } else {
      document.getElementById("client-perf-plot").innerHTML = `<div class="empty-state">No instrumented client-level history available.</div>`;
    }

    if (inst && inst.history && inst.history.length) {
      Plotly.react("comm-cost-plot", [
        { x: inst.history.map((h) => h.round), y: inst.history.map((h) => h.upload_mb), name: "Upload (MB)", type: "bar", marker: { color: "#356AE6" } },
        { x: inst.history.map((h) => h.round), y: inst.history.map((h) => h.broadcast_mb), name: "Broadcast (MB)", type: "bar", marker: { color: "#159D9A" } },
      ], plotThemeLayout({ barmode: "stack", xaxis: { title: "Round" }, yaxis: { title: "Volume (MB)" } }), { responsive: true });
    } else {
      document.getElementById("comm-cost-plot").innerHTML = `<div class="empty-state">No communication telemetry recorded.</div>`;
    }

    const sel = document.getElementById("model-select");
    sel.innerHTML = modelsRes.models.map((m) => `<option value="${m.model_id}">${m.model_id} (${m.total_params.toLocaleString()} params, ${m.feature_dim}-D)</option>`).join("");
    sel.onchange = () => inspectModel(sel.value);
    if (modelsRes.models.length) await inspectModel(modelsRes.models[0].model_id);
  } catch (err) {
    showToast(`Client network error: ${err.message}`, true);
  }
}

async function inspectModel(modelId) {
  const info = await apiGet(`/api/models/${modelId}/architecture`);
  document.getElementById("model-macs-badge").textContent = `${(info.estimated_macs / 1e6).toFixed(2)}M MACs • ${info.memory_mb} MB`;
  document.getElementById("model-meta-box").innerHTML = `
    <div class="kpi-grid">
      <div class="kpi-card"><div class="kpi-label">Total Params</div><div class="kpi-value">${info.total_params.toLocaleString()}</div></div>
      <div class="kpi-card"><div class="kpi-label">Feature Dim</div><div class="kpi-value">${info.feature_dim}-D</div></div>
      <div class="kpi-card"><div class="kpi-label">Leaf Layers</div><div class="kpi-value">${info.num_leaf_layers}</div></div>
      <div class="kpi-card"><div class="kpi-label">Output Shape</div><div class="kpi-value">${JSON.stringify(info.output_shape)}</div></div>
    </div>`;
  document.getElementById("model-layers-table").innerHTML = `
    <table class="sci-table">
      <thead><tr><th>Layer</th><th>Type</th><th>Input</th><th>Output</th><th>Params</th></tr></thead>
      <tbody>${info.layers.map((l) => `
        <tr><td class="mono">${l.name}</td><td>${l.type}</td><td class="mono">${JSON.stringify(l.input_shape)}</td><td class="mono">${JSON.stringify(l.output_shape)}</td><td>${l.params.toLocaleString()}</td></tr>`).join("")}
      </tbody>
    </table>`;
}

/* -------------------- 04. RESEARCH ALGORITHMS -------------------- */
async function loadAlgorithms() {
  const container = document.getElementById("papers-grid");
  container.innerHTML = `<div class="empty-state">Loading algorithms...</div>`;
  try {
    const data = await apiGet("/api/algorithms");
    container.innerHTML = data.methods.map((m) => `
      <article class="sci-card">
        <div class="card-header">
          <div>
            <div class="card-title">${m.name} — ${m.venue} ${m.year}</div>
            <div class="card-sub">${m.full_title}</div>
          </div>
          <span class="badge ${m.status === "EXPERIMENTALLY_TESTED" ? "badge-teal" : "badge-blue"}">${m.status}</span>
        </div>
        <p style="font-size:0.84rem; margin-bottom:6px;"><strong>Authors:</strong> ${m.authors}</p>
        <p style="font-size:0.84rem; margin-bottom:6px;"><strong>Problem:</strong> ${m.objective}</p>
        <p style="font-size:0.84rem; margin-bottom:6px;"><strong>Methodology:</strong> ${m.methodology}</p>
        <div data-tex="${m.equation.replace(/"/g, "&quot;")}" style="padding:8px; background:var(--surface-alt); border-radius:6px; margin:8px 0; overflow-x:auto;"></div>
        <p style="font-size:0.82rem; color:var(--text-muted);"><strong>Limitations:</strong> ${m.limitations}</p>
        <p style="font-size:0.82rem; margin-top:6px;"><strong>Source:</strong> <code>${m.source_file}</code> | <strong>PDF:</strong> <code>${m.source_pdf}</code></p>
      </article>`).join("");
    renderKatexInElement(container);
  } catch (err) {
    container.innerHTML = `<div class="empty-state">Error: ${err.message}</div>`;
  }
}

/* -------------------- 05. SCIENTIFIC ANALYTICS -------------------- */
async function loadAnalytics() {
  const hist = await apiGet("/api/experiments?page_size=25");
  const expSel = document.getElementById("matrix-exp-select");
  const items = hist.experiments || [];
  expSel.innerHTML = items.map((e) => `<option value="${e.experiment_id}">${e.experiment_name}</option>`).join("");
  const inst = items.find((e) => e.experiment_id === "prototype_instrumented_run");
  if (inst) expSel.value = inst.experiment_id;

  expSel.onchange = renderSelectedMatrix;
  document.getElementById("matrix-type-select").onchange = renderSelectedMatrix;
  await renderSelectedMatrix();
}

async function renderSelectedMatrix() {
  const expId = document.getElementById("matrix-exp-select").value;
  const mType = document.getElementById("matrix-type-select").value;
  const plotEl = document.getElementById("matrix-plot");
  const metaBar = document.getElementById("matrix-meta-bar");

  if (!expId) {
    plotEl.innerHTML = `<div class="empty-state">No experiments recorded.</div>`;
    return;
  }
  try {
    if (mType === "confusion") {
      const cm = await apiGet("/api/experiments/confusion");
      metaBar.innerHTML = `
        <div class="kpi-card"><div class="kpi-label">Checkpoint</div><div class="kpi-value" style="font-size:0.95rem;">${cm.checkpoint}</div></div>
        <div class="kpi-card"><div class="kpi-label">Dimensions</div><div class="kpi-value" style="font-size:0.95rem;">${cm.matrix.length} × ${cm.matrix.length}</div></div>
        <div class="kpi-card"><div class="kpi-label">Test Accuracy</div><div class="kpi-value" style="font-size:0.95rem;">${(cm.accuracy * 100).toFixed(1)}%</div></div>`;
      Plotly.react("matrix-plot", [{
        z: cm.matrix, x: cm.labels, y: cm.labels, type: "heatmap", colorscale: "Blues",
      }], plotThemeLayout({ title: `Confusion Matrix (${cm.model_name})`, yaxis: { autorange: "reversed" } }), { responsive: true });
      document.getElementById("matrix-png-dl").href = apiUrl("/api/downloads/png/confusion_matrix.png");
      return;
    }

    const exp = await apiGet(`/api/experiments/${expId}/metrics`);
    const mat = exp.matrices && exp.matrices[mType];
    const meta = (exp.matrix_metadata && exp.matrix_metadata[mType]) || {};
    if (!mat) {
      metaBar.innerHTML = "";
      plotEl.innerHTML = `<div class="empty-state">Matrix '${mType}' is unavailable for this experiment.</div>`;
      return;
    }
    metaBar.innerHTML = `
      <div class="kpi-card"><div class="kpi-label">Dimensions</div><div class="kpi-value" style="font-size:0.95rem;">${mat.length} × ${mat[0].length}</div></div>
      <div class="kpi-card"><div class="kpi-label">Value Range</div><div class="kpi-value" style="font-size:0.95rem;">${meta.value_range ? meta.value_range.map((v) => v === null ? "N/A" : v.toFixed(3)).join(" to ") : "N/A"}</div></div>
      <div class="kpi-card"><div class="kpi-label">Undefined (NaN)</div><div class="kpi-value" style="font-size:0.95rem;">${meta.undefined_count ?? 0}</div></div>
      <div class="kpi-card"><div class="kpi-label">Normalization</div><div class="kpi-value" style="font-size:0.80rem;">${meta.normalization || "Standard"}</div></div>`;

    const labels = mat.length <= 8 ? mat.map((_, i) => `Client ${i + 1}`) : mat.map((_, i) => `d${i}`);
    Plotly.react("matrix-plot", [{
      z: mat, x: labels, y: labels, type: "heatmap",
      colorscale: mType === "client_linear_cka" ? "Blues" : "RdBu",
      zmin: mType === "client_linear_cka" ? 0 : -1, zmax: 1,
    }], plotThemeLayout({ title: mType.replaceAll("_", " ").toUpperCase(), yaxis: { autorange: "reversed" } }), { responsive: true });

    document.getElementById("matrix-csv-dl").href = apiUrl(`/api/downloads/csv/${mType}_matrix.csv`);
    document.getElementById("matrix-png-dl").href = apiUrl(`/api/downloads/png/${mType === "feature_dimension_correlation" ? "feature_correlation_heatmap" : mType + "_matrix"}.png`);
  } catch (err) {
    plotEl.innerHTML = `<div class="empty-state">Error: ${err.message}</div>`;
  }
}

/* -------------------- 06. MODEL COMPARISON -------------------- */
async function loadModelComparison() {
  try {
    const [bench, hist] = await Promise.all([
      apiGet("/api/benchmarks/suite").catch(() => null),
      apiGet("/api/experiments?page_size=25"),
    ]);

    if (bench && bench.summary_by_method) {
      const entries = Object.entries(bench.summary_by_method);
      const completed = entries.filter(([, v]) => v.status === "completed");
      if (completed.length) {
        Plotly.react("bench-compare-plot", [{
          x: completed.map(([m]) => m),
          y: completed.map(([, v]) => v.accuracy.mean * 100),
          error_y: { type: "data", array: completed.map(([, v]) => v.accuracy.ci95 * 100), visible: true },
          type: "bar",
          marker: { color: "#356AE6" },
        }], plotThemeLayout({ yaxis: { title: "Accuracy (%) ± 95% CI", range: [0, 35] } }), { responsive: true });
      }
      document.getElementById("bench-compare-table").innerHTML = `
        <table class="sci-table">
          <thead><tr><th>Method</th><th>Status</th><th>Mean Acc ± Std</th><th>95% CI</th><th>Comm (MB)</th><th>Runtime (s)</th><th>Notes</th></tr></thead>
          <tbody>${entries.map(([m, v]) => v.status === "completed"
            ? `<tr><td><strong>${m}</strong></td><td><span class="badge badge-teal">completed</span></td><td>${(v.accuracy.mean*100).toFixed(2)}% ± ${(v.accuracy.std*100).toFixed(2)}%</td><td>±${(v.accuracy.ci95*100).toFixed(2)}%</td><td>${v.comm_mb.mean.toFixed(4)}</td><td>${v.runtime_sec.mean.toFixed(2)}</td><td>Seeds: ${bench.seeds.join(", ")}</td></tr>`
            : `<tr><td><strong>${m}</strong></td><td><span class="badge badge-muted">${v.status}</span></td><td>Unavailable</td><td>Unavailable</td><td>Unavailable</td><td>Unavailable</td><td>${v.reason || ""}</td></tr>`
          ).join("")}</tbody>
        </table>`;
    } else {
      document.getElementById("bench-compare-plot").innerHTML = `<div class="empty-state">No benchmark suite output found. Run <code>python -m experiments.benchmark.run_all</code>.</div>`;
      document.getElementById("bench-compare-table").innerHTML = "";
    }

    const rows = hist.experiments || [];
    if (rows.length) {
      Plotly.react("compare-plot", [
        { x: rows.map((r) => r.experiment_name), y: rows.map((r) => r.final_accuracy * 100), name: "Test Accuracy (%)", type: "bar", marker: { color: "#356AE6" } },
        { x: rows.map((r) => r.experiment_name), y: rows.map((r) => (r.macro_f1 || 0) * 100), name: "Macro F1 (%)", type: "bar", marker: { color: "#159D9A" } },
      ], plotThemeLayout({ barmode: "group", yaxis: { title: "Score (%)", range: [0, 105] } }), { responsive: true });
      document.getElementById("compare-table").innerHTML = `
        <table class="sci-table">
          <thead><tr><th>Experiment</th><th>Algo</th><th>Model</th><th>Partition</th><th>Test Acc</th><th>Macro F1</th><th>Comm (MB)</th><th>Time (s)</th></tr></thead>
          <tbody>${rows.map((r) => `<tr><td class="mono">${r.experiment_name}</td><td>${r.algorithm}</td><td>${r.model_name}</td><td>${r.partition}</td><td><strong>${(r.final_accuracy*100).toFixed(1)}%</strong></td><td>${((r.macro_f1||0)*100).toFixed(1)}%</td><td>${r.total_comm_mb}</td><td>${r.total_time_sec}</td></tr>`).join("")}</tbody>
        </table>`;
    } else {
      document.getElementById("compare-plot").innerHTML = `<div class="empty-state">No saved experiments available.</div>`;
    }
  } catch (err) {
    showToast(`Comparison error: ${err.message}`, true);
  }
}

/* -------------------- 07. ABLATION STUDIES -------------------- */
async function loadAblations() {
  try {
    const [ab, noniid] = await Promise.all([
      apiGet("/api/benchmarks/ablations").catch(() => null),
      apiGet("/api/benchmarks/non-iid").catch(() => null),
    ]);

    const sel = document.getElementById("ablation-method-select");
    const renderAb = () => {
      if (!ab) {
        document.getElementById("ablation-plot").innerHTML = `<div class="empty-state">No ablation results found. Run <code>python -m experiments.benchmark.run_all</code>.</div>`;
        document.getElementById("ablation-table").innerHTML = "";
        return;
      }
      const rows = ab[sel.value] || [];
      if (!rows.length) {
        document.getElementById("ablation-plot").innerHTML = `<div class="empty-state">No rows for selected ablation.</div>`;
        return;
      }
      const mKey = Object.keys(rows[0].metrics)[0];
      Plotly.react("ablation-plot", [{
        x: rows.map((r) => r.variant),
        y: rows.map((r) => r.metrics[mKey] * (mKey.includes("dice") ? 1 : 100)),
        type: "bar",
        marker: { color: "#159D9A" },
      }], plotThemeLayout({ yaxis: { title: mKey.includes("dice") ? "3D Dice" : "Accuracy (%)" } }), { responsive: true });

      document.getElementById("ablation-table").innerHTML = `
        <table class="sci-table">
          <thead><tr><th>Variant</th><th>Metric</th><th>Value</th><th>Experiment ID</th><th>Git Commit</th></tr></thead>
          <tbody>${rows.map((r) => `<tr><td class="mono">${r.variant}</td><td>${mKey}</td><td><strong>${r.metrics[mKey]}</strong></td><td class="mono">${r.experiment_id}</td><td class="mono">${r.git_commit}</td></tr>`).join("")}</tbody>
        </table>`;
    };
    sel.onchange = renderAb;
    renderAb();

    if (noniid && noniid.regimes) {
      const regEntries = Object.entries(noniid.regimes);
      Plotly.react("noniid-plot", [{
        x: regEntries.map(([k]) => k),
        y: regEntries.map(([, v]) => v.accuracy.mean * 100),
        error_y: { type: "data", array: regEntries.map(([, v]) => v.accuracy.ci95 * 100), visible: true },
        type: "bar",
        marker: { color: "#356AE6" },
      }], plotThemeLayout({ yaxis: { title: "Accuracy (%) ± 95% CI" } }), { responsive: true });
    } else {
      document.getElementById("noniid-plot").innerHTML = `<div class="empty-state">Non-IID suite data unavailable.</div>`;
    }
  } catch (err) {
    showToast(`Ablation error: ${err.message}`, true);
  }
}

/* -------------------- 08. EXPERIMENT HISTORY -------------------- */
async function loadHistory() {
  const search = encodeURIComponent(document.getElementById("hist-search").value.trim());
  const algo = encodeURIComponent(document.getElementById("hist-filter-algo").value);
  const ds = encodeURIComponent(document.getElementById("hist-filter-dataset").value);
  const seed = document.getElementById("hist-filter-seed").value.trim();
  const sort = document.getElementById("hist-sort").value;
  let url = `/api/experiments?search=${search}&algorithm=${algo}&dataset=${ds}&sort_by=${sort}&page_size=50`;
  if (seed) url += `&seed=${encodeURIComponent(seed)}`;

  const res = await apiGet(url);
  const rows = res.experiments || [];
  document.getElementById("hist-table").innerHTML = rows.length ? `
    <table class="sci-table">
      <thead><tr><th>Name</th><th>Algo / Model</th><th>Dataset</th><th>Seed</th><th>Test Acc</th><th>Comm (MB)</th><th>Actions</th></tr></thead>
      <tbody>${rows.map((r) => `
        <tr>
          <td class="mono">${r.experiment_name}</td>
          <td>${r.algorithm} / ${r.model_name}</td>
          <td>${r.dataset}</td>
          <td>${r.seed}</td>
          <td><strong>${(r.final_accuracy * 100).toFixed(1)}%</strong></td>
          <td>${r.total_comm_mb}</td>
          <td style="display:flex; gap:6px; flex-wrap:wrap;">
            <button class="btn btn-sm" type="button" onclick="inspectExperiment('${r.experiment_id}')">Details</button>
            <a class="btn btn-sm" href="${apiUrl(`/api/experiments/${r.experiment_id}/csv`)}" target="_blank" rel="noopener" download>CSV</a>
            <a class="btn btn-sm" href="${apiUrl(`/api/downloads/json/${r.filename}`)}" target="_blank" rel="noopener" download>JSON</a>
            <button class="btn btn-sm" type="button" onclick="reproduceExp('${r.experiment_id}')">Reproduce</button>
            <button class="btn btn-sm btn-danger" type="button" onclick="deleteExp('${r.experiment_id}')">Delete</button>
          </td>
        </tr>`).join("")}
      </tbody>
    </table>` : `<div class="empty-state">No matching experiments found.</div>`;
}

window.inspectExperiment = async (expId) => {
  try {
    const d = await apiGet(`/api/experiments/${expId}/metrics`);
    const card = document.getElementById("exp-detail-card");
    card.style.display = "block";
    document.getElementById("exp-detail-title").textContent = d.experiment_name || expId;
    document.getElementById("exp-detail-sub").textContent = `Device: ${d.device || "cpu"} • Partition: ${d.partition_type || "--"}`;
    const ft = d.final_test_metrics || {};
    document.getElementById("exp-detail-kpis").innerHTML = `
      <div class="kpi-card"><div class="kpi-label">Test Accuracy</div><div class="kpi-value">${((d.final_accuracy ?? 0)*100).toFixed(1)}%</div></div>
      <div class="kpi-card"><div class="kpi-label">Macro F1</div><div class="kpi-value">${ft.macro_f1 != null ? (ft.macro_f1*100).toFixed(1) + "%" : "Unavailable"}</div></div>
      <div class="kpi-card"><div class="kpi-label">Best Val Round</div><div class="kpi-value">${d.best_val_round ?? "N/A"}</div></div>
      <div class="kpi-card"><div class="kpi-label">Total Comm</div><div class="kpi-value">${d.total_comm_mb ?? 0} MB</div></div>`;
    const hist = d.history || [];
    if (hist.length) {
      Plotly.react("exp-detail-plot", [
        { x: hist.map((h) => h.round), y: hist.map((h) => (h.val_accuracy ?? h.test_accuracy ?? 0) * 100), name: "Val Acc (%)", mode: "lines+markers", line: { color: "#356AE6" } },
        { x: hist.map((h) => h.round), y: hist.map((h) => h.train_loss), name: "Train Loss", yaxis: "y2", mode: "lines+markers", line: { color: "#159D9A" } },
      ], plotThemeLayout({ yaxis: { title: "Val Acc (%)" }, yaxis2: { title: "Loss", overlaying: "y", side: "right" } }), { responsive: true });
    }
    document.getElementById("exp-detail-config").textContent = JSON.stringify(d.config || {}, null, 2);
  } catch (err) {
    showToast(err.message, true);
  }
};

window.reproduceExp = async (expId) => {
  try {
    await apiSend(`/api/experiments/${expId}/reproduce`, "POST");
    showToast(`Reproducing ${expId} in Experiment Studio...`);
    switchPage("p02");
  } catch (err) {
    showToast(err.message, true);
  }
};

window.deleteExp = async (expId) => {
  if (!window.confirm(`Delete experiment '${expId}'?`)) return;
  try {
    await apiSend(`/api/experiments/${expId}`, "DELETE", { confirm: true });
    showToast(`Deleted ${expId}.`);
    loadHistory();
  } catch (err) {
    showToast(err.message, true);
  }
};

/* -------------------- 09. REPRODUCIBILITY CENTER -------------------- */
async function loadReproducibilityCenter() {
  try {
    const m = await apiGet("/api/reproducibility/manifest");
    document.getElementById("repro-kpis").innerHTML = `
      <div class="kpi-card"><div class="kpi-label">Git Commit SHA</div><div class="kpi-value mono" style="font-size:1rem;">${String(m.git_commit_sha).slice(0, 10)}</div></div>
      <div class="kpi-card"><div class="kpi-label">Python / PyTorch</div><div class="kpi-value" style="font-size:1rem;">${m.python_version} / ${m.torch_version}</div></div>
      <div class="kpi-card"><div class="kpi-label">Compatibility</div><div class="kpi-value" style="font-size:1rem;">${m.compatible ? "Compatible" : "Issues Found"}</div></div>
      <div class="kpi-card"><div class="kpi-label">CUDA Available</div><div class="kpi-value" style="font-size:1rem;">${m.cuda_available ? "Yes" : "CPU-Only"}</div></div>
    `;
  } catch (err) {
    showToast(`Manifest error: ${err.message}`, true);
  }
}

/* -------------------- 10. RESEARCH REPORTS -------------------- */
async function loadReportsAndFigures() {
  const [hist, dl] = await Promise.all([apiGet("/api/experiments?page_size=25"), apiGet("/api/downloads/list")]);
  const sel = document.getElementById("report-exp-select");
  sel.innerHTML = (hist.experiments || []).map((e) => `<option value="${e.experiment_id}">${e.experiment_name}</option>`).join("");
  sel.onchange = () => loadReportMarkdown(sel.value);
  if (hist.experiments && hist.experiments.length) await loadReportMarkdown(hist.experiments[0].experiment_id);

  document.getElementById("downloads-list").innerHTML = `
    <div><strong>PNG (300 DPI):</strong> ${(dl.png || []).map((f) => `<a href="${apiUrl(`/api/downloads/png/${f}`)}" target="_blank" rel="noopener" download>${f}</a>`).join(", ") || "None"}</div><br/>
    <div><strong>SVG (Vector):</strong> ${(dl.svg || []).map((f) => `<a href="${apiUrl(`/api/downloads/svg/${f}`)}" target="_blank" rel="noopener" download>${f}</a>`).join(", ") || "None"}</div><br/>
    <div><strong>CSV Exports:</strong> ${(dl.csv || []).map((f) => `<a href="${apiUrl(`/api/downloads/csv/${f}`)}" target="_blank" rel="noopener" download>${f}</a>`).join(", ") || "None"}</div><br/>
    <div><strong>Checkpoints:</strong> ${(dl.checkpoints || []).map((f) => `<a href="${apiUrl(`/api/downloads/checkpoint/${f}`)}" target="_blank" rel="noopener" download>${f}</a>`).join(", ") || "None"}</div>
  `;

  const gallery = document.getElementById("figures-gallery");
  gallery.innerHTML = (dl.png && dl.png.length)
    ? dl.png.slice(0, 12).map((f) => `
      <div class="sci-card">
        <div class="card-sub mono" style="margin-bottom:8px;">${f}</div>
        <img src="${apiUrl(`/figures/${f}`)}" alt="${f}" style="width:100%; border-radius:6px; border:1px solid var(--border);" loading="lazy" />
      </div>`).join("")
    : `<div class="empty-state">No generated PNG figures found.</div>`;
}

async function loadReportMarkdown(expId) {
  const rep = await apiGet(`/api/experiments/${expId}/report`);
  document.getElementById("report-markdown").textContent = rep.markdown;
}

/* -------------------- 11. SYSTEM SETTINGS & BENGALI GUIDE -------------------- */
async function loadSystemSettings() {
  const [comp, sysRes] = await Promise.all([apiGet("/api/system/compute"), apiGet("/api/system/architecture")]);
  document.getElementById("sys-compute-kpis").innerHTML = `
    <div class="kpi-card"><div class="kpi-label">OS</div><div class="kpi-value" style="font-size:1rem;">${comp.os}</div></div>
    <div class="kpi-card"><div class="kpi-label">CPU Cores</div><div class="kpi-value" style="font-size:1rem;">${comp.cpu_cores}</div></div>
    <div class="kpi-card"><div class="kpi-label">RAM</div><div class="kpi-value" style="font-size:1rem;">${comp.ram_gb ?? "N/A"} GB</div></div>
    <div class="kpi-card"><div class="kpi-label">Device</div><div class="kpi-value" style="font-size:1rem;">${comp.selected_device.toUpperCase()}</div></div>`;

  document.getElementById("sys-arch-table").innerHTML = `
    <table class="sci-table">
      <thead><tr><th>Component</th><th>Module Path</th><th>Responsibility</th><th>Interface</th><th>Status</th></tr></thead>
      <tbody>${sysRes.components.map((c) => `
        <tr><td><strong>${c.name}</strong></td><td class="mono">${c.path}</td><td>${c.responsibility}</td><td class="mono">${c.interface}</td><td><span class="badge ${c.status === "Implemented" ? "badge-teal" : "badge-muted"}">${c.status}</span></td></tr>`).join("")}
      </tbody>
    </table>`;
  renderBengaliCenter();
}

function renderBengaliCenter() {
  const topics = [
    { title: "১. ফেডারেটেড লার্নিং ও FedAvg", body: "প্রতিটি ক্লায়েন্ট নিজের ডেটা সার্ভারে না পাঠিয়ে লোকালে ট্রেনিং করে ওয়েট পাঠায়।", tex: String.raw`w^{(t+1)} = \sum_{k=1}^{K} \frac{n_k}{N} w_k^{(t+1)}` },
    { title: "২. Non-IID ও Domain Shift", body: "Dirichlet(alpha) ক্লাস-অসমতা তৈরি করে, আর Domain Shift ইনপুটের চ্যানেল ও কনট্রাস্ট পরিবর্তন করে।", tex: String.raw`p_k \sim \text{Dirichlet}(\alpha)` },
    { title: "৩. FCCL ও FCCL+ (CVPR 2022 / TPAMI 2024)", body: "Public Data-তে লজিট Cross-Correlation ও Instance Similarity শেয়ার করে ভিন্ন মডেলের মধ্যে জ্ঞান বিনিময় করে।", tex: String.raw`\mathcal{L}_{Col} = \sum_u (1 - M_{uu})^2 + \lambda \sum_{u \neq v} (1 + M_{uv})^2` },
    { title: "৪. FedHARM, FedFoA ও MAPSeg", body: "FedHARM Top-k গ্রেডিয়েন্ট বের করে, FedFoA QR+SVD ব্যবহার করে, এবং MAPSeg 3D মেডিকেল সেগমেন্টেশন করে।", tex: String.raw`Z = Q R, \quad Q^* = V U^\top` },
  ];
  const container = document.getElementById("bengali-topics");
  container.innerHTML = topics.map((t) => `
    <article class="sci-card">
      <div class="card-title" style="margin-bottom:6px;">${t.title}</div>
      <p style="font-size:0.85rem; margin-bottom:8px;">${t.body}</p>
      <div data-tex="${t.tex.replace(/"/g, "&quot;")}" style="padding:8px; background:var(--surface-alt); border-radius:6px; overflow-x:auto;"></div>
    </article>`).join("");
  renderKatexInElement(container);
}

/* -------------------- INIT -------------------- */
function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("fl_lab_theme", theme);
  document.getElementById("theme-toggle").textContent = theme === "dark" ? "Theme: Dark" : "Theme: Light";
}

document.addEventListener("DOMContentLoaded", async () => {
  applyTheme(localStorage.getItem("fl_lab_theme") || "light");
  document.getElementById("theme-toggle").addEventListener("click", () => {
    applyTheme((document.documentElement.getAttribute("data-theme") || "light") === "dark" ? "light" : "dark");
  });
  document.getElementById("sidebar-toggle").addEventListener("click", () => document.getElementById("sidebar").classList.toggle("collapsed"));
  document.getElementById("mobile-menu-btn").addEventListener("click", () => document.getElementById("sidebar").classList.toggle("open"));
  document.querySelectorAll("#main-nav .nav-item").forEach((btn) => btn.addEventListener("click", () => switchPage(btn.dataset.page)));

  document.getElementById("btn-refresh-overview").addEventListener("click", loadOverview);
  document.getElementById("btn-refresh-repro").addEventListener("click", loadReproducibilityCenter);
  document.getElementById("btn-close-detail").addEventListener("click", () => { document.getElementById("exp-detail-card").style.display = "none"; });
  document.getElementById("hist-refresh").addEventListener("click", loadHistory);
  document.getElementById("hist-search").addEventListener("input", loadHistory);
  document.getElementById("hist-filter-algo").addEventListener("change", loadHistory);
  document.getElementById("hist-filter-dataset").addEventListener("change", loadHistory);
  document.getElementById("hist-filter-seed").addEventListener("input", loadHistory);
  document.getElementById("hist-sort").addEventListener("change", loadHistory);

  const keyInput = document.getElementById("session-api-key");
  const keyBtn = document.getElementById("btn-save-api-key");
  if (keyInput && keyBtn) {
    keyInput.value = getSessionApiKey();
    keyBtn.addEventListener("click", () => {
      const val = keyInput.value.trim();
      try {
        if (val) sessionStorage.setItem("fl_lab_api_key", val);
        else sessionStorage.removeItem("fl_lab_api_key");
        showToast(val ? "Session operator key applied." : "Session operator key cleared.");
      } catch (_) {}
    });
  }

  try {
    const [health, comp] = await Promise.all([apiGet("/api/health"), apiGet("/api/system/compute")]);
    document.getElementById("api-health-txt").textContent = health.status === "ok" ? "API & SQLite Online" : "API Degraded";
    document.getElementById("top-compute-pill").textContent = `Device: ${comp.selected_device.toUpperCase()} (${comp.cpu_cores} cores)`;
  } catch (_) {
    document.getElementById("api-health-txt").textContent = "API Offline";
  }
  loadOverview();
});
