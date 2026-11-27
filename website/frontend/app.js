/* FL_Research_Lab v4.0 — Scientific Research Platform Frontend (Parts 11-12) */

const PAGE_TITLES = {
  p01: "01 — Research Overview",
  p02: "02 — Research Paper Explorer",
  p03: "03 — Architecture Explorer",
  p04: "04 — Federated Learning Simulator",
  p05: "05 — Live Experiment Dashboard",
  p06: "06 — Matrix Explorer",
  p07: "07 — Performance Comparison",
  p08: "08 — Experiment History",
  p09: "09 — Results & Reports",
  p10: "10 — Bengali Learning Center",
};

let pollTimer = null;
let cachedExperiments = [];

async function apiGet(url) {
  const res = await fetch(url);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

async function apiSend(url, method = "POST", body = null) {
  const res = await fetch(url, {
    method,
    headers: { "Content-Type": "application/json" },
    body: body ? JSON.stringify(body) : null,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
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
    margin: { t: 28, r: 18, b: 46, l: 52 },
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
  if (pageId === "p02") loadPapers();
  if (pageId === "p03") loadArchitectureExplorer();
  if (pageId === "p04") syncSimulatorButtons();
  if (pageId === "p05") startPolling();
  if (pageId === "p06") loadMatrixExplorer();
  if (pageId === "p07") loadPerformanceComparison();
  if (pageId === "p08") loadHistory();
  if (pageId === "p09") loadReportsAndFigures();
  if (pageId === "p10") renderBengaliCenter();
}

/* -------------------- 01. OVERVIEW -------------------- */
async function loadOverview() {
  try {
    const [ov, hist, ds] = await Promise.all([
      apiGet("/api/overview"),
      apiGet("/api/experiments?page_size=6"),
      apiGet("/api/analysis/domain-shift").catch(() => null),
    ]);
    cachedExperiments = hist.experiments || [];

    document.getElementById("overview-kpis").innerHTML = `
      <div class="kpi-card"><div class="kpi-label">Registered Algorithms</div><div class="kpi-value">${ov.registered_algorithms}</div><div class="kpi-meta">${ov.implemented_algorithms} implemented modules</div></div>
      <div class="kpi-card"><div class="kpi-label">Experiments Run</div><div class="kpi-value">${ov.total_experiments}</div><div class="kpi-meta">${ov.completed_experiments} completed • ${ov.active_experiments} running</div></div>
      <div class="kpi-card"><div class="kpi-label">Datasets Cataloged</div><div class="kpi-value">${ov.available_datasets}</div><div class="kpi-meta">Safe download guard active</div></div>
      <div class="kpi-card"><div class="kpi-label">Latest Test Accuracy</div><div class="kpi-value">${(ov.global_accuracy * 100).toFixed(1)}%</div><div class="kpi-meta">${ov.active_clients} clients • Round ${ov.current_round}</div></div>
      <div class="kpi-card"><div class="kpi-label">Total Communication</div><div class="kpi-value">${ov.comm_overhead_mb.toFixed(2)} MB</div><div class="kpi-meta">${ov.execution_time_sec.toFixed(2)}s runtime</div></div>
    `;
    document.getElementById("ov-latest-label").textContent = `Source: ${ov.latest_experiment}`;
    document.getElementById("ov-device-badge").textContent = `Device: ${String(ov.device).toUpperCase()}`;

    const proto = await apiGet("/api/experiments/prototype").catch(() => null);
    if (proto && proto.history && proto.history.length) {
      const r = proto.history.map((h) => h.round);
      const acc = proto.history.map((h) => (h.test_accuracy * 100).toFixed(2));
      const loss = proto.history.map((h) => h.train_loss);
      Plotly.newPlot("ov-conv-plot", [
        { x: r, y: acc, name: "Accuracy (%)", type: "scatter", mode: "lines+markers", line: { color: "#356AE6", width: 2.2 } },
        { x: r, y: loss, name: "Train Loss", yaxis: "y2", type: "scatter", mode: "lines+markers", line: { color: "#159D9A", dash: "dash", width: 2 } },
      ], plotThemeLayout({
        yaxis: { title: "Accuracy (%)" },
        yaxis2: { title: "Loss", overlaying: "y", side: "right" },
        legend: { orientation: "h", y: 1.15 },
      }), { responsive: true });
    } else {
      document.getElementById("ov-conv-plot").innerHTML = `<div class="empty-state">No baseline convergence data found.</div>`;
    }

    if (ds && ds.cases && ds.cases.length) {
      const core = ds.cases.slice(0, 7);
      Plotly.newPlot("ov-domain-plot", [{
        x: core.map((c) => c.name.replace(/^\d+_/, "")),
        y: core.map((c) => c.final_test_accuracy * 100),
        type: "bar",
        marker: { color: core.map((c) => c.final_test_accuracy < 0.15 ? "#B45309" : "#356AE6") },
      }], plotThemeLayout({ yaxis: { title: "Test Accuracy (%)", range: [0, 100] } }), { responsive: true });
    } else {
      document.getElementById("ov-domain-plot").innerHTML = `<div class="empty-state">Domain-shift investigation JSON not generated yet.</div>`;
    }

    const rows = cachedExperiments;
    document.getElementById("ov-recent-table").innerHTML = rows.length ? `
      <table class="sci-table">
        <thead><tr><th>Experiment</th><th>Algorithm</th><th>Model</th><th>Partition</th><th>Accuracy</th><th>Comm (MB)</th><th>Status</th></tr></thead>
        <tbody>${rows.map((e) => `
          <tr>
            <td class="mono">${e.experiment_name}</td>
            <td>${e.algorithm}</td>
            <td>${e.model_name}</td>
            <td>${e.partition}</td>
            <td><strong>${(e.final_accuracy * 100).toFixed(1)}%</strong></td>
            <td>${e.total_comm_mb}</td>
            <td><span class="badge badge-teal">${e.status}</span></td>
          </tr>`).join("")}
        </tbody>
      </table>` : `<div class="empty-state">No completed experiments recorded yet.</div>`;
  } catch (err) {
    showToast(`Overview load error: ${err.message}`, true);
  }
}

/* -------------------- 02. RESEARCH PAPERS -------------------- */
async function loadPapers() {
  const container = document.getElementById("papers-grid");
  container.innerHTML = `<div class="empty-state">Loading research papers...</div>`;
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
        <p style="font-size:0.84rem; margin-bottom:8px;"><strong>Authors:</strong> ${m.authors}</p>
        <p style="font-size:0.84rem; margin-bottom:8px;"><strong>Problem:</strong> ${m.objective}</p>
        <p style="font-size:0.84rem; margin-bottom:8px;"><strong>Methodology:</strong> ${m.methodology}</p>
        <div data-tex="${m.equation.replace(/"/g, "&quot;")}" style="padding:8px; background:var(--surface-alt); border-radius:6px; margin:8px 0; overflow-x:auto;"></div>
        <p style="font-size:0.82rem; color:var(--text-muted);"><strong>Architecture:</strong> ${m.architecture}</p>
        <p style="font-size:0.82rem; color:var(--text-muted);"><strong>Advantages:</strong> ${m.advantages}</p>
        <p style="font-size:0.82rem; color:var(--text-muted);"><strong>Limitations:</strong> ${m.limitations}</p>
        <p style="font-size:0.82rem; color:var(--text-muted);"><strong>Protocol:</strong> ${m.evaluation_protocol}</p>
        <p style="font-size:0.82rem; margin-top:6px;"><strong>Source:</strong> <code>${m.source_file}</code> | <strong>PDF:</strong> <code>${m.source_pdf}</code></p>
      </article>
    `).join("");
    renderKatexInElement(container);
  } catch (err) {
    container.innerHTML = `<div class="empty-state">Failed to load papers: ${err.message}</div>`;
  }
}

/* -------------------- 03. ARCHITECTURE EXPLORER -------------------- */
async function loadArchitectureExplorer() {
  try {
    const [modelsRes, sysRes] = await Promise.all([apiGet("/api/models"), apiGet("/api/system/architecture")]);
    document.getElementById("arch-flow-diagram").innerHTML = [
      { title: "1. Federated Clients (Heterogeneous)", desc: "SimpleCNN (128-D), ResNetMini (256-D), MobileNetMini (64-D), EfficientNetMini (96-D) train locally on private Non-IID / domain-shifted partitions." },
      { title: "2. Knowledge Transfer Payloads", desc: "Homogeneous FedAvg shares state_dict weights; Heterogeneous methods exchange logits (FCCL), similarity matrices (FCCL+), Top-k grad descriptors (FedHARM), or QR R-factors (FedFoA)." },
      { title: "3. Central Server & Evaluation", desc: "Validates architectural compatibility, aggregates/aligns client knowledge, tracks communication bytes, and evaluates on disjoint validation & held-out test splits." },
    ].map((s) => `<div class="sci-card" style="background:var(--surface-alt);"><div class="card-title" style="margin-bottom:6px;">${s.title}</div><p style="font-size:0.83rem; color:var(--text-muted);">${s.desc}</p></div>`).join("");

    const sel = document.getElementById("model-select");
    sel.innerHTML = modelsRes.models.map((m) => `<option value="${m.model_id}">${m.model_id} (${m.total_params.toLocaleString()} params, ${m.feature_dim}-D)</option>`).join("");
    sel.onchange = () => inspectModel(sel.value);
    if (modelsRes.models.length) await inspectModel(modelsRes.models[0].model_id);

    document.getElementById("sys-arch-table").innerHTML = `
      <table class="sci-table">
        <thead><tr><th>Component</th><th>Module Path</th><th>Responsibility</th><th>Interface</th><th>Status</th></tr></thead>
        <tbody>${sysRes.components.map((c) => `
          <tr>
            <td><strong>${c.name}</strong></td>
            <td class="mono">${c.path}</td>
            <td>${c.responsibility}</td>
            <td class="mono">${c.interface}</td>
            <td><span class="badge ${c.status === "Implemented" ? "badge-teal" : "badge-muted"}">${c.status}</span></td>
          </tr>`).join("")}
        </tbody>
      </table>`;
  } catch (err) {
    showToast(`Architecture load error: ${err.message}`, true);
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

/* -------------------- 04 & 05. SIMULATOR & LIVE DASHBOARD -------------------- */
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
    showToast("Simulation launched. Switching to Live Dashboard...");
    switchPage("p05");
    startPolling();
  } catch (err) {
    showToast(err.message, true);
  }
});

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

document.getElementById("btn-stop-sim").addEventListener("click", stopRunningSimulation);
document.getElementById("btn-live-stop").addEventListener("click", stopRunningSimulation);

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
    document.getElementById("btn-live-stop").disabled = !running;
    document.getElementById("btn-start-sim").disabled = running;

    const last = (st.history && st.history.length) ? st.history[st.history.length - 1] : null;
    document.getElementById("live-kpis").innerHTML = `
      <div class="kpi-card"><div class="kpi-label">Round</div><div class="kpi-value">${st.current_round} / ${st.total_rounds}</div></div>
      <div class="kpi-card"><div class="kpi-label">Val Accuracy</div><div class="kpi-value">${last ? (last.val_accuracy * 100).toFixed(1) + "%" : "--"}</div></div>
      <div class="kpi-card"><div class="kpi-label">Train Loss</div><div class="kpi-value">${last ? last.train_loss : "--"}</div></div>
      <div class="kpi-card"><div class="kpi-label">Comm Cost</div><div class="kpi-value">${last ? last.round_comm_mb + " MB" : "--"}</div></div>
    `;

    if (st.history && st.history.length) {
      Plotly.newPlot("live-plot", [
        { x: st.history.map((h) => h.round), y: st.history.map((h) => h.val_accuracy * 100), name: "Val Accuracy (%)", mode: "lines+markers", line: { color: "#356AE6" } },
        { x: st.history.map((h) => h.round), y: st.history.map((h) => h.train_loss), name: "Train Loss", yaxis: "y2", mode: "lines+markers", line: { color: "#159D9A" } },
      ], plotThemeLayout({ yaxis: { title: "Accuracy (%)" }, yaxis2: { title: "Loss", overlaying: "y", side: "right" } }), { responsive: true });
    } else {
      document.getElementById("live-plot").innerHTML = `<div class="empty-state">Launch an experiment from Simulator to observe live round metrics.</div>`;
    }

    if (st.experiment_id) {
      const logs = await apiGet(`/api/experiments/${st.experiment_id}/logs`).catch(() => ({ logs: [] }));
      document.getElementById("live-logs").innerHTML = logs.logs.length
        ? logs.logs.map((l) => `<div>[${l.ts.slice(11, 19)}] ${l.message}</div>`).join("")
        : "Waiting for logs...";
    }

    if (st.status !== "running" && pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
  } catch (err) {
    if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
  }
}

/* -------------------- 06. MATRIX EXPLORER -------------------- */
async function loadMatrixExplorer() {
  const hist = await apiGet("/api/experiments?page_size=25");
  const expSel = document.getElementById("matrix-exp-select");
  const items = hist.experiments || [];
  expSel.innerHTML = items.map((e) => `<option value="${e.experiment_id}">${e.experiment_name}</option>`).join("");
  const inst = items.find((e) => e.experiment_id === "prototype_instrumented_run");
  if (inst) expSel.value = inst.experiment_id;

  const render = () => renderSelectedMatrix();
  expSel.onchange = render;
  document.getElementById("matrix-type-select").onchange = render;
  await renderSelectedMatrix();
}

async function renderSelectedMatrix() {
  const expId = document.getElementById("matrix-exp-select").value;
  const mType = document.getElementById("matrix-type-select").value;
  const plotEl = document.getElementById("matrix-plot");
  const metaBar = document.getElementById("matrix-meta-bar");

  if (!expId) {
    plotEl.innerHTML = `<div class="empty-state">No experiments available.</div>`;
    return;
  }

  try {
    if (mType === "confusion") {
      const cm = await apiGet("/api/experiments/confusion");
      metaBar.innerHTML = `
        <div class="kpi-card"><div class="kpi-label">Checkpoint</div><div class="kpi-value" style="font-size:1rem;">${cm.checkpoint}</div></div>
        <div class="kpi-card"><div class="kpi-label">Dimensions</div><div class="kpi-value" style="font-size:1rem;">${cm.matrix.length} × ${cm.matrix.length}</div></div>
        <div class="kpi-card"><div class="kpi-label">Test Accuracy</div><div class="kpi-value" style="font-size:1rem;">${(cm.accuracy * 100).toFixed(1)}%</div></div>`;
      Plotly.newPlot("matrix-plot", [{
        z: cm.matrix, x: cm.labels, y: cm.labels, type: "heatmap", colorscale: "Blues",
      }], plotThemeLayout({ title: `Confusion Matrix (${cm.model_name})`, yaxis: { autorange: "reversed" } }), { responsive: true });
      document.getElementById("matrix-png-dl").href = "/api/downloads/png/confusion_matrix.png";
      return;
    }

    const exp = await apiGet(`/api/experiments/${expId}/metrics`);
    const mat = exp.matrices && exp.matrices[mType];
    const meta = (exp.matrix_metadata && exp.matrix_metadata[mType]) || {};
    if (!mat) {
      metaBar.innerHTML = "";
      plotEl.innerHTML = `<div class="empty-state">Matrix '${mType}' was not recorded for this experiment (run with instrumentation enabled).</div>`;
      return;
    }
    metaBar.innerHTML = `
      <div class="kpi-card"><div class="kpi-label">Dimensions</div><div class="kpi-value" style="font-size:1rem;">${mat.length} × ${mat[0].length}</div></div>
      <div class="kpi-card"><div class="kpi-label">Value Range</div><div class="kpi-value" style="font-size:1rem;">${meta.value_range ? meta.value_range.map((v) => v === null ? "N/A" : v.toFixed(3)).join(" to ") : "--"}</div></div>
      <div class="kpi-card"><div class="kpi-label">Undefined (NaN)</div><div class="kpi-value" style="font-size:1rem;">${meta.undefined_count ?? 0}</div></div>
      <div class="kpi-card"><div class="kpi-label">Normalization</div><div class="kpi-value" style="font-size:0.82rem;">${meta.normalization || "Standard"}</div></div>`;

    const labels = mat.length <= 8 ? mat.map((_, i) => `Client ${i + 1}`) : mat.map((_, i) => `d${i}`);
    Plotly.newPlot("matrix-plot", [{
      z: mat, x: labels, y: labels, type: "heatmap",
      colorscale: mType === "client_linear_cka" ? "Blues" : "RdBu",
      zmin: mType === "client_linear_cka" ? 0 : -1,
      zmax: 1,
    }], plotThemeLayout({ title: mType.replaceAll("_", " ").toUpperCase(), yaxis: { autorange: "reversed" } }), { responsive: true });

    document.getElementById("matrix-csv-dl").href = `/api/downloads/csv/${mType}_matrix.csv`;
    document.getElementById("matrix-png-dl").href = `/api/downloads/png/${mType === "feature_dimension_correlation" ? "feature_correlation_heatmap" : mType + "_matrix"}.png`;
  } catch (err) {
    plotEl.innerHTML = `<div class="empty-state">Error loading matrix: ${err.message}</div>`;
  }
}

/* -------------------- 07. PERFORMANCE COMPARISON -------------------- */
async function loadPerformanceComparison() {
  const res = await apiGet("/api/experiments?page_size=25");
  const rows = res.experiments || [];
  if (!rows.length) {
    document.getElementById("compare-plot").innerHTML = `<div class="empty-state">No experiments available to compare.</div>`;
    document.getElementById("compare-table").innerHTML = "";
    return;
  }
  Plotly.newPlot("compare-plot", [
    { x: rows.map((r) => r.experiment_name), y: rows.map((r) => r.final_accuracy * 100), name: "Test Accuracy (%)", type: "bar", marker: { color: "#356AE6" } },
    { x: rows.map((r) => r.experiment_name), y: rows.map((r) => (r.macro_f1 || 0) * 100), name: "Macro F1 (%)", type: "bar", marker: { color: "#159D9A" } },
  ], plotThemeLayout({ barmode: "group", yaxis: { title: "Score (%)", range: [0, 105] } }), { responsive: true });

  document.getElementById("compare-table").innerHTML = `
    <table class="sci-table">
      <thead><tr><th>Experiment</th><th>Algorithm</th><th>Model</th><th>Partition</th><th>Domain Shift</th><th>Acc (%)</th><th>Macro F1</th><th>Comm (MB)</th><th>Time (s)</th></tr></thead>
      <tbody>${rows.map((r) => `
        <tr>
          <td class="mono">${r.experiment_name}</td><td>${r.algorithm}</td><td>${r.model_name}</td>
          <td>${r.partition}</td><td>${r.use_domain_shift ? "Yes" : "No"}</td>
          <td><strong>${(r.final_accuracy * 100).toFixed(1)}%</strong></td>
          <td>${((r.macro_f1 || 0) * 100).toFixed(1)}%</td>
          <td>${r.total_comm_mb}</td><td>${r.total_time_sec}</td>
        </tr>`).join("")}
      </tbody>
    </table>`;
}

/* -------------------- 08. EXPERIMENT HISTORY -------------------- */
async function loadHistory() {
  const search = encodeURIComponent(document.getElementById("hist-search").value.trim());
  const sort = document.getElementById("hist-sort").value;
  const res = await apiGet(`/api/experiments?search=${search}&sort_by=${sort}&page_size=50`);
  const rows = res.experiments || [];
  document.getElementById("hist-table").innerHTML = rows.length ? `
    <table class="sci-table">
      <thead><tr><th>Name</th><th>Algo / Model</th><th>Seed</th><th>Acc</th><th>Comm (MB)</th><th>Actions</th></tr></thead>
      <tbody>${rows.map((r) => `
        <tr>
          <td class="mono">${r.experiment_name}</td>
          <td>${r.algorithm} / ${r.model_name}</td>
          <td>${r.seed}</td>
          <td><strong>${(r.final_accuracy * 100).toFixed(1)}%</strong></td>
          <td>${r.total_comm_mb}</td>
          <td style="display:flex; gap:6px; flex-wrap:wrap;">
            <a class="btn btn-sm" href="/api/downloads/json/${r.filename}" download>JSON</a>
            <button class="btn btn-sm" type="button" onclick="reproduceExp('${r.experiment_id}')">Reproduce</button>
            <button class="btn btn-sm btn-danger" type="button" onclick="deleteExp('${r.experiment_id}')">Delete</button>
          </td>
        </tr>`).join("")}
      </tbody>
    </table>` : `<div class="empty-state">No matching experiments found.</div>`;
}

window.reproduceExp = async (expId) => {
  try {
    await apiSend(`/api/experiments/${expId}/reproduce`, "POST");
    showToast(`Reproducing ${expId}...`);
    switchPage("p05");
    startPolling();
  } catch (err) {
    showToast(err.message, true);
  }
};

window.deleteExp = async (expId) => {
  if (!window.confirm(`Delete experiment '${expId}'? This removes its JSON record and logs.`)) return;
  try {
    await apiSend(`/api/experiments/${expId}`, "DELETE", { confirm: true });
    showToast(`Deleted ${expId}.`);
    loadHistory();
  } catch (err) {
    showToast(err.message, true);
  }
};

/* -------------------- 09. REPORTS & FIGURES -------------------- */
async function loadReportsAndFigures() {
  const [hist, dl] = await Promise.all([apiGet("/api/experiments?page_size=25"), apiGet("/api/downloads/list")]);
  const sel = document.getElementById("report-exp-select");
  sel.innerHTML = (hist.experiments || []).map((e) => `<option value="${e.experiment_id}">${e.experiment_name}</option>`).join("");
  sel.onchange = () => loadReportMarkdown(sel.value);
  if (hist.experiments && hist.experiments.length) await loadReportMarkdown(hist.experiments[0].experiment_id);

  document.getElementById("downloads-list").innerHTML = `
    <div><strong>PNG (300 DPI):</strong> ${(dl.png || []).map((f) => `<a href="/api/downloads/png/${f}" download>${f}</a>`).join(", ") || "None"}</div><br/>
    <div><strong>SVG (Vector):</strong> ${(dl.svg || []).map((f) => `<a href="/api/downloads/svg/${f}" download>${f}</a>`).join(", ") || "None"}</div><br/>
    <div><strong>CSV Exports:</strong> ${(dl.csv || []).map((f) => `<a href="/api/downloads/csv/${f}" download>${f}</a>`).join(", ") || "None"}</div><br/>
    <div><strong>Checkpoints:</strong> ${(dl.checkpoints || []).map((f) => `<a href="/api/downloads/checkpoint/${f}" download>${f}</a>`).join(", ") || "None"}</div>
  `;

  const gallery = document.getElementById("figures-gallery");
  gallery.innerHTML = (dl.png && dl.png.length)
    ? dl.png.slice(0, 12).map((f) => `
      <div class="sci-card">
        <div class="card-sub mono" style="margin-bottom:8px;">${f}</div>
        <img src="/figures/${f}" alt="${f}" style="width:100%; border-radius:6px; border:1px solid var(--border);" loading="lazy" />
      </div>`).join("")
    : `<div class="empty-state">No generated PNG figures found.</div>`;
}

async function loadReportMarkdown(expId) {
  const rep = await apiGet(`/api/experiments/${expId}/report`);
  document.getElementById("report-markdown").textContent = rep.markdown;
}

/* -------------------- 10. BENGALI LEARNING CENTER -------------------- */
function renderBengaliCenter() {
  const topics = [
    {
      title: "১. ফেডারেটেড লার্নিং (Federated Learning) ও FedAvg",
      body: "প্রতিটি ক্লায়েন্ট নিজের ব্যক্তিগত ডেটা (D_k) সার্ভারে না পাঠিয়েই লোকালে মডেল ট্রেনিং করে এবং শুধুমাত্র মডেলের ওয়েট পাঠায়। সার্ভার স্যাম্পল সংখ্যার অনুপাতে গড় করে।",
      tex: String.raw`w^{(t+1)} = \sum_{k=1}^{K} \frac{n_k}{N} w_k^{(t+1)}`,
      dims: "Tensor: x (B, 3, 32, 32) -> features (B, D) -> logits (B, C)",
      code: "agg_param = sum((n_k / total_n) * w_k for n_k, w_k in clients)",
    },
    {
      title: "২. Non-IID ডেটা ও Domain Shift",
      body: "Dirichlet(alpha) ডিস্ট্রিবিউশনে ক্লায়েন্টদের ক্লাস-সংখ্যা অসম হয় (Label Skew)। আর Domain Shift-এ ক্লায়েন্টদের ইনপুটের রঙ/কনট্রাস্ট বা চ্যানেল বিন্যাস ভিন্ন হয়, যা FedAvg-এর পারফরম্যান্স কমিয়ে দেয় (আমাদের পরীক্ষায় 7.5%)।",
      tex: String.raw`p_k \sim \text{Dirichlet}(\alpha), \quad \tilde{x}_k = c_k \cdot \text{Perm}_k(x) + b_k`,
      dims: "Dirichlet proportions: (K,) | Shifted batch: (B, C, H, W)",
      code: "img = img.index_select(0, perm) * contrast + bias",
    },
    {
      title: "৩. FCCL ও FCCL+ (CVPR 2022 / TPAMI 2024)",
      body: "ভিন্ন মডেলের (Heterogeneous) ক্লায়েন্টরা Public Unlabeled Data-তে লজিট (Logits) শেয়ার করে এবং Cross-Correlation Matrix (C x C) ও Instance Similarity (B x (B-1)) ব্যবহার করে একে অপরের থেকে শেখে।",
      tex: String.raw`\mathcal{L}_{Col} = \sum_u (1 - M_{uu})^2 + \lambda \sum_{u \neq v} (1 + M_{uv})^2`,
      dims: "Public logits Z: (B, C) | FCCM matrix M: (C, C) | FISL sim: (B, B-1)",
      code: "M = cross_correlation_matrix(z_local, z_global_mean)",
    },
    {
      title: "৪. FedHARM ও FedFoA (ECCV 2024 / TNNLS 2025)",
      body: "FedHARM প্রতিটি ব্লক থেকে Top-k গ্রেডিয়েন্ট স্যালিয়েন্সি (1920-D) বের করে। আর FedFoA কোনো Public Data ছাড়াই QR ডিকম্পোজিশন (Z = QR) ও SVD-এর মাধ্যমে অর্থোগোনাল বেসিস Q* ক্যালিব্রেট করে।",
      tex: String.raw`Z = Q R, \quad Q^* = V U^\top \text{ where } U \Sigma V^\top = \text{SVD}(\hat{R} Z^\top)`,
      dims: "FedHARM descriptor: (B, 1920) | FedFoA Z: (D, B), Q: (D, r), R: (r, B)",
      code: "Q_star = optimal_orthogonal_basis_svd(Z_local, R_global)",
    },
    {
      title: "৫. MAPSeg (CVPR 2024 — 3D Medical Segmentation)",
      body: "৩ডি মেডিকেল ভলিউম (CT/MRI) সেগমেন্টেশনের জন্য 3D Multi-Scale MAE মাস্কিং (70%), EMA টিচার দিয়ে Masked Pseudo-Labeling (MPL) এবং Global-Local Collaboration (GLC) ব্যবহার করে।",
      tex: String.raw`\mathcal{L} = \mathcal{L}_{FSS} + \mathcal{L}_{MPL} + \mathcal{L}_{GLC}`,
      dims: "3D Volume: (B, 1, D, H, W) -> Seg Logits: (B, C, D, H, W)",
      code: "loss = hybrid_ce_dice_loss(logits, target) + glc_cosine_loss(f_l, f_g)",
    },
  ];

  const container = document.getElementById("bengali-topics");
  container.innerHTML = topics.map((t) => `
    <article class="sci-card">
      <div class="card-title" style="margin-bottom:8px;">${t.title}</div>
      <p style="font-size:0.86rem; margin-bottom:10px;">${t.body}</p>
      <div data-tex="${t.tex.replace(/"/g, "&quot;")}" style="padding:8px; background:var(--surface-alt); border-radius:6px; margin-bottom:8px; overflow-x:auto;"></div>
      <div class="mono" style="font-size:0.76rem; color:var(--text-muted); margin-bottom:6px;">${t.dims}</div>
      <pre class="log-box" style="padding:8px;">${t.code}</pre>
    </article>
  `).join("");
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
    const cur = document.documentElement.getAttribute("data-theme") || "light";
    applyTheme(cur === "dark" ? "light" : "dark");
  });

  document.getElementById("sidebar-toggle").addEventListener("click", () => {
    document.getElementById("sidebar").classList.toggle("collapsed");
  });

  document.getElementById("mobile-menu-btn").addEventListener("click", () => {
    document.getElementById("sidebar").classList.toggle("open");
  });

  document.querySelectorAll("#main-nav .nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchPage(btn.dataset.page));
  });

  document.getElementById("btn-refresh-overview").addEventListener("click", loadOverview);
  document.getElementById("hist-refresh").addEventListener("click", loadHistory);
  document.getElementById("hist-search").addEventListener("input", loadHistory);
  document.getElementById("hist-sort").addEventListener("change", loadHistory);

  try {
    const [health, comp] = await Promise.all([apiGet("/api/health"), apiGet("/api/system/compute")]);
    document.getElementById("api-health-txt").textContent = health.status === "ok" ? "API & SQLite Online" : "API Degraded";
    document.getElementById("top-compute-pill").textContent = `Device: ${comp.selected_device.toUpperCase()} (${comp.cpu_cores} cores)`;
  } catch (err) {
    document.getElementById("api-health-txt").textContent = "API Offline";
  }

  loadOverview();
});
