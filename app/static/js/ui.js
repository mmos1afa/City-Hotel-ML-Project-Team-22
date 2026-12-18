import { setReadingState } from "./scene.js";

const modal = document.getElementById("dossier-modal");
const badge = document.getElementById("dossier-badge");
const titleEl = document.getElementById("dossier-title");
const subtitleEl = document.getElementById("dossier-subtitle");
const tabsEl = document.getElementById("dossier-tabs");
const bodyEl = document.getElementById("dossier-body");
const closeBtn = document.getElementById("close-dossier-btn");
const openDatasetBtn = document.getElementById("open-dataset-btn");

const ACCENTS = {
  classification: "#8f2d2d",
  regression: "#1f4e78",
  clustering: "#1f6b5c",
  dataset: "#5c4632",
};

let currentTask = null;
let currentPage = "predict";
let cachedSummary = null;
let lastResult = null;

function esc(val) {
  return String(val ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function renderTable(rows) {
  if (!rows || rows.length === 0) {
    return `<p><em>No table records available yet.</em></p>`;
  }
  const cols = Object.keys(rows[0]);
  const head = cols.map((c) => `<th>${esc(c)}</th>`).join("");
  const body = rows
    .map((r) => `<tr>${cols.map((c) => `<td>${esc(typeof r[c] === "number" ? Number(r[c].toFixed(4)) : r[c])}</td>`).join("")}</tr>`)
    .join("");
  return `<div style="overflow-x:auto"><table class="data-table"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
}

function setActiveTab(page) {
  currentPage = page;
  for (const btn of tabsEl.querySelectorAll(".tab-btn")) {
    btn.classList.toggle("active", btn.dataset.page === page);
  }
  renderPage();
}

async function openDossier(id) {
  currentTask = id;
  lastResult = null;
  badge.style.background = ACCENTS[id] || "#333";

  if (id === "dataset") {
    badge.textContent = "SHARED REGISTRY";
    titleEl.textContent = "H2 City Hotel Dataset & EDA";
    subtitleEl.textContent = "79,330 source bookings • 31 variables";
    tabsEl.classList.add("hidden");
    modal.classList.remove("hidden");
    bodyEl.innerHTML = "<p>Loading dataset overview...</p>";
    const data = await fetch("/api/dataset").then((r) => r.json());
    cachedSummary = data;
    renderDatasetView(data);
    return;
  }

  tabsEl.classList.remove("hidden");
  badge.textContent = id.toUpperCase();
  titleEl.textContent = "Loading...";
  subtitleEl.textContent = "";
  modal.classList.remove("hidden");
  bodyEl.innerHTML = "<p>Loading dossier...</p>";

  cachedSummary = await fetch(`/api/task/${id}`).then((r) => r.json());
  titleEl.textContent = cachedSummary.title;
  subtitleEl.textContent = `${cachedSummary.target} • ${cachedSummary.prediction_point}`;
  setActiveTab("predict");
}

function closeDossier() {
  modal.classList.add("hidden");
  currentTask = null;
  setReadingState(null);
}

function renderDatasetView(data) {
  const segs = data.top_segments
    ? Object.entries(data.top_segments).map(([k, v]) => ({ MarketSegment: k, Bookings: v }))
    : [];

  bodyEl.innerHTML = `
    <div class="kpi-grid">
      <div class="kpi-box"><div class="kpi-label">Active File</div><div class="kpi-val">${esc(data.active_dataset || "H2.csv")}</div></div>
      <div class="kpi-box"><div class="kpi-label">Active Rows</div><div class="kpi-val">${(data.active_rows ?? data.raw_rows).toLocaleString()}</div></div>
      <div class="kpi-box"><div class="kpi-label">Cancel Rate</div><div class="kpi-val">${data.cancellation_rate_pct ?? "—"}%</div></div>
      <div class="kpi-box"><div class="kpi-label">Mean / Median ADR</div><div class="kpi-val">€${data.adr_mean ?? "—"} / €${data.adr_median ?? "—"}</div></div>
    </div>
    <div class="paper-card">
      <h3>Dataset Versions</h3>
      ${renderTable(data.datasets)}
    </div>
    <div class="paper-card" style="margin-top:14px">
      <h3>Top Market Segments (${esc(data.active_dataset || "H2")})</h3>
      ${renderTable(segs)}
    </div>
  `;
}

function renderPredictPage() {
  const actionLabel =
    currentTask === "regression" ? "Predict ADR" :
    currentTask === "classification" ? "Predict Cancellation" :
    "Assign Cluster";

  bodyEl.innerHTML = `
    <div class="split-grid">
      <form id="single-predict-form" class="paper-card">
        <h3>Option A — Single Booking Entry</h3>
        <div class="form-grid">
          <div class="field"><label>LeadTime (days)</label><input name="LeadTime" type="number" value="45" min="0" /></div>
          <div class="field"><label>ArrivalDateMonth</label>
            <select name="ArrivalDateMonth">
              ${["January","February","March","April","May","June","July","August","September","October","November","December"]
                .map((m) => `<option ${m === "July" ? "selected" : ""}>${m}</option>`).join("")}
            </select>
          </div>
          <div class="field"><label>Weekend Nights</label><input name="StaysInWeekendNights" type="number" value="1" min="0" /></div>
          <div class="field"><label>Week Nights</label><input name="StaysInWeekNights" type="number" value="2" min="0" /></div>
          <div class="field"><label>Adults</label><input name="Adults" type="number" value="2" min="0" /></div>
          <div class="field"><label>Children</label><input name="Children" type="number" value="0" min="0" /></div>
          <div class="field"><label>Babies</label><input name="Babies" type="number" value="0" min="0" /></div>
          <div class="field"><label>Meal</label>
            <select name="Meal"><option>BB</option><option>HB</option><option>FB</option><option>SC</option></select>
          </div>
          <div class="field"><label>ReservedRoomType</label>
            <select name="ReservedRoomType"><option>A</option><option>B</option><option>D</option><option>E</option><option>F</option><option>G</option></select>
          </div>
          <div class="field"><label>MarketSegment</label>
            <select name="MarketSegment"><option>Online TA</option><option>Offline TA/TO</option><option>Groups</option><option>Direct</option><option>Corporate</option></select>
          </div>
          <div class="field"><label>DistributionChannel</label>
            <select name="DistributionChannel"><option>TA/TO</option><option>Direct</option><option>Corporate</option></select>
          </div>
          <div class="field"><label>CustomerType</label>
            <select name="CustomerType"><option>Transient</option><option>Transient-Party</option><option>Contract</option><option>Group</option></select>
          </div>
          <div class="field"><label>IsRepeatedGuest</label>
            <select name="IsRepeatedGuest"><option value="0">0 (No)</option><option value="1">1 (Yes)</option></select>
          </div>
          <div class="field"><label>Prev. Cancellations</label><input name="PreviousCancellations" type="number" value="0" min="0" /></div>
          <div class="field"><label>Prev. Non-Canceled</label><input name="PreviousBookingsNotCanceled" type="number" value="0" min="0" /></div>
        </div>
        <button type="submit" class="action-btn">${actionLabel} &rarr; Next Page</button>
      </form>

      <div class="paper-card">
        <h3>Option B — Upload CSV Batch</h3>
        <div class="csv-drop">
          <p style="margin-top:0;font-size:13px;color:#5d564c">
            Upload a CSV with H2 booking columns to run batch inference across all rows.
          </p>
          <input id="csv-file-input" type="file" accept=".csv" />
          <br />
          <button id="upload-csv-btn" type="button" class="action-btn">Upload &amp; View Results &rarr;</button>
        </div>
        <p style="font-size:12px;color:#5d564c;margin-top:12px">
          Current inference mode: <span class="mode-pill">${esc(cachedSummary?.mode || "mock")}</span>
        </p>
      </div>
    </div>
  `;

  document.getElementById("single-predict-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fd = new FormData(e.target);
    const payload = {};
    for (const [k, v] of fd.entries()) {
      payload[k] = ["LeadTime","StaysInWeekendNights","StaysInWeekNights","Adults","Children","Babies","IsRepeatedGuest","PreviousCancellations","PreviousBookingsNotCanceled"].includes(k)
        ? Number(v) : v;
    }
    const res = await fetch(`/api/predict/${currentTask}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }).then((r) => r.json());
    lastResult = { type: "single", data: res };
    setActiveTab("results");
  });

  document.getElementById("upload-csv-btn").addEventListener("click", async () => {
    const input = document.getElementById("csv-file-input");
    if (!input.files.length) return alert("Please select a CSV file first.");
    const fd = new FormData();
    fd.append("file", input.files[0]);
    const res = await fetch(`/api/predict/${currentTask}/csv`, { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) return alert(data.detail || "CSV upload failed.");
    lastResult = { type: "csv", data };
    setActiveTab("results");
  });
}

function renderResultsPage() {
  if (!lastResult) {
    bodyEl.innerHTML = `<div class="paper-card"><p>No prediction submitted yet. Go to <strong>1. Predict / Test</strong> to enter a booking or upload a CSV.</p></div>`;
    return;
  }
  const { type, data } = lastResult;
  if (type === "single") {
    const headline =
      currentTask === "regression" ? `€${data.prediction}` :
      currentTask === "classification" ? `${data.details.label_text ?? data.prediction} (${Math.round((data.details.cancellation_probability ?? 0) * 100)}%)` :
      `Cluster ${data.prediction} — ${data.details.segment_label ?? ""}`;

    bodyEl.innerHTML = `
      <div class="result-banner" style="border-left-color:${ACCENTS[currentTask]}">
        <span class="mode-pill">${esc(data.mode)}</span>
        <div class="result-value">${esc(headline)}</div>
        <div style="font-size:13px;color:#5d564c">${esc(data.details.note || "Computed using saved model pipeline.")}</div>
      </div>
      <div class="paper-card">
        <h3>Detailed Output</h3>
        ${renderTable([data.details])}
      </div>
    `;
    return;
  }

  bodyEl.innerHTML = `
    <div class="result-banner" style="border-left-color:${ACCENTS[currentTask]}">
      <span class="mode-pill">${esc(data.mode)}</span>
      <div class="result-value">${data.total_rows.toLocaleString()} Bookings Processed</div>
      <div style="font-size:13px;color:#5d564c">${esc(JSON.stringify(data.summary))}</div>
    </div>
    <div class="paper-card">
      <h3>Batch Preview (first 25 rows)</h3>
      ${renderTable(data.preview)}
    </div>
  `;
}

function renderComparisonPage() {
  const s = cachedSummary;
  bodyEl.innerHTML = `
    <div class="paper-card">
      <h3>Baseline &amp; Model Comparison</h3>
      ${renderTable(s.baseline_comparison)}
    </div>
    ${s.tuning_comparison?.length ? `
      <div class="paper-card" style="margin-top:14px">
        <h3>Hyperparameter Tuning Comparison</h3>
        ${renderTable(s.tuning_comparison)}
      </div>` : ""}
    ${s.dim_reduction_comparison?.length ? `
      <div class="paper-card" style="margin-top:14px">
        <h3>PCA &amp; LDA Representation Comparison</h3>
        ${renderTable(s.dim_reduction_comparison)}
      </div>` : ""}
  `;
}

function renderEvaluationPage() {
  const s = cachedSummary;
  const figs = (s.figures || []).map((f) => `
    <figure class="figure-card">
      <img src="${esc(f.url)}" alt="${esc(f.name)}" />
      <figcaption>${esc(f.name)}</figcaption>
    </figure>
  `).join("");

  bodyEl.innerHTML = `
    <div class="paper-card">
      <h3>Selected Model</h3>
      <p><strong>Model:</strong> ${esc(s.selected_model?.name)}</p>
      <p><strong>Selection Criterion:</strong> ${esc(s.selected_model?.criterion)}</p>
      <p><strong>Status:</strong> ${esc(s.selected_model?.status)}</p>
    </div>
    <div class="figures-grid">${figs || "<p><em>No figures generated for this task yet.</em></p>"}</div>
  `;
}

function renderArtifactsPage() {
  const s = cachedSummary;
  bodyEl.innerHTML = `
    <div class="paper-card">
      <h3>Saved Inference Artifacts (<code>artifacts/${esc(currentTask)}/</code>)</h3>
      <p><strong>Artifact Loaded:</strong> ${s.artifact_loaded ? "Yes" : "No (using mock fallback)"}</p>
      <p><strong>Files:</strong> ${s.artifact_files?.length ? esc(s.artifact_files.join(", ")) : "None"}</p>
      <button id="reload-artifact-btn" class="action-btn">Reload Saved Artifacts</button>
    </div>
  `;
  document.getElementById("reload-artifact-btn").addEventListener("click", async () => {
    const res = await fetch(`/api/artifacts/${currentTask}/reload`, { method: "POST" }).then((r) => r.json());
    cachedSummary = { ...cachedSummary, ...res };
    renderArtifactsPage();
  });
}

function renderPage() {
  if (!cachedSummary) return;
  if (currentPage === "predict") renderPredictPage();
  else if (currentPage === "results") renderResultsPage();
  else if (currentPage === "comparison") renderComparisonPage();
  else if (currentPage === "evaluation") renderEvaluationPage();
  else if (currentPage === "artifacts") renderArtifactsPage();
}

window.addEventListener("open-dossier", (e) => openDossier(e.detail.id));
openDatasetBtn.addEventListener("click", () => {
  setReadingState("dataset");
  openDossier("dataset");
});
closeBtn.addEventListener("click", closeDossier);
modal.addEventListener("click", (e) => {
  if (e.target === modal) closeDossier();
});
for (const btn of tabsEl.querySelectorAll(".tab-btn")) {
  btn.addEventListener("click", () => setActiveTab(btn.dataset.page));
}
