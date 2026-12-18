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
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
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

// The backend's frozen feature list determines which inputs classification needs.
const CLASSIFICATION_INPUTS = {
  LeadTime: { label: "Lead time (days)", type: "number", value: 45, min: 0, max: 800 },
  ArrivalDateMonth: { label: "Arrival month", options: ["January","February","March","April","May","June","July","August","September","October","November","December"], value: "July" },
  Adults: { label: "Adults", type: "number", value: 2, min: 0, max: 20 },
  Children: { label: "Children", type: "number", value: 0, min: 0, max: 10 },
  Babies: { label: "Babies", type: "number", value: 0, min: 0, max: 10 },
  StaysInWeekendNights: { label: "Weekend nights", type: "number", value: 1, min: 0, max: 30 },
  StaysInWeekNights: { label: "Week nights", type: "number", value: 2, min: 0, max: 60 },
  Meal: { label: "Meal plan", options: ["BB","HB","FB","SC","Unknown"], value: "BB" },
  ReservedRoomType: { label: "Reserved room type", options: ["A","B","C","D","E","F","G","Unknown"], value: "A" },
  MarketSegment: { label: "Market segment", options: ["Online TA","Offline TA/TO","Groups","Direct","Corporate","Complementary","Aviation","Undefined","Unknown"], value: "Online TA" },
  DistributionChannel: { label: "Distribution channel", options: ["TA/TO","Direct","Corporate","GDS","Undefined","Unknown"], value: "TA/TO" },
  CustomerType: { label: "Customer type", options: ["Transient","Transient-Party","Contract","Group","Unknown"], value: "Transient" },
  IsRepeatedGuest: { label: "Repeated guest (0 = no, 1 = yes)", type: "number", value: 0, min: 0, max: 1 },
  PreviousCancellations: { label: "Previous cancellations", type: "number", value: 0, min: 0, max: 50 },
  PreviousBookingsNotCanceled: { label: "Previous non-canceled bookings", type: "number", value: 0, min: 0, max: 100 },
  TotalOfSpecialRequests: { label: "Total special requests", type: "number", min: 0, max: 5 },
  Agent: { label: "Agent ID", placeholder: "e.g. 9 or Unknown" },
  Company: { label: "Company ID", placeholder: "e.g. 40 or Unknown" },
  Country: { label: "Country (H2 three-letter code)", placeholder: "e.g. EGY or Unknown" },
  DepositType: { label: "Deposit type", options: ["No Deposit","Non Refund","Refundable"], value: "No Deposit" },
  ArrivalDateYear: { label: "Arrival year", type: "number", min: 1900, max: 2100, placeholder: "e.g. 2017" },
  ArrivalDateWeekNumber: { label: "Arrival week number (1–53)", type: "number", min: 1, max: 53 },
  ArrivalDateDayOfMonth: { label: "Arrival day of month", type: "number", min: 1, max: 31 },
};

function classificationFields(fields) {
  return fields.map((name) => {
    const f = CLASSIFICATION_INPUTS[name];
    if (!f) throw new Error("Unsupported input in frozen configuration: " + name);
    if (f.options) {
      return `<div class="field"><label>${esc(f.label)}</label><select name="${esc(name)}" required>
        ${f.options.map((v) => `<option value="${esc(v)}" ${v === f.value ? "selected" : ""}>${esc(v)}</option>`).join("")}
      </select></div>`;
    }
    return `<div class="field"><label>${esc(f.label)}</label><input name="${esc(name)}" type="${f.type || "text"}"
      value="${esc(f.value ?? "")}" placeholder="${esc(f.placeholder || "")}"
      ${f.type === "number" ? `min="${f.min}" max="${f.max}" step="1"` : ""} required /></div>`;
  }).join("");
}

async function readResponse(res) {
  const data = await res.json().catch(() => null);
  if (!res.ok) {
    const detail = data?.detail;
    throw new Error(typeof detail === "string" ? detail : detail ? JSON.stringify(detail) : `Request failed (HTTP ${res.status}). Check the server terminal.`);
  }
  if (!data) throw new Error("The server did not return a JSON response.");
  return data;
}

function renderPredictPage() {
  const isClassification = currentTask === "classification";
  if (isClassification && (!cachedSummary?.artifact_loaded || !cachedSummary.required_inputs?.length)) {
    bodyEl.innerHTML = `<div class="paper-card"><h3>Classification model unavailable</h3>
      <p>${esc(cachedSummary?.artifact_error || "Complete final evaluation and reload the saved artifacts.")}</p>
      <button id="open-artifacts-btn" type="button" class="action-btn">View saved artifacts</button></div>`;
    document.getElementById("open-artifacts-btn").addEventListener("click", () => setActiveTab("artifacts"));
    return;
  }
  const actionLabel =
    currentTask === "regression" ? "Predict ADR" :
    currentTask === "classification" ? "Predict Cancellation" :
    "Assign Cluster";

  bodyEl.innerHTML = `
    <div class="split-grid">
      <form id="single-predict-form" class="paper-card">
        <h3>Option A — Single Booking Entry</h3>
        ${isClassification ? `<p>Model: <strong>${esc(cachedSummary.selected_model?.name)}</strong> · Threshold 0.50</p>` : ""}
        <div class="form-grid">
          ${isClassification ? classificationFields(cachedSummary.required_inputs) : `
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
            <select name="ReservedRoomType"><option>A</option><option>B</option>${currentTask === "classification" ? "<option>C</option>" : ""}<option>D</option><option>E</option><option>F</option><option>G</option></select>
          </div>
          <div class="field"><label>MarketSegment</label>
            <select name="MarketSegment"><option>Online TA</option><option>Offline TA/TO</option><option>Groups</option><option>Direct</option><option>Corporate</option>${currentTask === "classification" ? "<option>Complementary</option><option>Aviation</option><option>Undefined</option>" : ""}</select>
          </div>
          <div class="field"><label>DistributionChannel</label>
            <select name="DistributionChannel"><option>TA/TO</option><option>Direct</option><option>Corporate</option>${currentTask === "classification" ? "<option>GDS</option><option>Undefined</option>" : ""}</select>
          </div>
          <div class="field"><label>CustomerType</label>
            <select name="CustomerType"><option>Transient</option><option>Transient-Party</option><option>Contract</option><option>Group</option></select>
          </div>
          <div class="field"><label>IsRepeatedGuest</label>
            <select name="IsRepeatedGuest"><option value="0">0 (No)</option><option value="1">1 (Yes)</option></select>
          </div>
          <div class="field"><label>Prev. Cancellations</label><input name="PreviousCancellations" type="number" value="0" min="0" /></div>
          <div class="field"><label>Prev. Non-Canceled</label><input name="PreviousBookingsNotCanceled" type="number" value="0" min="0" /></div>
          `}
        </div>
        <button type="submit" class="action-btn">${actionLabel} &rarr; Next Page</button>
      </form>

      <div class="paper-card">
        <h3>Option B — Upload CSV Batch</h3>
        <div class="csv-drop">
          <p style="margin-top:0;font-size:13px;color:#5d564c">
            Upload a CSV with H2 booking columns to run batch inference across all rows.
            ${isClassification ? `<br>Required raw inputs: ${esc(cachedSummary.required_inputs.join(", "))}. Engineered totals may be supplied directly.` : ""}
          </p>
          <input id="csv-file-input" type="file" accept=".csv" />
          <br />
          <button id="upload-csv-btn" type="button" class="action-btn">Upload &amp; View Results &rarr;</button>
        </div>
        <p style="font-size:12px;color:#5d564c;margin-top:12px">
          Current inference mode: <span class="mode-pill">${esc(cachedSummary?.mode || (currentTask === "classification" ? "unavailable" : "mock"))}</span>
        </p>
      </div>
    </div>
  `;

  document.getElementById("single-predict-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fd = new FormData(e.target);
    const payload = {};
    for (const [k, v] of fd.entries()) {
      payload[k] = ["LeadTime","StaysInWeekendNights","StaysInWeekNights","Adults","Children","Babies","IsRepeatedGuest","PreviousCancellations","PreviousBookingsNotCanceled","TotalOfSpecialRequests","ArrivalDateYear","ArrivalDateWeekNumber","ArrivalDateDayOfMonth"].includes(k)
        ? Number(v) : v;
    }
    try {
      const res = await fetch(`/api/predict/${currentTask}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
      const data = await readResponse(res);
      lastResult = { type: "single", data };
      setActiveTab("results");
    } catch (error) { alert(error.message); }
  });

  document.getElementById("upload-csv-btn").addEventListener("click", async () => {
    const input = document.getElementById("csv-file-input");
    if (!input.files.length) return alert("Please select a CSV file first.");
    const fd = new FormData();
    fd.append("file", input.files[0]);
    try {
      const res = await fetch(`/api/predict/${currentTask}/csv`, { method: "POST", body: fd });
      const data = await readResponse(res);
      lastResult = { type: "csv", data };
      setActiveTab("results");
    } catch (error) { alert(error.message); }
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
      currentTask === "classification" ? `${data.details.label_text ?? data.prediction} (${Math.round((data.details.cancellation_probability ?? 0) * 100)}% cancellation score)` :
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

function renderClassificationComparison(s) {
  const columns = (rows, keys) => (rows || []).map(row =>
    Object.fromEntries(keys.filter(key => key in row).map(key => [key, row[key]])));
  const card = (title, rows, note = "") => rows?.length
    ? `<div class="paper-card" style="margin-top:14px"><h3>${esc(title)}</h3>${note ? `<p>${esc(note)}</p>` : ""}${renderTable(rows)}</div>`
    : "";
  const measures = ["model", "n_features", "accuracy", "precision", "recall", "f1", "average_precision"];
  bodyEl.innerHTML = card("Nested feature-selection comparison (development only)",
    columns(s.baseline_comparison, ["model", "final_n_features", "mean_outer_n_features", "accuracy", "f1", "validation_roc_auc", "cv_overfitting_gap", "selected_pattern_overlap_fraction"]),
    "Initial grouped folds use all candidates; reduced-feature patterns can overlap at this stage.")
    + card("Selected feature sets", s.feature_comparison)
    + card("Optuna tuning — model-specific grouped development CV",
      columns(s.tuning_comparison, [...measures, "train_roc_auc", "validation_roc_auc", "cv_overfitting_gap", "selected_pattern_overlap_fraction"]),
      "The winning configuration maximizes validation ROC-AUC among trials with a mean train–validation gap ≤ 0.02. A gap above 0.01 is a warning. Threshold = 0.50.")
    + card("Final comparison — reused common holdout",
      columns(s.final_test_comparison, [...measures, "final_train_roc_auc", "final_test_roc_auc", "cv_overfitting_gap", "final_generalization_gap"]),
      "All predictions use threshold 0.50. The test split was used earlier in the project. CV gap = training − validation AUC; final gap = development training − holdout AUC.")
    + card("Reduced predictor-pattern overlap (holdout diagnostic)", s.predictor_pattern_overlap,
      "Identical all-candidate patterns are disjoint; selected-feature patterns can overlap across the common holdout.")
    + card("PCA & LDA representation comparison", s.dim_reduction_comparison);
  if (!bodyEl.innerHTML) bodyEl.innerHTML = "<div class='paper-card'><p>No classification results available yet.</p></div>";
}

function renderComparisonPage() {
  const s = cachedSummary;
  if (currentTask === "classification") return renderClassificationComparison(s);
  bodyEl.innerHTML = `
    <div class="paper-card">
      <h3>Baseline &amp; Model Comparison</h3>
      ${renderTable(s.baseline_comparison)}
    </div>
    ${s.tuning_comparison?.length ? `
      <div class="paper-card" style="margin-top:14px">
        <h3>Hyperparameter Tuning Comparison</h3>
        ${currentTask === "classification" ? "<p>overfitting_gap = mean fold training ROC-AUC − mean fold validation ROC-AUC.</p>" : ""}
        ${renderTable(s.tuning_comparison)}
      </div>` : ""}
    ${s.feature_comparison?.length ? `
      <div class="paper-card" style="margin-top:14px"><h3>Feature and Encoding Comparison (Development CV)</h3>${renderTable(s.feature_comparison)}</div>` : ""}
    ${s.retuning_comparison?.length ? `
      <div class="paper-card" style="margin-top:14px"><h3>Optuna Retuning (Development CV)</h3><p>overfitting_gap = mean fold training ROC-AUC − mean fold validation ROC-AUC.</p>${renderTable(s.retuning_comparison)}</div>` : ""}
    ${s.threshold_comparison?.length ? `
      <div class="paper-card" style="margin-top:14px"><h3>Development OOF (Fixed Threshold 0.50)</h3>${renderTable(s.threshold_comparison)}</div>` : ""}
    ${s.final_test_comparison?.length ? `
      <div class="paper-card" style="margin-top:14px"><h3>Final Held-out Test Comparison (Threshold 0.50)</h3><p><strong>CV overfitting gap:</strong> mean training ROC-AUC − mean validation ROC-AUC across the 5 development folds (primary warning).</p><p><strong>Final generalization gap:</strong> full development training ROC-AUC (train_roc_auc) − held-out test ROC-AUC (roc_auc). Both gaps use a warning limit of 0.01 (1 percentage point), not proof of overfitting.</p>${renderTable(s.final_test_comparison)}</div>` : ""}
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
      ${currentTask === "classification" && s.selected_model?.features?.length ? `<p><strong>Selected features (${s.selected_model.features.length}):</strong> ${esc(s.selected_model.features.join(", "))}</p>` : ""}
    </div>
    <div class="figures-grid">${figs || "<p><em>No figures generated for this task yet.</em></p>"}</div>
  `;
}

function renderArtifactsPage() {
  const s = cachedSummary;
  bodyEl.innerHTML = `
    <div class="paper-card">
      <h3>Saved Inference Artifacts (<code>${esc(s.artifact_directory || `artifacts/${currentTask}/`)}</code>)</h3>
      <p><strong>Artifact Loaded:</strong> ${s.artifact_loaded ? "Yes" : (currentTask === "classification" ? "No (prediction unavailable)" : "No (using mock fallback)")}</p>
      ${s.artifact_error ? `<p>${esc(s.artifact_error)}</p>` : ""}
      <p><strong>Files:</strong> ${s.artifact_files?.length ? esc(s.artifact_files.join(", ")) : "None"}</p>
      <button id="reload-artifact-btn" class="action-btn">Reload Saved Artifacts</button>
    </div>
  `;
  document.getElementById("reload-artifact-btn").addEventListener("click", async () => {
    const res = await fetch(`/api/artifacts/${currentTask}/reload`, { method: "POST" }).then((r) => r.json());
    cachedSummary = currentTask === "classification"
      ? await fetch(`/api/task/${currentTask}`).then(readResponse)
      : { ...cachedSummary, ...res };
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
