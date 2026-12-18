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
let selectedModel = "all"; // selector defaults to All models (union form)
let formValues = {}; // preserved when the form shrinks/grows

function esc(val) {
  return String(val ?? "")
    .replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;").replaceAll("'", "&#39;");
}

function renderTable(rows) {
  if (!rows || rows.length === 0) return `<p><em>No table records available yet.</em></p>`;
  const cols = Object.keys(rows[0]);
  const cell = (v) => {
    if (v === null || v === undefined) return "";
    if (typeof v === "number") return Number(v.toFixed(4));
    if (typeof v === "object") return JSON.stringify(v);
    return v;
  };
  const head = cols.map((c) => `<th>${esc(c)}</th>`).join("");
  const body = rows.map((r) =>
    `<tr>${cols.map((c) => `<td>${esc(cell(r[c]))}</td>`).join("")}</tr>`).join("");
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
  selectedModel = "all";
  formValues = {};
  badge.style.background = ACCENTS[id] || "#333";

  if (id === "credits") {
    badge.textContent = "CREDITS";
    titleEl.textContent = "Credits & Developers";
    subtitleEl.textContent = "Ring the bell, meet the team";
    tabsEl.classList.add("hidden");
    modal.classList.remove("hidden");
    renderCreditsPage("credits");
    return;
  }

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
  cachedSummary = await fetch(`/api/task/${id}`).then(readResponse);
  titleEl.textContent = cachedSummary.title;
  subtitleEl.textContent = `${cachedSummary.target} • ${cachedSummary.prediction_point}`;
  setActiveTab("predict");
}

function renderCreditsPage(page) {
  const tab = (id, label) => `<button type="button" class="action-btn" data-credits-page="${id}" ${page === id ? "disabled" : ""}>${label}</button>`;
  const content = page === "credits" ? `
    <div class="paper-card" style="text-align:center;padding:42px 24px">
      <h3 style="font-size:30px;margin-bottom:18px">Ta7eya lel Mondialy</h3>
      <p style="font-size:18px">Thanks to Eng. Ahmed Nezar for his guidance and support</p>
    </div>` : `
    <div class="paper-card" style="text-align:center;padding:36px 24px">
      <h3 style="font-size:28px;margin-bottom:24px">Developers</h3>
      <p style="font-size:20px;line-height:1.8">Carlos Bassem &nbsp;•&nbsp; Mohamed Kareem &nbsp;•&nbsp; Mostafa Atef</p>
      <p style="font-size:20px;line-height:1.8">Ahmed Saleh &nbsp;•&nbsp; Aly Badra &nbsp;•&nbsp; Kareem Elboghdady</p>
    </div>`;
  bodyEl.innerHTML = `
    <div style="display:flex;gap:10px;justify-content:center;margin-bottom:16px">
      ${tab("credits", "Credits")}${tab("developers", "Developers")}
    </div>${content}`;
  for (const btn of bodyEl.querySelectorAll("[data-credits-page]")) {
    btn.addEventListener("click", () => renderCreditsPage(btn.dataset.creditsPage));
  }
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
    <div class="paper-card"><h3>Dataset Versions</h3>${renderTable(data.datasets)}</div>
    <div class="paper-card" style="margin-top:14px">
      <h3>Top Market Segments (${esc(data.active_dataset || "H2")})</h3>${renderTable(segs)}
    </div>`;
}

// Raw input definitions. The backend registry decides which of these each
// model needs; engineered features arrive already expanded to components.
const INPUTS = {
  LeadTime: { label: "Lead time (days)", type: "number", value: 45, min: 0, max: 800 },
  ArrivalDate: { label: "Arrival date", type: "date", value: "2017-07-15" },
  ArrivalDateMonth: { label: "Arrival month", options: ["January","February","March","April","May","June","July","August","September","October","November","December"], value: "July" },
  ArrivalDateYear: { label: "Arrival year", type: "number", value: 2017, min: 1900, max: 2100 },
  ArrivalDateWeekNumber: { label: "Arrival week number (1–53)", type: "number", value: 28, min: 1, max: 53 },
  ArrivalDateDayOfMonth: { label: "Arrival day of month", type: "number", value: 15, min: 1, max: 31 },
  StaysInWeekendNights: { label: "Weekend nights", type: "number", value: 1, min: 0, max: 30 },
  StaysInWeekNights: { label: "Week nights", type: "number", value: 2, min: 0, max: 60 },
  Adults: { label: "Adults", type: "number", value: 2, min: 0, max: 20 },
  Children: { label: "Children", type: "number", value: 0, min: 0, max: 10 },
  Babies: { label: "Babies", type: "number", value: 0, min: 0, max: 10 },
  Meal: { label: "Meal plan", options: ["BB","HB","FB","SC","Unknown"], value: "BB" },
  ReservedRoomType: { label: "Reserved room type", options: ["A","B","C","D","E","F","G","H","L","P","Unknown"], value: "A" },
  MarketSegment: { label: "Market segment", options: ["Online TA","Offline TA/TO","Groups","Direct","Corporate","Complementary","Aviation","Undefined","Unknown"], value: "Online TA" },
  DistributionChannel: { label: "Distribution channel", options: ["TA/TO","Direct","Corporate","GDS","Undefined","Unknown"], value: "TA/TO" },
  CustomerType: { label: "Customer type", options: ["Transient","Transient-Party","Contract","Group","Unknown"], value: "Transient" },
  DepositType: { label: "Deposit type", options: ["No Deposit","Non Refund","Refundable"], value: "No Deposit" },
  IsRepeatedGuest: { label: "Repeated guest (0 = no, 1 = yes)", type: "number", value: 0, min: 0, max: 1 },
  PreviousCancellations: { label: "Previous cancellations", type: "number", value: 0, min: 0, max: 50 },
  PreviousBookingsNotCanceled: { label: "Previous non-canceled bookings", type: "number", value: 0, min: 0, max: 100 },
  TotalOfSpecialRequests: { label: "Total special requests", type: "number", value: 0, min: 0, max: 5 },
  RequiredCarParkingSpaces: { label: "Required car parking spaces", type: "number", value: 0, min: 0, max: 10 },
  BookingChanges: { label: "Booking changes", type: "number", value: 0, min: 0, max: 100 },
  DaysInWaitingList: { label: "Days in waiting list", type: "number", value: 0, min: 0, max: 1000 },
  Agent: { label: "Agent ID", value: "9", placeholder: "e.g. 9 or Unknown" },
  Company: { label: "Company ID", value: "Unknown", placeholder: "e.g. 40 or Unknown" },
  Country: { label: "Country (three-letter code)", value: "PRT", placeholder: "e.g. EGY or Unknown" },
  week: { label: "Arrival week Monday", type: "date", value: "2017-04-17" },
  active_90: { label: "Active bookings 90 days out", type: "number", value: 182, min: 0 },
  active_60: { label: "Active bookings 60 days out", type: "number", value: 267, min: 0 },
  active_30: { label: "Active bookings 30 days out", type: "number", value: 306, min: 0 },
  active_14: { label: "Active bookings 14 days out (optional)", type: "number", value: 307, min: 0, optional: true },
  target: { label: "Booking target (optional)", type: "number", value: "", min: 0, optional: true },
};

const NUMERIC_FIELDS = new Set(Object.entries(INPUTS)
  .filter(([, f]) => f.type === "number").map(([name]) => name));

function fieldHtml(name) {
  const f = INPUTS[name] || { label: name };
  const value = formValues[name] ?? f.value ?? "";
  if (f.options) {
    return `<div class="field"><label>${esc(f.label)}</label><select name="${esc(name)}" required>
      ${f.options.map((v) => `<option value="${esc(v)}" ${v === value ? "selected" : ""}>${esc(v)}</option>`).join("")}
    </select></div>`;
  }
  return `<div class="field"><label>${esc(f.label)}</label><input name="${esc(name)}"
    type="${f.type || "text"}" value="${esc(value)}" placeholder="${esc(f.placeholder || "")}"
    ${f.type === "number" ? `min="${f.min ?? 0}" ${f.max !== undefined ? `max="${f.max}"` : ""} step="1"` : ""}
    ${f.optional ? "" : "required"} /></div>`;
}

async function readResponse(res) {
  const data = await res.json().catch(() => null);
  if (!res.ok) {
    const detail = data?.detail;
    throw new Error(typeof detail === "string" ? detail
      : detail ? JSON.stringify(detail)
      : `Request failed (HTTP ${res.status}). Check the server terminal.`);
  }
  if (!data) throw new Error("The server did not return a JSON response.");
  return data;
}

function currentModels() {
  return cachedSummary?.models || [];
}

function selectedModelSpec() {
  return currentModels().find((m) => m.id === selectedModel) || null;
}

function activeFields() {
  if (selectedModel === "all") return cachedSummary.union_inputs || [];
  const spec = selectedModelSpec();
  if (!spec) return [];
  return [...spec.required_inputs, ...(spec.optional_inputs || [])];
}

function runAvailability() {
  const models = selectedModel === "all"
    ? currentModels().filter((m) => m.kind === "booking")
    : [selectedModelSpec()].filter(Boolean);
  const unavailable = models.filter((m) => !m.available);
  return { ok: models.length > 0 && unavailable.length === 0, unavailable };
}

function captureFormValues() {
  const form = document.getElementById("single-predict-form");
  if (!form) return;
  for (const [k, v] of new FormData(form).entries()) formValues[k] = v;
}

function csvHint() {
  if (selectedModel === "ward") {
    return "Ward weekly CSV columns: week, active_90, active_60, active_30 (optional active_14).";
  }
  const fields = activeFields().filter((f) => f !== "ArrivalDate");
  let hint = `CSV columns: ${fields.join(", ")}.`;
  if (currentTask === "regression") {
    hint += " Arrival timing can be ArrivalDate, or ArrivalDateYear/ArrivalDateMonth/ArrivalDateDayOfMonth, or DaysSinceDay0.";
  }
  if (currentTask === "classification") {
    hint += " Engineered totals (TotalGuests/TotalNights) may be supplied directly instead of components.";
  }
  return hint;
}

function renderPredictPage() {
  const models = currentModels();
  const spec = selectedModelSpec();
  const isWard = selectedModel === "ward";
  const availability = runAvailability();
  const fields = activeFields();
  const actionLabel = isWard ? "Forecast Week"
    : currentTask === "regression" ? "Predict ADR"
    : currentTask === "classification" ? "Predict Cancellation" : "Assign Cluster";
  const selectorOptions = [
    `<option value="all" ${selectedModel === "all" ? "selected" : ""}>All models</option>`,
    ...models.map((m) =>
      `<option value="${esc(m.id)}" ${selectedModel === m.id ? "selected" : ""}>${esc(m.label)}${m.available ? "" : " (unavailable)"}</option>`),
  ].join("");

  bodyEl.innerHTML = `
    <div class="split-grid">
      <form id="single-predict-form" class="paper-card">
        <h3>${isWard ? "Option A — Single Arrival Week (Ward)" : "Option A — Single Booking Entry"}</h3>
        <p>${selectedModel === "all"
          ? `Running all ${models.filter((m) => m.kind === "booking").length} models`
          : `Model: ${esc(spec?.label)}`}
        ${currentTask === "classification" ? " · Threshold 0.50" : ""}</p>
        ${availability.ok ? "" : `<p class="unavailable-note"><strong>Unavailable:</strong>
          ${esc(availability.unavailable.map((m) => `${m.label}: ${m.unavailable_reason}`).join("; "))}
          Reload from the Artifacts tab once they are in place.</p>`}
        <div class="form-grid">${fields.map(fieldHtml).join("")}</div>
        <button type="submit" class="action-btn" ${availability.ok ? "" : "disabled"}>${actionLabel} &rarr; Next Page</button>
      </form>

      <div class="paper-card">
        <h3>Option B — Upload CSV Batch</h3>
        <div class="csv-drop">
          <p style="margin-top:0;font-size:13px;color:#5d564c">${esc(csvHint())}</p>
          <input id="csv-file-input" type="file" accept=".csv" />
          <br />
          <button id="upload-csv-btn" type="button" class="action-btn" ${availability.ok ? "" : "disabled"}>Upload &amp; View Results &rarr;</button>
        </div>
        <div class="model-picker">
          <label for="model-selector"><strong>Model</strong></label>
          <select id="model-selector">${selectorOptions}</select>
          <div class="model-picker-actions">
            <button id="run-selected-btn" type="button" class="action-btn" ${availability.ok ? "" : "disabled"}>Run selected</button>
            <button id="run-all-btn" type="button" class="action-btn" ${selectedModel === "all" && availability.ok ? "" : "disabled"}
              title="${selectedModel === "all" ? "Run every booking model and compare" : "Select All models to enable Run All"}">Run All Models &amp; Compare</button>
          </div>
          <p style="font-size:12px;color:#5d564c">
            ${selectedModel === "all" ? "" : "Select All models to compare every model."}
            ${currentTask === "clustering" ? " Ward has its own weekly form." : ""}
          </p>
        </div>
        <p style="font-size:12px;color:#5d564c;margin-top:12px">
          Inference mode: <span class="mode-pill">${esc(cachedSummary?.mode || "unavailable")}</span>
        </p>
      </div>
    </div>`;

  document.getElementById("model-selector").addEventListener("change", (e) => {
    captureFormValues();
    selectedModel = e.target.value;
    renderPredictPage();
  });
  document.getElementById("run-selected-btn").addEventListener("click", () => {
    document.getElementById("single-predict-form").requestSubmit();
  });
  document.getElementById("run-all-btn").addEventListener("click", () => {
    if (selectedModel !== "all") return;
    document.getElementById("single-predict-form").requestSubmit();
  });

  document.getElementById("single-predict-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    captureFormValues();
    const payload = { model: selectedModel };
    for (const name of activeFields()) {
      const raw = formValues[name];
      if (raw === undefined || raw === "") continue;
      payload[name] = NUMERIC_FIELDS.has(name) ? Number(raw) : raw;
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
      const res = await fetch(
        `/api/predict/${currentTask}/csv?model=${encodeURIComponent(selectedModel)}`,
        { method: "POST", body: fd });
      const data = await readResponse(res);
      lastResult = { type: "csv", data };
      setActiveTab("results");
    } catch (error) { alert(error.message); }
  });
}

function detailRows(details) {
  return [Object.fromEntries(Object.entries(details || {}).map(([k, v]) =>
    [k, Array.isArray(v) ? v.join(" → ") : (v && typeof v === "object" ? JSON.stringify(v) : v)]))];
}

function renderResultsPage() {
  if (!lastResult) {
    bodyEl.innerHTML = `<div class="paper-card"><p>No prediction submitted yet. Go to <strong>1. Predict / Test</strong> to enter a booking or upload a CSV.</p></div>`;
    return;
  }
  const { type, data } = lastResult;
  if (type === "single") {
    const cards = (data.results || []).map((r) => `
      <div class="paper-card" style="margin-top:14px">
        <span class="mode-pill">${esc(r.group)}</span>
        <h3>${esc(r.label)}</h3>
        <div class="result-value">${esc(r.headline)}</div>
        ${renderTable(detailRows(r.details))}
      </div>`).join("");
    bodyEl.innerHTML = `
      <div class="result-banner" style="border-left-color:${ACCENTS[currentTask]}">
        <span class="mode-pill">${esc(data.mode)}</span>
        <div class="result-value">${data.results?.length > 1
          ? `${data.results.length} model predictions compared`
          : esc(data.results?.[0]?.headline ?? data.prediction)}</div>
      </div>${cards}`;
    return;
  }
  const summaryRows = (data.results || []).map((r) => ({
    model: r.label, group: r.group,
    ...Object.fromEntries(Object.entries(r.summary || {}).map(([k, v]) =>
      [k, v && typeof v === "object" ? JSON.stringify(v) : v])),
  }));
  bodyEl.innerHTML = `
    <div class="result-banner" style="border-left-color:${ACCENTS[currentTask]}">
      <span class="mode-pill">${esc(data.mode)}</span>
      <div class="result-value">${data.total_rows.toLocaleString()} Rows Processed</div>
      <div style="font-size:13px;color:#5d564c">Selection: ${esc(data.model)}</div>
    </div>
    <div class="paper-card"><h3>Per-model summary</h3>${renderTable(summaryRows)}</div>
    <div class="paper-card" style="margin-top:14px">
      <h3>Batch Preview (first 25 rows)</h3>${renderTable(data.preview)}
      <button id="download-predictions-btn" type="button" class="action-btn">Download all ${data.total_rows.toLocaleString()} predictions (CSV)</button>
    </div>`;
  document.getElementById("download-predictions-btn")?.addEventListener("click", () => {
    const blob = new Blob([data.download_csv], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = data.download_filename || "predictions.csv";
    link.click();
    URL.revokeObjectURL(url);
  });
}

function card(title, rows, note = "") {
  return rows?.length
    ? `<div class="paper-card" style="margin-top:14px"><h3>${esc(title)}</h3>${note ? `<p>${esc(note)}</p>` : ""}${renderTable(rows)}</div>`
    : "";
}

function columns(rows, keys) {
  return (rows || []).map((row) =>
    Object.fromEntries(keys.filter((k) => k in row).map((k) => [k, row[k]])));
}

function renderComparisonPage() {
  const s = cachedSummary;
  if (currentTask === "classification") {
    const measures = ["model", "n_features", "accuracy", "precision", "recall", "f1", "average_precision"];
    bodyEl.innerHTML =
      card("Ensemble (Best) — weighted soft voting, development OOF", s.ensemble_comparison,
        "CatBoost 0.5 + Random Forest 0.3 + MLP 0.2. Common grouped folds; threshold 0.50.")
      + card("Ensemble (Best) — reused test set", s.ensemble_test_comparison,
        "Same frozen weights and member artifacts; threshold 0.50.")
      + card("Baseline vs tuned — development CV validation ROC-AUC", s.baseline_vs_tuned,
        "Same selected features and threshold 0.50 for both. Baseline accuracy/F1/AP are development CV; tuned ROC-AUC is the frozen-config CV mean. Final holdout results are in the table below.")
      + card("Nested feature-selection comparison (development only)",
        columns(s.baseline_comparison, ["model", "final_n_features", "mean_outer_n_features", "accuracy", "f1", "validation_roc_auc", "cv_overfitting_gap", "selected_pattern_overlap_fraction"]),
        "Initial grouped folds use all candidates; reduced-feature patterns can overlap at this stage.")
      + card("Selected feature sets", s.feature_comparison)
      + card("Optuna tuning — model-specific grouped development CV",
        columns(s.tuning_comparison, [...measures, "train_roc_auc", "validation_roc_auc", "cv_overfitting_gap", "selected_pattern_overlap_fraction"]),
        "Winning configuration maximizes validation ROC-AUC among trials with mean train–validation gap ≤ 0.02. Threshold = 0.50.")
      + card("Final comparison — reused common holdout",
        columns(s.final_test_comparison, [...measures, "final_train_roc_auc", "final_test_roc_auc", "cv_overfitting_gap", "final_generalization_gap"]),
        "All predictions use threshold 0.50. The test split was used earlier in the project.")
      + card("Reduced predictor-pattern overlap (holdout diagnostic)", s.predictor_pattern_overlap);
  } else if (currentTask === "regression") {
    bodyEl.innerHTML =
      card("All models — train / validation / test", s.baseline_comparison)
      + card("Baseline test results", s.baseline_test)
      + card("Tuned test results", s.tuning_comparison)
      + card("Residual hybrid test results", s.residual_comparison)
      + card("Training time", s.training_time);
  } else {
    bodyEl.innerHTML =
      card("Temporal validation — all clustering models", s.baseline_comparison)
      + card("Manual vs Optuna best runs", s.tuning_comparison)
      + card("K-Means cluster profiles (mean/median)", s.cluster_profiles)
      + card("DBSCAN anomaly — normal vs outlier", s.dbscan_anomaly)
      + card("DBSCAN anomaly reason breakdown", s.dbscan_reasons)
      + card("GMM booking profiles (held-out)", s.gmm_group_profiles)
      + card("GMM — original vs tuned", s.gmm_original_vs_tuned)
      + card("Ward weekly forecast scores", s.ward_forecast_scores,
          "Weekly Ward is scored per arrival week, separately from booking-level clustering.")
      + card("Ward cluster metrics", s.ward_cluster_metrics)
      + card("Ward groups and subgroups", s.ward_groups);
  }
  if (!bodyEl.innerHTML) {
    bodyEl.innerHTML = "<div class='paper-card'><p>No comparison results available yet. Place the task outputs locally and reload.</p></div>";
  }
}

function figureHtml(f) {
  return `<figure class="figure-card"><a class="figure-zoom" href="${esc(f.url)}" target="_blank" rel="noopener" data-figure-name="${esc(f.name)}" title="Click to expand"><img src="${esc(f.url)}" alt="${esc(f.name)}" /></a><figcaption>${esc(f.name)}</figcaption></figure>`;
}

document.addEventListener("click", (event) => {
  const trigger = event.target.closest(".figure-zoom");
  if (trigger) {
    event.preventDefault();
    const overlay = document.createElement("div");
    overlay.className = "figure-lightbox";
    overlay.innerHTML = `<figure><img src="${trigger.href}" alt="${trigger.dataset.figureName}" /><figcaption>${trigger.dataset.figureName}</figcaption></figure><button type="button" class="figure-lightbox-close" aria-label="Close">&times;</button>`;
    overlay.addEventListener("click", () => overlay.remove());
    document.body.appendChild(overlay);
    return;
  }
  if (event.target.classList?.contains("figure-lightbox")) event.target.remove();
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") document.querySelector(".figure-lightbox")?.remove();
});

function renderPcaLdaPage() {
  const s = cachedSummary;
  const figs = (s.figures || []).filter((f) => /pca|lda|dim/i.test(f.name));
  bodyEl.innerHTML = `
    <div class="paper-card">
      <h3>PCA / LDA Comparison</h3>
      ${s.pca_lda_note ? `<p>${esc(s.pca_lda_note)}</p>` : ""}
    </div>
    ${card("Representation comparison", s.dim_reduction_comparison)}
    ${card("Per-fold results", s.dim_reduction_folds)}
    ${card("PCA explained variance", s.pca_explained_variance)}
    ${card("GMM/Ward booking baselines — with vs without PCA", s.gmm_ward_pca_scores)}
    ${card("GMM/Ward baseline PCA explained variance", s.gmm_ward_pca_variance)}
    <div class="figures-grid">${figs.map(figureHtml).join("")}</div>`;
}

function renderEvaluationPage() {
  const s = cachedSummary;
  const figs = (s.figures || []).map(figureHtml).join("");
  bodyEl.innerHTML = `
    <div class="paper-card">
      <h3>Selected Model</h3>
      <p><strong>Model:</strong> ${esc(s.selected_model?.name)}</p>
      <p><strong>Selection Criterion:</strong> ${esc(s.selected_model?.criterion)}</p>
      <p><strong>Status:</strong> ${esc(s.selected_model?.status)}</p>
      ${s.selected_model?.features?.length
        ? `<p><strong>Selected features (${s.selected_model.features.length}):</strong> ${esc(s.selected_model.features.join(", "))}</p>` : ""}
    </div>
    <div class="figures-grid">${figs || "<p><em>No figures generated for this task yet.</em></p>"}</div>`;
}

function renderArtifactsPage() {
  const s = cachedSummary;
  const modelRows = (s.models || []).map((m) => ({
    model: m.label, group: m.group, kind: m.kind,
    inputs: m.required_inputs.length,
    available: m.available ? "Yes" : "No",
    note: m.unavailable_reason || "",
  }));
  bodyEl.innerHTML = `
    <div class="paper-card">
      <h3>Saved Inference Artifacts (<code>${esc(s.artifact_directory || `artifacts/${currentTask}/`)}</code>)</h3>
      <p><strong>Mode:</strong> ${esc(s.mode)}${s.artifact_error ? ` — ${esc(s.artifact_error)}` : ""}</p>
      <p><strong>Files:</strong> ${s.artifact_files?.length ? esc(s.artifact_files.join(", ")) : "None"}</p>
      ${renderTable(modelRows)}
      <button id="reload-artifact-btn" class="action-btn">Reload Saved Artifacts</button>
    </div>`;
  document.getElementById("reload-artifact-btn").addEventListener("click", async () => {
    await fetch(`/api/artifacts/${currentTask}/reload`, { method: "POST" }).then(readResponse);
    cachedSummary = await fetch(`/api/task/${currentTask}`).then(readResponse);
    renderArtifactsPage();
  });
}

function renderPage() {
  if (!cachedSummary) return;
  if (currentPage === "predict") renderPredictPage();
  else if (currentPage === "results") renderResultsPage();
  else if (currentPage === "comparison") renderComparisonPage();
  else if (currentPage === "pcalda") renderPcaLdaPage();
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
