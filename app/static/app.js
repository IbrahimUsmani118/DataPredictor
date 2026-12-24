const MAX_BYTES = 4 * 1024 * 1024;

const state = {
  csv: "",
  filename: "",
  profile: null,
  defaultFeatures: [],
  train: null,
  scoreCsv: "",
  predCsv: "",
};

const $ = (id) => document.getElementById(id);

function setStatus(message, isError = false) {
  const el = $("status");
  el.textContent = message || "";
  el.classList.toggle("error", Boolean(isError));
}

function setTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("dp-theme", theme);
}

function initTheme() {
  const saved = localStorage.getItem("dp-theme");
  const theme = saved || (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  setTheme(theme);
}

function selectedFeatures() {
  const boxes = [...document.querySelectorAll("#feature-list input[type=checkbox]")];
  const checked = boxes.filter((b) => b.checked).map((b) => b.value);
  const defaults = state.defaultFeatures || [];
  const same = checked.length === defaults.length && checked.every((name, i) => name === defaults[i]);
  // Leave feature inference to the backend unless the user changed the default selection.
  if (!checked.length || same) return null;
  return checked;
}

function fmt(value, digits = 4) {
  if (value == null || value === "") return "n/a";
  const num = Number(value);
  if (!Number.isFinite(num)) return String(value);
  if (Math.abs(num) >= 1000) {
    return num.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  }
  return num.toFixed(digits);
}

function payloadBase() {
  return {
    csv: state.csv,
    target: $("target-select").value,
    features: selectedFeatures(),
    model: $("model-select").value,
    seed: Number($("seed-input").value || 42),
  };
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({ error: "The server returned a non-JSON response." }));
  if (!response.ok) {
    throw new Error(data.error || data.detail || `Request failed (${response.status})`);
  }
  return data;
}

function fillColumns(columns, suggested, autoExcluded = []) {
  const target = $("target-select");
  target.innerHTML = "";
  columns.forEach((col) => {
    const opt = document.createElement("option");
    opt.value = col;
    opt.textContent = col;
    target.appendChild(opt);
  });
  target.value = columns.includes(suggested) ? suggested : columns[columns.length - 1];
  const excluded = new Set(autoExcluded);
  const list = $("feature-list");
  list.innerHTML = "";
  const defaults = [];
  columns.forEach((col) => {
    const label = document.createElement("label");
    const box = document.createElement("input");
    box.type = "checkbox";
    box.value = col;
    box.checked = col !== target.value && !excluded.has(col);
    if (box.checked) defaults.push(col);
    label.append(box, document.createTextNode(" " + col));
    list.appendChild(label);
  });
  state.defaultFeatures = defaults;
}

function enableDataActions(enabled) {
  $("profile-btn").disabled = !enabled;
  $("train-btn").disabled = !enabled;
  $("predict-row-btn").disabled = !enabled;
  $("reuse-train-btn").disabled = !enabled;
  $("predict-batch-btn").disabled = !enabled;
}

async function loadCsvText(text, filename, suggestedTarget) {
  const bytes = new TextEncoder().encode(text).length;
  if (bytes > MAX_BYTES) {
    throw new Error("CSV is larger than 4 MB.");
  }
  state.csv = text;
  state.filename = filename;
  state.profile = null;
  state.train = null;
  $("file-meta").textContent = `${filename} · ${(bytes / 1024).toFixed(1)} KB`;
  const profile = await api("/api/profile", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ csv: text, target: suggestedTarget || undefined }),
  });
  renderProfile(profile);
  fillColumns(profile.columns_list, suggestedTarget || profile.suggested_target, profile.auto_excluded_id_cols || []);
  enableDataActions(true);
  showTab("profile");
  setStatus(`Loaded ${filename}.`);
}

function metricCard(label, value) {
  const wrap = document.createElement("div");
  wrap.className = "metric";
  const name = document.createElement("span");
  name.textContent = label;
  const strong = document.createElement("strong");
  strong.textContent = fmt(value);
  wrap.append(name, strong);
  return wrap;
}

function formatCell(col, value) {
  if (value == null) return "";
  if (typeof value !== "number") return String(value);
  if (col === "id" || col.endsWith("_id") || Number.isInteger(value)) return String(value);
  if (col === "prediction" || col.includes("rmse") || col.includes("mae") || col.includes("r2")) return fmt(value);
  return String(value);
}

function renderTable(columns, rows) {
  const table = document.createElement("table");
  const thead = document.createElement("thead");
  const hr = document.createElement("tr");
  columns.forEach((col) => {
    const th = document.createElement("th");
    th.textContent = col;
    hr.appendChild(th);
  });
  thead.appendChild(hr);
  const tbody = document.createElement("tbody");
  rows.forEach((row) => {
    const tr = document.createElement("tr");
    columns.forEach((col) => {
      const td = document.createElement("td");
      const value = row[col];
      td.textContent = formatCell(col, value);
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });
  table.append(thead, tbody);
  return table;
}

function renderProfile(profile) {
  state.profile = profile;
  $("profile-empty").hidden = true;
  const view = $("profile-view");
  view.hidden = false;
  view.innerHTML = "";

  const summary = document.createElement("div");
  summary.className = "summary-grid";
  [
    ["Rows", profile.n_rows],
    ["Columns", profile.n_cols],
    ["Duplicates", profile.duplicate_rows],
    ["Missing cells", profile.missing_cells],
  ].forEach(([label, value]) => {
    const cell = document.createElement("div");
    const span = document.createElement("span");
    span.textContent = label;
    const strong = document.createElement("strong");
    strong.textContent = String(value);
    cell.append(span, strong);
    summary.appendChild(cell);
  });
  view.appendChild(summary);

  const kinds = document.createElement("p");
  kinds.textContent = "Dtype breakdown: " + Object.entries(profile.dtype_breakdown || {})
    .map(([k, v]) => `${k} ${v}`).join(" · ");
  view.appendChild(kinds);

  const colRows = (profile.columns || []).map((col) => ({
    column: col.name,
    kind: col.kind,
    missing: `${col.missing} (${col.missing_pct}%)`,
    unique: col.unique,
    summary: col.kind === "numeric"
      ? `min=${col.min} median=${col.median} max=${col.max}`
      : (col.top_values || []).map((t) => `${t.value} (${t.count})`).join(", "),
  }));
  const wrap = document.createElement("div");
  wrap.className = "table-wrap";
  wrap.appendChild(renderTable(["column", "kind", "missing", "unique", "summary"], colRows));
  view.appendChild(wrap);

  const warns = document.createElement("ul");
  (profile.warnings || []).forEach((w) => {
    const li = document.createElement("li");
    li.className = w.level === "error" ? "bad" : "warn";
    li.textContent = `[${w.level}] ${w.message}`;
    warns.appendChild(li);
  });
  if (!profile.warnings || !profile.warnings.length) {
    const li = document.createElement("li");
    li.textContent = "No warnings.";
    warns.appendChild(li);
  }
  view.appendChild(warns);
}

function renderResults(result) {
  state.train = result;
  $("results-empty").hidden = true;
  const view = $("results-view");
  view.hidden = false;
  view.innerHTML = "";

  const verdict = document.createElement("p");
  verdict.className = "verdict";
  verdict.textContent = result.verdict;
  view.appendChild(verdict);

  const metrics = document.createElement("div");
  metrics.className = "metrics";
  metrics.append(
    metricCard("Test MAE", result.metrics.test.mae),
    metricCard("Test RMSE", result.metrics.test.rmse),
    metricCard("Test R²", result.metrics.test.r2),
    metricCard("Val MAE", result.metrics.val.mae),
    metricCard("Val RMSE", result.metrics.val.rmse),
    metricCard("Val R²", result.metrics.val.r2),
  );
  view.appendChild(metrics);

  const rows = Object.entries(result.comparison || {}).map(([name, info]) => ({
    model: (name === "linear_ridge" ? "ridge baseline" : name) + (name === result.selected_model ? " (selected)" : ""),
    role: info.role,
    val_rmse: fmt(info.val?.rmse),
    test_rmse: fmt(info.test?.rmse),
    test_mae: fmt(info.test?.mae),
    test_r2: fmt(info.test?.r2),
  }));
  const wrap = document.createElement("div");
  wrap.className = "table-wrap";
  wrap.appendChild(renderTable(["model", "role", "val_rmse", "test_rmse", "test_mae", "test_r2"], rows));
  view.appendChild(wrap);

  const imp = result.feature_importance || {};
  const heading = document.createElement("h3");
  heading.textContent = "Permutation feature importance";
  heading.style.marginTop = "18px";
  view.appendChild(heading);
  const scores = imp.scores || [];
  if (!scores.length) {
    const note = document.createElement("p");
    note.textContent = imp.note || "Not available.";
    view.appendChild(note);
  } else {
    const maxAbs = Math.max(...scores.map((s) => Math.abs(s.importance)), 1e-9);
    scores.forEach((s) => {
      const row = document.createElement("div");
      row.className = "bar-row";
      const label = document.createElement("div");
      label.textContent = s.feature;
      const track = document.createElement("div");
      track.className = "bar-track";
      const bar = document.createElement("div");
      bar.className = "bar" + (s.importance < 0 ? " neg" : "");
      bar.style.width = `${(100 * Math.abs(s.importance)) / maxAbs}%`;
      track.appendChild(bar);
      const val = document.createElement("div");
      val.textContent = fmt(s.importance, Math.abs(s.importance) >= 1 ? 2 : 4);
      row.append(label, track, val);
      view.appendChild(row);
    });
  }

  const reportHead = document.createElement("div");
  reportHead.className = "actions";
  reportHead.style.marginTop = "16px";
  const toggle = document.createElement("button");
  toggle.type = "button";
  toggle.textContent = "Show HTML report";
  const download = document.createElement("button");
  download.type = "button";
  download.textContent = "Download HTML report";
  const frame = document.createElement("iframe");
  frame.className = "report-frame";
  frame.hidden = true;
  frame.setAttribute("sandbox", "");
  toggle.addEventListener("click", () => {
    frame.hidden = !frame.hidden;
    if (!frame.hidden) frame.srcdoc = result.html_report;
    toggle.textContent = frame.hidden ? "Show HTML report" : "Hide HTML report";
  });
  download.addEventListener("click", () => {
    const blob = new Blob([result.html_report], { type: "text/html" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "datapredictor-report.html";
    a.click();
    URL.revokeObjectURL(url);
  });
  reportHead.append(toggle, download);
  view.append(reportHead, frame);

  renderPredictForm(result.schema);
}

function renderPredictForm(schema) {
  const form = $("single-form");
  form.innerHTML = "";
  (schema.feature_cols || []).forEach((col) => {
    const label = document.createElement("label");
    label.textContent = col;
    const input = document.createElement("input");
    input.type = "text";
    input.name = col;
    const fallback = schema.defaults ? schema.defaults[col] : "";
    input.value = fallback == null ? "" : String(fallback);
    label.appendChild(input);
    form.appendChild(label);
  });
}

function showTab(name) {
  document.querySelectorAll(".tab").forEach((tab) => tab.classList.toggle("active", tab.dataset.tab === name));
  document.querySelectorAll(".panel").forEach((panel) => panel.classList.toggle("active", panel.id === `panel-${name}`));
}

async function readFile(file) {
  if (file.size > MAX_BYTES) throw new Error("CSV is larger than 4 MB.");
  return file.text();
}

function bindDrop(zone, input, onText) {
  zone.addEventListener("dragover", (event) => {
    event.preventDefault();
    zone.classList.add("drag");
  });
  zone.addEventListener("dragleave", () => zone.classList.remove("drag"));
  zone.addEventListener("drop", async (event) => {
    event.preventDefault();
    zone.classList.remove("drag");
    const file = event.dataTransfer.files[0];
    if (file) await onText(file);
  });
  input.addEventListener("change", async () => {
    if (input.files[0]) await onText(input.files[0]);
  });
}

async function boot() {
  initTheme();
  $("theme-toggle").addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    setTheme(next);
  });
  document.querySelectorAll(".tab").forEach((tab) => tab.addEventListener("click", () => showTab(tab.dataset.tab)));

  try {
    const health = await api("/api/health");
    $("health-pill").textContent = `v${health.version} · ok`;
  } catch (err) {
    $("health-pill").textContent = "offline";
  }

  const samples = await api("/api/samples");
  const row = $("sample-row");
  samples.samples.forEach((sample) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = `Load ${sample.filename}`;
    btn.addEventListener("click", async () => {
      try {
        await loadCsvText(sample.csv, sample.filename, sample.suggested_target);
      } catch (err) {
        setStatus(err.message, true);
      }
    });
    row.appendChild(btn);
  });

  bindDrop($("dropzone"), $("file-input"), async (file) => {
    try {
      await loadCsvText(await readFile(file), file.name);
    } catch (err) {
      setStatus(err.message, true);
    }
  });
  bindDrop($("score-drop"), $("score-input"), async (file) => {
    try {
      state.scoreCsv = await readFile(file);
      $("score-meta").textContent = `${file.name} ready to score.`;
    } catch (err) {
      setStatus(err.message, true);
    }
  });

  $("target-select").addEventListener("change", () => {
    const target = $("target-select").value;
    document.querySelectorAll("#feature-list input").forEach((box) => {
      if (box.value === target) box.checked = false;
    });
  });

  $("profile-btn").addEventListener("click", async () => {
    try {
      setStatus("Profiling…");
      const profile = await api("/api/profile", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ csv: state.csv, target: $("target-select").value, features: selectedFeatures() }),
      });
      renderProfile(profile);
      fillColumns(profile.columns_list, $("target-select").value, profile.auto_excluded_id_cols || []);
      showTab("profile");
      setStatus("Profile ready.");
    } catch (err) {
      setStatus(err.message, true);
    }
  });

  $("train-btn").addEventListener("click", async () => {
    try {
      setStatus("Training… this can take a few seconds.");
      const result = await api("/api/train", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payloadBase()),
      });
      renderResults(result);
      showTab("results");
      setStatus(`Trained ${result.selected_model}.`);
    } catch (err) {
      setStatus(err.message, true);
    }
  });

  $("predict-row-btn").addEventListener("click", async () => {
    try {
      const row = {};
      [...$("single-form").elements].forEach((el) => {
        if (el.name) row[el.name] = el.value;
      });
      const result = await api("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...payloadBase(), rows: [row] }),
      });
      $("single-prediction").textContent = `Prediction: ${fmt(result.predictions[0])}`;
      showTab("predict");
    } catch (err) {
      setStatus(err.message, true);
    }
  });

  $("reuse-train-btn").addEventListener("click", () => {
    state.scoreCsv = state.csv;
    $("score-meta").textContent = "Using the training CSV for scoring.";
  });

  $("predict-batch-btn").addEventListener("click", async () => {
    try {
      const score = state.scoreCsv || state.csv;
      const result = await api("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...payloadBase(), score_csv: score }),
      });
      state.predCsv = result.csv;
      $("download-preds-btn").disabled = false;
      const tableHost = $("batch-table");
      tableHost.innerHTML = "";
      const note = document.createElement("p");
      note.className = "file-meta";
      const shown = Math.min(25, result.rows.length);
      note.textContent = `Showing ${shown} of ${result.n_rows} scored rows. Download the CSV for the full table.`;
      tableHost.append(note, renderTable(result.columns, result.rows.slice(0, 25)));
      showTab("predict");
      setStatus(`Scored ${result.n_rows} rows.`);
    } catch (err) {
      setStatus(err.message, true);
    }
  });

  $("download-preds-btn").addEventListener("click", () => {
    const blob = new Blob([state.predCsv], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "predictions.csv";
    a.click();
    URL.revokeObjectURL(url);
  });
}

boot().catch((err) => setStatus(err.message, true));
