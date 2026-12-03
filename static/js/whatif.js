/* GraftGuard AI - what-if simulator */
(async function () {
  "use strict";
  const { $, $$, el, pct, api, toast } = GG;
  let meta;
  try { meta = await GG.meta(); } catch (e) { toast(e.message, "error"); return; }
  if (meta.error) return;

  const features = meta.features.filter((f) => !f.leaky && !f.derived);
  const W = { baseline: null, baseProb: null, note: "", scenario: {}, controller: null, scenarios: [] };
  const modelSel = $("#model-select");
  GG.fillModelSelect(modelSel, meta);

  const sensSel = $("#sens-feature");
  const preferred = ["ANC_recovery", "PLT_recovery", "CD34_x1e6_per_kg", "recipient_age", "donor_age", "HLA_match", "acute_GvHD_III_IV", "relapse"];
  [...features].sort((a, b) => (preferred.indexOf(b.name) > -1) - (preferred.indexOf(a.name) > -1)).forEach((f) => sensSel.append(el("option", { value: f.name, text: f.label })));

  const SENTINEL = 1000000;
  const display = (f, v) => {
    if (v === null || v === undefined || v === "") return "unknown";
    if (f.type === "day") return Number(v) >= 100000 ? "never" : `day +${Math.round(v)}`;
    if (f.type === "num") return `${+Number(v).toFixed(2)}${f.unit && f.unit !== "count" ? " " + f.unit : ""}`;
    return String(v).replace(/_/g, " ");
  };

  function buildControls() {
    const root = $("#controls");
    root.replaceChildren();
    let group = null;
    for (const f of features) {
      if (f.group !== group) { group = f.group; root.append(el("h4", { class: "muted small", style: { margin: "12px 0 2px", textTransform: "uppercase", letterSpacing: ".05em" }, text: group })); }
      const v = W.scenario[f.name];
      const changed = JSON.stringify(v ?? null) !== JSON.stringify(W.baseline ? W.baseline[f.name] ?? null : null);
      const valEl = el("span", { class: `val${changed ? " changed" : ""}`, text: display(f, v) });
      let input;
      if (f.type === "cat") {
        input = el("select", { "data-f": f.name }, [el("option", { value: "", text: "unknown" }), ...f.options.map((o) => el("option", { value: o, text: o.replace(/_/g, " ") }))]);
        input.value = v ?? "";
        input.addEventListener("change", () => setValue(f, input.value || null));
      } else {
        const isNever = f.type === "day" && Number(v) >= 100000;
        const mid = (f.min + f.max) / 2;
        input = el("div", { class: "row", style: { flexWrap: "nowrap" } }, []);
        const range = el("input", { type: "range", min: f.min, max: f.max, step: f.step, value: v !== null && v !== undefined && !isNaN(v) && !isNever ? v : mid, "data-f": f.name, disabled: isNever || null });
        range.addEventListener("input", () => { valEl.textContent = display(f, range.value); setValue(f, Number(range.value)); });
        input.append(range);
        if (f.type === "day") {
          const cb = el("input", { type: "checkbox", checked: isNever || null });
          cb.addEventListener("change", () => { range.disabled = cb.checked; setValue(f, cb.checked ? SENTINEL : Number(range.value)); });
          input.append(el("label", { class: "small muted", style: { display: "inline-flex", gap: "4px", alignItems: "center" } }, [cb, "never"]));
        }
      }
      root.append(el("div", { class: "ctrl", "data-name": `${f.label} ${f.name}`.toLowerCase() }, [el("div", { class: "ctrl-h" }, [el("span", { text: f.label }), valEl]), input]));
    }
    $("#changed-count").textContent = `${changedList().length} changes`;
  }
  $("#ctrl-search").addEventListener("input", (e) => {
    const q = e.target.value.toLowerCase();
    $$(".ctrl").forEach((c) => (c.hidden = q && !c.dataset.name.includes(q)));
  });

  function changedList() {
    if (!W.baseline) return [];
    return features.filter((f) => JSON.stringify(W.scenario[f.name] ?? null) !== JSON.stringify(W.baseline[f.name] ?? null))
      .map((f) => `${f.label}: ${display(f, W.baseline[f.name])} → ${display(f, W.scenario[f.name])}`);
  }

  const refresh = GG.debounce(() => { predictScenario(); drawSensitivity(); }, 300);
  function setValue(f, v) {
    W.scenario[f.name] = v;
    const ctrl = $(`[data-f="${f.name}"]`).closest(".ctrl");
    const val = ctrl.querySelector(".val");
    val.textContent = display(f, v);
    val.classList.toggle("changed", JSON.stringify(v ?? null) !== JSON.stringify(W.baseline[f.name] ?? null));
    $("#changed-count").textContent = `${changedList().length} changes`;
    refresh();
  }

  function scenarioRecord() {
    const r = {};
    for (const f of features) {
      const v = W.scenario[f.name];
      if (v !== null && v !== undefined && v !== "") r[f.name] = f.type === "day" && Number(v) >= 100000 ? "never" : v;
    }
    return r;
  }

  async function predictScenario() {
    if (!W.baseline) return;
    if (W.controller) W.controller.abort();
    W.controller = new AbortController();
    try {
      const r = await api("/api/predict", { method: "POST", signal: W.controller.signal,
        body: { record: scenarioRecord(), note: W.note, model: modelSel.value, explain: false, consensus: false, use_note_fields: true } });
      W.scenProb = r.probability;
      GG.gauge($("#g-scen"), r.probability, { meta, decimals: 1 });
      const d = r.probability - W.baseProb;
      const delta = $("#delta");
      delta.textContent = `${d >= 0 ? "+" : ""}${(d * 100).toFixed(1)} pts`;
      delta.className = `delta ${d > 0.005 ? "up" : d < -0.005 ? "down" : ""}`;
      $("#wi-latency").textContent = `${r.timing_ms.total} ms`;
    } catch (e) { if (e.name !== "AbortError") toast(e.message, "error"); }
  }

  async function drawSensitivity() {
    if (!W.baseline) return;
    const name = sensSel.value;
    try {
      const s = await api("/api/sensitivity", { method: "POST", body: { record: scenarioRecord(), note: W.note, model: modelSel.value, feature: name } });
      const cur = s.values.findIndex((v) => String(v) === String(W.scenario[name]) || (typeof v === "number" && Math.abs(v - Number(W.scenario[name])) < 1e-6));
      const isCat = s.type === "cat";
      GG.chart($("#sens-chart"), {
        type: isCat ? "bar" : "line",
        data: { labels: s.display, datasets: [
          { label: "Predicted risk (%)", data: s.probabilities.map((p) => +(p * 100).toFixed(1)), borderColor: GG.css("--primary"), backgroundColor: isCat ? s.probabilities.map((p) => GG.bandColor(GG.band(p, meta))) : "transparent",
            tension: 0.25, pointRadius: s.values.map((_, i) => (i === cur ? 6 : 2)), pointBackgroundColor: s.values.map((_, i) => (i === cur ? GG.css("--accent") : GG.css("--primary"))), borderRadius: 4 },
          { label: "Threshold", data: s.values.map(() => 50), borderColor: GG.css("--muted"), borderDash: [6, 4], pointRadius: 0, type: "line", fill: false },
        ] },
        options: { responsive: true, maintainAspectRatio: false, animation: { duration: 200 }, plugins: { legend: { display: false } },
          scales: { y: { min: 0, max: 100, title: { display: true, text: "Risk (%)" } }, x: { title: { display: true, text: s.label } } } },
      });
    } catch (e) { toast(e.message, "error"); }
  }
  sensSel.addEventListener("change", drawSensitivity);
  modelSel.addEventListener("change", () => setBaseline(W.baseline, W.note, false));

  async function setBaseline(record, note, rebuild = true) {
    try {
      const r = await api("/api/predict", { method: "POST", body: { record: record || {}, note: note || "", model: modelSel.value, explain: false, consensus: false } });
      const base = {};
      features.forEach((f) => (base[f.name] = r.record[f.name] ?? null));
      if (rebuild) {
        W.baseline = base;
        W.scenario = { ...base };
        W.note = note || "";
        buildControls();
      }
      W.baseProb = r.probability;
      GG.gauge($("#g-base"), r.probability, { meta, decimals: 1 });
      $("#baseline-info").textContent = `Baseline: ${r.label} (${pct(r.probability)}) · ${W.note ? "note + record" : "structured record"}`;
      predictScenario();
      drawSensitivity();
    } catch (e) { toast(e.message, "error"); }
  }

  async function loadSample(risk) {
    try { const s = await api(`/api/sample?risk=${risk}`); toast(`Loaded ${s.patient_id}`); setBaseline(s.record, ""); } catch (e) { toast(e.message, "error"); }
  }
  $("#btn-load-high").addEventListener("click", () => loadSample("high"));
  $("#btn-load-low").addEventListener("click", () => loadSample("low"));
  $("#btn-load-last").addEventListener("click", () => {
    const st = GG.loadState();
    if (!st || !st.result) return toast("No recent assessment in this session — run one on the assessment page first.");
    if (st.model) modelSel.value = st.model;
    setBaseline(st.result.record, "");
  });
  $("#btn-reset").addEventListener("click", () => { if (W.baseline) { W.scenario = { ...W.baseline }; buildControls(); predictScenario(); drawSensitivity(); } });

  $("#btn-save-scenario").addEventListener("click", () => {
    if (!W.baseline || W.scenProb === undefined) return;
    const name = $("#scenario-name").value.trim() || `Scenario ${W.scenarios.length + 1}`;
    W.scenarios.push({ name, prob: W.scenProb, delta: W.scenProb - W.baseProb, changes: changedList(), state: { ...W.scenario } });
    $("#scenario-name").value = "";
    drawScenarios();
  });
  function drawScenarios() {
    const tb = $("#scenarios tbody");
    tb.replaceChildren();
    $("#scenarios-empty").hidden = W.scenarios.length > 0;
    W.scenarios.forEach((s, i) => tb.append(el("tr", {}, [
      el("td", { text: s.name }), el("td", {}, [GG.riskBadge(s.prob)]),
      el("td", { class: "num", style: { color: s.delta > 0 ? GG.css("--high") : GG.css("--low") }, text: `${s.delta >= 0 ? "+" : ""}${(s.delta * 100).toFixed(1)}` }),
      el("td", { class: "small", text: s.changes.join("; ") || "no changes" }),
      el("td", {}, [el("button", { class: "btn btn-sm", text: "Apply", onclick: () => { W.scenario = { ...s.state }; buildControls(); predictScenario(); drawSensitivity(); } }),
        el("button", { class: "btn btn-sm btn-ghost btn-danger", text: "✕", onclick: () => { W.scenarios.splice(i, 1); drawScenarios(); } })]),
    ])));
  }

  const st = GG.loadState();
  if (st && st.result) { if (st.model) modelSel.value = st.model; setBaseline(st.result.record, ""); }
  else loadSample("high");
})();
