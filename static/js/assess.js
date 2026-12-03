/* GraftGuard AI - real-time assessment page */
(async function () {
  "use strict";
  const { $, $$, el, pct, api, toast } = GG;
  let meta;
  try { meta = await GG.meta(); } catch (e) { toast(e.message, "error"); return; }
  if (meta.error) return;

  const S = { result: null, lastKey: null, controller: null, lastNote: "" };
  const noteEl = $("#note"), modelSel = $("#model-select"), liveEl = $("#live-toggle"), llmEl = $("#llm-toggle");
  const params = new URLSearchParams(location.search);

  GG.fillModelSelect(modelSel, meta, params.get("model"));
  if (!meta.llm.enabled) {
    llmEl.disabled = true;
    $("#llm-switch").classList.add("disabled");
    $("#llm-switch").title = "LLM-assisted extraction is not configured";
    $("#ask-input").disabled = true;
    $("#ask-input").placeholder = "Case Q&A requires the clinical LLM assistant (not configured)";
  }

  // ------------------------------------------------------------------ tabs
  $$(".tab").forEach((t) => t.addEventListener("click", () => showTab(t.dataset.tab)));
  function showTab(name) {
    $$(".tab").forEach((x) => x.classList.toggle("active", x.dataset.tab === name));
    $$(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${name}`));
  }

  // ------------------------------------------------------------------ structured form
  const features = meta.features.filter((f) => !f.leaky);
  const groups = {};
  features.forEach((f) => (groups[f.group] = groups[f.group] || []).push(f));
  const formRoot = $("#form-fields");
  for (const [group, fs] of Object.entries(groups)) {
    const grid = el("div", { class: "fields" });
    for (const f of fs) {
      const id = `f-${f.name}`;
      let control;
      if (f.type === "cat") {
        control = el("select", { id, "data-f": f.name, disabled: f.derived || null }, [el("option", { value: "", text: f.derived ? "auto" : "–" }), ...f.options.map((o) => el("option", { value: o, text: o.replace(/_/g, " ") }))]);
      } else if (f.type === "day") {
        control = el("div", { class: "day-input" }, [
          el("input", { type: "number", id, "data-f": f.name, min: f.min, max: f.max, step: f.step, placeholder: "day" }),
          el("label", { class: "never" }, [el("input", { type: "checkbox", "data-never": f.name }), "never"]),
        ]);
      } else {
        control = el("input", { type: "number", id, "data-f": f.name, min: f.min, max: f.max, step: f.step, readonly: f.derived || null, placeholder: f.derived ? "auto" : "" });
      }
      grid.append(el("div", { class: "fld", "data-field": f.name }, [
        el("label", { for: id }, [el("span", {}, [f.label, f.unit ? el("span", { class: "unit", text: ` (${f.unit})` }) : null]), el("span", { class: "src", "data-src": f.name })]),
        control,
      ]));
    }
    formRoot.append(el("fieldset", { class: "group" }, [el("legend", { text: group }), grid]));
  }

  function getRecord() {
    const rec = {};
    for (const f of features) {
      if (f.derived) continue;
      const input = $(`[data-f="${f.name}"]`);
      if (f.type === "day" && $(`[data-never="${f.name}"]`).checked) { rec[f.name] = "never"; continue; }
      if (input.value !== "") rec[f.name] = f.type === "cat" ? input.value : Number(input.value);
    }
    return rec;
  }
  function setRecord(rec, { onlyEmpty = false } = {}) {
    let n = 0;
    for (const f of features) {
      if (f.derived) continue;
      const v = rec[f.name];
      if (v === undefined || v === null) continue;
      const input = $(`[data-f="${f.name}"]`);
      if (onlyEmpty && (input.value !== "" || (f.type === "day" && $(`[data-never="${f.name}"]`).checked))) continue;
      if (f.type === "day") {
        const never = v === "never" || Number(v) >= 100000;
        $(`[data-never="${f.name}"]`).checked = never;
        input.value = never ? "" : Math.round(Number(v));
        input.disabled = never;
      } else input.value = f.type === "cat" ? String(v) : +Number(v).toFixed(4);
      n++;
    }
    updateFormCount();
    return n;
  }
  function clearForm() {
    $$("[data-f]").forEach((i) => { i.value = ""; i.disabled = i.tagName === "SELECT" && features.find((f) => f.name === i.dataset.f).derived; });
    $$("[data-never]").forEach((c) => (c.checked = false));
    $$("[data-src]").forEach((s) => { s.textContent = ""; s.className = "src"; });
    $$(".fld").forEach((f) => f.classList.remove("from-note"));
    updateFormCount();
  }
  function updateFormCount() { $("#form-count").textContent = Object.keys(getRecord()).length; }

  formRoot.addEventListener("input", (e) => {
    if (e.target.dataset.never) {
      const input = $(`[data-f="${e.target.dataset.never}"]`);
      input.disabled = e.target.checked;
      if (e.target.checked) input.value = "";
    }
    updateFormCount();
    scheduleLive();
  });

  // ------------------------------------------------------------------ note tools
  function noteStats() {
    const t = noteEl.value.trim();
    const words = t ? t.split(/\s+/).length : 0;
    $("#note-stats").textContent = `${words} words · ${noteEl.value.length} chars${words > 260 ? " · long note" : ""}`;
  }
  noteEl.addEventListener("input", () => { noteStats(); scheduleLive(); });

  $("#btn-autofill").addEventListener("click", async () => {
    if (!noteEl.value.trim()) return toast("Write or paste a clinical note first.");
    const btn = $("#btn-autofill");
    btn.disabled = true;
    try {
      const out = await api("/api/extract", { method: "POST", body: { note: noteEl.value, use_llm: llmEl.checked } });
      const n = setRecord(out.fields, { onlyEmpty: true });
      for (const k of Object.keys(out.fields)) {
        const fld = $(`.fld[data-field="${k}"]`);
        if (fld) fld.classList.add("from-note");
      }
      renderEntityStrip(out.entities);
      toast(`${n} fields filled from the note (${out.source === "llm" ? "LLM-assisted extraction" : "clinical NLP"}).`, "success");
      showTab("form");
    } catch (e) { toast(e.message, "error"); } finally { btn.disabled = false; }
  });

  // voice dictation
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  let recog = null;
  $("#btn-dictate").addEventListener("click", () => {
    if (!SR) return toast("Voice dictation is not supported in this browser (use Chrome or Edge).", "error");
    if (recog) { recog.stop(); return; }
    recog = new SR();
    recog.lang = "en-US"; recog.continuous = true; recog.interimResults = false;
    recog.onresult = (ev) => {
      for (let i = ev.resultIndex; i < ev.results.length; i++) {
        if (ev.results[i].isFinal) {
          const txt = ev.results[i][0].transcript.trim();
          noteEl.value += (noteEl.value && !/\s$/.test(noteEl.value) ? " " : "") + txt.charAt(0).toUpperCase() + txt.slice(1) + ".";
        }
      }
      noteStats(); scheduleLive();
    };
    recog.onend = () => { recog = null; $("#btn-dictate").classList.remove("dictating"); $("#btn-dictate").textContent = "🎙 Dictate"; };
    recog.onerror = (e) => toast(`Dictation error: ${e.error}`, "error");
    recog.start();
    $("#btn-dictate").classList.add("dictating");
    $("#btn-dictate").textContent = "■ Stop dictation";
  });

  // samples
  const menu = $("#sample-menu");
  $("#btn-sample").addEventListener("click", (e) => { e.stopPropagation(); menu.classList.toggle("open"); });
  document.addEventListener("click", () => menu.classList.remove("open"));
  menu.addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) loadSample(b.dataset.risk); });
  async function loadSample(risk) {
    try {
      const s = await api(`/api/sample?risk=${risk}`);
      clearForm();
      noteEl.value = s.note;
      noteStats();
      showTab("note");
      toast(`Loaded ${s.patient_id} (observed outcome: ${s.observed_outcome}). Record fields will be extracted from the note.`);
      analyze(true);
    } catch (e) { toast(e.message, "error"); }
  }

  $("#btn-clear").addEventListener("click", () => {
    noteEl.value = ""; clearForm(); noteStats();
    S.result = null; S.lastKey = null;
    $("#result-body").hidden = true; $("#empty-state").hidden = false;
    $("#entity-strip").replaceChildren(); $("#latency").textContent = "";
  });
  modelSel.addEventListener("change", () => analyze(true));
  llmEl.addEventListener("change", () => { if (llmEl.checked) analyze(true); });

  // ------------------------------------------------------------------ analysis
  const scheduleLive = GG.debounce(() => { if (liveEl.checked) analyze(false); }, 900);
  $("#btn-analyze").addEventListener("click", () => analyze(true));
  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); analyze(true); }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") { e.preventDefault(); if (S.result) openSave(); }
    if (e.altKey && e.key.toLowerCase() === "h") { e.preventDefault(); loadSample("high"); }
    if (e.altKey && e.key.toLowerCase() === "l") { e.preventDefault(); loadSample("low"); }
  });

  async function analyze(force) {
    const record = getRecord();
    const note = noteEl.value;
    if (!note.trim() && !Object.keys(record).length) { if (force) toast("Add a clinical note or some structured values first."); return; }
    const useLlm = llmEl.checked && force;
    const payload = { record, note, model: modelSel.value, explain: true, use_llm: useLlm };
    const key = JSON.stringify(payload);
    if (!force && key === S.lastKey) return;
    S.lastKey = key;
    if (S.controller) S.controller.abort();
    S.controller = new AbortController();
    $("#busy").hidden = false;
    $("#results").classList.add("loading-overlay", "busy");
    try {
      const res = await api("/api/predict", { method: "POST", body: payload, signal: S.controller.signal });
      S.result = res;
      S.lastNote = note;
      render(res, note);
      GG.saveState({ record, note, model: modelSel.value, result: res });
    } catch (e) {
      if (e.name !== "AbortError") toast(e.message, "error");
    } finally {
      $("#busy").hidden = true;
      $("#results").classList.remove("busy");
    }
  }

  function renderEntityStrip(entities) {
    const strip = $("#entity-strip");
    strip.replaceChildren();
    const seen = new Set();
    for (const e of entities || []) {
      const k = `${e.label}|${e.text}`;
      if (seen.has(k)) continue;
      seen.add(k);
      strip.append(el("span", { class: `chip${e.negated ? " neg" : ""}`, title: `${e.category}${e.negated ? " · negated" : ""}` }, [el("b", { text: e.label }), e.value !== null && e.value !== undefined ? `: ${String(e.value).replace(/_/g, " ")}` : ""]));
    }
  }

  let hlMode = "ig";
  function render(r, note) {
    $("#empty-state").hidden = true;
    $("#result-body").hidden = false;
    GG.gauge($("#gauge"), r.probability, { threshold: r.threshold, meta });
    $("#risk-label").replaceChildren(el("strong", { text: r.label }), GG.badge(r.band === "borderline" ? "borderline zone" : `${r.band} risk`, r.band));
    $("#risk-model").textContent = `${r.model.name} · ${r.model.family} · input: ${r.model.modality}`;
    $("#latency").textContent = `analysed in ${r.timing_ms.total} ms`;

    const u = r.uncertainty || {};
    $("#uncertainty").replaceChildren(
      el("div", { title: "Monte-Carlo dropout standard deviation (deep models)" }, [el("b", { text: u.mc_dropout_std !== undefined ? `±${pct(u.mc_dropout_std)}` : "n/a" }), el("span", { text: "MC-dropout" })]),
      el("div", { title: "Mean ± std of all deployed models" }, [el("b", { text: u.consensus_mean !== undefined ? `${pct(u.consensus_mean, 0)} ±${pct(u.consensus_std, 0)}` : "–" }), el("span", { text: "consensus" })]),
      el("div", { title: "Share of models agreeing with this High/Low call" }, [el("b", { text: u.agreement !== undefined ? pct(u.agreement, 0) : "–" }), el("span", { text: "agreement" })]));

    // field sources
    const counts = { note: 0, llm: 0, form: 0, derived: 0, imputed: 0 };
    for (const [k, v] of Object.entries(r.field_sources)) counts[v] = (counts[v] || 0) + 1;
    const total = Object.values(counts).reduce((a, b) => a + b, 0) || 1;
    const colors = { note: "--info", llm: "--accent", form: "--primary", derived: "--muted", imputed: "--mid" };
    $("#completeness").replaceChildren(...Object.entries(counts).filter(([, n]) => n).map(([k, n]) => el("span", { title: `${k}: ${n}`, style: { width: `${(100 * n) / total}%`, background: GG.css(colors[k]) } })));
    $("#completeness-text").textContent = `Record completeness ${pct(r.completeness, 0)} — ${counts.note + counts.llm} from note, ${counts.form} from form, ${counts.imputed} imputed`;
    for (const f of features) {
      const src = r.field_sources[f.name];
      const badge = $(`[data-src="${f.name}"]`);
      if (badge) { badge.textContent = src || ""; badge.className = `src ${src || ""}`; }
      if (f.derived) {
        const input = $(`[data-f="${f.name}"]`);
        const v = r.record[f.name];
        input.value = v === null || v === undefined ? "" : f.type === "cat" ? v : +Number(v).toFixed(3);
      }
    }

    const w = $("#warnings");
    const banners = [];
    if (r.alert) banners.push(el("div", { class: `banner ${r.alert.level === "critical" ? "error" : "warn"}`, style: { marginTop: "10px", marginBottom: 0 } },
      [el("b", { text: r.alert.level === "critical" ? "⚠ Clinical alert: " : "⚠ Review: " }), r.alert.message]));
    (r.warnings || []).forEach((m) => banners.push(el("div", { class: "banner warn", style: { marginTop: "10px", marginBottom: 0 }, text: m })));
    w.replaceChildren(...banners);

    // indicators
    const ind = $("#indicators");
    ind.replaceChildren();
    if (!r.indicators.length) ind.append(el("li", {}, [el("div", {}, [el("div", { class: "t", text: "No guideline indicators triggered" }), el("div", { class: "d", text: "Engraftment, GvHD, relapse and HLA signals are within expected ranges or undocumented." })])]));
    for (const i of r.indicators) {
      ind.append(el("li", { class: i.severity }, [el("div", {}, [el("div", { class: "t", text: i.title }), el("div", { class: "d", text: i.detail })]),
        GG.badge(i.severity, i.severity === "high" ? "high" : i.severity === "moderate" ? "borderline" : "info")]));
    }

    // shapley
    if (r.shap) {
      $("#shap-card").hidden = false;
      $("#shap-base").textContent = `baseline ${pct(r.shap.base)} → this patient ${pct(r.shap.fx)}`;
      $("#shap-method").textContent = r.shap.method;
      GG.shapChart($("#shap-chart"), r.shap.contributions, 12);
    } else $("#shap-card").hidden = true;

    // note evidence
    const ev = r.text_evidence;
    const hasNote = !!(note && note.trim());
    $("#evidence-card").hidden = !hasNote;
    $$("#hl-mode button").forEach((b) => (b.disabled = b.dataset.mode !== "entities" && !ev));
    if (!ev && hlMode !== "entities") hlMode = "entities";
    if (hasNote) drawEvidence(r, note);
    renderEntityStrip(r.entities);

    // consensus
    const cons = r.consensus || [];
    const cc = $("#consensus-chart");
    cc.parentElement.style.height = `${Math.max(160, cons.length * 24 + 50)}px`;
    GG.chart(cc, {
      type: "bar",
      data: { labels: cons.map((c) => c.name + (c.key === r.model.key ? " (selected)" : "")),
        datasets: [{ data: cons.map((c) => +(c.probability * 100).toFixed(1)), backgroundColor: cons.map((c) => GG.bandColor(GG.band(c.probability, meta))), borderRadius: 4, barPercentage: 0.7 }] },
      options: { indexAxis: "y", responsive: true, maintainAspectRatio: false, animation: { duration: 250 },
        plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => `${c.raw}% risk` } } },
        scales: { x: { min: 0, max: 100, title: { display: true, text: "Predicted risk (%)" } }, y: { ticks: { autoSkip: false, font: { size: 11 } }, grid: { display: false } } } },
    });

    $("#narrative").replaceChildren(el("p", { class: "muted small", text: "Generate a clinician-facing summary of this prediction." }));
    $("#ask-answers").replaceChildren();
  }

  function drawEvidence(r, note) {
    $$("#hl-mode button").forEach((b) => b.classList.toggle("active", b.dataset.mode === hlMode));
    const ev = r.text_evidence;
    const legend = $("#hl-legend");
    if (hlMode === "ig" && ev) {
      GG.renderNote($("#note-view"), note, ev.spans, "ig");
      legend.replaceChildren(el("span", {}, [el("i", { style: { background: "rgba(220,38,38,.55)" } }), "raises risk"]), el("span", {}, [el("i", { style: { background: "rgba(37,99,235,.55)" } }), "lowers risk"]));
    } else if (hlMode === "attention" && ev) {
      GG.renderNote($("#note-view"), note, ev.attention, "attention");
      legend.replaceChildren(el("span", {}, [el("i", { style: { background: "rgba(124,58,237,.5)" } }), "model attention (where the network looked)"]));
    } else {
      GG.renderNote($("#note-view"), note, r.entities, "entities");
      legend.replaceChildren(...[["engraftment", "#0891b2"], ["gvhd", "#db2777"], ["relapse", "#dc2626"], ["hla / compatibility", "#7c3aed"], ["graft", "#059669"], ["infection", "#ca8a04"], ["rejection mention", "#b91c1c"]]
        .map(([n, c]) => el("span", {}, [el("i", { style: { background: c } }), n])), el("span", { text: "struck-through = negated" }));
    }
    $("#words").hidden = !ev;
    const up = $("#words-up"), down = $("#words-down"), sent = $("#key-sentences");
    up.replaceChildren(); down.replaceChildren(); sent.replaceChildren();
    if (ev) {
      ev.top_risk_words.forEach((w) => up.append(el("span", { class: "chip up", text: w.word })));
      ev.top_protective_words.forEach((w) => down.append(el("span", { class: "chip down", text: w.word })));
      ev.sentences.slice(0, 5).forEach((s) => sent.append(el("li", {}, [s.text, el("span", { class: "score", style: { color: s.score >= 0 ? GG.css("--high") : GG.css("--info") }, text: `${s.score >= 0 ? "▲" : "▼"} ${Math.abs(s.score).toFixed(2)}` })])));
      $("#ev-method").textContent = ev.method;
    } else $("#ev-method").textContent = "Clinical entities detected by the NLP extractor (negation-aware).";
  }
  $("#hl-mode").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b || b.disabled || !S.result) return;
    hlMode = b.dataset.mode;
    drawEvidence(S.result, S.lastNote);
  });

  // ------------------------------------------------------------------ narrative + Q&A
  $("#btn-narrative").addEventListener("click", async () => {
    if (!S.result) return;
    const btn = $("#btn-narrative");
    btn.disabled = true;
    $("#narrative").replaceChildren(el("span", { class: "spinner" }), " Generating clinical explanation…");
    try {
      const out = await api("/api/narrative", { method: "POST", body: { result: S.result, note: S.lastNote, use_llm: meta.llm.enabled } });
      GG.renderNarrative($("#narrative"), out.text);
      $("#narrative").append(el("p", { class: "small muted", text: out.source === "llm" ? "AI-generated explanation. Verify against the patient record." : "Structured explanation generated from model outputs and clinical indicators." }));
      if (out.warning) toast(out.warning, "error");
    } catch (e) { toast(e.message, "error"); $("#narrative").replaceChildren(); } finally { btn.disabled = false; }
  });
  $("#ask-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const q = $("#ask-input").value.trim();
    if (!q || !S.result) return;
    const box = el("div", { class: "qa" }, [el("b", { text: q }), el("span", { class: "spinner" })]);
    $("#ask-answers").prepend(box);
    $("#ask-input").value = "";
    try {
      const out = await api("/api/ask", { method: "POST", body: { question: q, result: S.result, note: S.lastNote } });
      box.replaceChildren(el("b", { text: q }), out.answer);
    } catch (err) { box.replaceChildren(el("b", { text: q }), el("span", { class: "muted", text: err.message })); }
  });

  // ------------------------------------------------------------------ actions
  $("#btn-whatif").addEventListener("click", () => { GG.saveState({ record: getRecord(), note: noteEl.value, model: modelSel.value, result: S.result }); location.href = "/whatif"; });
  $("#btn-print").addEventListener("click", () => window.print());
  $("#btn-copy").addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(JSON.stringify(S.result, null, 2)); toast("Result JSON copied.", "success"); } catch (e) { toast("Clipboard unavailable.", "error"); }
  });

  const patientSel = $("#save-patient");
  $("#btn-save").addEventListener("click", openSave);
  async function openSave() {
    let patients = [];
    try { patients = await api("/api/patients"); } catch (e) { toast(e.message, "error"); }
    patientSel.replaceChildren(el("option", { value: "__new", text: "+ Register new patient" }), ...patients.map((p) => el("option", { value: p.id, text: `${p.mrn}${p.name ? " · " + p.name : ""}` })));
    const pre = params.get("patient");
    patientSel.value = pre && patients.some((p) => String(p.id) === pre) ? pre : patients.length ? String(patients[0].id) : "__new";
    toggleNew();
    const r = S.result && S.result.record;
    if (r) {
      $("#np-age").value = r.recipient_age ?? "";
      $("#np-gender").value = r.recipient_gender || "";
      $("#np-diagnosis").value = r.disease || "";
    }
    GG.openModal("save-modal");
  }
  function toggleNew() { $("#new-patient").hidden = patientSel.value !== "__new"; }
  patientSel.addEventListener("change", toggleNew);
  $("#save-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const btn = $("#save-submit");
    btn.disabled = true;
    try {
      let pid = patientSel.value;
      if (pid === "__new") {
        const p = await api("/api/patients", { method: "POST", body: { mrn: $("#np-mrn").value, name: $("#np-name").value, age: $("#np-age").value, gender: $("#np-gender").value, diagnosis: $("#np-diagnosis").value, transplant_date: $("#np-date").value } });
        pid = p.id;
      }
      const a = await api(`/api/patients/${pid}/assessments`, { method: "POST", body: { result: S.result, note: S.lastNote, day_post_tx: $("#save-day").value, comment: $("#save-comment").value } });
      $("#save-modal").close();
      toast(el("span", {}, ["Assessment saved. ", el("a", { href: `/patients/${pid}`, style: { color: "inherit", textDecoration: "underline" }, text: "Open patient" }), " · ", el("a", { href: `/report/${a.id}`, style: { color: "inherit", textDecoration: "underline" }, text: "Report" })]), "success", 6000);
    } catch (err) { toast(err.message, "error"); } finally { btn.disabled = false; }
  });

  // ------------------------------------------------------------------ restore state
  noteStats();
  if (params.get("assessment")) {
    try {
      const a = await api(`/api/assessments/${params.get("assessment")}`);
      noteEl.value = a.note || "";
      if (a.model_key) modelSel.value = a.model_key;
      setRecord(a.record || {});
      noteStats();
      analyze(true);
    } catch (e) { toast(e.message, "error"); }
  } else {
    const st = GG.loadState();
    if (st && (st.note || Object.keys(st.record || {}).length)) {
      noteEl.value = st.note || "";
      setRecord(st.record || {});
      if (st.model) modelSel.value = st.model;
      noteStats();
      if (st.result) { S.result = st.result; S.lastNote = st.note || ""; render(st.result, S.lastNote); }
    }
  }
})();
