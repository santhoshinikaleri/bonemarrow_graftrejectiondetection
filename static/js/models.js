/* GraftGuard AI - model performance page */
(async function () {
  "use strict";
  const { $, $$, el, pct, num, api, toast } = GG;
  let M;
  try { M = await api("/api/metrics"); } catch (e) { toast(e.message, "error"); return; }
  const meta = await GG.meta();
  const labels = Object.fromEntries(meta.features.map((f) => [f.name, f.label]));
  let proto = "B";
  const PALETTE = ["#0e7490", "#dc2626", "#7c3aed", "#16a34a", "#d97706", "#2563eb", "#db2777", "#0891b2", "#65a30d", "#9333ea", "#ea580c", "#475569"];
  const name = (k) => (M.catalog[k] || {}).name || k;

  // dataset KPIs
  const d = M.dataset;
  $("#dataset-kpis").append(
    kpi("Patients", d.n_patients, `${d.n_adverse} adverse outcomes (${pct(d.n_adverse / d.n_patients, 1)})`),
    kpi("Clinical variables", d.n_raw_features, `${M.protocols.B.n_encoded_features} encoded features after preprocessing`),
    kpi("Clinical notes", d.notes_generated, `max ${d.max_note_tokens} Bio_ClinicalBERT tokens · ${d.truncated_notes} truncated`),
    kpi("NLP extraction", pct(M.nlp_extraction.precision, 1), `precision · recall ${pct(M.nlp_extraction.recall, 1)} (${M.nlp_extraction.n_values} values)`));
  function kpi(label, value, sub) { return el("div", { class: "card kpi" }, [el("span", { class: "kpi-label", text: label }), el("span", { class: "kpi-value", text: value }), el("span", { class: "kpi-sub", text: sub })]); }

  $("#proto").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    proto = b.dataset.p;
    $$("#proto button").forEach((x) => x.classList.toggle("active", x === b));
    renderAll();
  });

  function renderAll() {
    const P = M.protocols[proto];
    $("#proto-desc").textContent = `${P.info.name}: ${P.info.description}`;
    leaderboard(P); roc(P); compare(P); confusion(P); pipeline(P); params(P);
  }

  function leaderboard(P) {
    const keys = Object.keys(P.cv).sort((a, b) => P.cv[b].roc_auc.mean - P.cv[a].roc_auc.mean);
    const cols = [["accuracy", "Accuracy"], ["precision", "Precision"], ["recall", "Recall"], ["specificity", "Specificity"], ["f1", "F1"], ["roc_auc", "ROC-AUC"], ["mcc", "MCC"]];
    const best = {};
    cols.forEach(([c]) => (best[c] = Math.max(...keys.map((k) => P.cv[k][c].mean))));
    const hoBestAcc = Math.max(...keys.map((k) => P.holdout[k].accuracy));
    const hoBestAuc = Math.max(...keys.map((k) => P.holdout[k].roc_auc));
    const showPaper = proto === "A";
    const head = el("tr", {}, [el("th", { text: "Model" }), el("th", { text: "Family" }), ...cols.map(([, l]) => el("th", { class: "num", text: `CV ${l}` })),
      el("th", { class: "num", text: "Hold-out Acc" }), el("th", { class: "num", text: "Hold-out AUC" }), showPaper ? el("th", { class: "num", text: "Paper Acc / AUC" }) : null]);
    const body = keys.map((k) => {
      const c = P.cv[k], h = P.holdout[k], ref = M.paper_reference[k];
      const deployed = proto === "B" && k === M.deployment.default_model;
      return el("tr", { class: deployed ? "deployed" : "" }, [
        el("td", {}, [el("b", { text: name(k) }), deployed ? el("span", { class: "badge info", style: { marginLeft: "6px" }, text: "deployed" }) : null]),
        el("td", { class: "small muted", text: (M.catalog[k] || {}).family }),
        ...cols.map(([col]) => el("td", { class: `num${Math.abs(c[col].mean - best[col]) < 1e-9 ? " best" : ""}`, text: `${num(c[col].mean, 3)} ± ${num(c[col].std, 3)}` })),
        el("td", { class: `num${h.accuracy === hoBestAcc ? " best" : ""}`, text: num(h.accuracy, 4) }),
        el("td", { class: `num${h.roc_auc === hoBestAuc ? " best" : ""}`, text: num(h.roc_auc, 4) }),
        showPaper ? el("td", { class: "num muted", text: ref ? `${num(ref.accuracy, 4)} / ${num(ref.roc_auc, 4)}` : "–" }) : null,
      ]);
    });
    $("#leaderboard").replaceChildren(el("thead", {}, [head]), el("tbody", {}, body));
    $("#lb-sub").textContent = `${P.cv_folds} CV folds · hold-out n = ${P.holdout_size}`;
  }

  function roc(P) {
    const keys = Object.keys(P.roc).sort((a, b) => P.holdout[b].roc_auc - P.holdout[a].roc_auc);
    const box = $("#roc-models");
    const selected = new Set(["graft_fusion", "ensemble", "ft_transformer", "clinical_text", "random_forest", "xgboost"].filter((k) => keys.includes(k)));
    box.replaceChildren(...keys.map((k, i) => {
      const cb = el("input", { type: "checkbox", checked: selected.has(k) || null });
      cb.addEventListener("change", draw);
      cb.dataset.k = k;
      return el("label", {}, [cb, el("span", { style: { color: PALETTE[i % PALETTE.length], fontWeight: 700 }, text: "■" }), `${name(k)} (${num(P.holdout[k].roc_auc, 3)})`]);
    }));
    function draw() {
      const on = $$("#roc-models input").filter((c) => c.checked).map((c) => c.dataset.k);
      GG.chart($("#roc"), {
        type: "scatter",
        data: { datasets: [
          ...on.map((k) => ({ label: name(k), data: P.roc[k].fpr.map((x, i) => ({ x, y: P.roc[k].tpr[i] })), showLine: true, borderColor: PALETTE[keys.indexOf(k) % PALETTE.length], pointRadius: 0, borderWidth: 2, stepped: true })),
          { label: "Chance", data: [{ x: 0, y: 0 }, { x: 1, y: 1 }], showLine: true, borderColor: GG.css("--border"), borderDash: [5, 5], pointRadius: 0 },
        ] },
        options: { responsive: true, maintainAspectRatio: false, animation: false, plugins: { legend: { display: false } },
          scales: { x: { min: 0, max: 1, title: { display: true, text: "False positive rate" } }, y: { min: 0, max: 1, title: { display: true, text: "True positive rate" } } } },
      });
    }
    draw();
  }

  function compare(P) {
    const keys = Object.keys(P.cv).sort((a, b) => P.cv[b].roc_auc.mean - P.cv[a].roc_auc.mean);
    const datasets = [
      { label: "CV accuracy", data: keys.map((k) => +(P.cv[k].accuracy.mean * 100).toFixed(1)), backgroundColor: GG.css("--primary"), borderRadius: 3 },
      { label: "CV ROC-AUC", data: keys.map((k) => +(P.cv[k].roc_auc.mean * 100).toFixed(1)), backgroundColor: GG.css("--accent"), borderRadius: 3 },
    ];
    if (proto === "A") datasets.push({ label: "Base paper accuracy (Table 7)", data: keys.map((k) => (M.paper_reference[k] ? +(M.paper_reference[k].accuracy * 100).toFixed(1) : null)), backgroundColor: GG.css("--mid"), borderRadius: 3 });
    $("#cmp-sub").textContent = proto === "A" ? "vs. values reported in the base paper" : "leakage-free protocol";
    GG.chart($("#compare"), { type: "bar", data: { labels: keys.map(name), datasets },
      options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { position: "bottom" } }, scales: { y: { min: 40, max: 100, title: { display: true, text: "%" } }, x: { ticks: { maxRotation: 50, minRotation: 30, font: { size: 10 } } } } } });
  }

  const cmSel = $("#cm-model");
  cmSel.addEventListener("change", () => confusion(M.protocols[proto]));
  function confusion(P) {
    const keys = Object.keys(P.holdout);
    if (!cmSel.options.length || !keys.includes(cmSel.value)) {
      cmSel.replaceChildren(...keys.map((k) => el("option", { value: k, text: name(k) })));
      cmSel.value = keys.includes(M.deployment.default_model) ? M.deployment.default_model : keys[0];
    }
    const h = P.holdout[cmSel.value];
    const [[tn, fp], [fn, tp]] = h.confusion;
    $("#cm").replaceChildren(
      el("div", { class: "cm" }, [
        el("div"), el("div", { class: "h", text: "Pred. Low-Risk" }), el("div", { class: "h", text: "Pred. High-Risk" }),
        el("div", { class: "h", text: "Actual Low" }), el("div", { class: "tn" }, [el("div", { class: "v", text: tn }), "TN"]), el("div", { class: "fp" }, [el("div", { class: "v", text: fp }), "FP"]),
        el("div", { class: "h", text: "Actual High" }), el("div", { class: "fn" }, [el("div", { class: "v", text: fn }), "FN"]), el("div", { class: "tp" }, [el("div", { class: "v", text: tp }), "TP"]),
      ]),
      el("table", { class: "table", style: { marginTop: "10px" } }, [el("tbody", {}, ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "pr_auc", "mcc", "brier"].map((m) =>
        el("tr", {}, [el("td", { text: m.replace("_", "-").toUpperCase() }), el("td", { class: "num", text: num(h[m], 4) })])))]));
  }

  function pipeline(P) {
    const rows = Object.values(P.pipeline);
    $("#pipeline").replaceChildren(
      el("thead", {}, [el("tr", {}, ["Pipeline", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "MCC"].map((t, i) => el("th", { class: i ? "num" : "", text: t })))]),
      el("tbody", {}, rows.map((r) => el("tr", {}, [el("td", { text: r.name }), ...["accuracy", "precision", "recall", "f1", "roc_auc", "mcc"].map((m) => el("td", { class: "num", text: num(r[m], 4) }))]))));
  }

  function params(P) {
    $("#params").replaceChildren(el("tbody", {}, Object.entries(P.best_params).map(([k, v]) => el("tr", {}, [el("td", {}, [el("b", { text: name(k) })]),
      el("td", { class: "mono", text: Object.entries(v).map(([a, b]) => `${a}=${b}`).join(", ") })]))));
  }

  // importance (deployment, protocol B)
  const impSel = $("#imp-model");
  const shapModels = Object.keys(M.global_importance.shap);
  impSel.append(...shapModels.map((k) => el("option", { value: k, text: `${name(k)} · SHAP` })), el("option", { value: "__rf", text: "Random Forest · impurity importance" }));
  impSel.addEventListener("change", importance);
  function importance() {
    const k = impSel.value;
    const pairs = (k === "__rf" ? M.global_importance.rf_native : M.global_importance.shap[k]).slice(0, 15);
    const scale = k === "__rf" ? 1 : 100;
    GG.chart($("#importance"), { type: "bar",
      data: { labels: pairs.map(([f]) => labels[f] || f), datasets: [{ data: pairs.map(([, v]) => +(v * scale).toFixed(3)), backgroundColor: GG.css("--primary"), borderRadius: 4 }] },
      options: { indexAxis: "y", responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: { x: { title: { display: true, text: k === "__rf" ? "Mean decrease in impurity" : "Mean |SHAP| (pts)" } }, y: { ticks: { autoSkip: false, font: { size: 11 } } } } } });
  }

  // NLP table
  const nlp = M.nlp_extraction;
  $("#nlp-sub").textContent = `precision ${pct(nlp.precision, 2)} · recall ${pct(nlp.recall, 2)}`;
  $("#nlp").replaceChildren(el("thead", {}, [el("tr", {}, [el("th", { text: "Variable" }), el("th", { class: "num", text: "Precision" }), el("th", { class: "num", text: "Recall" })])]),
    el("tbody", {}, Object.entries(nlp.per_field).map(([f, v]) => el("tr", {}, [el("td", { text: labels[f] || f }), el("td", { class: "num", text: v.precision === null ? "–" : pct(v.precision, 1) }), el("td", { class: "num", text: pct(v.recall, 1) })]))));

  renderAll();
  importance();
  document.addEventListener("gg:theme", () => { renderAll(); importance(); });
})();
