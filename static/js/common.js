/* GraftGuard AI - shared front-end helpers (window.GG) */
(function () {
  "use strict";
  const GG = {};

  // ------------------------------------------------------------------ DOM + formatting
  GG.$ = (sel, root = document) => root.querySelector(sel);
  GG.$$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  GG.el = function (tag, attrs = {}, children = []) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "class") node.className = v;
      else if (k === "text") node.textContent = v;
      else if (k === "html") node.innerHTML = v; // only used with static markup
      else if (k === "style" && typeof v === "object") Object.assign(node.style, v);
      else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
      else if (k === "dataset") Object.assign(node.dataset, v);
      else node.setAttribute(k, v === true ? "" : v);
    }
    for (const c of [].concat(children)) {
      if (c === null || c === undefined || c === false) continue;
      node.append(c instanceof Node ? c : document.createTextNode(String(c)));
    }
    return node;
  };
  GG.pct = (p, d = 1) => (p === null || p === undefined || isNaN(p) ? "–" : (p * 100).toFixed(d) + "%");
  GG.num = (v, d = 3) => (v === null || v === undefined || isNaN(v) ? "–" : Number(v).toFixed(d));
  GG.band = (p, meta) => {
    const b = (meta && meta.borderline) || [0.4, 0.6];
    return p >= b[1] ? "high" : p <= b[0] ? "low" : "borderline";
  };
  GG.bandColor = (band) => GG.css(band === "high" ? "--high" : band === "low" ? "--low" : "--mid");
  GG.css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  GG.badge = (label, band) => GG.el("span", { class: `badge ${band || "neutral"}`, text: label });
  GG.riskBadge = (p, label, meta) => {
    const band = GG.band(p, meta);
    return GG.badge(`${label || (p >= 0.5 ? "High-Risk" : "Low-Risk")} · ${GG.pct(p, 0)}`, band);
  };
  GG.fmtDate = (s) => {
    if (!s) return "–";
    const d = new Date(s.replace(" ", "T") + (s.includes("Z") || s.includes("+") ? "" : "Z"));
    return isNaN(d) ? s : d.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
  };
  GG.debounce = (fn, ms) => {
    let t;
    return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); };
  };

  // ------------------------------------------------------------------ API
  GG.api = async function (path, opts = {}) {
    const init = { method: opts.method || "GET", headers: {}, signal: opts.signal };
    if (opts.body instanceof FormData) init.body = opts.body;
    else if (opts.body !== undefined) {
      init.headers["Content-Type"] = "application/json";
      init.body = JSON.stringify(opts.body);
    }
    const res = await fetch(path, init);
    let data = null;
    const ct = res.headers.get("content-type") || "";
    if (ct.includes("application/json")) data = await res.json();
    if (!res.ok) throw new Error((data && data.error) || `Request failed (${res.status})`);
    return data;
  };
  let metaPromise = null;
  GG.meta = () => (metaPromise = metaPromise || GG.api("/api/meta"));

  // ------------------------------------------------------------------ toasts, modals, theme
  GG.toast = function (msg, type = "info", ms = 3800) {
    const t = GG.el("div", { class: `toast ${type}`, role: "status" }, [msg]);
    GG.$("#toasts").append(t);
    setTimeout(() => t.remove(), ms);
  };
  GG.openModal = (id) => { const d = document.getElementById(id); if (d && !d.open) d.showModal(); return d; };
  document.addEventListener("click", (e) => {
    const c = e.target.closest("[data-close]");
    if (c) c.closest("dialog").close();
  });
  GG.$("#theme-toggle").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("gg-theme", next); } catch (e) { /* ignore */ }
    document.dispatchEvent(new CustomEvent("gg:theme"));
  });
  GG.$("#shortcuts-link").addEventListener("click", (e) => { e.preventDefault(); GG.openModal("shortcuts-modal"); });

  const NAV = ["/", "/assess", "/whatif", "/batch", "/patients", "/models", "/about"];
  document.addEventListener("keydown", (e) => {
    const typing = /INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName);
    if (e.altKey && /^[1-7]$/.test(e.key)) { e.preventDefault(); location.href = NAV[+e.key - 1]; }
    else if (!typing && e.key === "?") { GG.openModal("shortcuts-modal"); }
    else if (!typing && e.key === "/") {
      const s = GG.$("input[type=search]");
      if (s) { e.preventDefault(); s.focus(); }
    }
  });

  // ------------------------------------------------------------------ session state (assess <-> what-if)
  GG.saveState = (s) => { try { sessionStorage.setItem("gg-state", JSON.stringify(s)); } catch (e) { /* quota */ } };
  GG.loadState = () => { try { return JSON.parse(sessionStorage.getItem("gg-state") || "null"); } catch (e) { return null; } };

  // ------------------------------------------------------------------ status pills
  GG.meta().then((m) => {
    const set = (id, ok, text, title) => {
      const p = GG.$(id);
      p.replaceChildren(GG.el("span", { class: `dot ${ok === true ? "ok" : ok === "warn" ? "warn" : "off"}` }), text);
      if (title) p.title = title;
    };
    if (m.error) {
      set("#pill-model", false, "Models not trained");
      const b = GG.$("#global-banner");
      b.hidden = false;
      b.replaceChildren("Model artifacts not found. Train the models first: ", GG.el("code", { text: "python -m ml.train" }), " then restart the app.");
      return;
    }
    const def = m.models.find((x) => x.key === m.default_model);
    set("#pill-model", true, def ? def.name : "Model ready", `Deployed ${m.models.length} models · trained ${m.trained_at || ""}`);
    set("#pill-lm", m.language_model.error ? false : m.language_model.loaded ? true : "warn",
      m.language_model.error ? "ClinicalBERT unavailable" : m.language_model.loaded ? "ClinicalBERT ready" : "ClinicalBERT (lazy load)",
      m.language_model.error || m.language_model.name);
    set("#pill-llm", m.llm.enabled ? true : false, m.llm.enabled ? "Clinical LLM · Active" : "Clinical LLM · Not configured",
      m.llm.enabled ? "LLM-assisted extraction, explanations and case Q&A available" : "Configure an LLM API key to enable LLM-assisted extraction, explanations and case Q&A");
  }).catch(() => {});

  // ------------------------------------------------------------------ gauge
  GG.gauge = function (container, p, opts = {}) {
    const band = GG.band(p, opts.meta);
    const color = GG.bandColor(band);
    const r = 80, cx = 100, cy = 95, len = Math.PI * r;
    const svgNS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("viewBox", "0 0 200 120");
    const arc = (stroke, dash) => {
      const path = document.createElementNS(svgNS, "path");
      path.setAttribute("d", `M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}`);
      path.setAttribute("fill", "none");
      path.setAttribute("stroke", stroke);
      path.setAttribute("stroke-width", "16");
      path.setAttribute("stroke-linecap", "round");
      if (dash !== undefined) {
        path.setAttribute("stroke-dasharray", `${dash} ${len}`);
        path.style.transition = "stroke-dasharray .6s ease";
      }
      return path;
    };
    svg.append(arc(GG.css("--surface-2") || "#eee"));
    const fg = arc(color, 0);
    svg.append(fg);
    const thr = document.createElementNS(svgNS, "line");
    const ang = Math.PI * (1 - (opts.threshold || 0.5));
    thr.setAttribute("x1", cx + (r - 12) * Math.cos(ang)); thr.setAttribute("y1", cy - (r - 12) * Math.sin(ang));
    thr.setAttribute("x2", cx + (r + 12) * Math.cos(ang)); thr.setAttribute("y2", cy - (r + 12) * Math.sin(ang));
    thr.setAttribute("stroke", GG.css("--muted")); thr.setAttribute("stroke-width", "2");
    svg.append(thr);
    const txt = document.createElementNS(svgNS, "text");
    txt.setAttribute("x", cx); txt.setAttribute("y", cy - 8); txt.setAttribute("text-anchor", "middle");
    txt.setAttribute("class", "g-val"); txt.setAttribute("fill", color);
    txt.textContent = GG.pct(p, opts.decimals ?? 0);
    svg.append(txt);
    const sub = document.createElementNS(svgNS, "text");
    sub.setAttribute("x", cx); sub.setAttribute("y", cy + 16); sub.setAttribute("text-anchor", "middle");
    sub.setAttribute("font-size", "10"); sub.setAttribute("fill", GG.css("--muted"));
    sub.textContent = opts.caption || "predicted risk";
    svg.append(sub);
    container.replaceChildren(svg);
    requestAnimationFrame(() => requestAnimationFrame(() => fg.setAttribute("stroke-dasharray", `${Math.max(0.001, p) * len} ${len}`)));
  };

  // ------------------------------------------------------------------ charts
  GG.chart = function (canvas, config) {
    if (canvas._chart) canvas._chart.destroy();
    const text = GG.css("--muted"), grid = GG.css("--border");
    Chart.defaults.color = text;
    Chart.defaults.borderColor = grid;
    Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
    canvas._chart = new Chart(canvas, config);
    return canvas._chart;
  };
  GG.shapChart = function (canvas, contributions, topN = 12) {
    const items = contributions.slice(0, topN).reverse();
    canvas.parentElement.style.height = `${Math.max(180, items.length * 28 + 40)}px`;
    const high = GG.css("--high"), low = GG.css("--info");
    return GG.chart(canvas, {
      type: "bar",
      data: {
        labels: items.map((c) => `${c.label} = ${c.display}`),
        datasets: [{ data: items.map((c) => +(c.phi * 100).toFixed(2)), backgroundColor: items.map((c) => (c.phi >= 0 ? high : low)), borderRadius: 4, barPercentage: 0.75 }],
      },
      options: {
        indexAxis: "y", responsive: true, maintainAspectRatio: false, animation: { duration: 300 },
        plugins: {
          legend: { display: false },
          tooltip: { callbacks: { label: (ctx) => { const c = items[ctx.dataIndex]; return `${c.phi >= 0 ? "+" : ""}${(c.phi * 100).toFixed(2)} pts risk · source: ${c.source}`; } } },
        },
        scales: { x: { title: { display: true, text: "Contribution to predicted risk (percentage points)" }, grid: { color: GG.css("--border") } }, y: { grid: { display: false }, ticks: { autoSkip: false, font: { size: 11 } } } },
      },
    });
  };

  // ------------------------------------------------------------------ note highlighting (safe DOM building)
  GG.renderNote = function (container, text, spans, mode) {
    container.replaceChildren();
    const sorted = (spans || []).filter((s) => s.end > s.start).sort((a, b) => a.start - b.start || b.end - a.end);
    let cursor = 0;
    for (const s of sorted) {
      if (s.start < cursor) continue;
      if (mode === "ig" && Math.abs(s.score) < 0.06) continue;
      if (mode === "attention" && s.score < 0.08) continue;
      container.append(document.createTextNode(text.slice(cursor, s.start)));
      const m = document.createElement("mark");
      m.textContent = text.slice(s.start, s.end);
      if (mode === "ig") {
        const a = Math.min(1, Math.abs(s.score)) * 0.6 + 0.08;
        m.style.background = s.score > 0 ? `rgba(220,38,38,${a})` : `rgba(37,99,235,${a})`;
        m.title = `${s.score > 0 ? "raises" : "lowers"} risk · attribution ${s.score.toFixed(3)}`;
      } else if (mode === "attention") {
        m.style.background = `rgba(124,58,237,${Math.min(1, s.score) * 0.55 + 0.05})`;
        m.title = `attention ${s.score.toFixed(3)}`;
      } else {
        m.className = `ent cat-${s.category}${s.negated ? " neg" : ""}`;
        m.title = `${s.label}${s.negated ? " (negated)" : ""}${s.value !== null && s.value !== undefined ? " → " + s.value : ""}`;
      }
      container.append(m);
      cursor = s.end;
    }
    container.append(document.createTextNode(text.slice(cursor)));
  };

  // ------------------------------------------------------------------ narrative rendering
  GG.renderNarrative = function (container, text) {
    container.replaceChildren();
    let list = null;
    for (const raw of text.split(/\r?\n/)) {
      const line = raw.replace(/\*\*/g, "").trim();
      if (!line) { list = null; continue; }
      const bullet = line.match(/^[-*•]\s+(.*)/) || line.match(/^\d+\.\s+(.*)/);
      if (bullet) {
        if (!list) { list = GG.el("ul"); container.append(list); }
        list.append(GG.el("li", { text: bullet[1] }));
      } else if (/^#+\s*/.test(line) || (line.length < 48 && !/[.:]$/.test(line))) {
        list = null;
        container.append(GG.el("h4", { text: line.replace(/^#+\s*/, "") }));
      } else {
        list = null;
        container.append(GG.el("p", { text: line }));
      }
    }
  };

  // ------------------------------------------------------------------ model select
  GG.fillModelSelect = function (select, meta, selected) {
    select.replaceChildren();
    const families = {};
    for (const m of meta.models) (families[m.family] = families[m.family] || []).push(m);
    for (const [fam, models] of Object.entries(families)) {
      const g = GG.el("optgroup", { label: fam });
      for (const m of models) {
        g.append(GG.el("option", { value: m.key, text: `${m.name}${m.key === meta.default_model ? " ★" : ""} — CV AUC ${GG.num(m.cv_auc, 3)}` }));
      }
      select.append(g);
    }
    select.value = selected && meta.models.some((m) => m.key === selected) ? selected : meta.default_model;
  };

  window.GG = GG;
})();
