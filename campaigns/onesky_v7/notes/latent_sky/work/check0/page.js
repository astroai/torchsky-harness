// Charts of the report. Data arrive as window.REPORT = {charts: {id: spec}}; every <figure data-chart="id"> is drawn from its spec.
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  function el(name, attrs, text) {
    const e = document.createElementNS(NS, name);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.textContent = text;
    return e;
  }
  function h(name, cls, text) {
    const e = document.createElement(name);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  }
  function fmt(v) {
    if (v === null || v === undefined || !isFinite(v)) return "–";
    const a = Math.abs(v);
    if (a >= 1000) return Math.round(v).toLocaleString("en-CA");
    if (a >= 100) return v.toFixed(0);
    if (a >= 10) return v.toFixed(1);
    return v.toFixed(2);
  }
  function logTicks(lo, hi) {
    const out = [];
    for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++)
      for (const m of [1, 2, 5]) { const v = m * Math.pow(10, e); if (v >= lo * 0.999 && v <= hi * 1.001) out.push(v); }
    return out;
  }
  function linTicks(lo, hi, n) {
    const raw = (hi - lo) / n, p = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * p).find((s) => s >= raw) || 10 * p;
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  }
  function legend(fig, series, kind) {
    const box = h("div", "legend");
    for (const s of series) {
      const item = h("span", "legend-item");
      const key = h("span", kind === "dot" ? "key-dot" : "key-line");
      key.style.background = css(s.color);
      item.appendChild(key);
      item.appendChild(h("span", "", s.name));
      box.appendChild(item);
    }
    fig.appendChild(box);
  }
  function tableView(fig, head, rows) {
    const d = h("details", "table-view");
    d.appendChild(h("summary", "", "The numbers"));
    const wrap = h("div", "table-scroll"), t = h("table"), thead = h("thead"), tr = h("tr");
    head.forEach((x) => tr.appendChild(h("th", "", x)));
    thead.appendChild(tr); t.appendChild(thead);
    const tb = h("tbody");
    rows.forEach((r) => { const row = h("tr"); r.forEach((x, i) => row.appendChild(h(i ? "td" : "th", "", x))); tb.appendChild(row); });
    t.appendChild(tb); wrap.appendChild(t); d.appendChild(wrap); fig.appendChild(d);
  }
  function tooltip(plot) { const t = h("div", "tip"); t.hidden = true; plot.appendChild(t); return t; }
  function place(tip, plot, x, y) {
    tip.hidden = false;
    const w = tip.offsetWidth, W = plot.clientWidth;
    tip.style.left = Math.max(4, Math.min(W - w - 4, x + 14 + w > W ? x - w - 14 : x + 14)) + "px";
    tip.style.top = Math.max(4, y - 10) + "px";
  }

  // ---- lines over ordered classes (or over a count), one y axis
  function lineChart(fig, spec) {
    const plot = fig.querySelector(".plot"); plot.textContent = "";
    const W = Math.max(300, plot.clientWidth), narrow = W < 600, H = narrow ? 300 : 340;
    const m = { l: 48, r: narrow ? 14 : 168, t: 14, b: 44 };
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img", "aria-label": spec.aria });
    const xs = spec.x, n = xs.length, vals = [];
    spec.series.forEach((s) => s.values.forEach((v) => { if (v !== null) vals.push(v); }));
    (spec.refs || []).forEach((r) => vals.push(r.y));
    let lo = Math.min.apply(null, vals), hi = Math.max.apply(null, vals);
    let Y, ticks;
    if (spec.log) {
      lo = Math.pow(10, Math.floor(Math.log10(lo) * 4) / 4) * 0.9; hi = hi * 1.25;
      const a = Math.log(lo), b = Math.log(hi);
      Y = (v) => m.t + (1 - (Math.log(v) - a) / (b - a)) * (H - m.t - m.b);
      ticks = logTicks(lo, hi);
    } else {
      const pad = (hi - lo) * 0.12 || 0.1; lo = spec.signed ? lo - pad : Math.max(0, lo - pad); hi += pad;
      Y = (v) => m.t + (1 - (v - lo) / (hi - lo)) * (H - m.t - m.b);
      ticks = linTicks(lo, hi, 5);
    }
    const X = (i) => m.l + 18 + (i * (W - m.l - m.r - 36)) / Math.max(1, n - 1);
    const grid = css("--grid"), axis = css("--axis"), muted = css("--muted"), ink2 = css("--ink-2"), surf = css("--surface");
    ticks.forEach((t) => {
      svg.appendChild(el("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), stroke: grid, "stroke-width": 1 }));
      svg.appendChild(el("text", { x: m.l - 8, y: Y(t) + 4, "text-anchor": "end", fill: muted, "font-size": 11 }, fmt(t).replace(/\.00$/, "").replace(/\.0$/, "")));
    });
    svg.appendChild(el("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, stroke: axis, "stroke-width": 1 }));
    xs.forEach((lab, i) => svg.appendChild(el("text", { x: X(i), y: H - m.b + 17, "text-anchor": "middle", fill: muted, "font-size": 11 }, lab)));
    svg.appendChild(el("text", { x: (m.l + W - m.r) / 2, y: H - 6, "text-anchor": "middle", fill: muted, "font-size": 11 }, spec.xTitle));
    (spec.refs || []).forEach((r) => {
      svg.appendChild(el("line", { x1: m.l, x2: W - m.r, y1: Y(r.y), y2: Y(r.y), stroke: axis, "stroke-width": 1 }));
      svg.appendChild(el("text", { x: W - m.r - 6, y: Y(r.y) - 5, "text-anchor": "end", fill: muted, "font-size": 11 }, r.label));
    });
    const ends = [];
    spec.series.forEach((s) => {
      const col = css(s.color);
      let d = "", pen = false, last = null;
      s.values.forEach((v, i) => { if (v === null) { pen = false; return; } d += (pen ? "L" : "M") + X(i).toFixed(1) + " " + Y(v).toFixed(1); pen = true; last = i; });
      svg.appendChild(el("path", { d, fill: "none", stroke: col, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }));
      s.values.forEach((v, i) => { if (v !== null) svg.appendChild(el("circle", { cx: X(i), cy: Y(v), r: 4, fill: col, stroke: surf, "stroke-width": 2 })); });
      if (last !== null) ends.push({ s, col, x: X(last), y: Y(s.values[last]) });
    });
    if (!narrow) {
      ends.sort((a, b) => a.y - b.y);
      let prev = -1e9;
      ends.forEach((e) => { e.ly = Math.max(e.y, prev + 15); prev = e.ly; });
      let over = prev - (H - m.b - 2);
      if (over > 0) for (let i = ends.length - 1; i >= 0; i--) { ends[i].ly -= over; if (i && ends[i].ly - ends[i - 1].ly >= 15) break; }
      ends.forEach((e) => {
        const lx = W - m.r + 14;
        if (Math.abs(e.ly - e.y) > 3 || e.x < W - m.r - 30) svg.appendChild(el("line", { x1: e.x + 6, y1: e.y, x2: lx - 3, y2: e.ly, stroke: muted, "stroke-width": 1 }));
        svg.appendChild(el("line", { x1: lx, x2: lx + 12, y1: e.ly, y2: e.ly, stroke: e.col, "stroke-width": 2, "stroke-linecap": "round" }));
        svg.appendChild(el("text", { x: lx + 17, y: e.ly + 4, fill: ink2, "font-size": 11.5 }, e.s.short || e.s.name));
      });
    }
    const cross = el("line", { y1: m.t, y2: H - m.b, stroke: axis, "stroke-width": 1, visibility: "hidden" });
    svg.appendChild(cross);
    const hit = el("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent", tabindex: 0 });
    hit.setAttribute("aria-label", "Move over the chart, or use the left and right arrow keys, to read each class");
    svg.appendChild(hit);
    plot.appendChild(svg);
    const tip = tooltip(plot);
    let cur = -1;
    function show(i, py) {
      cur = i; cross.setAttribute("x1", X(i)); cross.setAttribute("x2", X(i)); cross.setAttribute("visibility", "visible");
      tip.textContent = "";
      tip.appendChild(h("div", "tip-head", (spec.xPrefix || "") + xs[i]));
      spec.series.forEach((s) => {
        const row = h("div", "tip-row"), key = h("span", "key-line");
        key.style.background = css(s.color);
        row.appendChild(key);
        let txt = fmt(s.values[i]);
        row.appendChild(h("strong", "", txt));
        if (s.lo && s.lo[i] !== null && s.lo[i] !== undefined) row.appendChild(h("span", "tip-ci", `${fmt(s.lo[i])} to ${fmt(s.hi[i])}`));
        row.appendChild(h("span", "tip-name", s.name));
        tip.appendChild(row);
      });
      place(tip, plot, X(i), py);
    }
    function hide() { cross.setAttribute("visibility", "hidden"); tip.hidden = true; cur = -1; }
    hit.addEventListener("pointermove", (ev) => {
      const r = svg.getBoundingClientRect(), px = ((ev.clientX - r.left) * W) / r.width;
      let best = 0; for (let i = 1; i < n; i++) if (Math.abs(X(i) - px) < Math.abs(X(best) - px)) best = i;
      show(best, ((ev.clientY - r.top) * H) / r.height);
    });
    hit.addEventListener("pointerleave", hide);
    hit.addEventListener("blur", hide);
    hit.addEventListener("focus", () => show(0, m.t + 20));
    hit.addEventListener("keydown", (ev) => {
      if (ev.key === "ArrowRight") { show(Math.min(n - 1, cur + 1), m.t + 20); ev.preventDefault(); }
      if (ev.key === "ArrowLeft") { show(Math.max(0, cur - 1), m.t + 20); ev.preventDefault(); }
    });
  }

  // ---- one value with its interval per row
  function intervalChart(fig, spec) {
    const plot = fig.querySelector(".plot"); plot.textContent = "";
    const W = Math.max(300, plot.clientWidth), narrow = W < 600, rh = narrow ? 40 : 26;
    const m = { l: narrow ? 10 : 268, r: 54, t: 8, b: 34 }, rows = spec.rows, H = m.t + m.b + rows.length * rh;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img", "aria-label": spec.aria });
    const all = []; rows.forEach((r) => { all.push(r.lo === null ? r.value : r.lo, r.hi === null ? r.value : r.hi); });
    const lo = Math.min.apply(null, all) * 0.97, hi = Math.max.apply(null, all) * 1.03;
    const X = (v) => m.l + ((v - lo) / (hi - lo)) * (W - m.l - m.r);
    const grid = css("--grid"), axis = css("--axis"), muted = css("--muted"), ink = css("--ink"), ink2 = css("--ink-2"), surf = css("--surface");
    linTicks(lo, hi, narrow ? 4 : 7).forEach((t) => {
      svg.appendChild(el("line", { x1: X(t), x2: X(t), y1: m.t, y2: H - m.b, stroke: grid, "stroke-width": 1 }));
      svg.appendChild(el("text", { x: X(t), y: H - m.b + 15, "text-anchor": "middle", fill: muted, "font-size": 11 }, String(t)));
    });
    svg.appendChild(el("text", { x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle", fill: muted, "font-size": 11 }, spec.xTitle));
    (spec.refs || []).forEach((r) => {
      svg.appendChild(el("line", { x1: X(r.x), x2: X(r.x), y1: m.t, y2: H - m.b, stroke: axis, "stroke-width": 1.5 }));
    });
    const tip = h("div", "tip"); tip.hidden = true;
    rows.forEach((r, i) => {
      const y = m.t + i * rh + (narrow ? rh - 11 : rh / 2), col = css(r.color);
      const g = el("g", { tabindex: 0 });
      g.setAttribute("aria-label", `${r.label}: ${fmt(r.value)}` + (r.lo !== null ? `, interval ${fmt(r.lo)} to ${fmt(r.hi)}` : ""));
      g.appendChild(el("rect", { x: 0, y: m.t + i * rh, width: W, height: rh, fill: "transparent" }));
      if (narrow) g.appendChild(el("text", { x: m.l, y: m.t + i * rh + 14, fill: ink2, "font-size": 11.5 }, r.label));
      else g.appendChild(el("text", { x: m.l - 12, y: y + 4, "text-anchor": "end", fill: ink2, "font-size": 12 }, r.label));
      if (r.lo !== null) g.appendChild(el("line", { x1: X(r.lo), x2: X(r.hi), y1: y, y2: y, stroke: col, "stroke-width": 2, "stroke-linecap": "round" }));
      g.appendChild(el("circle", { cx: X(r.value), cy: y, r: 5, fill: col, stroke: surf, "stroke-width": 2 }));
      g.appendChild(el("text", { x: W - 6, y: y + 4, "text-anchor": "end", fill: ink, "font-size": 12, "font-weight": 600 }, fmt(r.value)));
      const on = () => {
        tip.textContent = "";
        tip.appendChild(h("div", "tip-head", r.label));
        const row = h("div", "tip-row"); row.appendChild(h("strong", "", fmt(r.value)));
        if (r.lo !== null) row.appendChild(h("span", "tip-ci", `68% interval ${fmt(r.lo)} to ${fmt(r.hi)}`));
        tip.appendChild(row);
        if (r.note) tip.appendChild(h("div", "tip-note", r.note));
        place(tip, plot, X(r.value), y - 4);
      };
      g.addEventListener("pointermove", on); g.addEventListener("focus", on);
      g.addEventListener("pointerleave", () => { tip.hidden = true; }); g.addEventListener("blur", () => { tip.hidden = true; });
      svg.appendChild(g);
    });
    plot.appendChild(svg); plot.appendChild(tip);
  }

  function draw() {
    document.querySelectorAll("figure[data-chart]").forEach((fig) => {
      const spec = window.REPORT.charts[fig.dataset.chart];
      if (!spec) return;
      if (!fig.dataset.built) {
        fig.dataset.built = "1";
        const fams = spec.kind === "interval" ? spec.families : spec.series;
        if (fams && fams.length > 1) legend(fig, fams, spec.kind === "interval" ? "dot" : "line");
        fig.appendChild(h("div", "plot"));
        if (spec.kind === "interval") {
          tableView(fig, ["Fit", "Score", "68% interval"], spec.rows.map((r) => [r.label, fmt(r.value), r.lo === null ? "–" : `${fmt(r.lo)} to ${fmt(r.hi)}`]));
        } else {
          tableView(fig, [spec.xTitle].concat(spec.series.map((s) => s.name)), spec.x.map((x, i) => [x].concat(spec.series.map((s) => fmt(s.values[i])))));
        }
        const cap = fig.querySelector("figcaption"); if (cap) fig.appendChild(cap);
      }
      (spec.kind === "interval" ? intervalChart : lineChart)(fig, spec);
    });
  }
  let t = null;
  window.addEventListener("resize", () => { clearTimeout(t); t = setTimeout(draw, 120); });
  const mq = window.matchMedia("(prefers-color-scheme: dark)");
  if (mq.addEventListener) mq.addEventListener("change", draw);
  new MutationObserver(draw).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  draw();
})();
