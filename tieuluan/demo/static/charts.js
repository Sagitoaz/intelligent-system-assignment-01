// Biểu đồ SVG nhỏ, không dùng thư viện ngoài: đường, thanh ngang, đồ thị nút–cạnh. Biểu đồ nào cũng có chú thích khi rê chuột và bảng số.
const NS = "http://www.w3.org/2000/svg";

/** Tạo phần tử HTML: h("div", {class: "card", onclick: f}, con1, "chữ", ...). Chữ luôn được chèn dạng text nên không lo mã độc. */
export function h(tag, props = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k in el && k !== "list" && k !== "style") el[k] = v;
    else if (v !== false && v != null) el.setAttribute(k === "class" ? "class" : k, v);
  }
  el.append(...kids.flat().filter(k => k != null && k !== false));
  return el;
}
function s(tag, attrs = {}, text) {
  const el = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (text != null) el.textContent = text;
  return el;
}
export const num = (v, d = 1) => v == null ? "–" : v.toLocaleString("vi-VN", {minimumFractionDigits: d, maximumFractionDigits: d});
export const pct = (v, d = 1) => v == null ? "–" : num(100 * v, d) + "%";

const tipBox = () => document.getElementById("tip");
function tip(el, text) {
  el.addEventListener("pointermove", e => showTip(e, typeof text === "function" ? text(e) : text));
  el.addEventListener("pointerleave", () => { tipBox().hidden = true; });
}
export function showTip(e, text) {
  const t = tipBox();
  t.textContent = text; t.hidden = false;
  t.style.left = Math.min(e.clientX + 14, innerWidth - t.offsetWidth - 8) + "px";
  t.style.top = Math.max(8, Math.min(e.clientY + 16, innerHeight - t.offsetHeight - 8)) + "px";
}

export function table(head, rows, numeric = []) {
  const cls = i => numeric.includes(i) ? "num" : "";
  return h("table", {}, h("thead", {}, h("tr", {}, head.map((t, i) => h("th", {class: cls(i)}, t)))),
    h("tbody", {}, rows.map(r => h("tr", {}, r.map((c, i) => h("td", {class: cls(i)}, c ?? "–"))))));
}
const asTable = (head, rows) => h("details", {}, h("summary", {}, "Xem bảng số"), h("div", {class: "scroll"}, table(head, rows, head.map((_, i) => i).slice(1))));

function ticks(lo, hi, n = 5) {
  const raw = (hi - lo) / n, p = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 5, 10].map(m => m * p).find(v => v >= raw);
  const out = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-6; v += step) out.push(+v.toPrecision(12));
  return out;
}

/** series: [{name, y, color, dash, width}]; hline/vline: {at, label}; point: {x, y, label}. Chuỗi cùng tên chỉ hiện một lần trong chú giải. */
export function line({x, series, xLabel, yLabel, fmt = v => num(v), xFmt = v => String(v), yMin, yMax, hline, vline, point, height = 300, tipNames}) {
  const W = 760, H = height, L = 62, R = 18, T = 14, B = 44;
  const all = series.flatMap(q => q.y).filter(v => v != null).concat(hline ? [hline.at] : []);
  let lo = yMin ?? Math.min(...all), hi = yMax ?? Math.max(...all);
  if (hi === lo) { hi += 1; lo -= 1; }
  const pad = (hi - lo) * .06;
  if (yMin == null) lo -= pad;
  if (yMax == null) hi += pad;
  const x0 = x[0], x1 = x[x.length - 1], X = v => L + (v - x0) / (x1 - x0) * (W - L - R), Y = v => T + (hi - v) / (hi - lo) * (H - T - B);
  const svg = s("svg", {viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${yLabel} theo ${xLabel}`});
  for (const t of ticks(lo, hi)) svg.append(s("line", {x1: L, x2: W - R, y1: Y(t), y2: Y(t), stroke: "var(--grid)"}), s("text", {x: L - 8, y: Y(t) + 4, "text-anchor": "end"}, fmt(t)));
  for (const t of ticks(x0, x1, 8)) svg.append(s("text", {x: X(t), y: H - B + 18, "text-anchor": "middle"}, xFmt(t)));
  svg.append(s("text", {x: (L + W - R) / 2, y: H - 6, "text-anchor": "middle"}, xLabel));
  if (hline) svg.append(s("line", {x1: L, x2: W - R, y1: Y(hline.at), y2: Y(hline.at), stroke: "var(--ink2)", "stroke-dasharray": "5 4"}), s("text", {x: W - R, y: Y(hline.at) - 6, "text-anchor": "end", class: "strong"}, hline.label));
  if (vline) svg.append(s("line", {x1: X(vline.at), x2: X(vline.at), y1: T, y2: H - B, stroke: "var(--ink2)", "stroke-dasharray": "5 4"}), s("text", {x: X(vline.at) + 6, y: T + 10, class: "strong"}, vline.label));
  for (const q of series) {
    const d = q.y.map((v, i) => v == null ? "" : `${i && q.y[i - 1] != null ? "L" : "M"}${X(x[i]).toFixed(1)} ${Y(v).toFixed(1)}`).join("");
    svg.append(s("path", {d, fill: "none", stroke: q.color, "stroke-width": q.width || 2, "stroke-linejoin": "round", ...(q.dash ? {"stroke-dasharray": q.dash} : {})}));
  }
  if (point) svg.append(s("circle", {cx: X(point.x), cy: Y(point.y), r: 6, fill: "var(--s2)", stroke: "#fff", "stroke-width": 2}),
    s("text", {x: X(point.x), y: Y(point.y) - 12, "text-anchor": X(point.x) > W - 90 ? "end" : X(point.x) < L + 50 ? "start" : "middle", class: "strong"}, point.label));
  const cross = s("line", {y1: T, y2: H - B, stroke: "var(--gray)", visibility: "hidden"}), area = s("rect", {x: L, y: T, width: W - L - R, height: H - T - B, fill: "transparent"});
  svg.append(cross, area);
  tip(area, e => {
    const box = svg.getBoundingClientRect(), v = x0 + ((e.clientX - box.left) * W / box.width - L) / (W - L - R) * (x1 - x0);
    const i = x.reduce((b, c, k) => Math.abs(c - v) < Math.abs(x[b] - v) ? k : b, 0);
    cross.setAttribute("x1", X(x[i])); cross.setAttribute("x2", X(x[i])); cross.setAttribute("visibility", "visible");
    return `${xLabel}: ${xFmt(x[i])}\n` + series.map((q, k) => `${tipNames?.[k] ?? q.name}: ${fmt(q.y[i])}`).join("\n");
  });
  area.addEventListener("pointerleave", () => cross.setAttribute("visibility", "hidden"));
  const names = [...new Map(series.map(q => [q.name, q])).values()];
  return h("div", {}, h("div", {class: "small muted"}, yLabel), names.length > 1 && h("div", {class: "legend"}, names.map(q => h("span", {}, h("i", {style: `background:${q.color}`}), q.name))), svg,
    asTable([xLabel, ...series.map((q, k) => tipNames?.[k] ?? q.name)], x.map((v, i) => [xFmt(v), ...series.map(q => fmt(q.y[i]))])));
}

/** Bản đồ nhiệt một màu: rows[i][j] từ 0 đến max. here = {row, col} đánh dấu vị trí hiện tại; onpick(row, col) khi bấm. */
export function heatmap({rows, rowNames, colNames, rowLabel, colLabel, here, max, threshold, onpick}) {
  const RAMP = ["#e9f3fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"], W = 760, L = 92, cw = (W - L - 8) / colNames.length, rh = 23, H = rows.length * rh + 52;
  const svg = s("svg", {viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `Xác suất theo ${rowLabel} và ${colLabel}`});
  rows.forEach((row, i) => {
    const y = 6 + (rows.length - 1 - i) * rh;
    svg.append(s("text", {x: L - 9, y: y + 16, "text-anchor": "end"}, rowNames[i]));
    row.forEach((v, j) => {
      const cell = s("rect", {x: L + j * cw, y, width: cw - 2, height: rh - 2, rx: 3, fill: RAMP[Math.min(7, Math.floor(v / max * 8))], class: "cell"});
      tip(cell, `${rowLabel} ${rowNames[i]}, ${colLabel} ${colNames[j]}\nXác suất ${pct(v)}${v >= threshold ? "\ntrên ngưỡng cảnh báo" : ""}`);
      cell.addEventListener("click", () => onpick(i, j));
      svg.append(cell);
    });
  });
  colNames.forEach((t, j) => j % 2 === 0 && svg.append(s("text", {x: L + (j + .5) * cw, y: H - 26, "text-anchor": "middle"}, t)));
  svg.append(s("text", {x: (L + W) / 2, y: H - 6, "text-anchor": "middle"}, colLabel));
  const x = L + (here.col + .5) * cw - 1, y = 6 + (rows.length - 1 - here.row + .5) * rh - 1;
  svg.append(s("circle", {cx: x, cy: y, r: 9, fill: "var(--s2)", stroke: "#fff", "stroke-width": 3, "pointer-events": "none"}));
  return h("div", {}, h("div", {class: "legend"}, h("span", {}, "0%"), h("span", {style: `flex:0 0 150px;height:11px;align-self:center;border-radius:6px;background:linear-gradient(90deg,${RAMP})`}), h("span", {}, pct(max, 0)), h("span", {}, h("i", {style: "background:var(--s2);width:11px;height:11px;border-radius:50%"}), "hồ sơ đang xét")), svg);
}

/** Đồng hồ xác suất hình vòng cung, có vạch ngưỡng. */
export function gauge(value, threshold, bad) {
  const arc = (a, b, r = 92) => { const p = t => [120 - r * Math.cos(Math.PI * t), 116 - r * Math.sin(Math.PI * t)].map(v => v.toFixed(2)).join(" "); return `M${p(a)}A${r} ${r} 0 0 1 ${p(b)}`; };
  const svg = s("svg", {viewBox: "0 0 240 132", role: "img", "aria-label": `Xác suất ${pct(value)}`, style: "max-width:300px;margin:0 auto"}), t = Math.PI * threshold;
  svg.append(s("path", {d: arc(0, 1), fill: "none", stroke: "#e3ebf8", "stroke-width": 19, "stroke-linecap": "round"}),
    s("path", {d: arc(0, 1), fill: "none", stroke: bad ? "#dc3c3d" : "#0aac23", "stroke-width": 19, "stroke-linecap": "round", pathLength: 1, "stroke-dasharray": `${Math.max(.001, value)} 2`, class: "fill"}),
    s("line", {x1: 120 - 77 * Math.cos(t), y1: 116 - 77 * Math.sin(t), x2: 120 - 107 * Math.cos(t), y2: 116 - 107 * Math.sin(t), stroke: "var(--ink)", "stroke-width": 3}),
    s("text", {x: 120, y: 108, "text-anchor": "middle", class: "strong", style: "font-size:38px;font-weight:800"}, pct(value)));
  return svg;
}

/** Thanh ngang, có nhãn và giá trị trực tiếp. rows: [{label, value, strong, note}] */
export function bars(rows, {fmt = pct, max, mark, label = "", compact} = {}) {
  const W = compact ? 520 : 760, rowH = 31, L = compact ? 196 : 268, R = 92, top = mark ? 22 : 4, H = rows.length * rowH + top + 4;
  const hi = max ?? Math.max(...rows.map(r => r.value ?? 0), mark?.at ?? 0, 1e-9), X = v => L + v / hi * (W - L - R);
  const svg = s("svg", {viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": label});
  rows.forEach((r, i) => {
    const y = top + i * rowH, w = Math.max(2, X(r.value ?? 0) - L), g = s("g"), q = Math.min(4, w / 2);
    g.append(s("rect", {x: 0, y, width: W, height: rowH, fill: "transparent"}),
      s("text", {x: L - 10, y: y + 20, "text-anchor": "end", ...(r.strong ? {class: "strong"} : {})}, r.label),
      s("path", {d: `M${L} ${y + 6}h${w - q}q${q} 0 ${q} ${q}v${19 - 2 * q}q0 ${q} ${-q} ${q}h${q - w}z`, fill: r.strong === false ? "#9dc8f7" : "var(--s1)"}),
      s("text", {x: L + w + 8, y: y + 20, class: "strong", stroke: "#fff", "stroke-width": 5, "paint-order": "stroke"}, fmt(r.value)));
    tip(g, `${r.label}: ${fmt(r.value)}${r.note ? "\n" + r.note : ""}`);
    svg.append(g);
  });
  if (mark) svg.prepend(s("line", {x1: X(mark.at), x2: X(mark.at), y1: top, y2: H, stroke: "var(--ink)", "stroke-dasharray": "5 4"}), s("text", {x: X(mark.at), y: 14, "text-anchor": "middle", class: "strong"}, mark.label));
  return svg;
}

const SHAPES = {circle: r => `M${-r} 0a${r} ${r} 0 1 0 ${2 * r} 0a${r} ${r} 0 1 0 ${-2 * r} 0`, square: r => `M${-r} ${-r}h${2 * r}v${2 * r}h${-2 * r}z`,
  triangle: r => `M0 ${-1.2 * r}L${1.15 * r} ${.9 * r}H${-1.15 * r}z`, diamond: r => `M0 ${-1.3 * r}L${1.3 * r} 0L0 ${1.3 * r}L${-1.3 * r} 0z`};
export const shapeIcon = (shape, color) => { const g = s("svg", {viewBox: "-10 -10 20 20", style: "display:inline-block;width:15px;height:15px;vertical-align:-2px;margin-right:5px"}); g.append(s("path", {d: SHAPES[shape](7), fill: color})); return g; };

/** Đồ thị: nút trung tâm ở giữa, hàng xóm xếp thành vòng. nodes: [{id, label, center, color, shape, tip}], links: [{source, target, tip}] */
export function network({nodes, links, labels = true, height = 470}) {
  const W = 760, H = height, cx = W / 2, cy = H / 2, mid = nodes.filter(n => n.center), ring = nodes.filter(n => !n.center), at = new Map();
  mid.forEach((n, i) => { const a = 2 * Math.PI * i / mid.length - Math.PI / 2, r = mid.length > 1 ? 62 : 0; at.set(n.id, [cx + 1.3 * r * Math.cos(a), cy + r * Math.sin(a)]); });
  ring.forEach((n, i) => { const a = 2 * Math.PI * (i + .5) / ring.length - Math.PI / 2; at.set(n.id, [cx + (labels ? 195 : 250) * Math.cos(a), cy + (H / 2 - 28) * Math.sin(a)]); });
  const svg = s("svg", {viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Đồ thị quan hệ"});
  for (const l of links) {
    const [a, b] = [at.get(l.source), at.get(l.target)], xy = {x1: a[0], y1: a[1], x2: b[0], y2: b[1]}, hit = s("line", {...xy, stroke: "transparent", "stroke-width": 11});
    svg.append(s("line", {...xy, stroke: "#b9c7de", "stroke-width": 1.4}), hit);
    tip(hit, l.tip);
  }
  for (const n of nodes) {
    const [x, y] = at.get(n.id), g = s("g", {transform: `translate(${x} ${y})`}), side = n.center ? 0 : Math.abs(x - cx) < 45 ? 0 : Math.sign(x - cx);
    g.append(s("path", {d: SHAPES[n.shape || "circle"](n.center ? 13 : 8), fill: n.color || (n.center ? "var(--s1)" : "#7d90b3"), stroke: "#fff", "stroke-width": 2}));
    if (labels || n.center) g.append(s("text", {x: side * 13, y: side ? 4 : n.center || y > cy ? 27 : -14, "text-anchor": side > 0 ? "start" : side < 0 ? "end" : "middle", stroke: "#fff", "stroke-width": 4, "paint-order": "stroke", ...(n.center ? {class: "strong"} : {})}, n.label));
    tip(g, n.tip || n.label);
    svg.append(g);
  }
  return svg;
}
