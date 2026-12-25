// Các cảnh nổi bật của demo, vẽ bằng canvas/CSS thuần: mạng nền, lát cắt CNN 3D, bút che ảnh, đường huyết kéo thả,
// bản đồ trí nhớ LSTM, Knowledge Graph 3D, thiên hà bài báo, cuộc đua ba kiến trúc đa agent.
import {h, num, showTip} from "./charts.js";

const TAU = 2 * Math.PI, INK = "#e8f0ff", DIM = "#8fa3c8";
export const DARK = ["#338ced", "#e76624", "#00a888", "#d28e05"];      // bốn màu phân loại trên nền tối
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
const hideTip = () => { document.getElementById("tip").hidden = true; };

/** Canvas nét trên mọi màn hình; draw(ctx, W, H, dt) chạy mỗi khung hình, tự nghỉ khi canvas không hiển thị. */
function scene(height, draw, label) {
  const canvas = h("canvas", {class: "scene", role: "img", "aria-label": label, style: `height:${height}px`}), ctx = canvas.getContext("2d");
  let last = 0;
  const loop = t => {
    if (canvas.isConnected && !document.hidden && canvas.clientWidth) {
      const r = devicePixelRatio || 1, W = canvas.clientWidth, H = canvas.clientHeight;
      if (canvas.width !== Math.round(W * r) || canvas.height !== Math.round(H * r)) { canvas.width = Math.round(W * r); canvas.height = Math.round(H * r); }
      ctx.setTransform(r, 0, 0, r, 0, 0);
      ctx.clearRect(0, 0, W, H);
      draw(ctx, W, H, Math.min(.05, (t - last) / 1000));
    }
    last = t;
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
  return canvas;
}
const at = (canvas, e) => { const b = canvas.getBoundingClientRect(); return [e.clientX - b.left, e.clientY - b.top]; };
const dot = (c, x, y, r, color) => { c.fillStyle = color; c.beginPath(); c.arc(x, y, r, 0, TAU); c.fill(); };

/** Nền trang mở đầu: các nút trôi chậm, tín hiệu chạy dọc theo cạnh. */
export function heroNetwork() {
  const P = Array.from({length: 62}, () => ({x: Math.random(), y: Math.random(), vx: (Math.random() - .5) * .018, vy: (Math.random() - .5) * .03, c: DARK[Math.random() * 4 | 0], s: Math.random()}));
  return scene(330, (c, W, H, dt) => {
    for (const p of P) {
      if (!calm) { p.x += p.vx * dt; p.y += p.vy * dt; p.s = (p.s + dt * .35) % 1; }
      if (p.x < 0 || p.x > 1) p.vx *= -1;
      if (p.y < 0 || p.y > 1) p.vy *= -1;
    }
    P.forEach((a, i) => P.slice(i + 1).forEach(b => {
      const x = (a.x - b.x) * W, y = (a.y - b.y) * H, d = Math.hypot(x, y);
      if (d > 135) return;
      c.strokeStyle = `rgba(143,163,200,${.42 * (1 - d / 135)})`; c.beginPath(); c.moveTo(a.x * W, a.y * H); c.lineTo(b.x * W, b.y * H); c.stroke();
      if (d < 85 && a.s < .5) dot(c, (a.x + (b.x - a.x) * a.s * 2) * W, (a.y + (b.y - a.y) * a.s * 2) * H, 1.8, INK);
    }));
    for (const p of P) dot(c, p.x * W, p.y * H, 4, p.c);
  }, "Mạng các nút chuyển động");
}

/** Ảnh đi qua từng tầng CNN: mỗi tầng là một chồng bản đồ đặc trưng nghiêng trong không gian 3 chiều. */
export function layerStack(src, layers) {
  const stack = (title, sub, imgs, i) => h("div", {class: "slab", style: `animation-delay:${i * .12}s`},
    h("div", {class: "tilt"}, imgs.map((m, k) => h("img", {src: m, alt: "", style: `--k:${k}`}))), h("b", {}, title), h("small", {}, sub));
  return h("div", {class: "slabs"}, stack("Ảnh vào", "điểm ảnh", [src], 0), layers.map((l, i) => stack(`Tầng ${i + 1}`, `${l.channels} kênh, ${l.size}×${l.size}`, [...l.maps].reverse(), i + 1)));
}

/** Tô che một phần ảnh; sau mỗi nét vẽ gọi onchange(ảnh mới dạng data URL). */
export function maskPainter(src, onchange) {
  const canvas = h("canvas", {class: "paint", "aria-label": "Rê chuột để che ảnh"}), c = canvas.getContext("2d"), img = new Image();
  const reset = () => { c.drawImage(img, 0, 0); };
  img.onload = () => { canvas.width = img.width; canvas.height = img.height; reset(); };
  img.src = src;
  let down = false;
  const paint = e => {
    const b = canvas.getBoundingClientRect(), r = canvas.width * .085;
    c.fillStyle = "#808080"; c.beginPath(); c.arc((e.clientX - b.left) / b.width * canvas.width, (e.clientY - b.top) / b.height * canvas.height, r, 0, TAU); c.fill();
  };
  canvas.addEventListener("pointerdown", e => { down = true; canvas.setPointerCapture(e.pointerId); paint(e); });
  canvas.addEventListener("pointermove", e => down && paint(e));
  for (const t of ["pointerup", "pointercancel"]) canvas.addEventListener(t, () => { if (down) { down = false; onchange(canvas.toDataURL("image/png")); } });
  return Object.assign(canvas, {reset: () => { reset(); onchange(null); }});
}

/** Bản đồ trí nhớ: mỗi hàng là một đơn vị LSTM, mỗi cột một bước; xanh là âm, đỏ là dương, xám là gần 0. */
export function memoryMap(cells) {
  const T = cells[0].length, top = Math.max(...cells.flat().map(Math.abs)), wrap = [[239, 239, 239], [37, 125, 224], [220, 60, 61]];
  let shown = calm ? T : 0;
  const canvas = scene(270, (c, W, H, dt) => {
    shown = Math.min(T, shown + dt * T / 2.6);
    const w = W / T, r = H / cells.length;
    cells.forEach((row, i) => { for (let t = 0; t < Math.floor(shown); t++) {
      const v = Math.min(1, Math.abs(row[t]) / top), to = wrap[row[t] < 0 ? 1 : 2];
      c.fillStyle = `rgb(${wrap[0].map((a, k) => Math.round(a + (to[k] - a) * v))})`; c.fillRect(t * w, i * r, w + .6, r - 1);
    } });
    if (shown < T) { c.fillStyle = "#14203d"; c.fillRect(shown * w, 0, 2, H); }
  }, "Giá trị ô nhớ của 32 đơn vị LSTM theo từng bước");
  canvas.classList.add("light");
  canvas.addEventListener("pointermove", e => { const [x, y] = at(canvas, e), t = Math.min(T - 1, Math.max(0, x / canvas.clientWidth * T | 0)), i = Math.min(cells.length - 1, Math.max(0, y / canvas.clientHeight * cells.length | 0)); showTip(e, `Đơn vị ${i + 1}, bước ${t + 1}\nđộ lệch ${num(cells[i][t], 2)}`); });
  canvas.addEventListener("pointerleave", hideTip);
  return canvas;
}

const KIND = {Concept: ["Khái niệm y khoa", 0], Compound: ["Thuốc", 1], Gene: ["Gen", 2]};
/** Knowledge Graph trong không gian 3 chiều. light(ids) làm sáng các nút liên quan tới câu hỏi và các cạnh nối chúng. */
export function graph3d(data) {
  const N = data.nodes.map(([id, label, kind, x, y, z]) => ({id, label, kind, p: [x, y, z], s: [0, 0, 1]})), key = new Map(N.map((n, i) => [n.id, i]));
  let yaw = .4, pitch = .25, zoom = 1, lit = new Set(), drag = null, hover = -1, glow = 0, idle = 0;
  const eye = [0, 0, 0, 1], aim = [0, 0, 0, 1];                // tâm nhìn (x, y, z) và độ phóng, đuổi dần theo mục tiêu
  const canvas = scene(520, (c, W, H, dt) => {
    idle += dt; glow += dt;
    if (!drag && !calm && idle > 1.2) yaw += dt * .13;
    eye.forEach((v, i) => { eye[i] += (aim[i] - v) * (calm ? 1 : 1 - Math.exp(-dt * 2.4)); });
    const R = Math.min(W * .46, H * .47) * zoom * eye[3], [cy, sy, cp, sp] = [Math.cos(yaw), Math.sin(yaw), Math.cos(pitch), Math.sin(pitch)];
    for (const n of N) { const [x, y, z] = n.p.map((v, i) => v - eye[i]), a = x * cy + z * sy, b = z * cy - x * sy, u = y * cp - b * sp, d = y * sp + b * cp, k = 2.6 / (2.6 + d); n.s = [W / 2 + a * R * k, H / 2 + u * R * k, d > -2.3 ? k : -1]; }
    const on = lit.size > 0;
    c.lineWidth = 1;
    for (const [a, b] of data.links) {
      if ((on && lit.has(a) && lit.has(b)) || N[a].s[2] < 0 || N[b].s[2] < 0) continue;
      const near = a === hover || b === hover, A = N[a].s, B = N[b].s;
      c.strokeStyle = near ? "rgba(232,240,255,.85)" : `rgba(143,163,200,${on ? .07 : .2})`; c.beginPath(); c.moveTo(A[0], A[1]); c.lineTo(B[0], B[1]); c.stroke();
    }
    if (on) for (const [a, b] of data.links) if (lit.has(a) && lit.has(b)) {
      const A = N[a].s, B = N[b].s, t = (glow * .6 + (a % 7) / 7) % 1;
      c.strokeStyle = "rgba(255,255,255,.6)"; c.lineWidth = 1.6; c.beginPath(); c.moveTo(A[0], A[1]); c.lineTo(B[0], B[1]); c.stroke();
      if (!calm) dot(c, A[0] + (B[0] - A[0]) * t, A[1] + (B[1] - A[1]) * t, 2.4, "#fff");
    }
    const order = N.map((_, i) => i).sort((a, b) => N[a].s[2] - N[b].s[2]), labels = [];
    for (const i of order) {
      const n = N[i], [x, y, k] = n.s, me = lit.has(i), r = (n.kind === "Concept" ? 5.5 : 3.4) * k * (me ? 1.6 : 1) * Math.sqrt(zoom);
      if (k < 0 || x < -20 || x > W + 20 || y < -20 || y > H + 20) continue;
      c.globalAlpha = on && !me && i !== hover ? .22 : Math.min(1, .3 + .6 * k);
      if (me) dot(c, x, y, r + 5 + 2 * Math.sin(glow * 3), "rgba(255,255,255,.18)");
      dot(c, x, y, r, DARK[KIND[n.kind][1]]);
      c.globalAlpha = 1;
      if (i === hover || (me && lit.size <= 32) || (!on && n.kind === "Concept" && k > 1.16)) labels.push([n, x, y - r - 5]);
    }
    c.font = "600 12.5px 'Segoe UI',Arial"; c.textAlign = "center"; c.lineJoin = "round";
    const used = [];
    for (const [n, x, y] of labels.reverse()) {              // nút gần người xem được ghi nhãn trước, nhãn chồng lên nhau thì bỏ
      const w = c.measureText(n.label).width / 2 + 4;
      if (used.some(q => Math.abs(q[0] - x) < q[2] + w && Math.abs(q[1] - y) < 15)) continue;
      used.push([x, y, w]); c.strokeStyle = "#0e1a36"; c.lineWidth = 4; c.strokeText(n.label, x, y); c.fillStyle = INK; c.fillText(n.label, x, y);
    }
  }, "Knowledge Graph về bệnh tiểu đường trong không gian 3 chiều");
  canvas.style.touchAction = "none";
  canvas.addEventListener("pointerdown", e => { drag = at(canvas, e); canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointerup", () => { drag = null; idle = 0; });
  canvas.addEventListener("pointermove", e => {
    const [x, y] = at(canvas, e); idle = 0;
    if (drag) { yaw -= (x - drag[0]) * .008; pitch = Math.max(-1.4, Math.min(1.4, pitch + (y - drag[1]) * .008)); drag = [x, y]; return hideTip(); }
    hover = N.reduce((best, n, i) => { const d = Math.hypot(n.s[0] - x, n.s[1] - y); return d < 12 && (best < 0 || d < Math.hypot(N[best].s[0] - x, N[best].s[1] - y)) ? i : best; }, -1);
    if (hover < 0) return hideTip();
    const mine = data.links.filter(l => l[0] === hover || l[1] === hover);
    showTip(e, `${N[hover].label} (${KIND[N[hover].kind][0].toLowerCase()})\n` + mine.slice(0, 7).map(([a, b, t]) => a === hover ? `→ ${t} → ${N[b].label}` : `← ${t} ← ${N[a].label}`).join("\n") + (mine.length > 7 ? `\nvà ${mine.length - 7} quan hệ khác` : ""));
  });
  canvas.addEventListener("pointerleave", () => { hover = -1; hideTip(); });
  const scale = f => { zoom = Math.max(.6, Math.min(4, zoom * f)); };
  const legend = h("div", {class: "stage-legend"}, Object.values(KIND).map(([t, i]) => h("span", {}, h("i", {style: `background:${DARK[i]}`}), t)));
  return Object.assign(h("div", {class: "stage"}, canvas, legend, h("div", {class: "stage-tools"}, h("button", {type: "button", title: "Phóng to", "aria-label": "Phóng to", onclick: () => scale(1.25)}, "+"), h("button", {type: "button", title: "Thu nhỏ", "aria-label": "Thu nhỏ", onclick: () => scale(.8)}, "−"))),
    {light: ids => { lit = new Set(ids.map(i => key.get(i)).filter(i => i != null)); glow = 0;
      const pts = [...lit].map(i => N[i].p);                  // bay tới giữa vùng sáng, phóng vừa đủ để thấy hết
      if (!pts.length) return aim.splice(0, 4, 0, 0, 0, 1);
      const mid = [0, 1, 2].map(k => pts.reduce((t, p) => t + p[k], 0) / pts.length), far = Math.max(...pts.map(p => Math.hypot(...p.map((v, k) => v - mid[k]))));
      aim.splice(0, 4, ...mid, Math.max(1, Math.min(3.6, .72 / (far + .05)))); zoom = 1; }});
}

/** Thiên hà bài báo: mỗi chấm là một bài, chuyển mượt giữa ba không gian biểu diễn. onpick(index) khi bấm vào một chấm. */
export function galaxy(data, classes, onpick) {
  const n = data.label.length, pos = data.maps[0].xy.map(p => [...p]); let target = 0, only = -1, hover = -1, chosen = -1;
  const place = (p, W, H) => [W / 2 + p[0] * (W / 2 - 26), H / 2 + p[1] * (H / 2 - 30)];
  const canvas = scene(560, (c, W, H, dt) => {
    const to = data.maps[target].xy, k = calm ? 1 : 1 - Math.exp(-dt * 2.6);
    for (let i = 0; i < n; i++) {
      pos[i][0] += (to[i][0] - pos[i][0]) * k; pos[i][1] += (to[i][1] - pos[i][1]) * k;
      const [x, y] = place(pos[i], W, H);
      c.globalAlpha = only < 0 ? .78 : only === data.label[i] ? .95 : .07;
      c.fillStyle = DARK[data.label[i]]; c.fillRect(x - 1.7, y - 1.7, 3.4, 3.4);
    }
    c.globalAlpha = 1;
    for (const i of [chosen, hover]) if (i >= 0) { const [x, y] = place(pos[i], W, H); dot(c, x, y, 5.5, DARK[data.label[i]]); c.strokeStyle = "#fff"; c.lineWidth = 2; c.beginPath(); c.arc(x, y, 8, 0, TAU); c.stroke(); }
  }, "Bản đồ t-SNE của các bài báo kiểm tra");
  const nearest = e => { const [x, y] = at(canvas, e); let best = -1, d = 14; for (let i = 0; i < n; i++) { if (only >= 0 && data.label[i] !== only) continue; const [a, b] = place(pos[i], canvas.clientWidth, canvas.clientHeight), q = Math.hypot(a - x, b - y); if (q < d) { d = q; best = i; } } return best; };
  canvas.addEventListener("pointermove", e => { hover = nearest(e); canvas.style.cursor = hover < 0 ? "default" : "pointer"; hover < 0 ? hideTip() : showTip(e, `${data.title[hover]}\n${classes[data.label[hover]]}`); });
  canvas.addEventListener("pointerleave", () => { hover = -1; hideTip(); });
  canvas.addEventListener("click", e => { const i = nearest(e); if (i >= 0) { chosen = i; onpick(data.index[i]); } });
  const legend = h("div", {class: "stage-legend"}, classes.map((t, i) => { const b = h("button", {type: "button", "aria-pressed": "false", title: "Chỉ hiện chủ đề này", onclick: () => { only = only === i ? -1 : i; [...legend.children].forEach((x, k) => x.setAttribute("aria-pressed", String(k === only))); }}, h("i", {style: `background:${DARK[i]}`}), t); return b; }));
  return Object.assign(h("div", {class: "stage"}, canvas, legend), {go: i => { target = i; }});
}

/** Ba kiến trúc đa agent phục vụ cùng một nhóm bệnh nhân. Chấm sáng là thông điệp, dấu × là agent hỏng. */
export function race(data, speed = 1.3) {
  const end = Math.max(...data.lanes.flatMap(l => l.done.map(d => d[0])), 1) + 1.5, FLY = .45, kinds = ["predictor", "knowledge", "responder"], kindVi = ["dự đoán", "tra cứu", "trả lời"];
  const crash = new Map(data.workers.map(w => [w.name, w.crash ?? Infinity])), per = data.workers.length / 3; let clock = calm ? end : 0, playing = !calm;
  const bosses = [["coordinator"], [], ["top", "leader-1", "leader-2", "leader-3"].filter(b => data.lanes[2].messages.some(m => m[2] === b || m[3] === b))];
  for (const l of data.lanes) {                              // khoảng thời gian bận của từng agent: từ lúc nhận việc tới lúc báo xong
    l.busy = {};
    for (const [t, act, from, to] of l.messages) {
      if (act === "accept-proposal" || (act === "request" && crash.has(to))) (l.busy[to] ??= []).push([t, Infinity]);
      if (act === "inform-done") { const open = (l.busy[from] || []).find(b => b[1] === Infinity); if (open) open[1] = t; }
    }
  }
  const spots = data.lanes.map((_, lane) => (W, H) => {
    const map = {}, x0 = lane * W / 3, w = W / 3, side = Math.ceil(Math.sqrt(data.patients * 1.5)), rows = Math.ceil(data.patients / side);
    for (let p = 0; p < data.patients; p++) map[`patient-${p}`] = map[`case-${p}`] = [x0 + 24 + (p % side + .5) * (w - 48) / side, H - 20 - (rows - 1 - (p / side | 0)) * 15];
    data.workers.forEach((q, i) => { map[q.name] = [x0 + w * (.2 + .3 * (i / per | 0)), 84 + (i % per) * 30]; });
    bosses[lane].forEach((b, i) => { const k = bosses[lane].length - 1; map[b] = i === 0 ? [x0 + w / 2, H * .7] : [x0 + w * (k === 1 ? .5 : .28 + .44 * (i - 1) / (k - 1)), H * .57]; });
    return map;
  });
  const canvas = scene(520, (c, W, H, dt) => {
    if (playing) clock = Math.min(end, clock + dt * speed);
    if (clock >= end && playing) { playing = false; sync(); }
    data.lanes.forEach((l, lane) => {
      const S = spots[lane](W, H), x0 = lane * W / 3, w = W / 3, dead = n => clock >= (crash.get(n) ?? Infinity);
      if (lane) { c.fillStyle = "#24345c"; c.fillRect(x0, 12, 1, H - 24); }
      const finished = l.done.filter(d => d[0] <= clock).length;
      c.textAlign = "center"; c.fillStyle = INK; c.font = "700 14px 'Segoe UI',Arial"; c.fillText(l.name, x0 + w / 2, 24, w - 12);
      c.font = "600 12px 'Segoe UI',Arial"; c.fillStyle = DIM; kindVi.forEach((t, i) => c.fillText(t, x0 + w * (.2 + .3 * i), 62));
      c.fillText(`${finished}/${data.patients} bệnh nhân xong`, x0 + w / 2, 42);
      const from = clock - FLY;
      for (const [t, act, a, b] of l.messages) {
        if (t > clock) break;
        if (t < from || !S[a] || !S[b]) continue;
        const k = (clock - t) / FLY, [A, B] = [S[a], S[b]];
        c.strokeStyle = `rgba(143,163,200,${.35 * (1 - k)})`; c.beginPath(); c.moveTo(...A); c.lineTo(...B); c.stroke();
        dot(c, A[0] + (B[0] - A[0]) * k, A[1] + (B[1] - A[1]) * k, 2.4, act.startsWith("inform") ? DARK[2] : act === "reject-proposal" ? DIM : DARK[3]);
      }
      const ok = new Set(l.done.filter(d => d[0] <= clock).map(d => d[1]));
      for (let p = 0; p < data.patients; p++) dot(c, ...S[`patient-${p}`], 4.5, ok.has(p) ? DARK[2] : "#3b4d78");
      for (const q of data.workers) {
        const [x, y] = S[q.name], busy = (l.busy[q.name] || []).some(b => b[0] <= clock && clock < b[1]);
        if (dead(q.name)) { c.strokeStyle = "#ff8a8a"; c.lineWidth = 3; c.beginPath(); c.moveTo(x - 6, y - 6); c.lineTo(x + 6, y + 6); c.moveTo(x + 6, y - 6); c.lineTo(x - 6, y + 6); c.stroke(); c.lineWidth = 1; }
        else { if (busy) dot(c, x, y, 13, "rgba(51,140,237,.28)"); dot(c, x, y, 8.5, busy ? DARK[0] : "#5b70a3"); }
      }
      bosses[lane].forEach((b, i) => {
        const [x, y] = S[b], gone = data.boss_crash != null && clock >= data.boss_crash && (lane === 0 || b === "leader-1");
        c.fillStyle = gone ? "#7d2b35" : DARK[1]; c.beginPath(); c.roundRect(x - 40, y - 12, 80, 24, 7); c.fill();
        c.fillStyle = "#fff"; c.font = "700 12px 'Segoe UI',Arial"; c.fillText(gone ? "× hỏng" : lane === 0 ? "điều phối" : i ? `nhóm ${i}` : "cấp trên", x, y + 4);
      });
      if (lane === 1) { c.fillStyle = DIM; c.font = "600 12px 'Segoe UI',Arial"; c.fillText("không có nút điều phối", x0 + w / 2, H * .7 + 4, w - 12); }
    });
  }, "Hoạt cảnh ba kiến trúc hệ đa agent");
  const play = h("button", {class: "btn primary", type: "button", onclick: () => { if (clock >= end) clock = 0; playing = !playing; sync(); }}), bar = h("input", {type: "range", min: 0, max: end, step: .05, "aria-label": "Thời điểm mô phỏng", oninput: () => { clock = +bar.value; playing = false; sync(); }});
  const sync = () => { play.textContent = playing ? "❚❚ Tạm dừng" : clock >= end ? "↺ Xem lại" : "▶ Chạy"; };
  const tick = () => { if (playing) bar.value = clock; requestAnimationFrame(tick); };
  sync(); tick();
  const key = (color, t) => h("span", {}, h("i", {style: `background:${color}`}), t);
  return h("div", {}, h("div", {class: "stage race"}, canvas), h("div", {class: "row", style: "margin:10px 0"}, play, bar),
    h("div", {class: "legend"}, key(DARK[0], "agent đang làm việc"), key("#5b70a3", "agent rảnh"), h("span", {}, h("b", {style: "color:#c42b2c"}, "✕ "), "agent hỏng"), key(DARK[3], "yêu cầu, mời thầu, trả giá"), key(DARK[2], "báo kết quả, bệnh nhân xong")));
}

/** Đường huyết kéo thả: 8 điểm chỉnh được bằng chuột hoặc phím mũi tên; setPrediction vẽ điểm dự báo. */
export function glucosePad(values, onchange) {
  const NS = "http://www.w3.org/2000/svg", W = 760, H = 380, lo = 40, hi = 320, X = i => 60 + i * 72, Y = v => 20 + (hi - v) / (hi - lo) * (H - 70);
  const s = (t, a, text) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (text != null) e.textContent = text; return e; };
  const svg = s("svg", {viewBox: `0 0 ${W} ${H}`, class: "pad"});
  svg.append(s("rect", {x: 40, y: Y(180), width: W - 50, height: Y(70) - Y(180), fill: "#e4f6ea"}), s("text", {x: W - 14, y: Y(180) + 16, "text-anchor": "end"}, "vùng mục tiêu 70–180"));
  for (const t of [50, 100, 150, 200, 250, 300]) svg.append(s("line", {x1: 40, x2: W - 10, y1: Y(t), y2: Y(t), stroke: "var(--grid)"}), s("text", {x: 34, y: Y(t) + 4, "text-anchor": "end"}, t));
  values.forEach((_, i) => svg.append(s("text", {x: X(i), y: H - 22, "text-anchor": "middle"}, i === 7 ? "bây giờ" : `−${(7 - i) * 15}′`)));
  svg.append(s("text", {x: X(9), y: H - 22, "text-anchor": "middle", class: "strong"}, "+30′"));
  const path = s("path", {fill: "none", stroke: "var(--s1)", "stroke-width": 3, "stroke-linejoin": "round"}), ahead = s("path", {fill: "none", stroke: "var(--s2)", "stroke-width": 3, "stroke-dasharray": "7 6"}), guess = s("circle", {r: 10, fill: "var(--s2)", stroke: "#fff", "stroke-width": 3, class: "glide"}), tag = s("text", {"text-anchor": "middle", class: "strong", style: "font-size:19px"});
  svg.append(path, ahead, guess, tag);
  const knobs = values.map((_, i) => {
    const k = s("circle", {r: 11, fill: "var(--s1)", stroke: "#fff", "stroke-width": 3, tabindex: 0, role: "slider", "aria-label": i === 7 ? "Đường huyết bây giờ" : `Đường huyết ${(7 - i) * 15} phút trước`, "aria-valuemin": 50, "aria-valuemax": 300, class: "knob"});
    const set = v => { values[i] = Math.round(Math.max(50, Math.min(300, v))); draw(); onchange(values); };
    k.addEventListener("pointerdown", e => { k.setPointerCapture(e.pointerId); e.preventDefault(); k.focus(); });
    k.addEventListener("pointermove", e => { if (k.hasPointerCapture(e.pointerId)) { const b = svg.getBoundingClientRect(); set(hi - ((e.clientY - b.top) * H / b.height - 20) / (H - 70) * (hi - lo)); } });
    k.addEventListener("keydown", e => { const d = {ArrowUp: 2, ArrowRight: 2, ArrowDown: -2, ArrowLeft: -2}[e.key]; if (d) { e.preventDefault(); set(values[i] + d); } });
    svg.append(k); return k;
  });
  const texts = values.map((_, i) => { const t = s("text", {x: X(i), "text-anchor": "middle", class: "strong"}); svg.append(t); return t; });
  let predicted = null;
  function draw() {
    path.setAttribute("d", values.map((v, i) => `${i ? "L" : "M"}${X(i)} ${Y(v)}`).join(""));
    values.forEach((v, i) => { knobs[i].setAttribute("cx", X(i)); knobs[i].setAttribute("cy", Y(v)); knobs[i].setAttribute("aria-valuenow", v); texts[i].setAttribute("y", Y(v) - 18); texts[i].textContent = v; });
    if (predicted != null) { const y = Y(Math.max(lo, Math.min(hi, predicted))); ahead.setAttribute("d", `M${X(7)} ${Y(values[7])}L${X(9)} ${y}`); guess.setAttribute("cx", X(9)); guess.setAttribute("cy", y); tag.setAttribute("x", X(9)); tag.setAttribute("y", y - 20); tag.textContent = Math.round(predicted); }
  }
  draw();
  return Object.assign(h("div", {}, svg), {setPrediction: v => { predicted = v; draw(); }, setValues: v => { v.forEach((x, i) => { values[i] = x; }); draw(); onchange(values); }});
}
