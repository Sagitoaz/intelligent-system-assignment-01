// Giao diện demo: mỗi chương là một hàm dựng tab, gọi API /api/chN/... rồi vẽ kết quả.
import {bars, gauge, h, heatmap, line, network, num, pct, shapeIcon, table} from "./charts.js";
import {galaxy, glucosePad, graph3d, heroNetwork, layerStack, maskPainter, memoryMap, race} from "./stage.js";

const $main = document.getElementById("main"), $tabs = document.getElementById("tabs");
const range = n => Array.from({length: n}, (_, i) => i);
const usd = v => "$" + num(v, 0);
let seed = 1;

async function api(path, body = {}) {
  let r;
  try { r = await fetch("/api/" + path, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)}); }
  catch { throw new Error("Không kết nối được máy chủ. Hãy chạy lại: python -m tieuluan.demo.server"); }
  const d = await r.json();
  if (!r.ok) throw new Error(d.error);
  return d;
}

/** Vùng kết quả: show(lời gọi API, hàm vẽ). Chỉ vẽ kết quả của lần gọi mới nhất. */
function result(waiting = "Đang tính…") {
  const box = h("div"); let turn = 0;
  box.show = async (request, draw) => {
    const mine = ++turn;
    if (box.childElementCount) box.classList.add("busy"); else box.append(h("div", {class: "loading"}, waiting));
    try { const d = await request; if (mine === turn) box.replaceChildren(...[draw(d)].flat()); }
    catch (e) { if (mine === turn) box.replaceChildren(h("div", {class: "error"}, e.message)); }
    finally { if (mine === turn) box.classList.remove("busy"); }
  };
  return box;
}
const card = (title, ...kids) => h("section", {class: "card"}, title && h("h2", {}, title), ...kids);
const note = (...t) => h("p", {class: "small muted"}, ...t);
const stats = items => h("div", {class: "stats"}, items.map(([v, t]) => h("div", {}, h("b", {}, v), h("span", {}, t))));
const button = (text, onclick, cls = "") => h("button", {class: "btn " + cls, type: "button", onclick}, text);
const later = (f, ms = 180) => { let t; return () => { clearTimeout(t); t = setTimeout(f, ms); }; };

function slider(label, min, max, step, value, fmt, onchange) {
  const out = h("output", {}, fmt(value)), input = h("input", {type: "range", min, max, step, value, "aria-label": label});
  input.addEventListener("input", () => { out.textContent = fmt(+input.value); onchange(); });
  return Object.assign(h("label", {class: "field"}, h("span", {}, label, out), input), {get: () => +input.value, set: v => { input.value = v; out.textContent = fmt(+input.value); }});
}
function select(label, options, value, onchange) {
  const input = h("select", {"aria-label": label, onchange}, options.map(([v, t]) => h("option", {value: v, selected: v === value}, t)));
  return Object.assign(h("label", {class: "field"}, h("span", {}, label), input), {get: () => input.value});
}
function check(label, value, onchange) {
  const input = h("input", {type: "checkbox", checked: value, onchange});
  return Object.assign(h("label", {class: "check"}, input, label), {get: () => input.checked});
}
/** Nhóm nút chuyển phần trong một chương; mỗi phần chỉ dựng khi mở lần đầu. */
function sections(items) {
  const holder = h("div"), made = {}, nav = h("div", {class: "subtabs"});
  const open = i => { made[i] ??= items[i][1](); holder.replaceChildren(made[i]); [...nav.children].forEach((b, k) => b.setAttribute("aria-pressed", k === i)); };
  nav.append(...items.map(([t], i) => button(t, () => open(i))));
  open(0);
  return h("div", {}, nav, holder);
}

// ------------------------------------------------------------------------------------------------ Chương 2
const AGES = ["18–24", "25–29", "30–34", "35–39", "40–44", "45–49", "50–54", "55–59", "60–64", "65–69", "70–74", "75–79", "80 trở lên"];
function diabetes() {
  const out = result("Đang nạp mô hình…"), go = later(run);
  const f = {
    age_code: slider("Nhóm tuổi", 1, 13, 1, 9, v => AGES[v - 1], go), sex: select("Giới tính", [["female", "Nữ"], ["male", "Nam"]], "male", go),
    bmi: slider("BMI (cân nặng / chiều cao²)", 16, 50, .5, 32, v => num(v), go),
    general_health: slider("Tự đánh giá sức khỏe", 1, 5, 1, 3, v => ["Rất tốt", "Tốt", "Khá", "Trung bình", "Kém"][v - 1], go),
    smoker_status: select("Hút thuốc", [["never", "Không bao giờ"], ["former", "Đã bỏ"], ["some_days", "Thỉnh thoảng"], ["daily", "Hằng ngày"]], "former", go)};
  const flags = {physical_activity: check("Có tập thể dục trong 30 ngày qua", false, go), high_blood_pressure: check("Tăng huyết áp", true, go), high_cholesterol: check("Mỡ máu cao", true, go),
    heart_disease: check("Bệnh tim", false, go), kidney_disease: check("Bệnh thận", false, go), difficulty_walking: check("Khó đi lại", false, go)};
  function run() {
    const body = {};
    for (const [k, c] of Object.entries(f)) body[k] = c.get();
    for (const [k, c] of Object.entries(flags)) body[k] = +c.get();
    out.show(api("ch2/diabetes", body), d => [
      card("Xác suất mắc tiểu đường theo mô hình", h("div", {class: "center"}, gauge(d.probability, d.threshold, d.high_risk),
        h("div", {class: "verdict" + (d.high_risk ? " bad" : "")}, d.high_risk ? "▲ Trên ngưỡng: nên đi xét nghiệm" : "✓ Dưới ngưỡng cảnh báo")),
        note(`Ngưỡng cảnh báo ${pct(d.threshold)}. Mô hình ${d.model}, học trên ${d.trained_on}. Đây là ước lượng sàng lọc, không thay cho xét nghiệm máu.`)),
      d.changes.length && card("Nếu chỉ đổi một câu trả lời", bars([{label: "Hiện tại", value: d.probability}, ...d.changes.map(c => ({label: c.label, value: c.probability, strong: false}))], {mark: {at: d.threshold, label: "ngưỡng"}, label: "Xác suất khi đổi một câu trả lời"}),
        note("Mô hình học mối tương quan trong khảo sát, không phải quan hệ nhân quả. Vì vậy có lúc một thói quen tốt vẫn làm con số tăng.")),
      card("Bản đồ nguy cơ theo tuổi và BMI", note("Bấm vào một ô để chuyển hồ sơ tới đó. Các câu trả lời khác giữ nguyên."),
        heatmap({rows: d.map.rows, rowNames: AGES, colNames: d.map.bmi, rowLabel: "Tuổi", colLabel: "BMI", max: Math.max(...d.map.rows.flat()), threshold: d.threshold,
          here: {row: f.age_code.get() - 1, col: d.map.bmi.reduce((b, v, i) => Math.abs(v - f.bmi.get()) < Math.abs(d.map.bmi[b] - f.bmi.get()) ? i : b, 0)}, onpick: (i, j) => { f.age_code.set(i + 1); f.bmi.set(d.map.bmi[j]); run(); }}))].filter(Boolean));
  }
  run();
  return h("div", {class: "cols"}, card("Hồ sơ một người", ...Object.values(f), ...Object.values(flags)), out);
}
function house() {
  const out = result("Đang nạp mô hình…"), go = later(run), form = card("Căn nhà");
  let place, bed, bath, size;
  function run() {
    const now = size.get();
    out.show(api("ch2/house", {place: +place.get(), bed: bed.get(), bath: bath.get(), house_size: now}), d => [
      card("Giá dự báo", h("div", {class: "hero"}, usd(d.price)), note(`Khoảng ${usd(d.price / (now * .092903))} mỗi m². Mô hình học trên 1,48 triệu tin nhà đất ở Mỹ.`)),
      card("Cùng căn nhà, đặt ở nơi khác", bars(d.places.map(p => ({label: p.label, value: p.price, strong: p.price === d.price})), {fmt: usd, label: "Giá theo thành phố"})),
      card("Giá theo diện tích", line({x: d.curve.x, series: [{name: "Giá", y: d.curve.y, color: "var(--s1)"}], xLabel: "Diện tích sàn (foot vuông)", yLabel: "Giá dự báo (USD)", fmt: usd, xFmt: v => num(v, 0), yMin: 0}))]);
  }
  out.show(api("ch2/places"), d => {
    place = select("Địa điểm", d.places.map((p, i) => [String(i), p]), "0", go); bed = slider("Phòng ngủ", 1, 8, 1, 3, v => v, go);
    bath = slider("Phòng tắm", 1, 6, 1, 2, v => v, go); size = slider("Diện tích sàn", 600, 5000, 50, 1800, v => `${num(v, 0)} ft² (${num(v * .092903, 0)} m²)`, go);
    form.append(place, bed, bath, size); setTimeout(run); return [];
  });
  return h("div", {class: "cols"}, form, out);
}

// ------------------------------------------------------------------------------------------------ Chương 3
function images() {
  const grid = result("Đang nạp ảnh và mô hình…"), out = result(), deep = h("div"); let dataset = "retina";
  const file = h("input", {type: "file", accept: "image/png,image/jpeg", hidden: true, onchange: () => {
    if (!file.files[0]) return;
    const r = new FileReader(); r.onload = () => { mark(null); predict({image: r.result}); }; r.readAsDataURL(file.files[0]); file.value = "";
  }});
  const mark = b => grid.querySelectorAll(".thumb").forEach(t => t.setAttribute("aria-pressed", t === b));
  function predict(what) {
    out.show(api("ch3/predict", {dataset, ...what}), d => card("Mạng nhìn thấy gì",
      h("div", {class: "pair"}, h("figure", {}, h("img", {src: d.src, alt: "Ảnh đầu vào"}), h("figcaption", {}, "Ảnh đưa vào mạng")), h("figure", {}, h("img", {src: d.cam, alt: "Grad-CAM"}), h("figcaption", {}, "Grad-CAM: vùng màu cam khiến mạng chọn đáp án này")),
        h("div", {}, h("p", {}, "Mạng đoán", h("br"), h("b", {style: "font-size:20px"}, d.predicted)), d.truth ? h("p", {}, "Nhãn thật: ", h("b", {}, d.truth), h("br"), h("span", {class: "verdict" + (d.truth === d.predicted ? "" : " bad")}, d.truth === d.predicted ? "✓ Đoán đúng" : "✗ Đoán sai")) : note("Ảnh tải lên không có nhãn thật."))),
      bars([...d.proba].sort((a, b) => b.p - a.p).map(p => ({label: p.label, value: p.p, strong: p.label === d.predicted})), {max: 1, label: "Xác suất từng lớp", compact: true}),
      !d.truth && note("Mạng luôn chọn một trong các lớp nó đã học, kể cả khi ảnh không thuộc lớp nào.")));
    api("ch3/predict", {dataset, ...what}).then(inside, () => deep.replaceChildren());
  }
  function inside(d) {
    const p0 = Math.max(...d.proba.map(p => p.p)), change = result();
    const painter = maskPainter(d.src, image => {
      if (!image) return change.replaceChildren(hint());
      change.show(api("ch3/predict", {dataset, image}), e => {
        const now = e.proba.find(p => p.label === d.predicted).p, flip = e.predicted !== d.predicted;
        return [h("div", {class: "verdict" + (flip ? " bad" : "")}, flip ? `Mạng đổi ý: ${e.predicted}` : `Mạng vẫn chọn: ${d.predicted}`),
          bars([{label: "Trước khi che", value: p0, strong: false}, {label: "Sau khi che", value: now}], {max: 1, label: "Xác suất trước và sau khi che"}), note(`Xác suất của “${d.predicted}”.`)];
      });
    });
    const hint = () => note("Giữ chuột và tô lên ảnh để che đi. Thử che đúng vùng cam của Grad-CAM, rồi thử che chỗ khác, xem chỗ nào làm mạng đổi ý.");
    change.replaceChildren(hint());
    deep.replaceChildren(card("Che một phần ảnh, mạng có đổi ý không?", h("div", {class: "pair"}, h("div", {}, painter, button("Xóa phần che", painter.reset)), h("div", {class: "grow"}, change))),
      card("Nhìn xuyên qua từng tầng của mạng", layerStack(d.src, d.layers), note("Mỗi tầng hiện tối đa 9 kênh phản ứng mạnh nhất. Càng vào sâu, ảnh càng nhỏ và càng khó nhận ra: mạng giữ lại dấu hiệu, bỏ dần chi tiết.")));
  }
  function load() {
    out.replaceChildren(); deep.replaceChildren();
    grid.show(api("ch3/samples", {dataset, seed: seed++}), d => {
      const thumbs = d.images.map(m => { const b = h("button", {class: "thumb", type: "button", onclick: () => { mark(b); predict({index: m.index}); }}, h("img", {src: m.src, alt: m.label}), m.label); return b; });
      setTimeout(() => thumbs[0].click());
      return card("Chọn một ảnh", stats([[pct(d.accuracy), `đúng trên ${num(d.n_test, 0)} ảnh kiểm tra`], [d.model, `ảnh ${d.size}×${d.size}, ${d.classes.length} lớp`]]), h("div", {class: "thumbs"}, thumbs),
        h("div", {class: "row", style: "margin-top:12px"}, button("Lấy ảnh khác", load), button("Tải ảnh của bạn", () => file.click())));
    });
  }
  const pick = select("Bộ ảnh", [["retina", "Đáy mắt: mức độ bệnh võng mạc tiểu đường (RetinaMNIST)"], ["derma", "Tổn thương da (DermaMNIST)"], ["cifar", "Vật thể thường gặp (CIFAR-10)"], ["fashion", "Quần áo (Fashion-MNIST)"]], dataset, () => { dataset = pick.get(); grid.replaceChildren(); load(); });
  load();
  return h("div", {}, file, card("", pick), h("div", {class: "two"}, grid, out), deep);
}

// ------------------------------------------------------------------------------------------------ Chương 4
const SERIES = [["cgm", "Đường huyết của một người (máy đo CGM)"], ["pm25", "Bụi mịn PM2.5 ở Hà Nội"], ["stocks", "Lợi suất cổ phiếu"]];
function forecast() {
  const out = result("Đang nạp dữ liệu và mạng…"); let name = "cgm";
  const run = () => out.show(api("ch4/forecast", {name, seed: seed++}), d => {
    const gain = 1 - d.rmse.pred / d.rmse.naive;
    return card(SERIES.find(q => q[0] === name)[1], stats([[num(d.rmse.pred, 2) + " " + d.unit, "sai số RMSE của LSTM, đoạn này"], [num(d.rmse.naive, 2) + " " + d.unit, name === "stocks" ? "sai số nếu luôn đoán 0" : "sai số nếu đoán “giữ nguyên”"], [(gain >= 0 ? "giảm " : "tăng ") + pct(Math.abs(gain)), "sai số so với cách đoán đơn giản"]]),
      line({x: range(d.length), series: [{name: "Thực tế", y: d.actual, color: "var(--s1)"}, {name: `LSTM dự báo trước ${d.ahead}`, y: d.pred, color: "var(--s2)"}], xLabel: `Bước thời gian (mỗi bước ${d.step})`, yLabel: `Giá trị (${d.unit})`}),
      note(name === "stocks" ? "Đường dự báo gần như nằm ngang: lợi suất ngày kế tiếp hầu như không đoán được từ giá quá khứ, đúng như kết luận trong báo cáo." : `Đoạn này lấy ngẫu nhiên từ tập kiểm tra ${num(d.n_test, 0)} mẫu mà mạng chưa thấy khi học.`));
  });
  const pick = select("Chuỗi thời gian", SERIES, name, () => { name = pick.get(); run(); });
  run();
  return h("div", {}, card("", h("div", {class: "row"}, pick, button("Đoạn khác", run, "primary"))), out);
}
const SHAPES_CGM = [["Sau bữa ăn", [105, 108, 118, 134, 153, 171, 186, 197]], ["Đang tụt", [176, 165, 152, 138, 124, 110, 97, 86]], ["Ổn định", [112, 114, 111, 113, 115, 112, 114, 113]], ["Dao động", [100, 140, 108, 150, 112, 158, 118, 160]]];
function glucose() {
  const text = h("div"); let turn = 0;
  const ask = later(async () => {
    const mine = ++turn;
    try { const d = await api("ch4/glucose", {values}); if (mine !== turn) return; pad.setPrediction(d.pred);
      const warn = d.pred < 70 ? ["▼ Sắp hạ đường huyết", " bad"] : d.pred > 180 ? ["▲ Trên vùng mục tiêu", " bad"] : ["✓ Trong vùng mục tiêu", ""];
      text.replaceChildren(...[h("div", {class: "stats"}, h("div", {}, h("div", {class: "hero"}, num(d.pred, 0)), h("span", {}, "mg/dL sau 30 phút")), h("div", {}, h("div", {class: "verdict" + warn[1]}, warn[0]), note(`${d.pred >= d.last ? "Tăng" : "Giảm"} ${num(Math.abs(d.pred - d.last), 0)} mg/dL so với bây giờ.`))),
        d.unusual && h("div", {class: "error"}, `Đường huyết đổi ${num(d.jump, 0)} mg/dL trong 15 phút, trong khi 99,9% dữ liệu huấn luyện đổi không quá ${num(d.usual, 0)}. Mạng gần như chưa gặp chuỗi như vậy nên dự báo này không đáng tin.`)].filter(Boolean));
    } catch (e) { text.replaceChildren(h("div", {class: "error"}, e.message)); }
  }, 60);
  const values = [...SHAPES_CGM[0][1]], pad = glucosePad(values, ask);
  ask();
  return card("Kéo các điểm xanh, LSTM đoán điểm cam", h("div", {class: "subtabs"}, SHAPES_CGM.map(([t, v]) => button(t, () => pad.setValues(v)))), text, pad,
    note("Mạng LSTM sáu lớp học từ người đeo máy đo đường huyết liên tục, chỉ nhìn 8 số đo gần nhất. Dùng để minh họa, không dùng để chỉnh thuốc."));
}
const SYMBOLS = ["A", "B", "C", "D"];
function memory() {
  const out = result("Đang nạp mạng…"), go = later(run);
  const symbol = select("Ký hiệu đầu tiên", SYMBOLS.map((t, i) => [String(i), t]), "2", go), length = slider("Độ dài chuỗi", 5, 200, 5, 100, v => v + " bước", go);
  function run() {
    out.show(api("ch4/memory", {symbol: +symbol.get(), length: length.get(), seed}), d => [
      card("Chuỗi đưa vào mạng", h("div", {class: "seq"}, d.sequence.map((v, i) => h("span", {class: i ? "" : "first"}, SYMBOLS[v]))), note("Đọc hết chuỗi, mạng phải nhắc lại ký hiệu đầu (ô xanh). Các ký hiệu sau chỉ để gây nhiễu.")),
      card("Bốn mạng trả lời", table(["Mạng", "Trả lời", "Kết quả", "Đúng trên 400 chuỗi"], d.rows.map(r => [r.label, SYMBOLS[r.answer], r.answer === d.sequence[0] ? "✓ đúng" : "✗ sai", pct(r.accuracy)]), [3]),
        note("Đoán bừa đúng khoảng 25%, nên một câu đúng có thể chỉ là may; hãy xem cột cuối. Các mạng này học với chuỗi dài 100. Khi học hai lần với khởi tạo khác nhau, SimpleRNN chỉ thành công một lần (bản dùng ở đây là lần thành công), GRU và LSTM mặc định thất bại cả hai lần, còn LSTM có cổng quên thiên về giữ đạt 100% và 75%.")),
      card("Bản đồ trí nhớ của LSTM", memoryMap(d.cells), note("Mỗi hàng là một trong 32 ô nhớ của LSTM có cổng quên thiên về giữ, mỗi cột là một bước. Màu cho biết ô nhớ lệch bao nhiêu so với trung bình khi bắt đầu bằng A, B, C, D với cùng phần nhiễu: đỏ là cao hơn, xanh là thấp hơn. Màu còn tới mép phải nghĩa là mạng vẫn nhớ ký hiệu đầu.")),
      card("Ô nhớ phân biệt bốn ký hiệu rõ nhất", line({x: range(d.unit[0].length).map(i => i + 1), series: d.unit.map((y, i) => ({name: `Bắt đầu bằng ${SYMBOLS[i]}`, y, color: `var(--s${i + 1})`, width: i === d.sequence[0] ? 4 : 2})), xLabel: "Bước", yLabel: "Độ lệch của ô nhớ so với trung bình bốn trường hợp", fmt: v => num(v, 2)}),
        note("Bốn đường tách nhau tới bước cuối thì ô này đang giữ ký hiệu đầu; đường đậm là ký hiệu bạn chọn."))]);
  }
  run();
  return h("div", {class: "cols"}, card("Bài nhớ ký hiệu đầu", symbol, length, button("Đổi phần nhiễu", () => { seed++; run(); })), out);
}

// ------------------------------------------------------------------------------------------------ Chương 5
function rag() {
  const out = result("Đang nạp 20 nghìn đoạn văn và mô hình vector (khoảng 15–30 giây, chỉ lần đầu)…");
  const q = h("input", {type: "text", maxLength: 300, "aria-label": "Câu hỏi", value: "Triệu chứng của bệnh tiểu đường là gì?"});
  const sky = result("Đang dựng đồ thị 3D…"); let graph, waiting = [];
  sky.show(api("ch5/space"), d => { graph = graph3d(d); graph.light(waiting); return card(`Knowledge Graph 3D: ${num(d.nodes.length, 0)} nút, ${num(d.links.length, 0)} quan hệ`, graph, note("Kéo để xoay, bấm + và − để phóng to, thu nhỏ, rê chuột vào nút để xem quan hệ. Khi có câu hỏi, các nút dùng để trả lời sẽ sáng lên.")); });
  const ask = t => { if (t) q.value = t; out.show(api("ch5/search", {question: q.value}), draw); };
  function draw(d) {
    const hits = h("div"), nav = h("div", {class: "subtabs"});
    const open = i => { [...nav.children].forEach((b, k) => b.setAttribute("aria-pressed", k === i)); hits.replaceChildren(...d.methods[i].hits.map((x, k) => h("div", {class: "hit"}, h("b", {}, `${k + 1}. ${x.title}`), h("span", {class: "tag"}, x.source), h("span", {class: "small"}, x.text)))); };
    nav.append(...d.methods.map((m, i) => button(m.name, () => open(i))));
    open(3);
    const f = d.facts; waiting = d.lit; graph?.light(d.lit);
    return [d.english && note("Kho tài liệu bằng tiếng Anh, câu hỏi được đổi thành từ khóa: ", h("b", {}, d.english)),
      card("Sự kiện từ Knowledge Graph", f.rows.length ? [h("div", {class: "scroll"}, table(["Từ", "Quan hệ", "Đến", "Nguồn"], f.rows.map(r => [r.s, h("span", {class: "tag"}, r.p), r.o + (r.criterion ? ` (${r.criterion})` : ""), r.source]))), h("details", {}, h("summary", {}, "Xem câu Cypher"), h("pre", {}, f.cypher)), note(`${f.rows.length} sự kiện, đọc từ ${f.backend}.`)]
        : note("Câu hỏi này không khớp mẫu quan hệ nào (thuốc, gen, triệu chứng, biến chứng, xét nghiệm, nguy cơ, phòng ngừa), nên chỉ dùng đoạn văn.")),
      card(`Năm đoạn văn đầu, chọn từ ${num(d.n_docs, 0)} đoạn`, nav, hits)].filter(Boolean);
  }
  const samples = ["Biến chứng của bệnh tiểu đường là gì?", "Which drugs are contraindicated for type 2 diabetes?", "Which genes does Metformin target?", "How can type 2 diabetes be prevented?"];
  ask();
  return h("div", {}, card("Đặt câu hỏi", h("form", {class: "row", onsubmit: e => { e.preventDefault(); ask(); }}, q, h("button", {class: "btn primary"}, "Tìm")), h("div", {class: "row", style: "margin-top:10px"}, samples.map(t => button(t, () => ask(t))))), sky, out);
}
function qwen() {
  const out = result();
  out.show(api("ch5/saved"), d => {
    const view = h("div"), pick = select("Câu hỏi", d.rows.map((r, i) => [String(i), r.question]), "0", show);
    function show() {
      const r = d.rows[+pick.get()], one = (t, a, v) => card(t, h("p", {style: "white-space:pre-wrap"}, a), note(`Nhắc được ${pct(v, 0)} trong ${r.n_facts} mục mà KG biết.`));
      view.replaceChildren(h("div", {class: "two"}, one("Chỉ đọc đoạn văn", r.answer_passages, r.answer_recall_passages), one("Đọc đoạn văn và sự kiện từ KG", r.answer_both, r.answer_recall_both)));
    }
    show();
    return [card("Câu trả lời đã lưu của Qwen2.5-1.5B", pick, stats([[pct(d.summary.answer_recall_passages), "mục được nhắc, chỉ đọc đoạn văn"], [pct(d.summary.answer_recall_both), "mục được nhắc, có thêm sự kiện từ KG"]]),
      note("Đây là kết quả thí nghiệm mục 5.9.3 trên 20 câu, không chạy trực tiếp vì mỗi câu mất 1–2 phút trên CPU. Đưa thêm sự kiện lại làm kết quả kém đi: mô hình 1,5 tỉ tham số quá nhỏ để dùng tốt danh sách sự kiện dài.")), view];
  });
  return out;
}

// ------------------------------------------------------------------------------------------------ Chương 6
const TOPIC = [["Típ 1", "circle", "var(--s1)"], ["Típ 2", "square", "var(--s2)"], ["Thai kỳ", "triangle", "var(--s3)"], ["Tiền tiểu đường", "diamond", "var(--s4)"]];
function gnn() {
  const list = result("Đang nạp đồ thị trích dẫn và bốn mô hình (khoảng 15 giây, chỉ lần đầu)…"), out = result(), info = h("div"); let disagree = false;
  const q = h("input", {type: "text", placeholder: "Từ trong tiêu đề, ví dụ: insulin", "aria-label": "Tìm bài báo"});
  const best = p => p.indexOf(Math.max(...p));
  function open(b, i) {
    list.querySelectorAll(".pick").forEach(x => x.setAttribute("aria-pressed", x === b));
    out.show(api("ch6/predict", {index: i}), d => {
      const cell = p => `${d.topics[best(p)]} (${pct(Math.max(...p), 0)})`, truth = d.article.topic;
      return [card(d.article.title, h("p", {}, h("span", {class: "tag"}, `Chủ đề thật: ${truth}`), h("a", {href: `https://pubmed.ncbi.nlm.nih.gov/${d.article.pmid}/`, target: "_blank", rel: "noopener"}, `PubMed ${d.article.pmid}`), ` · ${d.article.year}`),
        table(["Mô hình", "Dùng cạnh trích dẫn", "Cắt hết cạnh của bài này"], d.models.map(m => [m.name + (m.name === "MLP" ? " (chỉ đọc văn bản)" : ""), (d.topics[best(m.with)] === truth ? "✓ " : "✗ ") + cell(m.with), (d.topics[best(m.without)] === truth ? "✓ " : "✗ ") + cell(m.without)])),
        note("Số trong ngoặc là độ tin của mô hình. MLP không nhìn cạnh nên hai cột giống nhau.")),
      card("Các bài trích dẫn nhau", h("div", {class: "legend"}, TOPIC.map(([t, shape, color]) => h("span", {}, shapeIcon(shape, color), t))),
        network({labels: false, height: d.nodes.length > 5 ? 360 : 200, nodes: d.nodes.map(n => { const t = TOPIC.find(x => x[0] === n.topic); return {id: n.index, label: "bài đang xét", center: n.center, shape: t[1], color: t[2], tip: `${n.title}\n${n.topic}, ${n.year}${n.train ? "\nThuộc tập huấn luyện" : ""}`}; }), links: d.links.map(([a, b]) => ({source: a, target: b, tip: "trích dẫn"}))}),
        note(d.article.degree > d.nodes.length - 1 ? `Hiện ${d.nodes.length - 1} trong ${d.article.degree} bài liên quan. ` : "", "Rê chuột vào nút để xem tiêu đề."))];
    });
  }
  const load = () => list.show(api("ch6/articles", {query: q.value, disagree, seed: seed++}), d => {
    info.replaceChildren(card("Độ chính xác trên tập kiểm tra", bars(Object.entries(d.accuracy).map(([k, v]) => ({label: k, value: v})), {max: 1, label: "Độ chính xác"}), note(`Đồ thị có ${num(d.stats.nodes, 0)} bài báo và ${num(d.stats.edges, 0)} trích dẫn; kiểm tra trên ${num(d.stats.test, 0)} bài.`)));
    const picks = d.articles.map(a => { const b = h("button", {class: "pick", type: "button", onclick: () => open(b, a.index)}, a.title, h("div", {class: "small muted"}, `${a.year} · ${a.degree} liên kết trích dẫn`)); return b; });
    if (picks.length) setTimeout(() => picks[0].click()); else out.replaceChildren();
    return [note(`${num(d.found, 0)} bài phù hợp${d.found > 8 ? ", hiện 8 bài ngẫu nhiên" : ""}.`), ...picks];
  });
  const sky = result("Đang vẽ bản đồ bài báo…");
  sky.show(api("ch6/galaxy"), d => {
    const map = galaxy(d, TOPIC.map(t => t[0]), i => { open(null, i); out.scrollIntoView({behavior: "smooth", block: "start"}); }), names = ["1. Văn bản gốc", "2. Sau khi MLP học", "3. Sau khi GCN học thêm trích dẫn"], nav = h("div", {class: "subtabs"});
    const go = k => { map.go(k); [...nav.children].forEach((b, i) => b.setAttribute("aria-pressed", String(i === k))); };
    nav.append(...names.map((t, k) => button(t, () => go(k)))); go(0);
    return card(`Thiên hà ${num(d.index.length, 0)} bài báo`, nav, map, note("Mỗi chấm là một bài trong tập kiểm tra, màu là chủ đề thật. Chuyển từ 1 sang 3 để thấy các bài cùng chủ đề tự gom lại. Bấm vào một chấm để mở bài đó, bấm tên chủ đề để chỉ xem chủ đề ấy. Vị trí tính bằng t-SNE nên chỉ nên đọc theo cụm, không đọc theo khoảng cách."));
  });
  load();
  return h("div", {}, sky, h("div", {class: "cols"}, card("Chọn bài báo", h("form", {class: "row", onsubmit: e => { e.preventDefault(); load(); }}, q, h("button", {class: "btn primary"}, "Tìm")), h("div", {style: "margin:10px 0"}, check("Chỉ bài mà MLP và GCN đoán khác nhau", false, e => { disagree = e.target.checked; load(); })), list), h("div", {}, out, info)));
}

// ------------------------------------------------------------------------------------------------ Chương 7
function mdp() {
  const out = result(), go = later(run, 300);
  const gamma = slider("Hệ số chiết khấu γ (nhìn xa đến đâu)", .5, .99, .01, .95, v => num(v, 2), go), burden = slider("Gánh nặng của can thiệp", 0, 5, .25, 1, v => `× ${num(v, 2)}`, go);
  function run() {
    out.show(api("ch7/mdp", {gamma: gamma.get(), burden: burden.get()}), d => {
      const states = d.glycemia.flatMap(g => d.weight.map(w => `${g}, ${w}`)), same = d.learned.filter((a, i) => a === d.policy[i]).length;
      return [card("Agent nên chọn gì ở mỗi trạng thái", table(["Trạng thái", "Chính sách tối ưu", "Q-learning tự học được", "Mắc bệnh sau 10 năm: chỉ theo dõi", "Mắc bệnh sau 10 năm: theo tối ưu"], states.map((t, i) => [t, h("b", {}, d.actions[d.policy[i]]), d.actions[d.learned[i]] + (d.learned[i] === d.policy[i] ? " ✓" : " ✗"), pct(d.ten_year[i].watch, 0), pct(d.ten_year[i].best, 0)]), [3, 4]),
        note(`Value iteration hội tụ sau ${d.iterations} vòng. Q-learning không biết xác suất chuyển, học qua ${num(d.episodes, 0)} lượt thử và trùng tối ưu ở ${same}/${states.length} trạng thái.`)),
      card("", note("Tỉ lệ mắc bệnh khi can thiệp lấy từ nghiên cứu DPP (NEJM 2002). Điểm chất lượng sống và gánh nặng can thiệp là giả định minh họa, nên bảng này không phải lời khuyên điều trị."))];
    });
  }
  run();
  return h("div", {class: "cols"}, card("Tham số MDP", gamma, burden, note("Thử kéo gánh nặng lên cao: agent chuyển dần sang chỉ theo dõi.")), out);
}
function mas() {
  const out = result(), show = result("Đang dựng hoạt cảnh…"), go = later(run, 250);
  const patients = slider("Số bệnh nhân", 10, 200, 10, 60, v => v, go), workers = slider("Số agent mỗi loại", 2, 10, 1, 4, v => v, go), crash = slider("Tỉ lệ agent bị hỏng", 0, .6, .05, .25, v => pct(v, 0), go), boss = check("Nút điều phối cũng hỏng", true, go);
  function run() {
    const small = {patients: Math.min(60, patients.get()), workers: Math.min(6, workers.get()), crash: crash.get(), coordinator_crash: boss.get(), seed};
    show.show(api("ch7/replay", small), d => card("Cuộc đua của ba kiến trúc", race(d), note("Một lượt chạy thật của mô phỏng, cả ba nhận cùng bộ agent và cùng lịch hỏng.", patients.get() > 60 || workers.get() > 6 ? ` Hoạt cảnh thu gọn còn ${small.patients} bệnh nhân, ${small.workers} agent mỗi loại cho dễ nhìn; bảng bên dưới dùng đúng số bạn chọn.` : "")));
    out.show(api("ch7/mas", {patients: patients.get(), workers: workers.get(), crash: crash.get(), coordinator_crash: boss.get(), seed}), d => [
      card("Tỉ lệ bệnh nhân được phục vụ xong", bars(d.architectures.map(a => ({label: a.name, value: a.completion})), {max: 1, label: "Tỉ lệ hoàn thành"})),
      card("Cái giá phải trả", table(["Kiến trúc", "Thời gian xong hết", "Tổng số thông điệp", "Thông điệp ở nút bận nhất"], d.architectures.map(a => [a.name, num(a.makespan), num(a.messages, 0), num(a.peak, 0)]), [1, 2, 3]),
        note(`Trung bình ${d.runs} lượt mô phỏng; ba kiến trúc nhận cùng bộ agent và cùng lịch hỏng. Thời gian tính theo đơn vị mô phỏng, chỉ trên những ca đã xong, nên kiến trúc bỏ dở nhiều ca có thể trông nhanh hơn.`)),
      card("Một vòng đấu thầu Contract Net", h("div", {class: "scroll"}, table(["Lúc", "Hành động", "Từ", "Đến", "Nội dung"], d.trace.map(m => [num(m.time, 2), h("span", {class: "tag"}, m.act), m.from, m.to, Object.entries(m.content).map(([k, v]) => `${k}: ${v}`).join(", ")]))))]);
  }
  run();
  return h("div", {class: "cols"}, card("Kịch bản", patients, workers, crash, boss, button("Chạy với ngẫu nhiên khác", () => { seed += 20; run(); })), h("div", {}, show, out));
}
function trust() {
  const out = result(), go = later(run, 250), liars = slider("Số phòng khám nói dối", 0, 5, 1, 3, v => `${v} trên 5`, go);
  function run() {
    out.show(api("ch7/trust", {liars: liars.get(), seed}), d => {
      const group = a => a[0] === "S" ? ["Đổi phe: thật rồi dối (S1)", "var(--s1)", 3] : a[0] === "L" ? ["Hay nói sai (L1, L2)", "var(--s2)", 2] : ["Trung thực (A1–A5)", "var(--gray)", 1.5];
      return [card("Quyết định đúng", bars(d.methods.map(m => ({label: m.label, value: m.accuracy})), {max: 1, label: "Tỉ lệ quyết định đúng"}), note("Trung bình 5 lượt, mỗi lượt 300 ca bệnh.")),
        card("Độ tin cậy dành cho từng agent tư vấn", line({x: d.trust[0].map((_, i) => i * d.step), series: d.advisors.map((a, i) => { const [name, color, width] = group(a); return {name, color, width, y: d.trust[i]}; }), tipNames: d.advisors, xLabel: "Ca bệnh thứ", yLabel: "Độ tin cậy (0–1)", fmt: v => num(v, 2), yMin: 0, yMax: 1, vline: {at: d.switch, label: "S1 bắt đầu nói dối"}})),
        card("Năm phòng khám giới thiệu, sau ca cuối", table(["Phòng khám", "Thực ra", "Độ đáng tin mà agent tự tính"], d.credibility.map((c, i) => [`Phòng khám ${i + 1}`, d.lying[i] ? "nói dối" : "nói thật", num(c, 2)]), [2]))];
    });
  }
  run();
  return h("div", {class: "cols"}, card("Kịch bản", liars, button("Chạy với ngẫu nhiên khác", () => { seed += 5; run(); }), note("Mỗi ca, agent điều phối hỏi 3 trong 8 agent tư vấn. Kết quả xét nghiệm sau đó cho biết ai đúng, và năm phòng khám khác chia sẻ nhận xét của họ.")), out);
}

// ------------------------------------------------------------------------------------------------ khung trang
const CHAPTERS = [
  [2, "Học máy", "Nhập một hồ sơ, mô hình trả lời ngay. Kéo thử từng yếu tố để xem kết quả đổi ra sao.", () => sections([["Nguy cơ tiểu đường", diabetes], ["Giá nhà", house]]), "Bản đồ nguy cơ theo tuổi và BMI", "#1b64be,#338ced"],
  [3, "CNN", "Mạng tích chập đoán nội dung ảnh. Che thử một phần ảnh để xem nó có đổi ý không.", images, "Che ảnh và nhìn xuyên từng tầng mạng", "#a8430f,#e76624"],
  [4, "RNN, LSTM", "Mạng hồi quy đọc một chuỗi theo thời gian rồi đoán giá trị tiếp theo.", () => sections([["Kéo thả đường huyết", glucose], ["Dự báo chuỗi thật", forecast], ["Bài nhớ ký hiệu đầu", memory]]), "Kéo thả đường huyết, dự báo tức thì", "#00695a,#00a888"],
  [5, "KG và RAG", "Một câu hỏi được trả lời bằng hai nguồn: đoạn văn tìm được và sự kiện trong Knowledge Graph.", () => sections([["Hỏi và truy hồi", rag], ["Câu trả lời của Qwen", qwen]]), "Đồ thị tri thức 3D sáng lên theo câu hỏi", "#4a32b0,#7a5cf0"],
  [6, "GNN", "Đoán chủ đề một bài báo từ nội dung của nó và từ các bài trích dẫn quanh nó.", gnn, "Thiên hà 3.414 bài báo tự gom cụm", "#0e3d7e,#6a4ce2"],
  [7, "Agent", "Agent ra quyết định, nhiều agent phối hợp, và cách agent biết nên tin ai.", () => sections([["Ba kiến trúc đa agent", mas], ["MDP và Q-learning", mdp], ["Mô hình tin cậy", trust]]), "Cuộc đua trực tiếp của ba kiến trúc", "#8a2458,#d2447f"]];
const pages = {};
function home() {
  return h("div", {}, h("section", {class: "welcome"}, heroNetwork(), h("div", {class: "welcome-text"}, h("h1", {}, "Các hệ thống thông minh"), h("p", {}, "Sáu chương, sáu demo chạy trên chính mô hình và dữ liệu của tiểu luận."), h("p", {class: "small"}, "Bấm phím 2–7 để chuyển chương, phím 0 để về trang này."))),
    h("div", {class: "tiles"}, CHAPTERS.map(([n, name, , , highlight, colors]) => h("a", {class: "tile", href: "#ch" + n, style: `--g:linear-gradient(135deg,${colors})`}, h("span", {class: "tile-n"}, n), h("b", {}, name), h("span", {}, highlight)))));
}
function openChapter() {
  const c = CHAPTERS.find(k => location.hash === "#ch" + k[0]), key = c ? c[0] : 0;
  pages[key] ??= c ? h("div", {}, h("div", {class: "banner", style: `--g:linear-gradient(120deg,${c[5]})`}, h("span", {class: "tile-n"}, c[0]), h("div", {}, h("h1", {}, c[1]), h("p", {}, c[2]))), c[3]()) : home();
  $main.replaceChildren(pages[key]);
  scrollTo(0, 0);
  document.getElementById("tip").hidden = true;
  [...$tabs.children].forEach((b, i) => b.setAttribute("aria-selected", String(CHAPTERS[i] === c)));
}
const visit = n => { location.hash = n ? "ch" + n : ""; };
$tabs.append(...CHAPTERS.map(([n, name]) => h("button", {class: "tab", role: "tab", type: "button", onclick: () => visit(n)}, `${n}. ${name}`)));
document.getElementById("p01").href = `http://${location.hostname}:8200`;
addEventListener("hashchange", openChapter);
addEventListener("keydown", e => { if (!e.ctrlKey && !e.altKey && !e.metaKey && !e.target.closest("input,select,textarea") && /^[02-7]$/.test(e.key)) visit(+e.key); });
openChapter();
