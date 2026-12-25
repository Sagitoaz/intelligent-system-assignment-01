/* Tab "Xét nghiệm": kéo số đo để LSTM dự báo đường huyết 30 phút, và xem ảnh đáy mắt bằng CNN (mas/lab.py). */
(function () {
  'use strict';
  var A = window.ClinicApp, esc = A.esc, root = null, info = null, tab = 'glucose', seed = 1;
  var PRESETS = [['Sau bữa ăn', [105, 108, 118, 134, 153, 171, 186, 197]], ['Đang tụt nhanh', [150, 139, 127, 116, 105, 95, 86, 77]], ['Ổn định', [112, 114, 111, 113, 115, 112, 114, 113]]];
  function $(s) { return root.querySelector(s); }
  function vn(x, d) { return Number(x).toFixed(d || 0).replace('.', ','); }
  function pct(x) { return vn(x * 100, x > 0 && x < 0.1 ? 1 : 0) + '%'; }
  function mg(x) { return x < 40 ? '<40' : String(Math.round(x)); }     // máy đo chỉ hiển thị từ 40 mg/dL
  function fail(box, e) { box.innerHTML = '<div class="lb-warn">' + esc(e.message || 'Có lỗi') + '</div>'; }

  function onEnter() {
    if (!root) {
      root = document.getElementById('view-lab');
      root.innerHTML = '<div class="card hero"><h2>Phòng xét nghiệm</h2><p>Hai mô hình học sâu từ tiểu luận: <b>LSTM</b> đoán đường huyết 30 phút tới, <b>CNN</b> xem ảnh đáy mắt để tìm biến chứng võng mạc.</p>' +
        '<div class="lb-seg"><button data-t="glucose"><i class="ic ic-drop"></i>Đường huyết (LSTM)</button><button data-t="eye"><i class="ic ic-eye"></i>Đáy mắt (CNN)</button></div></div><div id="lbGlucose"></div><div id="lbEye" hidden></div>';
      root.querySelectorAll('.lb-seg button').forEach(function (b) { b.onclick = function () { show(b.dataset.t); }; });
      A.api('/api/lab/status').then(function (s) { info = s; quality(); }, function () {});
      buildGlucose();
    }
    show(tab);
  }
  function show(t) {
    tab = t; root.querySelectorAll('.lb-seg button').forEach(function (b) { b.setAttribute('aria-pressed', b.dataset.t === t); });
    $('#lbGlucose').hidden = t !== 'glucose'; $('#lbEye').hidden = t !== 'eye';
    if (t === 'eye' && !$('#lbEye').firstChild) buildEye();
    board();
  }
  function board() { Clinic.showOnBoard(A.S.mode !== 'lab' ? null : tab === 'eye' ? (seen ? drawEye : null) : drawGlucose); }
  function onLeave() { Clinic.showOnBoard(null); }

  /* ------------------------------------------------------------------ LSTM */
  var values = PRESETS[1][1].slice(), result = null, truth = null, turn = 0, timer = 0, knobs = [], NS = 'http://www.w3.org/2000/svg', W = 700, H = 400, LO = 40, HI = 320;
  function X(i) { return 62 + i * 64; }
  function Y(v) { return 24 + (HI - Math.max(LO, Math.min(HI, v))) / (HI - LO) * (H - 74); }
  function el(t, a, text) { var e = document.createElementNS(NS, t); for (var k in a) e.setAttribute(k, a[k]); if (text != null) e.textContent = text; return e; }

  function buildGlucose() {
    var box = $('#lbGlucose');
    box.innerHTML = '<div class="card"><h3>Kéo các điểm xanh, mạng đoán điểm cam</h3><div class="lb-row">' + PRESETS.map(function (p, i) { return '<button class="btn sm" data-i="' + i + '">' + p[0] + '</button>'; }).join('') +
      '<button class="btn sm primary" data-real="1">Lấy đoạn đo thật</button></div><div id="lbPad"></div><div id="lbOut"></div></div>' +
      '<div class="card"><h3>Mạng này đúng tới đâu?</h3><p>Mạng LSTM 6 lớp học từ người đeo máy đo đường huyết liên tục, chỉ nhìn 8 số đo gần nhất (2 giờ).</p><div class="lb-kpi" id="lbQ1"></div><p class="lb-note">So với cách đoán đơn giản “30 phút nữa vẫn như bây giờ”. Không dùng kết quả để chỉnh thuốc hay insulin.</p></div>';
    box.querySelectorAll('[data-i]').forEach(function (b) { b.onclick = function () { truth = null; set(PRESETS[+b.dataset.i][1]); }; });
    $('[data-real]').onclick = function () {
      var mine = ++turn; clearTimeout(timer);
      A.api('/api/lab/glucose/sample', { seed: ++seed }).then(function (d) { if (mine !== turn) return; truth = d; values = d.values.map(function (v) { return Math.round(v); }); got(d); }, function (e) { fail($('#lbOut'), e); });
    };
    pad(); draw(); ask();
  }
  function pad() {
    var svg = el('svg', { viewBox: '0 0 ' + W + ' ' + H, 'class': 'lb-pad' });
    svg.append(el('rect', { x: 40, y: Y(180), width: W - 50, height: Y(70) - Y(180), fill: '#e4f6ea', rx: 6 }), el('text', { x: W - 16, y: Y(180) + 19, 'text-anchor': 'end' }, 'vùng mục tiêu 70–180'));
    [50, 100, 150, 200, 250, 300].forEach(function (t) { svg.append(el('line', { x1: 40, x2: W - 10, y1: Y(t), y2: Y(t), stroke: '#dbe4ef' }), el('text', { x: 34, y: Y(t) + 5, 'text-anchor': 'end' }, t)); });
    values.forEach(function (_, i) { svg.append(el('text', { x: X(i), y: H - 18, 'text-anchor': 'middle' }, i === 7 ? 'bây giờ' : '−' + (7 - i) * 15 + '′')); });
    svg.append(el('text', { x: X(9), y: H - 18, 'text-anchor': 'middle', 'class': 'v' }, '+30′'));
    pad.line = el('path', { fill: 'none', stroke: '#0b7399', 'stroke-width': 3.5, 'stroke-linejoin': 'round' }); pad.next = el('path', { fill: 'none', stroke: '#e0662f', 'stroke-width': 3, 'stroke-dasharray': '7 6' });
    pad.real = el('circle', { r: 9, fill: '#fff', stroke: '#152238', 'stroke-width': 3 }); pad.realText = el('text', { 'text-anchor': 'start', 'class': 'v' }); pad.dot = el('circle', { r: 11, fill: '#e0662f', stroke: '#fff', 'stroke-width': 3 }); pad.tag = el('text', { 'text-anchor': 'middle', 'class': 'p' });
    svg.append(pad.line, pad.next, pad.real, pad.realText, pad.dot, pad.tag);
    knobs = values.map(function (_, i) {
      var k = el('circle', { r: 12, fill: '#0b7399', stroke: '#fff', 'stroke-width': 3, tabindex: 0, role: 'slider', 'aria-label': i === 7 ? 'Đường huyết bây giờ' : 'Đường huyết ' + (7 - i) * 15 + ' phút trước', 'aria-valuemin': 50, 'aria-valuemax': 300, 'class': 'lb-knob' });
      var t = el('text', { x: X(i), 'text-anchor': 'middle', 'class': 'v' });
      function move(v) { truth = null; values[i] = Math.round(Math.max(50, Math.min(300, v))); draw(); ask(); }
      k.addEventListener('pointerdown', function (e) { k.setPointerCapture(e.pointerId); e.preventDefault(); k.focus(); });
      k.addEventListener('pointermove', function (e) { if (!k.hasPointerCapture(e.pointerId)) return; var b = svg.getBoundingClientRect(); move(HI - ((e.clientY - b.top) * H / b.height - 24) / (H - 74) * (HI - LO)); });
      k.addEventListener('keydown', function (e) { var d = { ArrowUp: 2, ArrowRight: 2, ArrowDown: -2, ArrowLeft: -2 }[e.key]; if (d) { e.preventDefault(); move(values[i] + d); } });
      svg.append(t, k); return [k, t];
    });
    $('#lbPad').replaceChildren(svg);
  }
  function draw() {
    pad.line.setAttribute('d', values.map(function (v, i) { return (i ? 'L' : 'M') + X(i) + ' ' + Y(v); }).join(''));
    knobs.forEach(function (k, i) { k[0].setAttribute('cx', X(i)); k[0].setAttribute('cy', Y(values[i])); k[0].setAttribute('aria-valuenow', values[i]); k[1].setAttribute('y', Y(values[i]) - 19); k[1].textContent = values[i]; });
    var on = !!result, real = on && truth; [pad.dot, pad.next, pad.tag].forEach(function (e) { e.style.display = on ? '' : 'none'; }); [pad.real, pad.realText].forEach(function (e) { e.style.display = real ? '' : 'none'; });
    if (!on) return;
    var y = Y(result.pred); pad.next.setAttribute('d', 'M' + X(7) + ' ' + Y(values[7]) + 'L' + X(9) + ' ' + y); pad.dot.setAttribute('cx', X(9)); pad.dot.setAttribute('cy', y);
    pad.tag.setAttribute('x', X(9)); pad.tag.textContent = mg(result.pred);
    var above = !real || truth.truth <= result.pred; pad.tag.setAttribute('y', above ? y - 20 : y + 34);
    if (real) { var r = Y(truth.truth), ty = above ? Math.max(r + 5, y + 30) : Math.min(r + 5, y - 20); pad.real.setAttribute('cx', X(9)); pad.real.setAttribute('cy', r); pad.realText.setAttribute('x', X(9) - 16); pad.realText.setAttribute('text-anchor', 'end'); pad.realText.setAttribute('y', ty); pad.realText.textContent = 'thật ' + Math.round(truth.truth); }
  }
  function set(v) { values = v.slice(); draw(); ask(); }
  function ask() {
    clearTimeout(timer); timer = setTimeout(function () {
      var mine = ++turn;
      A.api('/api/lab/glucose', { values: values }).then(function (d) { if (mine === turn) got(d); }, function (e) { if (mine === turn) fail($('#lbOut'), e); });
    }, 70);
  }
  function got(d) {
    result = d; draw();
    $('#lbOut').innerHTML = '<div class="lb-big ' + d.level + '"><b>' + esc(mg(d.pred)) + '</b><div><small>mg/dL sau 30 phút, ' + esc(d.trend) + '</small>' + esc(d.text) + '</div></div>' +
      (truth ? '<p class="lb-note">Đoạn đo thật, chọn ngẫu nhiên. Sau 30 phút đường huyết thật là <b>' + Math.round(d.truth) + '</b>: mạng lệch ' + Math.round(d.error) + ', cách đoán “giữ nguyên” lệch ' + Math.round(d.naive_error) + ' mg/dL.</p>' : '') +
      (d.unusual ? '<div class="lb-warn">Có bước nhảy ' + Math.round(d.jump) + ' mg/dL trong 15 phút, gần như chưa từng gặp trong dữ liệu học. Đừng tin dự báo này.</div>' : '') +
      (d.level === 'danger' ? '<div class="lb-row" style="margin:10px 0 0"><button class="btn sm" id="lbAsk">Hỏi bác sĩ cách xử trí khi hạ đường huyết →</button></div>' : '');
    var b = $('#lbAsk'); if (b) b.onclick = function () { A.askDoctor('Làm gì khi đường huyết xuống dưới 70 mg/dL?'); };
    board();
  }
  function drawGlucose(c, w, h, font) {
    c.fillStyle = '#0f1b33'; c.fillRect(0, 0, w, h); c.fillStyle = '#fff'; c.font = 'bold 62px ' + font; c.textBaseline = 'middle'; c.fillText('Đường huyết 2 giờ qua và 30 phút tới', 60, 70);
    var x = function (i) { return 130 + i * 140; }, y = function (v) { return 150 + (HI - Math.max(LO, Math.min(HI, v))) / (HI - LO) * (h - 210); };
    c.fillStyle = 'rgba(60,190,120,.2)'; c.fillRect(70, y(180), 1390, y(70) - y(180)); c.fillStyle = '#9fe0bb'; c.font = 'bold 32px ' + font; c.fillText('70–180', 82, y(180) + 26);
    c.lineWidth = 10; c.lineJoin = 'round'; c.strokeStyle = '#4fc3f0'; c.beginPath(); values.forEach(function (v, i) { c.lineTo(x(i), y(v)); }); c.stroke();
    values.forEach(function (v, i) { c.fillStyle = '#4fc3f0'; c.beginPath(); c.arc(x(i), y(v), 15, 0, 7); c.fill(); });
    if (!result) return; var col = { ok: '#63d796', warn: '#ffc14d', danger: '#ff6b5e' }[result.level];
    c.setLineDash([22, 18]); c.strokeStyle = col; c.beginPath(); c.moveTo(x(7), y(values[7])); c.lineTo(x(9), y(result.pred)); c.stroke(); c.setLineDash([]); c.fillStyle = col; c.beginPath(); c.arc(x(9), y(result.pred), 24, 0, 7); c.fill();
    c.textAlign = 'center'; c.font = 'bold 260px ' + font; c.fillText(mg(result.pred), 1755, 400); c.fillStyle = '#d5e2f7'; c.font = 'bold 46px ' + font; c.fillText('mg/dL sau 30 phút', 1755, 575); c.fillText(result.trend, 1755, 645); c.textAlign = 'left';
  }

  /* ------------------------------------------------------------------ CNN */
  var seen = null, pics = [], first = null;
  function buildEye() {
    $('#lbEye').innerHTML = '<div class="card"><h3>Chọn một ảnh đáy mắt</h3><div class="lb-thumbs" id="lbThumbs"></div><div class="lb-row" style="margin:0"><button class="btn sm" id="lbMore">Lấy ảnh khác</button><button class="btn sm" id="lbUp">Tải ảnh của bạn</button><input type="file" id="lbFile" accept="image/png,image/jpeg" hidden></div></div>' +
      '<div id="lbEyeOut"></div><div class="card"><h3>Mạng này đúng tới đâu?</h3><p>ResNet-18 học chuyển giao trên bộ RetinaMNIST, ảnh chỉ 64×64 điểm nên bài toán khó.</p><div class="lb-kpi" id="lbQ2"></div><p class="lb-note">Mạng còn bỏ sót nhiều ca, nên chỉ để minh họa cách CNN làm việc, không thay cho bác sĩ mắt.</p></div>';
    $('#lbMore').onclick = thumbs; $('#lbUp').onclick = function () { $('#lbFile').click(); };
    $('#lbFile').onchange = function () { var f = this.files[0]; if (!f) return; var r = new FileReader(); r.onload = function () { mark(null); look({ image: r.result }); }; r.readAsDataURL(f); this.value = ''; };
    quality(); thumbs();
  }
  function mark(b) { root.querySelectorAll('#lbThumbs button').forEach(function (x) { x.setAttribute('aria-pressed', x === b); }); }
  function thumbs() {
    var box = $('#lbThumbs'); box.innerHTML = '<div class="spinner"></div>';
    A.api('/api/lab/eyes', { seed: ++seed }).then(function (d) {
      box.innerHTML = d.images.map(function (m, i) { return '<button data-n="' + m.index + '" aria-label="Ảnh đáy mắt ' + (i + 1) + '"><img src="' + m.src + '" alt=""></button>'; }).join('');
      box.querySelectorAll('button').forEach(function (b) { b.onclick = function () { mark(b); look({ index: +b.dataset.n }); }; });
      box.firstChild.click();
    }, function (e) { fail(box, e); });
  }
  function bars(d) { return d.proba.map(function (p, i) { return '<div class="lb-bar' + (i === d.grade ? ' on' : '') + '"><span>' + esc(p.label) + '</span><i><u style="width:' + (p.p * 100).toFixed(1) + '%"></u></i><span>' + pct(p.p) + '</span></div>'; }).join(''); }
  function look(what) {
    var mine = ++turn, box = $('#lbEyeOut');
    A.api('/api/lab/eye', what).then(function (d) {
      if (mine !== turn) return; first = seen = d; load(d);
      var ok = d.truth === d.predicted;
      box.innerHTML = '<div class="card"><h3>Mạng nhìn thấy gì</h3><div class="lb-pair"><figure><canvas id="lbPaint" aria-label="Tô lên ảnh để che"></canvas><figcaption>Ảnh gốc, tô chuột lên để che</figcaption></figure><figure><img id="lbCam" src="' + d.cam + '" alt="Bản đồ Grad-CAM"><figcaption>Vùng cam là nơi mạng chú ý</figcaption></figure></div>' +
        (d.warning ? '<div class="lb-warn">' + esc(d.warning) + '</div>' : '') +
        '<div class="lb-big ' + (d.warning ? 'warn' : d.grade >= 3 ? 'danger' : d.grade ? 'warn' : '') + '"><b>' + d.grade + '</b><div><small>Mức bệnh võng mạc (0–4)</small>' + esc(d.warning ? 'Hãy dùng ảnh chụp đáy mắt.' : d.advice) + '</div></div>' +
        '<div id="lbBars">' + bars(d) + '</div>' + (d.truth ? '<p class="lb-note">' + (ok ? '✓ Đoán đúng.' : '✗ Đoán sai.') + ' Bác sĩ đã gán nhãn ảnh này là <b>' + esc(d.truth) + '</b>.</p>' : '') + '<p class="lb-note" id="lbMask"></p>' +
        '<div class="lb-row" style="margin:10px 0 0"><button class="btn sm" id="lbReset">Bỏ phần che</button><button class="btn sm" id="lbEyeAsk">Tiểu đường ảnh hưởng tới mắt thế nào? →</button></div></div>';
      painter(d.src); $('#lbReset').onclick = function () { look(what); }; $('#lbEyeAsk').onclick = function () { A.askDoctor('Tiểu đường có thể gây những vấn đề gì về mắt?'); };
    }, function (e) { if (mine === turn) fail(box, e); });
  }
  function painter(src) {
    var cv = $('#lbPaint'), c = cv.getContext('2d'), img = new Image(), down = false;
    img.onload = function () { cv.width = img.width; cv.height = img.height; c.drawImage(img, 0, 0); }; img.src = src;
    function dab(e) { var b = cv.getBoundingClientRect(); c.fillStyle = '#808080'; c.beginPath(); c.arc((e.clientX - b.left) / b.width * cv.width, (e.clientY - b.top) / b.height * cv.height, cv.width * .09, 0, 7); c.fill(); }
    cv.onpointerdown = function (e) { down = true; cv.setPointerCapture(e.pointerId); dab(e); }; cv.onpointermove = function (e) { if (down) dab(e); };
    cv.onpointerup = cv.onpointercancel = function () {
      if (!down) return; down = false; var mine = ++turn;
      A.api('/api/lab/eye', { image: cv.toDataURL('image/png'), masked: true }).then(function (d) {
        if (mine !== turn || !$('#lbBars')) return; seen = d; load(d); $('#lbBars').innerHTML = bars(d); $('#lbCam').src = d.cam;
        $('#lbMask').innerHTML = 'Sau khi che: xác suất của “' + esc(first.predicted) + '” từ ' + pct(first.proba[first.grade].p) + ' thành <b>' + pct(d.proba[first.grade].p) + '</b>' + (d.grade !== first.grade ? ', mạng đổi ý sang <b>' + esc(d.predicted) + '</b>.' : ', mạng vẫn giữ ý kiến.');
      }, function () {});
    };
  }
  function load(d) { pics = [d.src, d.cam].map(function (s) { var i = new Image(); i.onload = board; i.src = s; return i; }); }
  function drawEye(c, w, h, font) {
    c.fillStyle = '#0b1120'; c.fillRect(0, 0, w, h); c.imageSmoothingQuality = 'high'; c.textBaseline = 'middle';
    pics.forEach(function (p, i) { if (p.complete && p.width) c.drawImage(p, 50 + i * 690, 110, 660, 660); });
    c.fillStyle = '#dbe6fb'; c.font = 'bold 42px ' + font; c.fillText('Ảnh đáy mắt', 50, 62); c.fillText('CNN chú ý vùng cam', 740, 62);
    c.textAlign = 'center'; c.fillStyle = seen.warning ? '#ffc14d' : ['#63d796', '#ffd166', '#ffb03a', '#ff7d4d', '#ff5a5a'][seen.grade]; c.font = 'bold 300px ' + font; c.fillText(seen.warning ? '?' : seen.grade, 1735, 330);
    c.font = 'bold 54px ' + font; c.fillText(seen.warning ? 'không phải đáy mắt' : seen.predicted.split('– ')[1], 1735, 540); c.fillStyle = '#dbe6fb'; c.font = 'bold 40px ' + font; c.fillText('mức bệnh võng mạc', 1735, 620); c.fillText('độ tin ' + pct(seen.proba[seen.grade].p), 1735, 685); c.textAlign = 'left';
  }

  function quality() {
    if (!info) return; var g = info.glucose, e = info.eye, a = $('#lbQ1'), b = $('#lbQ2');
    function kpi(rows) { return rows.map(function (r) { return '<div><b>' + r[0] + '</b><span>' + r[1] + '</span></div>'; }).join(''); }
    if (a && g) a.innerHTML = kpi([[vn(g.rmse, 1), 'mg/dL, sai số của LSTM'], [vn(g.naive, 1), 'mg/dL nếu đoán “giữ nguyên”'], [Number(g.n_test).toLocaleString('vi-VN'), 'lần đo dùng để kiểm tra']]);
    if (b && e) b.innerHTML = kpi([[pct(e.accuracy), 'đúng cả 5 mức, trên ' + e.n_test + ' ảnh'], [pct(e.referable_accuracy), 'đúng khi chỉ hỏi “có cần đi khám mắt sớm không”'], [pct(e.referable_recall), 'số ca cần khám được phát hiện']]);
  }
  A.registerMode('lab', { onEnter: onEnter, onLeave: onLeave });
  window.ClinicLab = { show: show };
})();
