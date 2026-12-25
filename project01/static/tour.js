/* Chế độ trình diễn: tự chạy qua sáu phần chính của phòng khám, có lời dẫn. Bấm "Phần tiếp" để sang phần sau, Esc hoặc T để dừng. */
(function () {
  'use strict';
  var A = window.ClinicApp, S = A.S, $ = function (s) { return document.querySelector(s); };
  var run = 0, skip = false, box = null, before = null;
  function wait(ms) { return new Promise(function (r) { setTimeout(r, ms); }); }
  /** Chờ tới khi điều kiện đúng, hết giờ, người dùng bấm "Phần tiếp" (skip) hoặc dừng trình diễn. */
  async function until(ok, id, limit) { var t = Date.now(); while (run === id && !skip && !ok() && Date.now() - t < limit) await wait(150); }
  async function hold(ms, id) { await until(function () { return false; }, id, ms); }
  function set(sel, on) { var e = $(sel); if (e && e.checked !== on) e.click(); }

  var STEPS = [
    ['Hội chẩn đa agent', 'Bác Hùng, 67 tuổi, vào khám. Các agent lần lượt dự đoán nguy cơ, tra tài liệu, phản biện nhau rồi mới kết luận.', async function (id) {
      A.switchMode('consult'); var again = $('#btnAgain'); if (again && !$('#consultRun').hidden) again.click();
      var p = document.querySelector('.persona[data-id="hung"]'); if (p) p.click(); if (!S.fast) $('#btnFast').click();
      await hold(1500, id); if (run !== id) return; $('#btnConsult').click();
      await until(function () { return S.playing; }, id, 20000); await until(function () { return !S.playing; }, id, 240000);
      if (run === id && S.playing) $('#btnSkip').click(); if (!skip) await hold(6000, id); }],
    ['Sống 24 giờ, đấu với AI', 'Huấn luyện viên học tăng cường chọn từng hành động trong ngày. Trời ngoài cửa sổ chuyển từ sáng sang đêm theo giờ mô phỏng.', async function (id) {
      A.switchMode('life'); $('#lifeEnd').hidden = true; $('#lifePlay').hidden = true; $('#lifeIntro').hidden = false; S.life = null; set('#lifeFast', true); set('#autoPlay', true); $('#btnLifeStart').click();
      await until(function () { return S.life; }, id, 20000); await hold(1500, id); if (run !== id || !S.life || skip) return;
      var first = document.querySelector('#actionGrid .act.rec-coach'); if (first) first.click();
      await until(function () { return S.life && S.life.done; }, id, 90000); if (!skip) await hold(7000, id); }],
    ['Bản đồ tri thức', 'Những khái niệm và quan hệ mà Thủ thư tri thức dùng để trích dẫn. Câu hỏi về bệnh dùng phần lõi 41 khái niệm, câu hỏi về thuốc và gen dùng lớp mở rộng 547 nút.', async function (id) {
      A.switchMode('kg'); await hold(2500, id); if (run !== id || skip) return;
      $('#kgQ').value = 'triệu chứng tiểu đường'; $('#kgForm').requestSubmit(); await hold(8000, id); if (run !== id || skip) return;
      $('#kgQ').value = 'thuốc chống chỉ định với típ 2'; $('#kgForm').requestSubmit(); await hold(12000, id); }],
    ['Độ tin cậy', 'Mô hình đúng tới đâu, xác suất có đáng tin không, và có công bằng giữa các nhóm tuổi, giới, thu nhập không.', async function (id) { A.switchMode('trust'); await hold(12000, id); }],
    ['Hàng đợi bệnh nhân', 'Nhiều bệnh nhân cùng chờ, hệ thống xếp ai cần khám trước và theo dõi xu hướng bốn tuần.', async function (id) { A.switchMode('queue'); await hold(12000, id); }],
    ['Phòng xét nghiệm', 'LSTM đoán đường huyết 30 phút tới từ tám số đo gần nhất, CNN xem ảnh đáy mắt và chỉ ra vùng nó chú ý.', async function (id) {
      A.switchMode('lab'); window.ClinicLab.show('glucose'); await hold(3500, id); if (run !== id || skip) return;
      var b = $('#view-lab [data-real]'); if (b) b.click(); await hold(6500, id); if (run !== id || skip) return;
      window.ClinicLab.show('eye'); await hold(10000, id); }]];

  function show(i) {
    if (!box) { box = document.createElement('div'); box.className = 'tour'; box.setAttribute('role', 'status'); $('#stage').appendChild(box); }
    box.innerHTML = '<h3></h3><p></p><div class="row"><div class="dots">' + STEPS.map(function (_, k) { return '<i class="' + (k <= i ? 'on' : '') + '"></i>'; }).join('') + '</div><button class="btn sm" data-a="next"></button><button class="btn sm" data-a="stop">Dừng</button></div>';
    box.querySelector('h3').textContent = (i + 1) + '. ' + STEPS[i][0]; box.querySelector('p').textContent = STEPS[i][1];
    var next = box.querySelector('[data-a=next]'); next.textContent = i < STEPS.length - 1 ? 'Phần tiếp ▶' : 'Kết thúc'; next.onclick = function () { skip = true; }; box.querySelector('[data-a=stop]').onclick = stop;
  }
  function stop() {
    if (!before) return; run++; if (box) { box.remove(); box = null; }
    document.body.classList.remove('touring'); $('#tourBtn').textContent = 'Trình diễn';
    set('#autoPlay', before.auto); set('#lifeFast', before.quick); if (S.fast !== before.fast) $('#btnFast').click(); before = null;
  }
  async function start() {
    var id = ++run; before = { auto: $('#autoPlay').checked, quick: $('#lifeFast').checked, fast: !!S.fast };
    document.body.classList.add('touring'); $('#tourBtn').textContent = '■ Dừng';
    for (var i = 0; i < STEPS.length; i++) {
      skip = false; show(i);
      try { await STEPS[i][2](id); } catch (e) { console.warn('trình diễn', e); }
      if (run !== id) return;
    }
    stop(); A.switchMode('consult');
  }
  window.ClinicTour = { toggle: function () { if (before) stop(); else start(); } };
  $('#tourBtn').onclick = window.ClinicTour.toggle;
  document.addEventListener('keydown', function (e) { if (e.key === 'Escape') stop(); });
})();
