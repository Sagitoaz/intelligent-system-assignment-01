/* Chế độ "Hỏi bác sĩ": hỏi đáp tự do về bệnh tiểu đường, câu trả lời kèm trích dẫn từ kho NIDDK/CDC/MedlinePlus (POST /api/ask). */
(function () {
  'use strict';
  var A = window.ClinicApp, esc = A.esc, root = null, built = false, busy = false, seq = 0;
  var SAMPLES = [
    ['<i class="ic ic-drop"></i>', 'Tiểu đường là gì?'], ['<i class="ic ic-info"></i>', 'Triệu chứng của tiểu đường là gì?'], ['<i class="ic ic-dna"></i>', 'Nguyên nhân gây tiểu đường típ 2 là gì?'],
    ['<i class="ic ic-flask"></i>', 'Xét nghiệm A1C đo gì?'], ['<i class="ic ic-food"></i>', 'Người tiểu đường nên chọn đồ uống nào?'], ['<i class="ic ic-run"></i>', 'Mỗi tuần nên tập thể dục bao nhiêu phút?'],
    ['<i class="ic ic-foot"></i>', 'Tôi nên kiểm tra bàn chân bao lâu một lần?'], ['<i class="ic ic-warn"></i>', 'Làm gì khi đường huyết xuống dưới 70 mg/dL?'], ['<i class="ic ic-pill"></i>', 'Metformin hoạt động như thế nào?'],
    ['<i class="ic ic-ban"></i>', 'Thuốc nào chống chỉ định với tiểu đường típ 2?'], ['<i class="ic ic-dna"></i>', 'Metformin tác động lên gen nào?']
  ];

  /* Nhãn quanh câu trả lời, cùng thứ tiếng với câu trả lời */
  var T = {
    vi: { graph: '<i class="ic ic-graph"></i>Đồ thị tri thức', qwen: '<i class="ic ic-brain"></i>Qwen viết lại', extract: '<i class="ic ic-quote"></i>Trích đoạn', from: 'Từ', rel: 'Quan hệ', to: 'Đến', cypher: 'Câu Cypher tương đương trên Neo4j', sec: ' giây', refused: 'Từ chối để an toàn', cites: 'Trích dẫn tài liệu (bản dịch máy)', same: 'độ giống ', score: 'điểm ', open: 'Mở trang nguồn ↗', orig: 'Bản gốc tiếng Anh', listen: 'Nghe', reading: 'Đang đọc…', source: 'Xem nguồn ' },
    en: { graph: '<i class="ic ic-graph"></i>Knowledge graph', qwen: '<i class="ic ic-brain"></i>Written by Qwen', extract: '<i class="ic ic-quote"></i>Extract', from: 'From', rel: 'Relation', to: 'To', cypher: 'Equivalent Cypher query in Neo4j', sec: ' s', refused: 'Declined for safety', cites: 'Quoted documents', same: 'similarity ', score: 'score ', open: 'Open source page ↗', orig: '', listen: 'Listen', reading: 'Reading…', source: 'See source ' }
  };
  function lang() { var b = root.querySelector('#akLang [aria-pressed=true]'); return b ? b.dataset.l : 'auto'; }

  function onEnter() {
    if (!root) root = document.getElementById('view-ask');
    if (!built) build();
  }

  function build() {
    built = true;
    root.innerHTML =
      '<div class="ak-wrap">' +
      '<div class="card hero ak-hero"><h2><i class="ic ic-chat"></i>Hỏi bác sĩ về tiểu đường</h2>' +
      '<p>Hỏi tiếng Việt thì trả lời tiếng Việt, hỏi tiếng Anh thì trả lời tiếng Anh. Thủ thư tri thức tìm các đoạn tài liệu liên quan trong <b>720 đoạn</b> của NIDDK, CDC và MedlinePlus (trang web và PDF), hoặc đi theo quan hệ thuốc, gen trong đồ thị tri thức, rồi trả lời <b>kèm trích dẫn [1], [2]</b> để bạn tự kiểm tra.</p>' +
      '<div class="ak-honest"><i class="ic ic-shield"></i>Đây là công cụ học tập: <b>không chẩn đoán</b>, không kê liều thuốc và không thay thế bác sĩ. Nếu không tìm thấy tài liệu đủ liên quan, agent sẽ từ chối thay vì đoán.</div></div>' +
      '<div class="card ak-samples"><h3>Thử một câu hỏi mẫu</h3><div class="ak-chips" id="akChips">' +
      SAMPLES.map(function (s, i) { return '<button class="ak-chip c' + (i % 6) + '" data-q="' + esc(s[1]) + '"><span>' + s[0] + '</span>' + esc(s[1]) + '</button>'; }).join('') + '</div></div>' +
      '<div class="ak-log" id="akLog" aria-live="polite"><div class="ak-empty" id="akEmpty">Chưa có câu hỏi nào. Chọn một câu mẫu ở trên hoặc tự gõ vào ô bên dưới.</div></div>' +
      '<form class="ak-form card" id="akForm" autocomplete="off">' +
      '<div class="ak-row"><input type="text" id="akInput" maxlength="300" placeholder="Ví dụ: Triệu chứng của tiểu đường là gì?" aria-label="Câu hỏi của bạn">' +
      '<button class="btn primary" id="akSend" type="submit">Hỏi <i class="ic ic-send"></i></button></div>' +
      '<div class="ak-lang" id="akLang" role="group" aria-label="Ngôn ngữ trả lời"><span>Trả lời bằng</span><button type="button" data-l="auto" aria-pressed="true" title="Không rõ thì dùng tiếng Việt">Theo câu hỏi</button><button type="button" data-l="vi" aria-pressed="false">Tiếng Việt</button><button type="button" data-l="en" aria-pressed="false">English</button></div>' +
      '<div class="ak-opts"><label title="Một câu mở đầu dựa trên tuổi, BMI, huyết áp trong biểu mẫu Khám bệnh"><input type="checkbox" id="akProfile" checked> Nhắc đến hồ sơ của tôi</label>' +
      '<label title="Qwen2.5-1.5B chạy ngay trên máy này, lần đầu có thể mất vài chục giây; quá 60 giây sẽ tự chuyển về trích đoạn"><input type="checkbox" id="akQwen"> Cho Qwen viết lại câu trả lời (chậm hơn)</label></div></form>' +
      '</div>';
    document.getElementById('akChips').onclick = function (e) {
      var b = e.target.closest('.ak-chip'); if (!b) return; ask(b.getAttribute('data-q'));
    };
    root.querySelectorAll('#akLang button').forEach(function (b) { b.onclick = function () { root.querySelectorAll('#akLang button').forEach(function (x) { x.setAttribute('aria-pressed', x === b); }); }; });
    document.getElementById('akForm').onsubmit = function (e) { e.preventDefault(); var i = document.getElementById('akInput'); ask(i.value); };
  }

  function log() { return document.getElementById('akLog'); }
  function scrollDown() { var l = log(); var p = document.getElementById('panel'); if (p) p.scrollTop = p.scrollHeight; if (l.lastChild && l.lastChild.scrollIntoView) l.lastChild.scrollIntoView({ block: 'nearest' }); }

  function ask(q) {
    q = String(q || '').trim();
    if (busy || q.length < 3) { if (!busy) flash('Hãy nhập câu hỏi dài hơn một chút.'); return; }
    busy = true; var my = ++seq;
    var empty = document.getElementById('akEmpty'); if (empty) empty.remove();
    var useQwen = document.getElementById('akQwen').checked, withProfile = document.getElementById('akProfile').checked;
    var L = log();
    L.insertAdjacentHTML('beforeend', '<div class="ak-msg me"><div class="ak-bub">' + esc(q) + '</div><span class="ak-av"><i class="ic ic-user"></i></span></div>');
    var pending = document.createElement('div'); pending.className = 'ak-msg bot';
    pending.innerHTML = '<span class="ak-av"><i class="ic ic-book"></i></span><div class="ak-bub ak-wait"><span class="ak-dots"><i></i><i></i><i></i></span> <b>Đang tra cứu kho tri thức…</b>' +
      '<div class="ak-sub">' + (useQwen ? 'Qwen đang đọc các đoạn tài liệu và viết câu trả lời; lần đầu có thể mất tới khoảng 60 giây.' : 'Đang tìm các đoạn tài liệu liên quan nhất.') + '</div></div>';
    L.appendChild(pending); scrollDown();
    document.getElementById('akInput').value = ''; setBusy(true);
    A.say('knowledge', 'Để mình tra cứu tài liệu…', { compact: true });
    var body = { question: q, mode: useQwen ? 'auto' : 'retrieval', lang: lang() };
    if (withProfile) { try { body.profile = A.buildProfile(); } catch (e) {} }
    A.api('/api/ask', body).then(function (r) {
      if (my !== seq) return; pending.replaceWith(render(r)); finish(r);
    }, function (e) {
      pending.querySelector('.ak-bub').className = 'ak-bub ak-err';
      pending.querySelector('.ak-bub').innerHTML = '<i class="ic ic-warn"></i>Chưa hỏi được: ' + esc(e.message || 'lỗi không rõ') + ' <button class="btn sm" data-retry="1">Thử lại</button>';
      pending.querySelector('[data-retry]').onclick = function () { pending.remove(); busy = false; ask(q); };
      setBusy(false);
    });
  }

  function setBusy(v) {
    busy = v; var b = document.getElementById('akSend'); if (b) b.disabled = v;
    var i = document.getElementById('akInput'); if (i) i.disabled = v;
    if (!v && i) i.focus();
  }

  function flash(t) { A.banner && A.banner(t); }

  function finish(r) {
    setBusy(false); scrollDown();
    var s;
    if (r.lang === 'en') s = r.refused ? r.speak : r.facts ? r.speak : 'I found ' + r.citations.length + ' relevant passages.';
    else if (r.refused) s = r.refused === 'emergency' ? 'Có thể là cấp cứu, hãy đến cơ sở y tế ngay.' : r.refused === 'personal' ? 'Câu này cần bác sĩ đánh giá riêng cho bạn.' : 'Mình chưa tìm thấy tài liệu đủ liên quan.';
    else if (r.facts) s = r.speak;
    else s = 'Mình tìm thấy ' + r.citations.length + ' đoạn tài liệu liên quan, mời bạn xem trích dẫn.';
    A.say('knowledge', s, { compact: true, sticky: true });
  }

  function linkCites(text, t) {
    return esc(text).replace(/\[(\d)\]/g, function (m, n) { return '<a class="ak-ref" href="#" data-ref="' + n + '" title="' + t.source + n + '">' + n + '</a>'; }).replace(/(<\/a>) (?=\S)/g, '$1<span class="ak-gap"></span>').replace(/(Theo tài liệu:|From the documents:) /, '<span class="ak-gap"></span><b>$1</b><br>');
  }

  function render(r) {
    var el = document.createElement('div'); el.className = 'ak-msg bot';
    var refused = !!r.refused, en = r.lang === 'en', t = T[en ? 'en' : 'vi'];
    var modeTxt = r.mode === 'graph' ? t.graph : r.mode === 'qwen' ? t.qwen : t.extract;
    var facts = '';
    if (r.facts) {
      facts = '<div class="ak-facts"><table class="data"><thead><tr><th>' + t.from + '</th><th>' + t.rel + '</th><th>' + t.to + '</th></tr></thead><tbody>' + r.facts.rows.map(function (x) { return '<tr><td>' + esc(x.s) + '</td><td>' + esc(x.p) + '</td><td>' + esc(x.o) + '</td></tr>'; }).join('') + '</tbody></table></div><details class="cy"><summary>' + t.cypher + '</summary><pre>' + esc(r.facts.cypher) + '</pre></details>';
    }
    var meta = '<div class="ak-meta"><span class="ak-badge ' + (r.mode === 'qwen' ? 'qw' : 'rt') + '">' + modeTxt + '</span><span class="ak-badge sec"><i class="ic ic-clock"></i>' + (en ? r.seconds : String(r.seconds).replace('.', ',')) + t.sec + '</span>' +
      (refused ? '<span class="ak-badge no">' + t.refused + '</span>' : '') + '</div>';
    var cites = '';
    if (r.citations && r.citations.length) {
      cites = '<div class="ak-cites"><div class="ak-ct">' + t.cites + '</div>' + r.citations.map(function (c, i) {
        return '<details class="ak-cite" id="ak-c' + seq + '-' + (i + 1) + '"><summary><span class="ak-t"><b>[' + (i + 1) + ']</b> ' + esc(c.org || '') + ' · ' + esc((en ? c.title : c.title_vi || c.title) || c.id) + '</span><span class="ak-sc">' + (c.score <= 1 ? t.same + Math.round(c.score * 100) + '%' : t.score + c.score) + '</span></summary>' +
          '<blockquote>' + esc((en ? c.quote.replace(/- trang (\d+):/, '- page $1:') : c.quote_vi || c.quote)) + '</blockquote>' + (!en && c.quote_vi && c.quote_vi !== c.quote ? '<details class="orig"><summary>' + t.orig + '</summary><p lang="en">' + esc(c.quote) + '</p></details>' : '') + '<a href="' + esc(c.url) + '" target="_blank" rel="noopener">' + t.open + '</a> <code>' + esc(c.id) + '</code></details>';
      }).join('') + '</div>';
    }
    var notes = (r.notes || []).map(function (n) { return '<div class="ak-note"><i class="ic ic-info"></i>' + esc(n) + '</div>'; }).join('');
    el.innerHTML = '<span class="ak-av"><i class="ic ic-book"></i></span><div class="ak-bub ' + (refused ? 'ak-refuse' : '') + '"><div class="ak-ans">' + linkCites(r.answer, t) + '</div>' + facts + cites + meta + notes +
      '<div class="ak-act"><button class="btn sm" data-say="1" title="Đọc câu trả lời bằng giọng nói">' + t.listen + '</button></div></div>';
    el.querySelector('[data-say]').onclick = function () {
      var b = this; b.disabled = true; b.textContent = t.reading;
      Promise.resolve(A.speakText(r.speak || r.answer, 'knowledge', r.lang)).then(function () { b.disabled = false; b.textContent = t.listen; }, function () { b.disabled = false; b.textContent = t.listen; });
    };
    var my = seq;
    el.querySelectorAll('.ak-ref').forEach(function (a) {
      a.onclick = function (e) { e.preventDefault(); var d = el.querySelector('#ak-c' + my + '-' + a.getAttribute('data-ref')); if (d) { d.open = true; d.scrollIntoView({ block: 'nearest', behavior: 'smooth' }); } };
    });
    return el;
  }

  A.registerMode('ask', { onEnter: onEnter });
  window.ClinicAsk = { ask: ask };
})();
