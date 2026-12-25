/* Phòng khám AI - cảnh 3D (three r128). Xuất đối tượng toàn cục `Clinic`. */
(function (global) {
  'use strict';
  var T = THREE;

  var ZONES = {
    low: { color: '#2f7bf0', label: 'Thấp' },
    ok: { color: '#16a34a', label: 'An toàn' },
    high: { color: '#f59e0b', label: 'Cao' },
    danger: { color: '#e5342d', label: 'Nguy hiểm' }
  };
  var TYPE_COLORS = {
    condition: '#e5483d', symptom: '#f59e0b', risk_factor: '#8b5cf6', test: '#2589e0',
    treatment: '#16a34a', lifestyle: '#0d9f8f', complication: '#d6336c', drug: '#f0843a', gene: '#8fa3d4'
  };
  var TYPE_LABELS = {
    condition: 'Bệnh', symptom: 'Triệu chứng', risk_factor: 'Yếu tố nguy cơ', test: 'Xét nghiệm',
    treatment: 'Điều trị', lifestyle: 'Lối sống', complication: 'Biến chứng', drug: 'Thuốc', gene: 'Gen'
  };
  var REL_VI = {
    treats: 'dùng để điều trị', contraindicated_for: 'chống chỉ định với', off_label_for: 'dùng ngoài chỉ định cho', targets: 'tác động lên', associated_with: 'liên quan tới',
    raises_risk: 'làm tăng nguy cơ', progresses_to: 'tiến triển thành', symptom_of: 'là triệu chứng của',
    diagnoses: 'giúp chẩn đoán', treats: 'điều trị', prevents: 'giúp phòng ngừa', supports: 'hỗ trợ',
    leads_to: 'dẫn đến', causes: 'gây ra', reduces_risk: 'giảm nguy cơ', indicates: 'gợi ý', measures: 'đo', is_a: 'là một loại', treated_by: 'được điều trị bằng', diagnosed_by: 'được chẩn đoán bằng', complication_of: 'là biến chứng của', monitors: 'theo dõi', helps: 'giúp ích cho', prevented_by: 'được ngăn ngừa nhờ', risk_factor_for: 'là yếu tố nguy cơ của'
  };
  function relVi(r) { return REL_VI[r] || String(r || '').replace(/_/g, ' '); }

  var DEFAULT_AGENTS = {
    doctor: { name: 'Bác sĩ trưởng', role: 'Điều phối, kết luận', color: '#2589e0', pos: [0, -3.5], kind: 'doctor' },
    predictor: { name: 'Bác sĩ dữ liệu', role: 'Deep Learning', color: '#7060d8', pos: [-4.95, -2.7], kind: 'predictor' },
    knowledge: { name: 'Thủ thư tri thức', role: 'KB + RAG', color: '#0d9f8f', pos: [4.95, -2.7], kind: 'knowledge' },
    coach: { name: 'Huấn luyện viên', role: 'Reinforcement learning', color: '#f0603a', pos: [-5.0, 2.15], kind: 'coach' },
    guardian: { name: 'Hộ lý an toàn', role: 'Luật cảnh báo', color: '#e8a317', pos: [5.0, 2.15], kind: 'guardian' },
    reporter: { name: 'Thư ký báo cáo', role: 'Sinh hình và bảng', color: '#e8508a', pos: [-2.6, -3.25], kind: 'reporter' },
    critic: { name: 'Bác sĩ phản biện', role: 'Kiểm tra chéo', color: '#8a5cf0', pos: [2.6, -3.25], kind: 'critic' }
  };
  var FACE_POINT = new T.Vector3(0, 0, 6);
  var PATIENT_SPOT = new T.Vector3(1.05, 0, 1.0);
  var PATIENT_DOOR = new T.Vector3(5.7, 0, 4.7);

  /* ---------- tiện ích ---------- */
  var stage, canvas, renderer, scene, camera, controls, clock;
  var clinic, kgGroup, bubblesEl;
  var chars = {}, patient = null, fxList = [], monitors = [], boardState = { tex: null, ctx: null, canvas: null };
  var mode = 'clinic', tween = null, speakerId = null, started = false, W = 800, H = 600;
  var alertState = { until: 0, color: '#f59e0b', level: 'warn' };
  var standMon = null, siren = null, sirenLight = null, hemi = null;
  var kgRadius = 7, kgData = null, kgLayout2d = null, kgNodeMeshes = [], kgHighlight = null, kgSelected = null, onPick = null;
  var raycaster = new T.Raycaster(), mouse = new T.Vector2(), pointerDown = null, hoverId = null;
  var glucoseState = { value: 112, zone: 'ok', hour: 6, series: [] };

  var stdMats = [];  // mọi vật liệu, để chỉnh độ phản chiếu môi trường theo ngày/đêm
  function stdMat(color, o) {
    var m = new T.MeshStandardMaterial(Object.assign({ color: color, roughness: 0.62, metalness: 0.02 }, o || {})); stdMats.push(m); return m;
  }
  function add(parent, geo, mat, x, y, z, noShadow) {
    var m = new T.Mesh(geo, mat);
    m.position.set(x || 0, y || 0, z || 0);
    m.castShadow = !noShadow; m.receiveShadow = true;
    parent.add(m); return m;
  }
  function B(w, h, d) { return new T.BoxGeometry(w, h, d); }
  function Sp(r, a, b, c, d, e, f) { return new T.SphereGeometry(r, a || 20, b || 14, c, d, e, f); }
  function Cy(rt, rb, h, s, hs, oe, ts, tl) { return new T.CylinderGeometry(rt, rb, h, s || 20, hs, oe, ts, tl); }
  // Màu viết dạng #rrggbb (sRGB) được đổi sang tuyến tính khi vào vật liệu, rồi đổi lại lúc xuất hình: sáng tối chuyển mềm và đúng màu.
  ['setStyle', 'setHex'].forEach(function (k) { var old = T.Color.prototype[k]; T.Color.prototype[k] = function (v) { old.call(this, v); return this.convertSRGBToLinear(); }; });
  /** Màu giữ nguyên giá trị sRGB, dùng để tính toán trên mã màu và làm màu nền. */
  function raw(hex) { var n = parseInt(hex.slice(1), 16); return new T.Color().setRGB((n >> 16 & 255) / 255, (n >> 8 & 255) / 255, (n & 255) / 255); }
  function shade(hex, l) { var c = raw(hex), q = {}; c.getHSL(q); c.setHSL(q.h, q.s, clamp(q.l + l, 0, 1)); return '#' + c.getHexString(); }
  function clamp(v, a, b) { return Math.max(a, Math.min(b, v)); }
  function lerp(a, b, t) { return a + (b - a) * t; }
  function ease(t) { return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2; }
  function angDiff(a, b) { var d = (b - a) % (Math.PI * 2); if (d > Math.PI) d -= Math.PI * 2; if (d < -Math.PI) d += Math.PI * 2; return d; }
  function mulberry(seed) { var a = seed >>> 0; return function () { a |= 0; a = a + 0x6D2B79F5 | 0; var t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }

  function canvasTex(w, h, draw) {
    var c = document.createElement('canvas'); c.width = w; c.height = h;
    var ctx = c.getContext('2d'); if (draw) draw(ctx, w, h);
    var tex = new T.CanvasTexture(c); tex.anisotropy = 4; tex.minFilter = T.LinearFilter; tex.encoding = T.sRGBEncoding;
    return { canvas: c, ctx: ctx, tex: tex };
  }
  function rrect(ctx, x, y, w, h, r) {
    ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
  }
  var FONT = '"Segoe UI","Helvetica Neue",Arial,sans-serif';

  /* ---------- biển tên ---------- */
  function makeSign(name, role, color) {
    var ct = canvasTex(512, 170);
    function draw(n, r) {
      var ctx = ct.ctx; ctx.clearRect(0, 0, 512, 170); ctx.fillStyle = color; rrect(ctx, 14, 34, 12, 104, 6); ctx.fill();
      ctx.fillStyle = '#14213c'; ctx.font = 'bold 60px ' + FONT; ctx.textBaseline = 'middle'; ctx.fillText(n, 48, 62, 456);
      ctx.fillStyle = shade(color, -0.2); ctx.font = '600 37px ' + FONT; ctx.fillText(r, 48, 120, 456); ct.tex.needsUpdate = true;
    }
    draw(name, role);
    var m = new T.Mesh(new T.PlaneGeometry(1.72, 0.571), new T.MeshBasicMaterial({ map: ct.tex, transparent: true }));
    m.userData.redraw = draw; return m;
  }

  /* ---------- mô hình 3D: xem models.js ---------- */
  var M = global.ClinicModels({ T: T, stdMat: stdMat, add: add, canvasTex: canvasTex, shade: shade, FONT: FONT });
  var buildRobot = M.buildRobot, buildPatient = M.buildPatient, setFood = M.setFood;

  var ACTION_STATE = { rest: 'rest', sweet: 'eat', light_meal: 'eat', normal_meal: 'eat', heavy_meal: 'eat', walk: 'walk', workout: 'workout', skip: 'skip' };

  function updatePatient(t, dt) {
    var u = patient.userData, p = u.pose, s = u.state;
    u.stateT += dt;
    var tp = { aLx: 0, aRx: 0, aLz: -0.08, aRz: 0.08, lLx: 0, lRx: 0, lLz: 0, lRz: 0, eL: -0.2, eR: -0.2, y: Math.sin(t * 1.8 + 1) * 0.008, rz: 0, hx: 0, hz: 0 };
    var closed = false;
    if (s === 'walk') {
      var w = Math.sin(u.stateT * 7);
      tp.lLx = w * 0.45; tp.lRx = -w * 0.45; tp.aLx = -w * 0.45; tp.aRx = w * 0.45; tp.eL = tp.eR = -0.55; tp.y = Math.abs(w) * 0.03;
    } else if (s === 'eat') {
      var e = 0.5 + 0.5 * Math.sin(u.stateT * 5.5);
      tp.aRx = -0.75 - 0.3 * e; tp.eR = -1.35 - 0.65 * e; tp.aRz = 0.02; tp.hx = 0.08 * e; tp.aLx = -0.3; tp.eL = -0.7;
    } else if (s === 'workout') {
      var ph = Math.sin(u.stateT * 6.5), ab = 0.5 + 0.5 * ph;
      tp.aLz = -(0.2 + 2.6 * ab); tp.aRz = 0.2 + 2.6 * ab; tp.lLz = -0.28 * ab; tp.lRz = 0.28 * ab; tp.y = Math.abs(ph) * 0.2;
    } else if (s === 'rest') {
      var st = 0.5 + 0.5 * Math.sin(u.stateT * 1.6);
      tp.aLz = -(0.3 + 2.3 * st); tp.aRz = 0.3 + 2.3 * st; tp.hx = 0.15; tp.hz = 0.12 * Math.sin(u.stateT * 1.2); tp.y = -0.04; closed = true;
    } else if (s === 'skip') {
      tp.aLz = -0.7; tp.aRz = 0.7; tp.y = Math.max(0, Math.sin(u.stateT * 5)) * 0.05; tp.hz = 0.18 * Math.sin(u.stateT * 3.5); tp.rz = 0.05 * Math.sin(u.stateT * 3.5);
    } else if (s === 'wave') {
      tp.aRz = 2.5 + 0.22 * Math.sin(u.stateT * 8); tp.eR = 0;
    }
    var k = Math.min(1, dt * 9);
    Object.keys(tp).forEach(function (key) { p[key] = lerp(p[key], tp[key], k); });
    u.arms[0].rotation.x = p.aLx; u.arms[1].rotation.x = p.aRx;
    u.arms[0].rotation.z = p.aLz; u.arms[1].rotation.z = p.aRz;
    u.fores[0].rotation.x = p.eL; u.fores[1].rotation.x = p.eR;
    u.legs[0].rotation.x = p.lLx; u.legs[1].rotation.x = p.lRx; u.legs[0].rotation.z = p.lLz; u.legs[1].rotation.z = p.lRz;
    u.rig.position.y = p.y; u.rig.rotation.z = p.rz;
    u.food.visible = (s === 'eat');
    u.zzz.visible = (s === 'rest'); if (u.zzz.visible) u.zzz.position.y = 2.85 + Math.sin(u.stateT * 2) * 0.12;
    u.closed = closed;
    // di chuyển
    if (u.move) {
      var m = u.move, dx = m.to.x - patient.position.x, dz = m.to.z - patient.position.z, d = Math.sqrt(dx * dx + dz * dz);
      if (d < 0.08) { var r = m.resolve; u.move = null; setPatientState('idle'); patient.rotation.y = m.faceYaw; if (r) r(); }
      else {
        var step = Math.min(d, m.speed * dt); patient.position.x += dx / d * step; patient.position.z += dz / d * step;
        var ty = Math.atan2(dx, dz); patient.rotation.y += angDiff(patient.rotation.y, ty) * Math.min(1, dt * 8);
      }
    }
  }
  function setPatientState(s) { var u = patient.userData; if (u.state !== s) { u.state = s; u.stateT = 0; } }

  /* ---------- cập nhật robot mỗi khung ---------- */
  function updateChar(c, t, dt) {
    var u = c.userData, speaking = c.userData.speaking, working = c.userData.working;
    var ph = t + u.phase;
    var bounce = Math.sin(ph * 1.7) * 0.007;
    var arm0 = -0.07 - Math.sin(ph * 1.3) * 0.015, arm1 = 0.07 + Math.sin(ph * 1.3 + 1) * 0.015;
    var ax0 = 0, ax1 = 0;
    var glow = 0.05;
    if (speaking) {
      bounce = Math.sin(t * 3.2) * 0.012; glow = 0.17 + 0.05 * Math.sin(t * 4);
      arm1 = 0.24 + 0.16 * Math.sin(t * 2.6); ax1 = -0.5 + 0.18 * Math.sin(t * 3.4); arm0 = -0.12; ax0 = -0.12 + 0.08 * Math.sin(t * 2.1);
      u.mouth.scale.y = 0.4 + Math.abs(Math.sin(t * 13)) * 1.0;
    } else u.mouth.scale.y = lerp(u.mouth.scale.y, 0.5, 0.3);
    if (working) { glow = 0.14 + 0.06 * Math.sin(t * 6); }
    u.rig.position.y = lerp(u.rig.position.y, bounce, 0.4);
    u.arms[0].rotation.z = lerp(u.arms[0].rotation.z, arm0, 0.2); u.arms[1].rotation.z = lerp(u.arms[1].rotation.z, arm1, 0.2);
    u.arms[0].rotation.x = lerp(u.arms[0].rotation.x, ax0, 0.2); u.arms[1].rotation.x = lerp(u.arms[1].rotation.x, ax1, 0.2);
    u.mats.forEach(function (m) { m.emissiveIntensity = lerp(m.emissiveIntensity, glow, 0.25); });
    u.ring.material.opacity = lerp(u.ring.material.opacity, speaking ? 0.55 + 0.25 * Math.sin(t * 6) : 0, 0.2);
    u.ring.scale.setScalar(1 + (speaking ? 0.08 * Math.sin(t * 6) : 0));
    u.orb.visible = !!working; if (working) { u.orb.rotation.y += dt * 4; }
    if (u.book && speaking) u.book.rotation.z = Math.sin(t * 2.4) * 0.04; else if (u.book) u.book.rotation.z *= 0.9;
    // quay đầu
    var target;
    if (c.userData.look && c.userData.look !== c) {
      var dx = c.userData.look.position.x - c.position.x, dz = c.userData.look.position.z - c.position.z;
      target = angDiff(c.rotation.y, Math.atan2(dx, dz));
    } else target = Math.sin(t * 0.45 + u.phase * 2) * 0.24 * (Math.sin(t * 0.17 + u.phase) > 0 ? 1 : 0.3);
    u.head.rotation.y = lerp(u.head.rotation.y, clamp(target, -0.9, 0.9), 0.07);
    u.head.rotation.x = lerp(u.head.rotation.x, working ? -0.2 : (speaking ? 0.06 * Math.sin(t * 8) : 0), 0.12);
    // chớp mắt
    blinkEyes(u, t, false);
  }
  function blinkEyes(u, t, forceClosed) {
    if (t > u.blinkAt) { u.blink = t + 0.13; u.blinkAt = t + 2.3 + Math.random() * 3; }
    var shut = forceClosed || t < u.blink;
    u.eyes.forEach(function (e) { e.scale.y = lerp(e.scale.y, shut ? 0.12 : 1.35, 0.5); });
  }

  /* ---------- đồ vật phòng khám ---------- */
  /* ---------- ngày và đêm (chế độ Sống 24 giờ) ---------- */
  var skyTex = null, clockTex = null, lamps = [], glows = [], lights = {}, dayGoal = 1, dayNow = 1, skyHour = 12;
  /** Độ sáng của trời theo giờ: 0 là đêm, 1 là ban ngày; chuyển dần lúc 5–7 giờ và 17–19 giờ. */
  function daylight(h) { h = ((h % 24) + 24) % 24; return h < 12 ? clamp((h - 5) / 2, 0, 1) : 1 - clamp((h - 17) / 2, 0, 1); }
  function mix(a, b, k) { return '#' + raw(a).lerp(raw(b), k).getHexString(); }
  function drawSky(hour) {
    var ctx = skyTex.ctx, k = daylight(hour), dusk = 1 - Math.abs(2 * k - 1), i, gr = ctx.createLinearGradient(0, 0, 0, 256);
    gr.addColorStop(0, mix(mix('#0b1640', '#7cc8ff', k), '#6d6bc4', dusk * 0.6)); gr.addColorStop(1, mix(mix('#24356e', '#f3fbff', k), '#ffab73', dusk));
    ctx.fillStyle = gr; ctx.fillRect(0, 0, 256, 256);
    var rnd = mulberry(11); ctx.fillStyle = 'rgba(255,255,255,' + (0.95 * (1 - k)) + ')';
    for (i = 0; i < 46; i++) { ctx.beginPath(); ctx.arc(rnd() * 256, rnd() * 190, 0.8 + rnd() * 1.7, 0, 7); ctx.fill(); }
    if (k < 0.5) { ctx.fillStyle = '#fff4c9'; ctx.beginPath(); ctx.arc(190, 62, 27, 0, 7); ctx.fill(); ctx.fillStyle = mix('#0b1640', '#24356e', 0.25); ctx.beginPath(); ctx.arc(178, 54, 24, 0, 7); ctx.fill(); }
    ctx.fillStyle = 'rgba(255,255,255,' + (0.95 * k) + ')';
    [[60, 80, 36], [100, 72, 44], [150, 88, 34], [190, 180, 30], [220, 170, 24]].forEach(function (c) { ctx.beginPath(); ctx.arc(c[0], c[1], c[2], 0, 7); ctx.fill(); });
    [[mix('#1b2a55', '#c3d6e8', k), 12, 40, 64], [mix('#141f42', '#a5bfd8', k), 9, 24, 44]].forEach(function (q, d) {
      for (var x = -4, n = 0; x < 256; n++) { var w = 14 + rnd() * 20, ht = q[2] + rnd() * q[3], y = 256 - ht; ctx.fillStyle = q[0]; ctx.fillRect(x, y, w, ht); ctx.fillStyle = k < 0.55 ? 'rgba(255,221,140,.85)' : 'rgba(255,255,255,.35)'; for (var a = x + 3; a < x + w - 3; a += 5) for (var b = y + 5; b < 250; b += 7) if (rnd() < (k < 0.55 ? 0.42 : 0.6)) ctx.fillRect(a, b, 2, 3); x += w + (d ? 5 : 1); }
    }); skyTex.tex.needsUpdate = true;
  }
  function drawClock(hour) {
    var ctx = clockTex.ctx, i, a; ctx.fillStyle = '#fff'; ctx.beginPath(); ctx.arc(128, 128, 120, 0, 7); ctx.fill(); ctx.lineWidth = 9; ctx.strokeStyle = '#24314f'; ctx.stroke();
    ctx.strokeStyle = '#16213e'; ctx.lineCap = 'round'; ctx.lineWidth = 6;
    for (i = 0; i < 12; i++) { a = i * Math.PI / 6; ctx.beginPath(); ctx.moveTo(128 + Math.cos(a) * 98, 128 + Math.sin(a) * 98); ctx.lineTo(128 + Math.cos(a) * 110, 128 + Math.sin(a) * 110); ctx.stroke(); }
    ctx.lineWidth = 10; [[hour / 12, 52], [hour % 1, 78]].forEach(function (q) { a = q[0] * Math.PI * 2 - Math.PI / 2; ctx.beginPath(); ctx.moveTo(128, 128); ctx.lineTo(128 + Math.cos(a) * q[1], 128 + Math.sin(a) * q[1]); ctx.stroke(); });
    clockTex.tex.needsUpdate = true;
  }
  /** Bản đồ môi trường kiểu phòng chụp: trần sáng, tường ấm, vài tấm đèn; nhờ nó kim loại, kính và nhựa bóng có phản chiếu. */
  function studioLight() {
    var sc = new T.Scene(), pm = new T.PMREMGenerator(renderer), g = new T.SphereGeometry(20, 24, 16), col = [], p = g.attributes.position, a = raw('#c9b79f'), b = raw('#e9eef6'), c = raw('#f8fbff'), q = new T.Color();
    for (var i = 0; i < p.count; i++) { var y = p.getY(i) / 20; if (y < 0) q.copy(b).lerp(a, -y); else q.copy(b).lerp(c, y); col.push(q.r * 0.75, q.g * 0.75, q.b * 0.75); }
    g.setAttribute('color', new T.Float32BufferAttribute(col, 3)); sc.add(new T.Mesh(g, new T.MeshBasicMaterial({ vertexColors: true, side: T.BackSide })));
    [[0, 14, 4, 9, 5, 5], [-13, 6, 5, 4, 7, 3.2], [13, 7, 6, 4, 7, 2.6]].forEach(function (e) { var m = new T.Mesh(new T.PlaneGeometry(e[3], e[4]), new T.MeshBasicMaterial({ side: T.DoubleSide })); m.material.color.setRGB(e[5], e[5], e[5]); m.position.set(e[0], e[1], e[2]); m.lookAt(0, 0, 0); sc.add(m); });
    var t = pm.fromScene(sc, 0.03).texture; pm.dispose(); return t;
  }
  /** Chuyển dần ánh sáng phòng về đúng mức của giờ hiện tại. */
  function applyDaylight(dt) {
    if (Math.abs(dayNow - dayGoal) < 0.002 && lights.set === dayGoal) return;
    dayNow = lerp(dayNow, dayGoal, 1 - Math.exp(-dt * 2.2)); if (Math.abs(dayNow - dayGoal) < 0.002) { dayNow = dayGoal; lights.set = dayGoal; }
    var k = dayNow; hemi.intensity = lerp(0.1, 0.24, k); hemi.color.set(mix('#7f95e0', '#ffffff', k)); lights.amb.intensity = 0.03; stdMats.forEach(function (m) { m.envMapIntensity = lerp(0.1, 0.5, k); });
    lights.sun.intensity = lerp(0.16, 0.62, k); lights.sun.color.set(mix('#8fa8ff', '#fff4e0', k));
    lamps.forEach(function (l) { l.intensity = lerp(1.0, 0, k); });
    glows.forEach(function (m) { m.color.set(mix('#ffe3b0', '#ffffff', k)); });
    if (mode !== 'kg') scene.background.copy(raw(mix('#101c42', '#e4edf6', k)));
  }

  /* ---------- pháo giấy và vòng sáng dưới chân người đang nói ---------- */
  function confetti() {
    var g = new T.Group(), cols = ['#f0603a', '#e8a317', '#0d9f8f', '#2589e0', '#7060d8', '#e8508a'], bits = [], i, t0 = performance.now(); clinic.add(g);
    for (i = 0; i < 150; i++) {
      var m = new T.Mesh(new T.PlaneGeometry(0.13, 0.2), new T.MeshBasicMaterial({ color: cols[i % 6], side: T.DoubleSide }));
      m.position.set((Math.random() - 0.5) * 9, 5 + Math.random() * 3.5, (Math.random() - 0.3) * 6); m.userData = { v: 1.1 + Math.random() * 1.3, w: Math.random() * 6, s: 3 + Math.random() * 5 }; g.add(m); bits.push(m);
    }
    fxList.push({ update: function (dt) {
      var t = (performance.now() - t0) / 1000;
      bits.forEach(function (m) { if (m.position.y > 0.05) { m.position.y -= m.userData.v * dt; m.position.x += Math.sin(t * 2 + m.userData.w) * dt * 0.5; m.rotation.x = t * m.userData.s; m.rotation.y = t * m.userData.s * 0.7; } });
      if (t < 7.5) return true; clinic.remove(g); bits.forEach(function (m) { m.geometry.dispose(); m.material.dispose(); }); return false;
    } });
  }
  var halo = null;
  function updateHalo(t) {
    if (!halo) { halo = new T.Mesh(new T.RingGeometry(0.6, 0.72, 48), new T.MeshBasicMaterial({ transparent: true, depthWrite: false })); halo.rotation.x = -Math.PI / 2; clinic.add(halo); }
    var c = speakerId === 'patient' ? patient : chars[speakerId]; halo.visible = !!c; if (!c) return;
    halo.position.set(c.position.x, 0.09, c.position.z); halo.scale.setScalar(1.15 + 0.12 * Math.sin(t * 4)); halo.material.color.set(c.userData.color || '#2589e0'); halo.material.opacity = 0.6 + 0.25 * Math.sin(t * 4);
  }

  function buildRoom() {
    var g = new T.Group(); clinic = g; scene.add(g); var HT = 7.7, white = stdMat('#fbfcfe', { roughness: 0.8 }), wall = stdMat('#f1f5f9', { roughness: 0.9 }), side = stdMat('#f4f7fb', { roughness: 0.9, emissive: '#e6eef7', emissiveIntensity: 0.13 }), low = stdMat('#d5e1ec', { roughness: 0.8 }), oak = stdMat('#c9a27a', { roughness: 0.7 }), frameM = stdMat('#3b4763', { roughness: 0.5 }), i;
    // sàn gạch khổ lớn, hơi bóng; ở giữa là vòng tròn hội chẩn
    var floorTex = canvasTex(1024, 1024, function (ctx) {
      var rnd = mulberry(5), a, b, k; ctx.fillStyle = '#e8ecf1'; ctx.fillRect(0, 0, 1024, 1024);
      for (a = 0; a < 4; a++) for (b = 0; b < 4; b++) { var v = Math.floor(rnd() * 7); ctx.fillStyle = 'rgb(' + (229 + v) + ',' + (233 + v) + ',' + (238 + v) + ')'; ctx.fillRect(a * 256, b * 256, 256, 256); }
      for (k = 0; k < 5200; k++) { ctx.fillStyle = rnd() < 0.5 ? 'rgba(120,136,160,.13)' : 'rgba(255,255,255,.4)'; ctx.fillRect(rnd() * 1024, rnd() * 1024, 1 + rnd() * 2.4, 1 + rnd() * 2.4); }
      ctx.strokeStyle = 'rgba(140,156,180,.5)'; ctx.lineWidth = 3; for (a = 0; a <= 4; a++) { ctx.beginPath(); ctx.moveTo(a * 256, 0); ctx.lineTo(a * 256, 1024); ctx.moveTo(0, a * 256); ctx.lineTo(1024, a * 256); ctx.stroke(); }
    });
    floorTex.tex.wrapS = floorTex.tex.wrapT = T.RepeatWrapping; floorTex.tex.repeat.set(2.4, 2.23); floorTex.tex.anisotropy = 8;
    var floor = new T.Mesh(new T.PlaneGeometry(14.4, 13.4), stdMat('#c3ccd6', { map: floorTex.tex, roughness: 0.4 })); floor.rotation.x = -Math.PI / 2; floor.position.set(0, 0, 0.7); floor.receiveShadow = true; g.add(floor);
    add(g, Cy(2.75, 2.75, 0.02, 64), stdMat('#a9bfd2', { roughness: 0.55 }), 0, 0.012, 1.0, true); add(g, Cy(2.52, 2.52, 0.024, 64), stdMat('#c4d3e0', { roughness: 0.5 }), 0, 0.014, 1.0, true);
    var led = new T.Mesh(new T.RingGeometry(2.6, 2.66, 72), new T.MeshBasicMaterial({ color: '#58b4e8' })); led.rotation.x = -Math.PI / 2; led.position.set(0, 0.03, 1.0); g.add(led);
    // tường, phào và dải đèn hắt
    add(g, B(14.6, HT, 0.3), wall, 0, HT / 2, -6.15).castShadow = false;
    [-1, 1].forEach(function (s) {
      add(g, B(0.3, HT, 13.4), side, s * 7.15, HT / 2, 0.6).castShadow = false; add(g, B(0.34, 1.15, 13.4), low, s * 7.1, 0.58, 0.6, true); add(g, B(0.38, 0.06, 13.4), oak, s * 7.08, 1.18, 0.6, true); add(g, B(0.4, 0.14, 13.4), frameM, s * 7.06, 0.07, 0.6, true);
      var strip = new T.MeshBasicMaterial({ color: '#ffffff' }); glows.push(strip); add(g, B(0.09, 0.09, 12.8), strip, s * 6.93, HT - 0.12, 0.6, true);
    });
    add(g, B(14.6, 1.15, 0.34), low, 0, 0.58, -6.1, true); add(g, B(14.6, 0.06, 0.38), oak, 0, 1.18, -6.08, true); add(g, B(14.6, 0.14, 0.4), frameM, 0, 0.07, -6.06, true);
    var top = new T.MeshBasicMaterial({ color: '#ffffff' }); glows.push(top); add(g, B(13.8, 0.09, 0.09), top, 0, HT - 0.12, -5.93, true);
    // hai mảng nan gỗ hai bên màn hình lớn
    [-1, 1].forEach(function (s) { add(g, B(1.75, HT - 1.5, 0.05), stdMat('#8a6849', { roughness: 0.9 }), s * 6.05, 1.25 + (HT - 1.5) / 2, -5.98, true); for (i = 0; i < 11; i++) add(g, B(0.09, HT - 1.5, 0.1), oak, s * 6.05 - 0.78 + i * 0.156, 1.25 + (HT - 1.5) / 2, -5.93, true); });
    // tên phòng khám trên tường
    var name = canvasTex(1536, 128, function (ctx) { ctx.fillStyle = '#2378d6'; rrect(ctx, 306, 14, 100, 100, 26); ctx.fill(); ctx.fillStyle = '#fff'; ctx.fillRect(344, 32, 24, 64); ctx.fillRect(324, 52, 64, 24); ctx.fillStyle = '#1b2c4d'; ctx.font = 'bold 82px ' + FONT; ctx.textBaseline = 'middle'; ctx.fillText('PHÒNG KHÁM AI', 440, 68); });
    var nm = new T.Mesh(new T.PlaneGeometry(6.6, 0.55), new T.MeshBasicMaterial({ map: name.tex, transparent: true })); nm.position.set(0, 7.12, -5.97); g.add(nm);
    // cửa sổ cao nhìn ra thành phố
    skyTex = canvasTex(256, 256); drawSky(12);
    [[-6.97, -3.2, 1], [-6.97, 4.0, 1], [6.97, -2.9, -1]].forEach(function (w) {
      var wg = new T.Group(); wg.position.set(w[0], 3.95, w[1]); wg.rotation.y = w[2] * Math.PI / 2; g.add(wg); add(wg, B(3.0, 4.3, 0.1), frameM, 0, 0, 0, true);
      var pane = new T.Mesh(new T.PlaneGeometry(2.84, 4.14), new T.MeshBasicMaterial({ map: skyTex.tex })); pane.position.z = 0.06; wg.add(pane); add(wg, B(0.06, 4.14, 0.05), frameM, 0, 0, 0.09, true); add(wg, B(2.84, 0.06, 0.05), frameM, 0, 0.9, 0.09, true); add(wg, B(3.2, 0.09, 0.34), white, 0, -2.2, 0.14, true);
    });
    // cửa kính ra vào (tường phải)
    var door = new T.Group(); door.position.set(6.96, 0, 4.7); door.rotation.y = -Math.PI / 2; g.add(door); add(door, B(2.5, 4.3, 0.1), frameM, 0, 2.15, 0, true); [-1, 1].forEach(function (s) { add(door, B(1.12, 4.1, 0.05), stdMat('#cfe6f5', { roughness: 0.15, emissive: '#bfe0f4', emissiveIntensity: 0.25 }), s * 0.59, 2.1, 0.05, true); add(door, B(0.04, 0.9, 0.08), stdMat('#c3cedb', { metalness: 0.85, roughness: 0.25 }), s * 0.12, 2.0, 0.12, true); });
    var dsign = canvasTex(512, 96, function (ctx) { ctx.fillStyle = '#1f7a5c'; rrect(ctx, 0, 0, 512, 96, 18); ctx.fill(); ctx.fillStyle = '#fff'; ctx.font = 'bold 52px ' + FONT; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText('LỐI VÀO', 256, 50); }), dm = new T.Mesh(new T.PlaneGeometry(1.7, 0.32), new T.MeshBasicMaterial({ map: dsign.tex, transparent: true })); dm.position.set(0, 4.62, 0.1); door.add(dm);
    // màn hình lớn: đồ thị tri thức, hoặc kết quả xét nghiệm
    var board = new T.Group(); board.position.set(0, 4.45, -5.93); g.add(board); clinic.userData.board = board; add(board, M.RB(10.06, 4.36, 0.14, 0.06), stdMat('#10182c', { roughness: 0.3 }), 0, 0, 0, true);
    boardState = canvasTex(2048, 860); var bm = new T.Mesh(new T.PlaneGeometry(9.8, 4.11), new T.MeshBasicMaterial({ map: boardState.tex })); bm.position.z = 0.08; board.add(bm); drawBoard();
    // đồng hồ
    clockTex = canvasTex(256, 256); drawClock(10.2); var cm = new T.Mesh(new T.CircleGeometry(0.46, 40), new T.MeshBasicMaterial({ map: clockTex.tex })); cm.position.set(-6.05, 5.7, -5.85); g.add(cm);
    // đèn buổi tối (không có chao đèn để khỏi che màn hình)
    [-4.2, 4.2].forEach(function (x) { var bulb = new T.PointLight('#ffe0b0', 0, 15, 1.6); bulb.position.set(x, 6.2, 0.6); g.add(bulb); lamps.push(bulb); });
    M.furniture(g);
  }

  /* bàn làm việc cho từng nhân vật */
  function buildDesk(id, def) {
    var g = new T.Group(), p = chars[id].position;
    var dir = new T.Vector3(FACE_POINT.x - p.x, 0, FACE_POINT.z - p.z).normalize();
    g.position.set(p.x + dir.x * 0.95, 0, p.z + dir.z * 0.95);
    g.rotation.y = Math.atan2(dir.x, dir.z);
    var reg = {}; M.desk(g, def, reg); if (reg.siren) { siren = reg.siren; sirenLight = reg.sirenLight; }
    var sign = makeSign(def.name, def.role, def.color); sign.position.set(0, 0.66, 0.306); g.add(sign); chars[id].userData.sign = sign;
    clinic.add(g); return g;
  }

  /* màn hình theo dõi đường huyết */
  function makeMonitor(w, h, standing) {
    var g = new T.Group();
    var cvs = canvasTex(1024, Math.round(1024 * h / w));
    var mon = { ct: cvs, w: 1024, h: Math.round(1024 * h / w), group: g };
    M.monitor(g, w, h, standing);
    var screen = new T.Mesh(new T.PlaneGeometry(w, h), new T.MeshBasicMaterial({ map: cvs.tex })); screen.position.z = 0.07; g.add(screen);
    monitors.push(mon); drawMonitor(mon); return g;
  }
  function drawMonitor(mon) {
    var ctx = mon.ct.ctx, W2 = mon.w, H2 = mon.h, z = ZONES[glucoseState.zone] || ZONES.ok;
    ctx.fillStyle = '#0c1f3d'; ctx.fillRect(0, 0, W2, H2);
    var gx = W2 * 0.05, gy = H2 * 0.6, gw = W2 * 0.9, gh = H2 * 0.34;
    // dải an toàn 70-180, thang 40-300
    function yOf(v) { return gy + gh - (clamp(v, 40, 300) - 40) / 260 * gh; }
    ctx.fillStyle = 'rgba(34,197,94,0.28)'; ctx.fillRect(gx, yOf(180), gw, yOf(70) - yOf(180));
    ctx.strokeStyle = 'rgba(255,255,255,0.35)'; ctx.lineWidth = 2; ctx.setLineDash([8, 8]);
    [70, 180].forEach(function (v) { ctx.beginPath(); ctx.moveTo(gx, yOf(v)); ctx.lineTo(gx + gw, yOf(v)); ctx.stroke(); }); ctx.setLineDash([]);
    ctx.fillStyle = '#9fe9b5'; ctx.font = 'bold ' + Math.round(H2 * 0.05) + 'px ' + FONT; ctx.textBaseline = 'middle'; ctx.fillText('70', gx + 4, yOf(70) - 14); ctx.fillText('180', gx + 4, yOf(180) + 14);
    var s = glucoseState.series;
    if (s.length > 1) {
      ctx.lineWidth = Math.max(5, H2 * 0.016); ctx.lineJoin = 'round'; ctx.strokeStyle = '#7fe3ff'; ctx.beginPath();
      s.forEach(function (p, i) { var x = gx + gw * (p.hour - 6) / 24, y = yOf(p.glucose); if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); }); ctx.stroke();
      var last = s[s.length - 1]; ctx.fillStyle = z.color; ctx.beginPath(); ctx.arc(gx + gw * (last.hour - 6) / 24, yOf(last.glucose), H2 * 0.03, 0, 7); ctx.fill();
    }
    ctx.fillStyle = z.color; ctx.font = 'bold ' + Math.round(H2 * 0.3) + 'px ' + FONT; ctx.textBaseline = 'alphabetic';
    var vt = String(Math.round(glucoseState.value)); ctx.fillText(vt, gx, H2 * 0.56); var vw = ctx.measureText(vt).width;
    ctx.fillStyle = '#e6f0ff'; ctx.font = 'bold ' + Math.round(H2 * 0.075) + 'px ' + FONT; ctx.fillText('mg/dL', gx + vw + 12, H2 * 0.56);
    var hh = Math.floor(glucoseState.hour) % 24;
    ctx.fillStyle = '#ffd166'; ctx.font = 'bold ' + Math.round(H2 * 0.1) + 'px ' + FONT; ctx.fillText('Giờ ' + (hh < 10 ? '0' : '') + hh + ':00', gx, H2 * 0.13);
    ctx.fillStyle = z.color; rrect(ctx, W2 * 0.62, H2 * 0.03, W2 * 0.33, H2 * 0.14, 14); ctx.fill();
    ctx.fillStyle = '#ffffff'; ctx.font = 'bold ' + Math.round(H2 * 0.09) + 'px ' + FONT; ctx.textAlign = 'center'; ctx.fillText(z.label.toUpperCase(), W2 * 0.785, H2 * 0.14); ctx.textAlign = 'left';
    mon.ct.tex.needsUpdate = true;
  }

  /* ---------- bảng đồ thị trên tường ---------- */
  var boardExtra = null, boardShow = null;
  function drawBoard() {
    var ctx = boardState.ctx, W2 = 2048, H2 = 860;
    if (boardShow) { ctx.save(); boardShow(ctx, W2, H2, FONT); ctx.restore(); boardState.tex.needsUpdate = true; return; }
    var bg = ctx.createLinearGradient(0, 0, W2, H2); bg.addColorStop(0, '#0c1730'); bg.addColorStop(1, '#14264a');
    ctx.fillStyle = bg; ctx.fillRect(0, 0, W2, H2);
    ctx.fillStyle = '#ffffff'; ctx.font = 'bold 64px ' + FONT; ctx.textBaseline = 'middle'; ctx.fillText('Đồ thị tri thức', 40, 54); if (boardExtra) { ctx.font = 'bold 34px ' + FONT; ctx.fillStyle = '#9db4e0'; ctx.fillText(boardExtra.total + ' nút, gồm cả thuốc và gen', 40, 108); }
    // chú giải
    var lx = W2 - 40;
    Object.keys(TYPE_COLORS).filter(function (k) { return k !== 'drug' && k !== 'gene'; }).reverse().forEach(function (k) { ctx.font = 'bold 34px ' + FONT; var tw = ctx.measureText(TYPE_LABELS[k]).width; lx -= tw; ctx.fillStyle = '#dbe6fb'; ctx.fillText(TYPE_LABELS[k], lx, 54); lx -= 26; ctx.fillStyle = TYPE_COLORS[k]; ctx.beginPath(); ctx.arc(lx, 54, 12, 0, 7); ctx.fill(); lx -= 26; });
    if (!kgData || !kgLayout2d) { ctx.fillStyle = '#9db4e0'; ctx.font = 'bold 48px ' + FONT; ctx.textAlign = 'center'; ctx.fillText('Đang tải đồ thị tri thức...', W2 / 2, H2 / 2 + 30); ctx.textAlign = 'left'; boardState.tex.needsUpdate = true; return; }
    var hl = kgHighlight; var X = function (p) { return 190 + p[0] * (W2 - 380); }, Y = function (p) { return 150 + p[1] * (H2 - 230); };
    if (boardExtra) boardExtra.dots.forEach(function (d) {
      var p = kgLayout2d[d.home]; if (!p) return; var x = X(p), y = Y(p), q = x + Math.cos(d.a) * d.r * 1.25, w = y + Math.sin(d.a) * d.r; if (w < 125 || w > H2 - 8) return;
      ctx.globalAlpha = hl ? 0.35 : 0.8; ctx.strokeStyle = 'rgba(140,165,225,.2)'; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(q, w); ctx.stroke(); ctx.fillStyle = d.gene ? '#8fa3d4' : '#f0843a'; ctx.beginPath(); ctx.arc(q, w, d.gene ? 5.5 : 8.5, 0, 7); ctx.fill(); ctx.globalAlpha = 1;
    });
    kgData.edges.forEach(function (e) {
      var a = kgLayout2d[e.source], b = kgLayout2d[e.target]; if (!a || !b) return;
      var on = hl && hl[e.source] && hl[e.target];
      ctx.strokeStyle = on ? '#ffc04d' : 'rgba(140,165,220,0.5)'; ctx.lineWidth = on ? 7 : 3; ctx.beginPath(); ctx.moveTo(X(a), Y(a)); ctx.lineTo(X(b), Y(b)); ctx.stroke();
    });
    var deg = {}, used = []; kgData.edges.forEach(function (e) { deg[e.source] = (deg[e.source] || 0) + 1; deg[e.target] = (deg[e.target] || 0) + 1; });
    kgData.nodes.forEach(function (n) {
      var p = kgLayout2d[n.id]; if (!p) return; var on = hl && hl[n.id], x = X(p), y = Y(p), r = on ? 30 : 20;
      if (on) { ctx.fillStyle = 'rgba(255,170,0,0.35)'; ctx.beginPath(); ctx.arc(x, y, 54, 0, 7); ctx.fill(); ctx.fillStyle = 'rgba(255,170,0,0.55)'; ctx.beginPath(); ctx.arc(x, y, 42, 0, 7); ctx.fill(); }
      ctx.globalAlpha = hl && !on ? 0.45 : 1; ctx.fillStyle = TYPE_COLORS[n.type] || '#667'; ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fill(); ctx.lineWidth = 4; ctx.strokeStyle = 'rgba(255,255,255,.85)'; ctx.stroke(); ctx.globalAlpha = 1;
      used.push([x - r, y - r, x + r, y + r]);
    });
    // nhãn: ưu tiên nút đang sáng rồi tới nút nhiều quan hệ; thử trên, dưới, phải, trái; không còn chỗ trống thì bỏ (tab Bản đồ tri thức có đủ nhãn)
    kgData.nodes.slice().sort(function (a, b) { return (hl ? !!hl[b.id] - !!hl[a.id] : 0) || (deg[b.id] || 0) - (deg[a.id] || 0); }).forEach(function (n) {
      var p = kgLayout2d[n.id]; if (!p) return; var on = hl && hl[n.id], x = X(p), y = Y(p), r = on ? 30 : 20, fs = on ? 42 : 33, tx = n.vi || n.label;
      ctx.font = 'bold ' + fs + 'px ' + FONT; var w = ctx.measureText(tx).width, tries = [[x - w / 2, y - r - 18], [x - w / 2, y + r + 24], [x + r + 12, y], [x - r - 12 - w, y]], k, q, box;
      for (k = 0; k < 4; k++) {
        q = tries[k]; box = [q[0] - 4, q[1] - fs / 2, q[0] + w + 4, q[1] + fs / 2];
        if (box[0] > 8 && box[2] < W2 - 8 && box[1] > 90 && box[3] < H2 - 6 && !used.some(function (u) { return box[0] < u[2] && box[2] > u[0] && box[1] < u[3] && box[3] > u[1]; })) break;
      }
      if (k === 4) return;
      used.push(box); ctx.globalAlpha = hl && !on ? 0.45 : 1; ctx.lineWidth = 9; ctx.strokeStyle = '#0f1d3b'; ctx.strokeText(tx, q[0], q[1]); ctx.fillStyle = on ? '#ffd483' : '#eaf1ff'; ctx.fillText(tx, q[0], q[1]); ctx.globalAlpha = 1;
    });
    boardState.tex.needsUpdate = true;
  }

  /* ---------- bố cục đồ thị (lực) ---------- */
  function forceLayout(nodes, edges, dim, seed) {
    var rnd = mulberry(seed || 7), n = nodes.length, idx = {}, P = [], V = [];
    var types = Object.keys(TYPE_COLORS);
    nodes.forEach(function (nd, i) {
      idx[nd.id] = i; var ti = Math.max(0, types.indexOf(nd.type));
      if (dim === 3) {
        var y = 1 - (ti + 0.5) / types.length * 2, rr = Math.sqrt(1 - y * y), th = ti * 2.399963;
        P.push([Math.cos(th) * rr * 7 + (rnd() - 0.5) * 3.6, y * 7 + (rnd() - 0.5) * 3.6, Math.sin(th) * rr * 7 + (rnd() - 0.5) * 3.6]);
      } else { var a = ti / types.length * Math.PI * 2 + rnd() * 0.5; P.push([Math.cos(a) * 2 + rnd() - 0.5, Math.sin(a) * 2 + rnd() - 0.5, 0]); }
      V.push([0, 0, 0]);
    });
    var L = dim === 3 ? 3.4 : 2.0, rep = dim === 3 ? 26 : 6;
    for (var it = 0; it < 420; it++) {
      var cool = 1 - it / 420;
      for (var i = 0; i < n; i++) for (var j = i + 1; j < n; j++) {
        var dx = P[i][0] - P[j][0], dy = P[i][1] - P[j][1], dz = P[i][2] - P[j][2], d2 = dx * dx + dy * dy + dz * dz + 0.05, d = Math.sqrt(d2), f = rep / d2;
        V[i][0] += dx / d * f; V[i][1] += dy / d * f; V[i][2] += dz / d * f; V[j][0] -= dx / d * f; V[j][1] -= dy / d * f; V[j][2] -= dz / d * f;
      }
      edges.forEach(function (e) {
        var a = idx[e.source], b = idx[e.target]; if (a == null || b == null) return;
        var dx = P[b][0] - P[a][0], dy = P[b][1] - P[a][1], dz = P[b][2] - P[a][2], d = Math.sqrt(dx * dx + dy * dy + dz * dz) + 0.01, f = (d - L) * (dim === 3 ? 0.03 : 0.08);
        V[a][0] += dx / d * f; V[a][1] += dy / d * f; V[a][2] += dz / d * f; V[b][0] -= dx / d * f; V[b][1] -= dy / d * f; V[b][2] -= dz / d * f;
      });
      for (var k = 0; k < n; k++) {
        for (var c = 0; c < 3; c++) { V[k][c] -= P[k][c] * 0.006; P[k][c] += clamp(V[k][c], -0.4, 0.4) * cool * 0.5; V[k][c] *= 0.6; }
        if (dim !== 3) P[k][2] = 0;
      }
    }
    return { idx: idx, P: P };
  }

  /* ---------- đồ thị 3D ---------- */
  var kgLinks = [], kgShowRel = true, kgTick = 0, glowTex = null, KG_BG = '#0d1730';
  /** Chữ trắng viền tối, cỡ không đổi theo khoảng cách (sizeAttenuation = false) nên luôn đọc được. */
  function plainLabel(text, px, color) {
    var c = document.createElement('canvas'), ctx = c.getContext('2d'), fs = 44, f = '600 ' + fs + 'px ' + FONT; ctx.font = f; c.width = Math.ceil(ctx.measureText(text).width) + 24; c.height = 64;
    ctx = c.getContext('2d'); ctx.font = f; ctx.textBaseline = 'middle'; ctx.lineJoin = 'round'; ctx.lineWidth = 11; ctx.strokeStyle = KG_BG; ctx.strokeText(text, 12, 33); ctx.fillStyle = color; ctx.fillText(text, 12, 33);
    var tex = new T.CanvasTexture(c); tex.minFilter = T.LinearFilter; tex.encoding = T.sRGBEncoding;
    var sp = new T.Sprite(new T.SpriteMaterial({ map: tex, transparent: true, depthTest: false, sizeAttenuation: false })); sp.renderOrder = 6; sp.userData = { w: c.width, h: c.height, px: px }; return sp;
  }
  function kgRadiusOf(n) { return 0.24 + Math.min(n, 12) * 0.045; }
  var kgMats = {}, kgTubes = null, kgCones = null, kgDots = [], UP = new T.Vector3(0, 1, 0), kgBig = false;
  /** Ba vật liệu cho mỗi loại nút (thường, sáng, mờ), dùng chung giữa mọi nút để đồ thị hàng trăm nút vẫn mượt. */
  function kgMat(type, state) {
    var k = type + state, col = TYPE_COLORS[type] || '#667788'; if (kgMats[k]) return kgMats[k];
    return kgMats[k] = stdMat(col, { roughness: 0.35, emissive: col, emissiveIntensity: state === 'on' ? 0.7 : 0.38, transparent: state === 'dim', opacity: state === 'dim' ? 0.16 : 1, depthWrite: state !== 'dim' });
  }
  /** data.nodes[i].pos (bán kính khoảng 1) nếu máy chủ đã tính sẵn; không có thì tự xếp bằng forceLayout. */
  function buildKG(data) {
    if (kgGroup) { scene.remove(kgGroup); kgGroup.traverse(function (o) { if (o.userData.own && o.material) { if (o.material.map) o.material.map.dispose(); o.material.dispose(); } }); }
    kgGroup = new T.Group(); kgGroup.visible = (mode === 'kg'); scene.add(kgGroup); kgNodeMeshes = []; kgLinks = []; kgDots = []; hoverId = null; kgSelected = null; kgBig = data.nodes.length > 150;
    if (!glowTex) glowTex = canvasTex(128, 128, function (ctx) { var g = ctx.createRadialGradient(64, 64, 4, 64, 64, 64); g.addColorStop(0, 'rgba(255,255,255,.7)'); g.addColorStop(0.35, 'rgba(255,255,255,.2)'); g.addColorStop(1, 'rgba(255,255,255,0)'); ctx.fillStyle = g; ctx.fillRect(0, 0, 128, 128); }).tex;
    var rnd = mulberry(3), star = [], i; for (i = 0; i < 900; i++) { var u = rnd() * 2 - 1, q = rnd() * 6.283, w = Math.sqrt(1 - u * u), R = 44 + rnd() * 24; star.push(R * w * Math.cos(q), R * u, R * w * Math.sin(q)); }
    var sg = new T.BufferGeometry(); sg.setAttribute('position', new T.Float32BufferAttribute(star, 3)); kgGroup.add(new T.Points(sg, new T.PointsMaterial({ color: '#9db4e6', size: 0.18, transparent: true, opacity: 0.7 })));
    var P = data.nodes[0].pos ? data.nodes.map(function (n) { return n.pos; }) : forceLayout(data.nodes, data.edges, 3, 11).P, maxR = 0.01; if (!data.nodes[0].pos) P.forEach(function (p) { maxR = Math.max(maxR, Math.hypot(p[0], p[1], p[2])); }); else maxR = 1;
    kgRadius = kgBig ? 11.5 : 9; var scale = kgRadius / maxR, deg = {}, posById = {}, ball = Sp(1, kgBig ? 18 : 28, kgBig ? 12 : 20), radius = {};
    data.edges.forEach(function (e) { deg[e.source] = (deg[e.source] || 0) + 1; deg[e.target] = (deg[e.target] || 0) + 1; });
    data.nodes.forEach(function (n, i) {
      var p = P[i], v = new T.Vector3(p[0] * scale, p[1] * scale, p[2] * scale), d = deg[n.id] || 0, r = n.type === 'gene' ? 0.1 + Math.min(d, 12) * 0.012 : n.type === 'drug' ? 0.17 + Math.min(d, 20) * 0.007 : kgRadiusOf(d); posById[n.id] = v; radius[n.id] = r;
      var m = new T.Mesh(ball, kgMat(n.type, '')); m.position.copy(v); m.scale.setScalar(r); m.userData = { id: n.id, r: r, node: n, deg: d, baseScale: 1, core: n.type !== 'gene' && n.type !== 'drug' }; kgGroup.add(m); kgNodeMeshes.push(m);
      if (m.userData.core || !kgBig) { var h = new T.Sprite(new T.SpriteMaterial({ map: glowTex, color: TYPE_COLORS[n.type] || '#667788', transparent: true, depthWrite: false, blending: T.AdditiveBlending })); h.position.copy(v); kgGroup.add(h); m.userData.halo = h; }
    });
    var good = data.edges.filter(function (e) { return posById[e.source] && posById[e.target] && e.source !== e.target; }), mat = new T.MeshBasicMaterial({ color: '#ffffff' }), o = new T.Object3D();
    kgTubes = new T.InstancedMesh(Cy(0.02, 0.02, 1, 5), mat, good.length); kgCones = new T.InstancedMesh(new T.ConeGeometry(0.08, 0.22, 8), mat, good.length); kgTubes.frustumCulled = kgCones.frustumCulled = false; kgGroup.add(kgTubes, kgCones);
    good.forEach(function (e, i) {
      var a = posById[e.source], b = posById[e.target], dir = new T.Vector3().subVectors(b, a), len = dir.length(), unit = dir.clone().normalize(), thin = kgBig && !REL_CORE[e.rel] ? 0.45 : 1; o.quaternion.setFromUnitVectors(UP, unit);
      o.position.addVectors(a, b).multiplyScalar(0.5); o.scale.set(thin, len, thin); o.updateMatrix(); kgTubes.setMatrixAt(i, o.matrix);
      o.position.copy(b).addScaledVector(unit, -(radius[e.target] + 0.13 * thin)); o.scale.setScalar(thin); o.updateMatrix(); kgCones.setMatrixAt(i, o.matrix);
      kgLinks.push({ s: e.source, t: e.target, rel: e.rel, a: a, b: b, phase: (i % 7) / 7, label: null });
    });
    var dg = Sp(0.07, 8, 6), dm = new T.MeshBasicMaterial({ color: '#ffe9b8' }); for (i = 0; i < 70; i++) { var dot = new T.Mesh(dg, dm); dot.visible = false; kgGroup.add(dot); kgDots.push(dot); }
    applyKgHighlight();
  }
  var REL_CORE = {}; Object.keys(REL_VI).forEach(function (k) { REL_CORE[k] = ['treats', 'contraindicated_for', 'off_label_for', 'targets', 'associated_with'].indexOf(k) < 0; });

  /** Cạnh đang nổi bật: chạm vào nút đang chọn/rê chuột, hoặc nối hai nút trong kết quả tìm kiếm. */
  function kgLinkOn(l) { var f = hoverId || kgSelected; return f ? (l.s === f || l.t === f) : !!(kgHighlight && kgHighlight[l.s] && kgHighlight[l.t]); }
  function applyKgHighlight() {
    if (!kgTubes) return;
    var focus = hoverId || kgSelected, near = null, col = new T.Color(), n = 0;
    if (focus) { near = {}; near[focus] = true; kgLinks.forEach(function (l) { if (l.s === focus) near[l.t] = true; if (l.t === focus) near[l.s] = true; }); }
    var lit = near || kgHighlight;
    kgNodeMeshes.forEach(function (m) {
      var u = m.userData, on = !!(lit && lit[u.id]), dim = !!lit && !on; u.lit = on; u.dim = dim; m.material = kgMat(u.node.type, dim ? 'dim' : on ? 'on' : '');
      u.baseScale = u.id === focus ? 1.45 : on ? (u.core ? 1.2 : 1.55) : 1; if (u.halo) u.halo.material.opacity = dim ? 0.1 : on ? 0.95 : 0.55;
    });
    kgLinks.forEach(function (l, i) { l.on = kgLinkOn(l); if (l.on) n++; col.set(l.on ? '#ffc65c' : lit ? '#1b2847' : REL_CORE[l.rel] ? '#52689c' : '#2c3d68'); kgTubes.setColorAt(i, col); kgCones.setColorAt(i, col); });
    kgTubes.instanceColor.needsUpdate = kgCones.instanceColor.needsUpdate = true; kgFew = n <= 45; kgTick = 0;
  }
  var kgFew = true;
  /** Mỗi vài khung hình: xếp nhãn theo độ quan trọng (thử trên rồi dưới nút), nhãn nào đè lên nhãn đã đặt thì ẩn. */
  function placeKgLabels() {
    var used = [], v = new T.Vector3(), k = 2 * Math.tan(camera.fov * Math.PI / 360) / H, focus = hoverId || kgSelected, all = [], close = camera.position.distanceTo(controls.target) < kgRadius * 1.3;
    kgNodeMeshes.forEach(function (m) {
      var u = m.userData, want = !u.dim && (u.core || u.lit || !kgBig || (u.node.type === 'drug' && (close || u.deg > 11)) || u.deg > 14); if (!want) { if (u.label) u.label.visible = false; return; }
      if (!u.label) { u.label = plainLabel(u.node.vi || u.node.label, u.core ? (u.deg > 5 ? 19 : 15.5) : 13.5, u.node.type === 'gene' ? '#b9c9ef' : '#f1f6ff'); u.label.userData.own = true; u.label.position.copy(m.position); kgGroup.add(u.label); }
      all.push({ s: u.label, at: m.position, r: m.scale.x, p: (u.id === focus ? 1000 : 0) + (u.lit ? 100 : 0) + (u.core ? 40 : 0) + Math.min(u.deg, 30) });
    });
    kgLinks.forEach(function (l) {
      if (!l.on || !kgShowRel || !kgFew) { if (l.label) l.label.visible = false; return; }
      if (!l.label) { l.label = plainLabel(relVi(l.rel), 13, '#ffd98a'); l.label.userData.own = true; l.label.position.addVectors(l.a, l.b).multiplyScalar(0.5); kgGroup.add(l.label); }
      all.push({ s: l.label, at: l.label.position, r: 0, p: 60 });
    });
    all.sort(function (a, b) { return b.p - a.p; }).forEach(function (o) {
      var u = o.s.userData, h = u.px * 64 / 44, w = u.w / 64 * h; o.s.visible = false;
      o.s.scale.set(w * k, h * k, 1); v.copy(o.at); var dist = v.distanceTo(camera.position), lift = o.r ? o.r / (dist * k) + 3 : -h / 2; v.project(camera); if (v.z > 1) return;
      var x = (v.x + 1) / 2 * W, y = (1 - v.y) / 2 * H, spot = [y - lift, y + lift + h].map(function (b) { return [x - w / 2, b - h, x + w / 2, b]; }).filter(function (box) {
        return !used.some(function (q) { return box[0] < q[2] && box[2] > q[0] && box[1] < q[3] - 3 && box[3] > q[1] + 3; });
      })[0];
      if (!spot) return; used.push(spot); o.s.center.set(0.5, (spot[3] - y) / h); o.s.visible = true;
    });
  }

  /* ---------- camera ---------- */
  function homeView() {
    var asp = W / Math.max(H, 1), d = 21.5 * Math.max(1, 1.32 / asp);
    if (mode === 'kg') return { pos: new T.Vector3(0, 3, Math.max(12, kgRadius * 2.3) * Math.max(1, 1.5 / asp)), tgt: new T.Vector3(0, 0, 0) };
    var tgt = new T.Vector3(0, 2.95, -0.9), pol = 1.3;
    return { pos: new T.Vector3(0, tgt.y + d * Math.cos(pol), tgt.z + d * Math.sin(pol)), tgt: tgt };
  }
  function flyTo(pos, tgt, ms) {
    tween = { t0: performance.now(), dur: ms || 1300, p0: camera.position.clone(), t0v: controls.target.clone(), p1: pos, t1: tgt };
  }
  function flyToChar(id, ms) {
    var c = id === 'patient' ? patient : chars[id]; if (!c) return;
    var asp = W / Math.max(H, 1), d = 13.5 * Math.max(1, 1.32 / asp), az = clamp(c.rotation.y * 0.7, -0.7, 0.7), pol = 1.33;
    var tgt = new T.Vector3(c.position.x * 0.9, 2.2, c.position.z - 0.2);
    var pos = new T.Vector3(tgt.x + Math.sin(az) * Math.sin(pol) * d, tgt.y + Math.cos(pol) * d, tgt.z + Math.cos(az) * Math.sin(pol) * d);
    flyTo(pos, tgt, ms);
  }
  function flyToBoard(ms) {
    var asp = W / Math.max(H, 1), d = 17 * Math.max(1, 1.32 / asp);
    var tgt = new T.Vector3(0.6, 3.7, -4.5), pol = 1.38;
    flyTo(new T.Vector3(tgt.x, tgt.y + d * Math.cos(pol), tgt.z + d * Math.sin(pol)), tgt, ms);
  }
  function flyHome(ms) { var h = homeView(); flyTo(h.pos, h.tgt, ms); }
  function flyLife(ms) {
    var asp = W / Math.max(H, 1), d = 20.4 * Math.max(1, 1.32 / asp), tgt = new T.Vector3(0.0, 2.75, -0.6), pol = 1.3;
    flyTo(new T.Vector3(tgt.x, tgt.y + d * Math.cos(pol), tgt.z + d * Math.sin(pol)), tgt, ms);
  }

  function applyControlLimits() {
    camera.fov = mode === 'kg' ? 42 : 28; camera.updateProjectionMatrix();
    if (mode === 'kg') {
      controls.minAzimuthAngle = -Infinity; controls.maxAzimuthAngle = Infinity; controls.minPolarAngle = 0.15; controls.maxPolarAngle = Math.PI - 0.15;
      controls.minDistance = 4; controls.maxDistance = 46; controls.autoRotate = true; controls.autoRotateSpeed = 0.7;
    } else {
      controls.minAzimuthAngle = -1.0; controls.maxAzimuthAngle = 1.0; controls.minPolarAngle = 0.62; controls.maxPolarAngle = 1.5;
      controls.minDistance = 5; controls.maxDistance = 34; controls.autoRotate = false;
    }
  }

  /* ---------- bong bóng thoại (HTML) ---------- */
  var bubbles = {};
  function getBubble(id) {
    if (bubbles[id]) return bubbles[id];
    var el = document.createElement('div'); el.className = 'bubble'; el.style.display = 'none';
    el.innerHTML = '<div class="bubble-name"></div><div class="bubble-text"></div>'; bubblesEl.appendChild(el);
    bubbles[id] = { el: el, nameEl: el.firstChild, textEl: el.lastChild, timer: null, lift: 0 }; return bubbles[id];
  }
  function charInfo(id) {
    if (id === 'patient') return { name: patient.userData.displayName || 'Bệnh nhân', color: patient.userData.color || '#2589e0' };
    var c = chars[id]; return c ? { name: c.userData.displayName, color: c.userData.color } : { name: id, color: '#2589e0' };
  }
  function say(id, text, opt) {
    opt = opt || {}; var b = getBubble(id), info = charInfo(id);
    if (b.timer) { clearInterval(b.timer); b.timer = null; }
    b.el.style.display = 'block'; b.el.style.setProperty('--c', info.color); b.nameEl.textContent = info.name; b.el.classList.toggle('sticky', !!opt.sticky);
    b.el.classList.toggle('compact', !!opt.compact); b.el.classList.toggle('mini', !!opt.mini);
    var typeMs = opt.typeMs == null ? 0 : opt.typeMs, i = 0;
    if (!typeMs) { b.textEl.textContent = text; }
    else {
      var step = Math.max(14, typeMs / Math.max(text.length, 1)); b.textEl.textContent = '';
      b.timer = setInterval(function () { i += Math.max(1, Math.round(16 / step)); b.textEl.textContent = text.slice(0, i); if (i >= text.length) { clearInterval(b.timer); b.timer = null; } }, 16 > step ? 16 : step);
    }
    b.lastText = text; b.visible = true; b.followChar = id;
  }
  function hideBubble(id) { var b = bubbles[id]; if (!b) return; if (b.timer) { clearInterval(b.timer); b.timer = null; } b.el.style.display = 'none'; b.visible = false; }
  function hideAllBubbles() { Object.keys(bubbles).forEach(hideBubble); }
  var tmpV = new T.Vector3();
  function updateBubbles() {
    var rect = { w: W, h: H }, placed = [];
    Object.keys(bubbles).forEach(function (id) {
      var b = bubbles[id]; if (!b.visible) return;
      var c = id === 'patient' ? patient : chars[id]; if (!c || mode === 'kg') { b.el.style.visibility = 'hidden'; return; }
      tmpV.set(c.position.x, id === 'patient' ? 3.2 : 3.25, c.position.z); tmpV.project(camera);
      if (tmpV.z > 1) { b.el.style.visibility = 'hidden'; return; }
      var bw = b.el.offsetWidth, bh = b.el.offsetHeight;
      var x = (tmpV.x * 0.5 + 0.5) * W, y = (-tmpV.y * 0.5 + 0.5) * H;
      x = clamp(x, bw / 2 + 8, W - bw / 2 - 8); y = clamp(y, bh + 14, H - 10);
      // tránh chồng nhau: đẩy xuống nếu hết chỗ phía trên, luôn giữ bong bóng trong khung nhìn
      placed.forEach(function (p) { if (Math.abs(p.x - x) < (p.w + bw) / 2 && Math.abs(p.y - y) < (p.h + 8)) { var up = p.y - p.h - 10; y = up >= bh + 14 ? up : p.y + bh + 10; } });
      y = clamp(y, bh + 14, H - 10);
      placed.push({ x: x, y: y, w: bw, h: bh });
      b.el.style.visibility = 'visible'; b.el.style.transform = 'translate(' + Math.round(x - bw / 2) + 'px,' + Math.round(y - bh) + 'px)';
    });
  }

  /* ---------- hiệu ứng tia sáng handoff ---------- */
  function beam(fromId, toId, color, ms) {
    var a = chars[fromId], b = chars[toId]; if (!a || !b) return;
    color = color || a.userData.color; ms = ms || 1000;
    var p0 = new T.Vector3(a.position.x, 3.0, a.position.z), p2 = new T.Vector3(b.position.x, 3.0, b.position.z);
    var p1 = new T.Vector3().addVectors(p0, p2).multiplyScalar(0.5); p1.y += 1.8;
    var curve = new T.QuadraticBezierCurve3(p0, p1, p2);
    var g = new T.Group(); clinic.add(g);
    var tube = new T.Mesh(new T.TubeGeometry(curve, 28, 0.05, 6), new T.MeshBasicMaterial({ color: color, transparent: true, opacity: 0.0 })); g.add(tube);
    var sparks = []; for (var i = 0; i < 9; i++) { var s = new T.Mesh(Sp(0.1 - i * 0.006, 8, 6), new T.MeshBasicMaterial({ color: color, transparent: true })); g.add(s); sparks.push(s); }
    var arrow = new T.Mesh(new T.ConeGeometry(0.2, 0.5, 12), new T.MeshBasicMaterial({ color: color })); arrow.visible = false; g.add(arrow);
    var t0 = performance.now();
    fxList.push({ update: function () {
      var k = (performance.now() - t0) / ms; if (k >= 1.15) { clinic.remove(g); return false; }
      var head = clamp(k / 0.8, 0, 1);
      tube.material.opacity = k < 0.8 ? 0.45 : Math.max(0, 0.45 * (1.15 - k) / 0.35);
      sparks.forEach(function (s, i) { var u = clamp(head - i * 0.03, 0, 1); curve.getPoint(ease(u), s.position); s.visible = u > 0 && u < 1; s.material.opacity = 1 - i * 0.09; });
      if (head >= 1) { arrow.visible = true; arrow.position.copy(p2).add(new T.Vector3(0, 0.55 + Math.sin(k * 20) * 0.08, 0)); arrow.rotation.x = Math.PI; var s = 1 + Math.sin(k * 25) * 0.15; arrow.scale.setScalar(s); }
      return true;
    } });
  }

  /* ---------- vòng lặp ---------- */
  function resize() {
    if (!stage) return; var r = stage.getBoundingClientRect(); W = Math.max(200, Math.round(r.width)); H = Math.max(200, Math.round(r.height));
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, QUALITY[quality].ratio)); renderer.setSize(W, H, false);
    canvas.style.width = W + 'px'; canvas.style.height = H + 'px'; camera.aspect = W / H; camera.updateProjectionMatrix();
  }

  var lastT = 0, frameNo = 0;
  // Tự chỉnh chất lượng theo tốc độ thật của máy: chậm hơn 30 khung hình/giây thì giảm độ nét và số lần vẽ lại bóng, mượt trở lại lâu thì tăng.
  var QUALITY = [{ ratio: 2, shadowEvery: 3 }, { ratio: 1, shadowEvery: 6 }, { ratio: 0.9, shadowEvery: 12 }, { ratio: 0.85, shadowEvery: 30 }], quality = 0, tuneAt = 0, tuneFrames = 0, calm = 0;
  function tuneQuality(now) {
    tuneFrames++; if (!tuneAt || now - tuneAt > 4000) { tuneAt = now; tuneFrames = 0; return; } if (now - tuneAt < 1500) return;
    var fps = tuneFrames * 1000 / (now - tuneAt), old = quality; tuneAt = now; tuneFrames = 0;
    if (fps < 30 && quality < 3) { quality++; calm = 0; } else if (fps > 54 && quality > 0) { if (++calm > 6) { quality--; calm = 0; } } else calm = 0;
    if (quality !== old) resize();
  }
  function frame(now) {
    requestAnimationFrame(frame);
    if (document.hidden) { lastT = 0; return; }
    var t = now / 1000, dt = lastT ? Math.min(0.05, t - lastT) : 0.016; lastT = t;
    if (tween) {
      var k = clamp((performance.now() - tween.t0) / tween.dur, 0, 1), e = ease(k);
      camera.position.lerpVectors(tween.p0, tween.p1, e); controls.target.lerpVectors(tween.t0v, tween.t1, e);
      if (k >= 1) tween = null;
    }
    controls.update();
    if (mode !== 'kg') {
      applyDaylight(dt); updateHalo(t);
      Object.keys(chars).forEach(function (id) { updateChar(chars[id], t, dt); });
      updatePatient(t, dt); blinkEyes(patient.userData, t, patient.userData.closed);
      patient.userData.mouth.scale.y = patient.userData.speaking ? 0.4 + Math.abs(Math.sin(t * 12)) : 0.45;
      // cảnh báo
      var on = performance.now() < alertState.until;
      var blinkv = on ? (Math.sin(t * 14) > 0 ? 1 : 0.15) : 0;
      if (siren) { siren.material.emissive.set(alertState.color); siren.material.emissiveIntensity = on ? 0.2 + blinkv * 1.4 : 0.1; }
      if (sirenLight) { sirenLight.color.set(alertState.color); sirenLight.intensity = blinkv * 3.5; }
      if (stage) { if (on !== stage._alert) { stage._alert = on; stage.classList.toggle('alerting', on); stage.style.setProperty('--alert', alertState.color); } }
      fxList = fxList.filter(function (f) { return f.update(dt); });
    } else {
      kgNodeMeshes.forEach(function (m) {
        var u = m.userData, g = u.r * u.baseScale * (kgHighlight && kgHighlight[u.id] ? 1 + Math.sin(t * 5) * 0.07 : 1); m.scale.setScalar(lerp(m.scale.x, g, 0.2)); if (u.halo) u.halo.scale.setScalar(m.scale.x * 5.2);
      });
      var nd = 0; kgLinks.forEach(function (l) { if (l.on && nd < kgDots.length) { kgDots[nd].visible = true; kgDots[nd++].position.lerpVectors(l.a, l.b, (t * 0.45 + l.phase) % 1); } }); while (nd < kgDots.length && kgDots[nd].visible) kgDots[nd++].visible = false;
      if (kgTick++ % 5 === 0) placeKgLabels();
    }
    frameNo++; tuneQuality(now); renderer.shadowMap.needsUpdate = mode !== 'kg' && frameNo % QUALITY[quality].shadowEvery === 0;
    renderer.render(scene, camera);
    updateBubbles();
  }

  /* ---------- KG: chọn nút ---------- */
  function pickNode(ev) {
    var r = canvas.getBoundingClientRect(); mouse.x = ((ev.clientX - r.left) / r.width) * 2 - 1; mouse.y = -((ev.clientY - r.top) / r.height) * 2 + 1;
    raycaster.setFromCamera(mouse, camera); var hits = raycaster.intersectObjects(kgNodeMeshes, false); return hits.length ? hits[0].object.userData.id : null;
  }

  /* ---------- API công khai ---------- */
  var Clinic = {
    ZONES: ZONES, TYPE_COLORS: TYPE_COLORS, TYPE_LABELS: TYPE_LABELS, relVi: relVi,
    init: function (stageEl, bubblesContainer) {
      stage = stageEl; bubblesEl = bubblesContainer;
      canvas = document.createElement('canvas'); canvas.className = 'gl'; stage.insertBefore(canvas, stage.firstChild);
      renderer = new T.WebGLRenderer({ canvas: canvas, antialias: true }); renderer.outputEncoding = T.sRGBEncoding;
      renderer.shadowMap.enabled = true; renderer.shadowMap.autoUpdate = false; renderer.shadowMap.type = T.PCFSoftShadowMap; renderer.setClearColor('#cfe8ff');
      scene = new T.Scene(); scene.background = raw('#e4edf6');
      camera = new T.PerspectiveCamera(42, 1.5, 0.1, 120);
      controls = new T.OrbitControls(camera, canvas); controls.enablePan = false; controls.enableDamping = true; controls.dampingFactor = 0.08; controls.rotateSpeed = 0.6;
      controls.addEventListener('start', function () { tween = null; });
      scene.environment = studioLight();
      hemi = new T.HemisphereLight('#ffffff', '#ffe4c4', 0.17); scene.add(hemi); lights.amb = new T.AmbientLight('#ffffff', 0.03); scene.add(lights.amb);
      var sun = new T.DirectionalLight('#fff1dc', 0.72); sun.position.set(6, 13, 9); sun.castShadow = true; sun.shadow.mapSize.set(1536, 1536); sun.shadow.radius = 5;
      var sh = sun.shadow.camera; sh.left = -11; sh.right = 11; sh.top = 10; sh.bottom = -9; sh.near = 1; sh.far = 40; sun.shadow.bias = -0.0004; sun.shadow.normalBias = 0.03; scene.add(sun); lights.sun = sun;
      buildRoom();
      Object.keys(DEFAULT_AGENTS).forEach(function (id) {
        var d = DEFAULT_AGENTS[id], c = buildRobot(id, d.color, d.kind); c.position.set(d.pos[0], 0, d.pos[1]);
        c.rotation.y = Math.atan2(FACE_POINT.x - d.pos[0], FACE_POINT.z - d.pos[1]); c.userData.displayName = d.name; c.userData.color = d.color; c.userData.id = id;
        c.scale.setScalar(1.12); clinic.add(c); chars[id] = c;
      });
      Object.keys(DEFAULT_AGENTS).forEach(function (id) { buildDesk(id, DEFAULT_AGENTS[id]); });
      // màn hình theo dõi: treo tường trái + đứng cạnh bệnh nhân
      var wm = makeMonitor(3.0, 1.6, false); wm.position.set(-6.8, 3.7, 0.4); wm.rotation.y = Math.PI / 2; clinic.add(wm);
      var sm = makeMonitor(1.5, 0.93, 1.75); sm.position.set(-1.15, 1.75, 1.1); sm.rotation.y = 0.18; sm.visible = false; clinic.add(sm); standMon = sm;
      M.bake(clinic, Object.keys(chars).map(function (k) { return chars[k]; }), Object.keys(chars).map(function (k) { return chars[k]; }).concat([siren, sm]));
      patient = buildPatient(); clinic.add(patient); patient.userData.displayName = 'Bạn'; patient.userData.color = '#2589e0';
      Clinic.patientReset();
      resize(); var h = homeView(); camera.position.copy(h.pos); controls.target.copy(h.tgt); applyControlLimits(); controls.update();
      if (global.ResizeObserver) new ResizeObserver(resize).observe(stage); window.addEventListener('resize', resize);
      canvas.addEventListener('pointerdown', function (e) { pointerDown = { x: e.clientX, y: e.clientY }; });
      canvas.addEventListener('pointerup', function (e) {
        if (!pointerDown || mode !== 'kg') return; var d = Math.hypot(e.clientX - pointerDown.x, e.clientY - pointerDown.y); pointerDown = null;
        if (d < 5) { var id = pickNode(e); if (id) { Clinic.kgSelect(id); if (onPick) onPick(id); } }
      });
      canvas.addEventListener('pointermove', function (e) {
        if (mode !== 'kg' || e.buttons) return; var id = pickNode(e); if (id !== hoverId) { hoverId = id; canvas.style.cursor = id ? 'pointer' : 'grab'; applyKgHighlight(); }
      });
      started = true; requestAnimationFrame(frame);
    },
    setMode: function (m) {
      if (m === mode) return; var wasKg = mode === 'kg'; mode = m; clinic.visible = (m !== 'kg'); if (kgGroup) kgGroup.visible = (m === 'kg');
      scene.background.copy(raw(m === 'kg' ? KG_BG : mix('#101c42', '#e4edf6', dayNow))); if (m !== 'life') Clinic.setHour(null); hideAllBubbles(); applyControlLimits();
      if (standMon) standMon.visible = m === 'life';
      if (m === 'kg' || wasKg) { var h = homeView(); camera.position.copy(h.pos); controls.target.copy(h.tgt); tween = null; controls.update(); }
      if (m === 'life') flyLife(1000); else if (m === 'clinic' && !wasKg) flyHome(1000);
    },
    setAgents: function (list) {
      (list || []).forEach(function (a) {
        var c = chars[a.id]; if (!c) return; c.userData.displayName = a.name; c.userData.color = a.color || c.userData.color;
        if (c.userData.sign) c.userData.sign.userData.redraw(a.name, a.role);
      });
    },
    flyToChar: flyToChar, flyToBoard: flyToBoard, flyHome: flyHome, flyLife: flyLife,
    say: say, hideBubble: hideBubble, hideAllBubbles: hideAllBubbles, beam: beam,
    speak: function (id, on) {
      Object.keys(chars).forEach(function (k) { chars[k].userData.speaking = false; chars[k].userData.look = null; });
      if (patient) { patient.userData.speaking = false; }
      speakerId = on ? id : null;
      if (on) {
        var c = id === 'patient' ? patient : chars[id]; if (c) c.userData.speaking = true;
        Object.keys(chars).forEach(function (k) { if (k !== id && c) chars[k].userData.look = c; });
      }
    },
    work: function (id, on) { if (chars[id]) chars[id].userData.working = !!on; },
    stopAll: function () { Object.keys(chars).forEach(function (k) { chars[k].userData.speaking = false; chars[k].userData.working = false; chars[k].userData.look = null; }); alertState.until = 0; },
    alert: function (level, ms) {
      alertState.level = level; alertState.color = level === 'danger' ? '#ff2a2a' : level === 'info' ? '#2f9bff' : '#ffaa00'; alertState.until = performance.now() + (ms || 2500);
    },
    getCharPos: function (id) { var c = id === 'patient' ? patient : chars[id]; return c ? c.position.clone() : null; },
    /* bảng tường */
    setKG: function (data) {
      kgData = data; kgLayout2d = null;
      var lay = forceLayout(data.nodes, data.edges, 2, 5), minx = 1e9, maxx = -1e9, miny = 1e9, maxy = -1e9;
      lay.P.forEach(function (p) { minx = Math.min(minx, p[0]); maxx = Math.max(maxx, p[0]); miny = Math.min(miny, p[1]); maxy = Math.max(maxy, p[1]); });
      kgLayout2d = {}; data.nodes.forEach(function (n, i) { var p = lay.P[i]; kgLayout2d[n.id] = [(p[0] - minx) / (maxx - minx || 1), (p[1] - miny) / (maxy - miny || 1)]; });
      drawBoard(); buildKG(data);
    },
    /** Lớp thuốc và gen trên bảng tường: mỗi chấm nằm quanh loại bệnh mà nó nối tới (gen thì qua thuốc tác động lên nó nếu không nối thẳng). */
    setBoardExtra: function (full) {
      var type = {}, home = {}, rnd = mulberry(17); full.nodes.forEach(function (n) { type[n.id] = n.type; });
      function ext(id) { return type[id] === 'drug' || type[id] === 'gene'; }
      full.edges.forEach(function (e) { if (ext(e.source) && !ext(e.target)) home[e.source] = home[e.source] || e.target; if (ext(e.target) && !ext(e.source)) home[e.target] = home[e.target] || e.source; });
      full.edges.forEach(function (e) { if (type[e.target] === 'gene' && !home[e.target]) home[e.target] = home[e.source]; });
      boardExtra = { total: full.nodes.length, dots: full.nodes.filter(function (n) { return ext(n.id) && home[n.id]; }).map(function (n) { var g = n.type === 'gene'; return { home: home[n.id], gene: g, a: rnd() * 6.283, r: g ? 95 + rnd() * 75 : 52 + rnd() * 34 }; }) };
      drawBoard();
    },
    /** Chiếu nội dung khác lên bảng tường: draw(ctx, rộng, cao, font). null = trả lại đồ thị tri thức. */
    showOnBoard: function (draw) { boardShow = draw; if (boardState.ctx) drawBoard(); },
    /** Chỉ đổi đồ thị 3D (lõi, hoặc lõi + thuốc và gen). */
    setKG3d: function (data) { kgHighlight = null; buildKG(data); if (mode === 'kg') { var h = homeView(); flyTo(h.pos, h.tgt, 900); } },
    highlightKg: function (ids) {
      kgHighlight = null; kgSelected = null; if (ids && ids.length) { kgHighlight = {}; ids.forEach(function (i) { kgHighlight[i] = true; }); }
      drawBoard(); applyKgHighlight();
    },
    kgSelect: function (id) { kgSelected = id; applyKgHighlight(); if (id && controls) controls.autoRotate = false; },
    kgFocus: function (id) {
      var m = kgNodeMeshes.filter(function (x) { return x.userData.id === id; })[0]; if (!m) return;
      var dir = m.position.clone().normalize(); if (dir.length() < 0.1) dir.set(0, 0, 1);
      flyTo(m.position.clone().addScaledVector(dir, 7).add(new T.Vector3(0, 1.2, 0)), m.position.clone(), 1100);
    },
    kgEdgeLabels: function (on) { kgShowRel = !!on; },
    kgAutoRotate: function (on) { if (controls) controls.autoRotate = !!on; },
    onNodePick: function (cb) { onPick = cb; },
    /* giờ trong ngày của phòng khám; null = ban ngày bình thường */
    setHour: function (h) {
      var x = h == null ? 12 : h; dayGoal = daylight(x); lights.set = null;
      if (skyTex && x !== skyHour) { skyHour = x; drawSky(x); drawClock(h == null ? 10.2 : x % 12); }
    },
    confetti: confetti,
    /* màn hình đường huyết */
    setGlucose: function (g) { glucoseState = Object.assign({}, glucoseState, g); monitors.forEach(drawMonitor); },
    /* bệnh nhân */
    setPatient: function (o) {
      var u = patient.userData; if (o.name != null) { u.displayName = o.name || 'Bạn'; }
      if (o.color) { u.shirtM.color.set(o.color); u.color = o.color; }
      if (o.sex) { var f = o.sex === 'female'; u.longHair.visible = f; u.bun.visible = f; u.skirt.visible = f; u.hairM.color.set(f ? '#5a3320' : '#2e2420'); }
      if (o.bmi != null) {
        var k = clamp((o.bmi - 18) / 17, 0, 1); var sx = lerp(0.82, 1.38, k); u.torso.scale.set(sx, 1, lerp(0.85, 1.3, k)); u.belly.scale.set(0.9 + k * 0.25, 0.7 + k * 0.2, 0.6 + k * 0.5);
        u.skirt.scale.set(lerp(0.88, 1.3, k), 1, lerp(0.88, 1.3, k)); u.legs.forEach(function (l) { l.scale.x = lerp(0.9, 1.25, k); l.scale.z = lerp(0.9, 1.25, k); });
        u.arms.forEach(function (a, i) { a.position.x = (i ? 1 : -1) * (0.274 * sx + (sx - 0.82) * 0.03); });
      }
    },
    patientReset: function () { patient.position.copy(PATIENT_DOOR); patient.rotation.y = -2.2; patient.userData.move = null; setPatientState('wave'); patient.visible = true; },
    patientEnter: function () {
      return new Promise(function (res) {
        patient.userData.move = { to: PATIENT_SPOT.clone(), speed: 2.4, faceYaw: -0.55, resolve: function () { setPatientState('wave'); setTimeout(function () { setPatientState('idle'); }, 1100); res(); } };
        setPatientState('walk');
      });
    },
    patientAtSpot: function () { patient.position.copy(PATIENT_SPOT); patient.rotation.y = -0.55; patient.userData.move = null; setPatientState('idle'); },
    patientAct: function (actionId, ms) {
      return new Promise(function (res) {
        var u = patient.userData, st = ACTION_STATE[actionId] || 'skip';
        if (patient.position.distanceTo(PATIENT_SPOT) > 0.3 && !u.move) { patient.position.copy(PATIENT_SPOT); patient.rotation.y = -0.55; }
        if (st === 'eat') setFood(u, actionId);
        setPatientState(st); patient.rotation.y = -0.2;
        setTimeout(function () { setPatientState('idle'); patient.rotation.y = -0.55; res(); }, ms || 1600);
      });
    },
    patientIdle: function () { setPatientState('idle'); },
    patientSpeaking: function (on) { patient.userData.speaking = !!on; },
    debug: function () { return { quality: quality, calls: renderer.info.render.calls, triangles: renderer.info.render.triangles, pos: camera.position.toArray(), tgt: controls.target.toArray(), W: W, H: H, aspect: camera.aspect, fov: camera.fov }; },
    resize: resize, isStarted: function () { return started; }, getMode: function () { return mode; }
  };
  global.Clinic = Clinic;
})(window);
