/* Mô hình 3D của Phòng khám AI: nhân vật, bệnh nhân, bàn làm việc, đồ đạc. Tất cả dựng bằng code (three r128), không tải tệp ngoài.
   ClinicModels(h) nhận các hàm dùng chung của scene.js và trả về các hàm dựng.
   Quy ước mà scene.js dựa vào để diễn hoạt (userData của nhân vật): rig, head, arms[2] (xoay quanh vai), fores[2] (xoay quanh khuỷu), eyes[] (scale.y chớp mắt),
   mouth (scale.y khi nói), mats[] (phát sáng khi nói), orb, book; bệnh nhân có thêm legs, torso, belly, skirt, food, longHair, bun, shirtM, hairM, zzz. */
(function (global) {
  'use strict';
  global.ClinicModels = function (h) {
    var T = h.T, stdMat = h.stdMat, add = h.add, canvasTex = h.canvasTex, shade = h.shade, FONT = h.FONT, PI = Math.PI;
    var DARK = '#26314d', STEEL = '#c3cedb', WHITE = '#fbfcfe';

    /* ---------- hình cơ bản ---------- */
    function Sp(r, a, b) { return new T.SphereGeometry(r, Math.min(a || 20, 26), Math.min(b || 14, 18)); }
    function Cy(a, b, y, s) { return new T.CylinderGeometry(a, b, y, Math.min(s || 22, 32)); }
    function Dome(r, theta, s) { return new T.SphereGeometry(r, 28, 12, 0, PI * 2, 0, theta); }
    function Tor(r, t, arc) { return new T.TorusGeometry(r, t, 7, 28, arc || PI * 2); }
    /** Hộp bo tròn mọi cạnh, tâm ở gốc. */
    function RB(w, y, d, r) {
      r = Math.min(r == null ? 0.06 : r, w / 2.02, y / 2.02, d / 2.02); var a = w / 2 - r, b = y / 2 - r, c = 0.004, s = new T.Shape();
      s.moveTo(-a, -b - c); s.lineTo(a, -b - c); s.quadraticCurveTo(a + c, -b - c, a + c, -b); s.lineTo(a + c, b); s.quadraticCurveTo(a + c, b + c, a, b + c); s.lineTo(-a, b + c); s.quadraticCurveTo(-a - c, b + c, -a - c, b); s.lineTo(-a - c, -b); s.quadraticCurveTo(-a - c, -b - c, -a, -b - c);
      var g = new T.ExtrudeGeometry(s, { depth: d - 2 * r, bevelEnabled: true, bevelThickness: r, bevelSize: r - c, bevelSegments: 3, curveSegments: 2 }); g.translate(0, 0, -(d - 2 * r) / 2); return g;
    }
    /** Viên nang dọc trục y: phần thẳng dài len, hai đầu tròn bán kính r. */
    function Cap(r, len, s) {
      var p = [], i, a; for (i = 0; i <= 4; i++) { a = -PI / 2 + i / 4 * PI / 2; p.push(new T.Vector2(Math.max(0.0001, r * Math.cos(a)), -len / 2 + r * Math.sin(a))); }
      for (i = 0; i <= 4; i++) { a = i / 4 * PI / 2; p.push(new T.Vector2(Math.max(0.0001, r * Math.cos(a)), len / 2 + r * Math.sin(a))); } return new T.LatheGeometry(p, Math.min(s || 13, 13));
    }
    /** Khối tròn xoay từ vài điểm [bán kính, cao], nối mượt; gap > 0 thì hở phía trước (áo khoác mở). */
    function Lathe(pts, gap) {
      var c = new T.SplineCurve(pts.map(function (q) { return new T.Vector2(q[0], q[1]); })).getPoints(18).map(function (q) { q.x = Math.max(0.0001, q.x); return q; });
      return gap ? new T.LatheGeometry(c, 28, gap, PI * 2 - 2 * gap) : new T.LatheGeometry(c, 28);
    }
    function put(p, geo, mat, x, y, z, rx, ry, rz) { var m = add(p, geo, mat, x, y, z); m.rotation.set(rx || 0, ry || 0, rz || 0); return m; }
    function sc(m, x, y, z) { m.scale.set(x, y, z); return m; }
    /** Bóng mềm dưới chân đồ vật để chúng "đứng" trên sàn. */
    var blobTex = null;
    function blob(p, x, z, rx, rz, op) {
      if (!blobTex) blobTex = canvasTex(128, 128, function (c) { var g = c.createRadialGradient(64, 64, 6, 64, 64, 64); g.addColorStop(0, 'rgba(30,38,60,.62)'); g.addColorStop(0.55, 'rgba(30,38,60,.26)'); g.addColorStop(1, 'rgba(30,38,60,0)'); c.fillStyle = g; c.fillRect(0, 0, 128, 128); }).tex;
      var m = new T.Mesh(new T.PlaneGeometry(rx * 2, rz * 2), new T.MeshBasicMaterial({ map: blobTex, transparent: true, opacity: op || 0.8, depthWrite: false })); m.rotation.x = -PI / 2; m.position.set(x, 0.055, z); m.renderOrder = 1; p.add(m); return m;
    }

    /* ---------- người: cao 2,62 (đầu 0,53), mắt nhìn về +z ---------- */
    var smile = (function () { var s = new T.Shape(); s.moveTo(-0.045, 0); s.quadraticCurveTo(0, -0.012, 0.045, 0); s.quadraticCurveTo(0, -0.07, -0.045, 0); return new T.ShapeGeometry(s, 10); })();
    var HEAD_Y = 2.35;
    /** Mắt: nhóm có scale.y = 1,35 khi mở (scene.js ép dẹt khi chớp). */
    function eye(head, u, x, iris) {
      var e = new T.Group(); e.position.set(x, 0.018, 0.208); e.rotation.y = x * 2.2; e.scale.set(1, 1.35, 1); head.add(e); u.eyes.push(e);
      sc(add(e, Sp(0.036, 16, 12), stdMat('#ffffff', { roughness: 0.25 }), 0, 0, 0, true), 1.12, 0.62, 0.45);
      sc(add(e, Sp(0.0245, 14, 10), stdMat(shade(iris, -0.06), { roughness: 0.15 }), 0, 0, 0.012, true), 1, 0.78, 0.4);
      var w = new T.Mesh(Sp(0.0055, 8, 6), new T.MeshBasicMaterial({ color: '#ffffff' })); w.position.set(0.007, 0.007, 0.021); e.add(w);
    }
    function face(head, u, o) {
      var skin = o.skinM, brow = stdMat(o.brow || o.hair, { roughness: 0.85 }), lip = stdMat(shade(o.skin, -0.2), { roughness: 0.6, side: T.DoubleSide });
      sc(add(head, Lathe([[0.001, -0.262], [0.075, -0.25], [0.128, -0.205], [0.168, -0.13], [0.198, -0.03], [0.209, 0.06], [0.193, 0.14], [0.145, 0.205], [0.075, 0.235], [0.001, 0.243]]), skin, 0, 0, 0), 1, 1, 1.06);       // đầu thuôn về cằm
      [-1, 1].forEach(function (s) {
        sc(add(head, Sp(0.05, 14, 10), skin, s * 0.212, -0.015, -0.01), 0.42, 1, 0.7); eye(head, u, s * 0.08, o.iris || '#4a3426');
        put(head, Cap(0.0085, 0.052, 6), brow, s * 0.082, 0.08, 0.213, -0.2, s * 0.3, PI / 2 + s * (o.stern ? -0.16 : 0.1)).castShadow = false;
      });
      sc(add(head, Sp(0.026, 14, 10), skin, 0, -0.045, 0.207), 0.85, 1.25, 1); var m = new T.Mesh(smile, lip); m.position.set(0, -0.118, 0.1885); m.rotation.x = 0.36; m.scale.set(1, 0.5, 1); head.add(m); u.mouth = m;
    }
    function glasses(head, mat) { [-1, 1].forEach(function (s) { sc(put(head, Tor(0.054, 0.0065), mat, s * 0.083, 0.018, 0.236, 0, s * 0.18), 1.1, 0.86, 1); put(head, Cap(0.005, 0.2, 6), mat, s * 0.198, 0.025, 0.125, PI / 2, 0, -s * 0.16); }); put(head, Cap(0.005, 0.03, 6), mat, 0, 0.028, 0.243, 0, 0, PI / 2); }
    /** Tóc: chỏm ôm đầu cộng các khối tạo kiểu. style: side | short | bun | bob | grey | cap (mũ phẫu thuật) */
    function hair(head, mat, style) {
      mat.side = T.DoubleSide; var cap = sc(add(head, Dome(0.262, 1.76, 30), mat, 0, 0.03, -0.016), 0.92, 1.03, 1.0); cap.rotation.x = -0.52;
      if (style === 'cap') { sc(add(head, Sp(0.2, 20, 14), mat, 0, 0.13, -0.09), 1.05, 0.72, 1); put(head, Tor(0.238, 0.013), mat, 0, 0.115, -0.004, PI / 2 - 0.42).scale.set(0.95, 1.02, 1); return; }
      var f = { side: [[-0.09, 0.19, 0.13, 0.095, 0.35], [0.03, 0.205, 0.14, 0.1, 0.1], [0.125, 0.165, 0.11, 0.08, -0.5]], short: [[-0.07, 0.2, 0.11, 0.09, 0.2], [0.07, 0.2, 0.11, 0.09, -0.2]], bun: [[-0.08, 0.185, 0.12, 0.09, 0.5], [0.08, 0.185, 0.12, 0.09, -0.5]],
        bob: [[-0.1, 0.165, 0.135, 0.09, 0.75], [0.02, 0.195, 0.145, 0.1, 0.2], [0.12, 0.16, 0.125, 0.08, -0.6]], grey: [[-0.1, 0.18, 0.09, 0.075, 0.4], [0.1, 0.18, 0.09, 0.075, -0.4]] }[style];
      f.forEach(function (q) { sc(add(head, Sp(q[3], 16, 12), mat, q[0], q[1], q[2]), 1.2, 0.55, 0.62).rotation.set(0.45, 0, q[4]); });
      if (style === 'bun') { sc(add(head, Sp(0.1, 18, 14), mat, 0, 0.17, -0.235), 1, 0.95, 0.9); sc(add(head, Sp(0.2, 20, 14), mat, 0, 0.0, -0.075), 1.02, 1.05, 0.85); }
      if (style === 'bob') { sc(add(head, Sp(0.225, 22, 16), mat, 0, -0.04, -0.075), 1.06, 1.12, 0.82); [-1, 1].forEach(function (s) { sc(add(head, Sp(0.1, 16, 12), mat, s * 0.2, -0.085, 0.015), 0.5, 1.75, 0.95); }); }
    }

    var BODY = [[0.02, 1.08], [0.24, 1.09], [0.272, 1.22], [0.238, 1.48], [0.283, 1.76], [0.272, 1.9], [0.17, 2.0], [0.086, 2.05]];
    var SLIM = [[0.02, 1.08], [0.235, 1.09], [0.268, 1.2], [0.2, 1.48], [0.243, 1.74], [0.235, 1.88], [0.15, 1.98], [0.078, 2.05]];
    function hand(p, skin, y, s) { sc(add(p, Sp(0.06, 14, 10), skin, 0, y, 0), 0.72, 1.25, 0.5); put(p, Cap(0.018, 0.05, 6), skin, -s * 0.035, y + 0.015, 0.03, 0.35, 0, -s * 0.35); }
    /** Tay có khuỷu; trả về nhóm bàn tay để gắn đồ cầm. o: sleeve, fore (cẳng tay), skin, r, wide, bend */
    function arm(rig, u, s, o) {
      var piv = new T.Group(), fore = new T.Group(), grip = new T.Group(), r = o.r || 0.074; piv.position.set(s * (o.wide || 0.274), 1.875, 0); rig.add(piv); u.arms.push(piv);
      add(piv, Sp(r * 1.06, 16, 12), o.sleeve, 0, 0, 0); add(piv, Cap(r, 0.27), o.sleeve, 0, -0.18, 0); fore.position.set(0, -0.37, 0); fore.rotation.x = o.bend == null ? -1.15 : o.bend; piv.add(fore); (u.fores = u.fores || []).push(fore);
      add(fore, Cap(r * 0.84, 0.24), o.fore || o.sleeve, 0, -0.15, 0); if (o.cuff) add(fore, Cy(r * 0.93, r * 0.96, 0.035, 18), o.cuff, 0, -0.3, 0); hand(fore, o.skin, -0.375, s); grip.position.set(0, -0.4, 0.02); fore.add(grip); return grip;
    }
    function legs(rig, pants, shoe) { [-1, 1].forEach(function (s) { add(rig, Cy(0.125, 0.082, 1.02, 18), pants, s * 0.13, 0.62, 0); add(rig, RB(0.17, 0.11, 0.37, 0.05), shoe, s * 0.135, 0.065, 0.06); }); }
    function band(rig, y, r, t, mat, z) { return sc(put(rig, Tor(r, t), mat, 0, y, 0, PI / 2), 1, z || 0.7, 1); }

    /* ---------- bảy agent ---------- */
    function buildRobot(id, hex, kind) {
      var root = new T.Group(), rig = new T.Group(); root.add(rig); blob(root, 0, 0, 0.62, 0.55, 0.8);
      var u = { rig: rig, mats: [], eyes: [], arms: [], blinkAt: 2, blink: 0, phase: Math.random() * 6, color: hex };
      function glow(c, o) { var m = stdMat(c, Object.assign({ emissive: hex, emissiveIntensity: 0.04 }, o || {})); u.mats.push(m); return m; }
      var main = glow(shade(hex, -0.04), { roughness: 0.7 }), deep = glow(shade(hex, -0.16), { roughness: 0.7 }), pale = glow(shade(hex, 0.3), { roughness: 0.7 }), white = glow('#f7f9fc', { roughness: 0.72 });
      var dark = stdMat(DARK, { roughness: 0.5 }), steel = stdMat(STEEL, { metalness: 0.85, roughness: 0.25 }), shoe = stdMat('#2b3245', { roughness: 0.4 }), slate = stdMat('#46526b', { roughness: 0.8 });
      var head = new T.Group(); head.position.set(0, HEAD_Y, 0); rig.add(head); u.head = head;
      function person(o) {
        o.skinM = glow(o.skin, { roughness: 0.6 }); sc(add(rig, Lathe(o.slim ? SLIM : BODY), o.top, 0, 0, 0), 1, 1, 0.7);
        add(rig, Cy(0.07, 0.082, 0.16, 18), o.skinM, 0, 2.08, 0.0); face(head, u, o); hair(head, stdMat(o.hairMat || o.hair, { roughness: 0.75 }), o.style); legs(rig, o.pants || slate, o.shoes || shoe); return o;
      }
      /** Áo blouse trắng mở vạt, dài quá hông. */
      function coat(slim) {
        white.side = T.DoubleSide; var d = slim ? -0.03 : 0; sc(add(rig, Lathe([[0.335, 0.72], [0.318, 1.0], [0.298 + d * 0.5, 1.25], [0.272 + d, 1.5], [0.306 + d, 1.76], [0.294 + d, 1.9], [0.19, 2.01], [0.115, 2.05]], 0.27), white, 0, 0, 0), 1, 1, 0.74);
        [-1, 1].forEach(function (s) { put(rig, RB(0.072, 0.4, 0.016, 0.007), white, s * 0.085, 1.8, 0.212, -0.09, s * 0.3, s * 0.2); put(rig, RB(0.13, 0.13, 0.014, 0.006), white, s * 0.185, 1.12, 0.2, 0, s * 0.62); });
      }
      function badge(x, y, z) { put(rig, RB(0.075, 0.1, 0.012, 0.005), stdMat('#ffffff', { roughness: 0.4 }), x, y, z, 0, x * 1.6); put(rig, RB(0.075, 0.026, 0.014, 0.005), main, x, y + 0.034, z + 0.002, 0, x * 1.6); }
      function vneck(skinM) { put(rig, new T.ConeGeometry(0.075, 0.2, 3), skinM, 0, 1.92, 0.145, PI - 0.18, 0, 0).scale.z = 0.4; }
      function arms(o) { return [arm(rig, u, -1, o), arm(rig, u, 1, o)]; }
      function tablet(y, z, tilt, paper) {
        var b = new T.Group(); b.position.set(0, y, z); b.rotation.x = tilt; rig.add(b); u.book = b; put(b, RB(0.34, 0.46, 0.022, 0.01), paper ? stdMat('#8f6a4a') : dark, 0, 0, 0);
        put(b, RB(0.3, 0.41, 0.012, 0.004), paper ? stdMat('#ffffff', { roughness: 0.9 }) : stdMat('#eaf4ff', { emissive: '#bfe0ff', emissiveIntensity: 0.35 }), 0, 0, 0.01);
        [[-0.08, 0.1, '#e8a317'], [0, 0.17, '#0d9f8f'], [0.08, 0.24, hex]].forEach(function (q) { put(b, RB(0.05, q[1], 0.008, 0.003), stdMat(q[2]), q[0], -0.15 + q[1] / 2, 0.018); }); return b;
      }
      var o;
      if (kind === 'doctor') {
        o = person({ skin: '#eec39c', hair: '#3a2c25', style: 'side', iris: '#33557a', top: glow('#dbe9f8', { roughness: 0.75 }) }); coat(); arms({ sleeve: white, skin: o.skinM, cuff: pale });
        put(rig, RB(0.05, 0.34, 0.016, 0.007), main, 0, 1.74, 0.204, -0.05); put(rig, RB(0.055, 0.05, 0.022, 0.009), main, 0, 1.935, 0.17);
        var tube = new T.CatmullRomCurve3([[-0.09, 2.04, -0.02], [-0.135, 1.93, 0.17], [-0.1, 1.72, 0.232], [-0.02, 1.6, 0.232], [0.07, 1.68, 0.236], [0.13, 1.93, 0.17], [0.09, 2.04, -0.02]].map(function (q) { return new T.Vector3(q[0], q[1], q[2]); }));
        add(rig, new T.TubeGeometry(tube, 40, 0.0115, 7), dark, 0, 0, 0); put(rig, Cy(0.037, 0.037, 0.02, 20), steel, -0.02, 1.565, 0.235, PI / 2); badge(0.17, 1.72, 0.2);
      } else if (kind === 'predictor') {
        // robot trợ lý: vỏ trắng, mặt kính đen, đường viền phát sáng
        var shell = glow('#eef2f8', { roughness: 0.35 }), joint = stdMat('#59647d', { roughness: 0.45, metalness: 0.4 }), glass = stdMat('#0d1529', { roughness: 0.08, metalness: 0.35 }), led = stdMat('#9fe9ff', { emissive: '#3fd2ff', emissiveIntensity: 1 }), line = stdMat(hex, { emissive: hex, emissiveIntensity: 0.9 });
        sc(add(rig, Lathe([[0.02, 1.34], [0.2, 1.36], [0.27, 1.55], [0.31, 1.78], [0.28, 1.93], [0.14, 2.02], [0.02, 2.03]]), shell, 0, 0, 0), 1, 1, 0.74); add(rig, Cy(0.12, 0.13, 0.26, 20), joint, 0, 1.27, 0); sc(add(rig, Lathe([[0.02, 1.02], [0.2, 1.04], [0.235, 1.13], [0.17, 1.22], [0.02, 1.23]]), shell, 0, 0, 0), 1, 1, 0.78);
        put(rig, Cy(0.07, 0.07, 0.02, 28), glass, 0, 1.76, 0.232, PI / 2 - 0.05); put(rig, Tor(0.072, 0.009), line, 0, 1.76, 0.24, -0.05); band(rig, 1.5, 0.263, 0.008, line, 0.745);
        [-1, 1].forEach(function (s) { add(rig, Cy(0.095, 0.075, 0.42, 18), shell, s * 0.13, 0.8, 0); add(rig, Sp(0.078, 16, 12), joint, s * 0.13, 0.57, 0); add(rig, Cy(0.08, 0.065, 0.4, 18), shell, s * 0.13, 0.34, 0); add(rig, RB(0.18, 0.12, 0.36, 0.055), joint, s * 0.135, 0.07, 0.055); });
        add(rig, Cy(0.055, 0.065, 0.14, 16), joint, 0, 2.08, 0); sc(add(head, Sp(0.25, 30, 22), shell, 0, 0.01, 0), 0.98, 0.98, 0.94); sc(put(head, Sp(0.225, 30, 22), glass, 0, 0.0, 0.045), 0.93, 0.7, 0.93);
        [-1, 1].forEach(function (s) { put(head, Cy(0.062, 0.062, 0.04, 22), joint, s * 0.243, 0, 0, 0, 0, PI / 2); put(head, Tor(0.045, 0.007), line, s * 0.265, 0, 0, 0, PI / 2); var e = new T.Mesh(Cap(0.017, 0.022, 10), led); e.position.set(s * 0.078, 0.022, 0.2455); e.scale.set(1, 1.35, 0.4); head.add(e); u.eyes.push(e); });
        u.mouth = new T.Mesh(smile, led); u.mouth.material.side = T.DoubleSide; u.mouth.position.set(0, -0.055, 0.247); u.mouth.scale.set(0.8, 0.5, 1); head.add(u.mouth);
        arms({ sleeve: shell, skin: joint, r: 0.064, wide: 0.31, cuff: line });
      } else if (kind === 'knowledge') {
        o = person({ skin: '#f3cfb0', hair: '#2a2024', style: 'bun', iris: '#3c2b22', top: main, slim: true, pants: deep }); coat(true); vneck(o.skinM); arms({ sleeve: white, skin: o.skinM, r: 0.066, wide: 0.237, bend: -1.5 }); glasses(head, dark);
        var bk = new T.Group(); bk.position.set(0, 1.5, 0.43); bk.rotation.x = -0.75; rig.add(bk); u.book = bk; [-1, 1].forEach(function (s) { put(bk, RB(0.2, 0.28, 0.018, 0.007), deep, s * 0.1, 0, 0, 0, -s * 0.22); put(bk, RB(0.18, 0.255, 0.024, 0.007), stdMat('#fffdf7'), s * 0.093, 0, 0.014, 0, -s * 0.22); });
      } else if (kind === 'coach') {
        o = person({ skin: '#b97f56', hair: '#191516', style: 'short', iris: '#2e1f17', top: main, pants: dark, shoes: stdMat('#f4f6fa') }); arms({ sleeve: main, fore: o.skinM, skin: o.skinM, r: 0.08, wide: 0.282 });
        sc(put(rig, Tor(0.105, 0.02), white, 0, 2.0, 0.01, PI / 2 - 0.15), 1, 0.85, 1); put(rig, RB(0.03, 0.16, 0.014, 0.006), white, 0, 1.88, 0.192, -0.12); [-1, 1].forEach(function (s) { put(rig, RB(0.022, 0.5, 0.012, 0.005), white, s * 0.245, 1.6, 0.105, 0, s * 0.95); });
        put(rig, Tor(0.12, 0.006), dark, 0, 1.86, 0.1, 1.15).scale.set(0.9, 1.5, 1); badge(0, 1.63, 0.196); add(u.fores[0], Cy(0.071, 0.071, 0.05, 18), dark, 0, -0.29, 0); put(u.fores[0], RB(0.055, 0.06, 0.02, 0.008), stdMat('#9fe9ff', { emissive: '#3fd2ff', emissiveIntensity: 0.6 }), 0, -0.29, 0.068);
      } else if (kind === 'guardian') {
        o = person({ skin: '#e8b88e', hair: '#5a3d28', hairMat: shade(hex, -0.02), style: 'cap', iris: '#40583a', top: main, pants: glow('#33456b', { roughness: 0.8 }) }); vneck(o.skinM); arms({ sleeve: main, fore: o.skinM, skin: glow('#cfe3f5', { roughness: 0.4 }), r: 0.078 });
        var red = stdMat('#d93a3a', { roughness: 0.55 }), patch = stdMat('#ffffff', { roughness: 0.5 }); put(rig, Cy(0.062, 0.062, 0.012, 24), patch, 0.14, 1.75, 0.197, PI / 2, 0, -0.42); put(rig, RB(0.07, 0.022, 0.012, 0.004), red, 0.143, 1.75, 0.205, 0, 0.42); put(rig, RB(0.022, 0.07, 0.012, 0.004), red, 0.143, 1.75, 0.205, 0, 0.42); badge(-0.14, 1.72, 0.196);
        band(rig, 1.22, 0.277, 0.012, deep); [-1, 1].forEach(function (s) { put(rig, RB(0.13, 0.12, 0.014, 0.006), deep, s * 0.13, 1.32, 0.178, 0, s * 0.45); });
      } else if (kind === 'critic') {
        o = person({ skin: '#eec6a5', hair: '#a4aab6', brow: '#8b909c', style: 'grey', iris: '#40486b', top: main, stern: true }); coat(); arms({ sleeve: white, skin: o.skinM, cuff: pale }); glasses(head, stdMat('#6d5a34', { metalness: 0.7, roughness: 0.35 }));
        put(rig, RB(0.05, 0.32, 0.016, 0.007), dark, 0, 1.75, 0.204, -0.05); put(rig, RB(0.055, 0.05, 0.022, 0.009), dark, 0, 1.935, 0.17); badge(0.17, 1.72, 0.2);
        var beard = stdMat('#a4aab6', { roughness: 0.9 }); sc(add(head, Sp(0.135, 20, 14), beard, 0, -0.178, 0.062), 1.02, 0.62, 0.92); [-1, 1].forEach(function (s) { sc(put(head, Sp(0.036, 12, 8), beard, s * 0.032, -0.09, 0.2, 0, 0, -s * 0.3), 1.2, 0.42, 0.5); });
      } else { // thư ký báo cáo
        o = person({ skin: '#f7d6bd', hair: '#5d3723', style: 'bob', iris: '#3f5f4c', top: main, slim: true, pants: slate }); vneck(o.skinM); arms({ sleeve: main, fore: o.skinM, skin: o.skinM, r: 0.066, wide: 0.237, bend: -1.45 }); badge(0.13, 1.73, 0.17); band(rig, 1.2, 0.274, 0.01, deep); tablet(1.52, 0.42, -0.55);
      }

      var ring = new T.Mesh(new T.RingGeometry(0.62, 0.74, 40), new T.MeshBasicMaterial({ color: hex, transparent: true, opacity: 0, side: T.DoubleSide, depthWrite: false })); ring.rotation.x = -PI / 2; ring.position.y = 0.07; root.add(ring); u.ring = ring;
      var orb = new T.Group(); orb.position.set(0, 2.86, 0); orb.visible = false; rig.add(orb); u.orb = orb;
      for (var i = 0; i < 3; i++) { var q = new T.Mesh(Sp(0.045, 12, 8), new T.MeshBasicMaterial({ color: hex })); q.position.set(Math.cos(i * 2.09) * 0.2, 0, Math.sin(i * 2.09) * 0.2); orb.add(q); }
      bake(rig, [head].concat(u.arms, u.fores, u.eyes, u.book ? [u.book] : []), [u.mouth, orb], u.mats);
      root.userData = u; return root;
    }

    /* ---------- bệnh nhân ---------- */
    function buildPatient() {
      var root = new T.Group(), rig = new T.Group(); root.add(rig); root.scale.setScalar(1.12); blob(root, 0, 0, 0.6, 0.52, 0.8);
      var u = { rig: rig, eyes: [], blinkAt: 3, blink: 0, phase: 1, color: '#2589e0', legs: [], arms: [], fores: [] };
      var skinM = stdMat('#eec5a0', { roughness: 0.6 }), hairM = stdMat('#3b2a22', { roughness: 0.75, side: T.DoubleSide }), pantsM = stdMat('#3a4866', { roughness: 0.8 }), shirtM = stdMat('#2589e0', { roughness: 0.72 }), shoe = stdMat('#f2f4f8', { roughness: 0.5 });
      u.shirtM = shirtM; u.hairM = hairM;
      [-1, 1].forEach(function (s) { var lp = new T.Group(); lp.position.set(s * 0.13, 1.13, 0); rig.add(lp); u.legs.push(lp); add(lp, Cy(0.128, 0.084, 1.02, 18), pantsM, 0, -0.51, 0); add(lp, RB(0.17, 0.11, 0.37, 0.05), shoe, 0.005 * s, -1.065, 0.06); });
      var torso = new T.Group(); rig.add(torso); u.torso = torso; sc(add(torso, Lathe(BODY), shirtM, 0, 0, 0), 1, 1, 0.7); put(torso, Tor(0.1, 0.017), shirtM, 0, 2.0, 0.005, PI / 2 - 0.15);
      u.belly = sc(add(torso, Sp(0.27, 24, 18), shirtM, 0, 1.35, 0.055), 0.9, 0.7, 0.6); u.skirt = new T.Group(); rig.add(u.skirt); add(rig, Cy(0.07, 0.082, 0.16, 18), skinM, 0, 2.08, 0);
      [-1, 1].forEach(function (s) { var g = arm(torso, u, s, { sleeve: shirtM, fore: skinM, skin: skinM, bend: -0.2 }); if (s > 0) { var food = new T.Group(); food.visible = false; food.scale.setScalar(0.8); food.rotation.x = 1.6; food.position.set(0, -0.02, 0.05); g.add(food); u.food = food; } });
      var head = new T.Group(); head.position.set(0, HEAD_Y, 0); rig.add(head); u.head = head; face(head, u, { skin: '#eec5a0', skinM: skinM, hair: '#3a2a20', iris: '#4a3020' }); hair(head, hairM, 'side'); u.hair = head;
      var lh = new T.Group(); head.add(lh); u.longHair = lh; lh.visible = false; sc(add(lh, Sp(0.225, 22, 16), hairM, 0, -0.1, -0.085), 1.05, 1.42, 0.75); [-1, 1].forEach(function (s) { sc(add(lh, Sp(0.09, 16, 12), hairM, s * 0.203, -0.12, 0.0), 0.5, 2.3, 0.95); });
      var bun = new T.Group(); head.add(bun); u.bun = bun; bun.visible = false;
      var zz = canvasTex(256, 128, function (c) { c.fillStyle = '#2f5bd8'; c.font = 'bold 90px ' + FONT; c.textBaseline = 'middle'; c.fillText('Z z z', 20, 64); }), zs = new T.Sprite(new T.SpriteMaterial({ map: zz.tex, transparent: true })); zs.scale.set(0.9, 0.45, 1); zs.position.set(0.55, 2.85, 0); zs.visible = false; rig.add(zs); u.zzz = zs;
      Object.assign(u, { state: 'idle', stateT: 0, move: null, foodKind: 'normal_meal', pose: { aLx: 0, aRx: 0, aLz: -0.08, aRz: 0.08, lLx: 0, lRx: 0, lLz: 0, lRz: 0, eL: -0.2, eR: -0.2, y: 0, rz: 0, hx: 0, hz: 0 } });
      bake(rig, [torso, head, lh, bun].concat(u.arms, u.fores, u.legs, u.eyes), [u.mouth, u.belly, u.skirt, u.food], [shirtM, hairM, pantsM]);
      root.userData = u; return root;
    }

    function setFood(u, kind) {
      var f = u.food, m = function (c, r) { return stdMat(c, { roughness: r || 0.6 }); }; while (f.children.length) f.remove(f.children[0]);
      if (kind === 'sweet') { put(f, Tor(0.12, 0.062), m('#d9995a'), 0, 0.08, 0.08, PI / 2); sc(put(f, Tor(0.12, 0.06), m('#ff7db0', 0.35), 0, 0.105, 0.08, PI / 2), 1, 1, 0.75); for (var i = 0; i < 9; i++) put(f, Cap(0.008, 0.022, 5), m(['#fff', '#ffe066', '#7fe3ff'][i % 3]), Math.cos(i * 0.7) * 0.12, 0.155, 0.08 + Math.sin(i * 0.7) * 0.12, PI / 2, 0, i); }
      else if (kind === 'light_meal') { add(f, Lathe([[0.05, 0], [0.13, 0.02], [0.2, 0.11]]), m('#ffffff', 0.3), 0, 0, 0.08).material.side = T.DoubleSide; [['#69b83c', -0.07, 0], ['#8ed45a', 0.06, 0.05], ['#5aa632', 0, -0.07], ['#e8483f', 0.08, -0.05], ['#e8483f', -0.05, 0.08]].forEach(function (q) { sc(add(f, Sp(0.07, 12, 8), m(q[0]), q[1], 0.12, 0.08 + q[2]), 1, 0.7, 1); }); }
      else if (kind === 'heavy_meal') { [[0.03, 0.08, '#dca45c'], [0.095, 0.05, '#6a3a22'], [0.13, 0.025, '#ffc845'], [0.155, 0.03, '#6fbf3f']].forEach(function (q) { add(f, Cy(0.19, 0.19, q[1], 24), m(q[2]), 0, q[0], 0.08); }); sc(add(f, Dome(0.195, PI / 2), m('#dca45c'), 0, 0.17, 0.08), 1, 0.7, 1); for (var j = 0; j < 7; j++) sc(add(f, Sp(0.012, 6, 5), m('#fff6dc'), Math.cos(j * 2.4) * 0.1, 0.285, 0.08 + Math.sin(j * 2.4) * 0.1), 1, 0.6, 1.5); }
      else { var bowl = add(f, Lathe([[0.06, 0], [0.15, 0.03], [0.2, 0.13]]), m('#4a8fdc', 0.3), 0, 0, 0.08); bowl.material.side = T.DoubleSide; sc(add(f, Dome(0.185, PI / 2), m('#fffdf6', 0.8), 0, 0.11, 0.08), 1, 0.6, 1); [-0.02, 0.03].forEach(function (x) { put(f, Cap(0.008, 0.34, 6), m('#8a5a35'), x + 0.08, 0.24, 0.08, 0.3, 0, -0.7); }); }
    }

    /* ---------- quầy làm việc của từng agent (mặt quầy cao 1,2; đồ trên quầy tính từ mốc 0,86 của nhóm g) ---------- */
    function desk(base, def, reg) {
      var c = def.color, k = def.kind, dark = stdMat(DARK, { roughness: 0.4 }), white = stdMat(WHITE, { roughness: 0.35 }), paper = stdMat('#ffffff', { roughness: 0.9 }), steel = stdMat(STEEL, { metalness: 0.85, roughness: 0.25 }), main = stdMat(c, { roughness: 0.5 });
      blob(base, 0, 0, 1.2, 0.72, 0.7); add(base, RB(1.86, 1.04, 0.6, 0.07), white, 0, 0.6, 0); add(base, RB(1.98, 0.075, 0.82, 0.034), stdMat('#fdfefe', { roughness: 0.25 }), 0, 1.163, 0); add(base, RB(1.78, 0.09, 0.52, 0.03), dark, 0, 0.05, 0);
      put(base, RB(1.9, 0.028, 0.014, 0.006), stdMat(c, { emissive: c, emissiveIntensity: 0.75 }), 0, 1.085, 0.304).receiveShadow = false; [-1, 1].forEach(function (s) { add(base, RB(0.05, 1.04, 0.62, 0.02), main, s * 0.93, 0.6, 0); });
      var g = new T.Group(); g.position.y = 0.34; g.scale.setScalar(0.86); g.position.y = 1.2 - 0.866 * 0.86; base.add(g);
      function cup(x, z, col) { add(g, Cy(0.065, 0.055, 0.14, 24), stdMat(col, { roughness: 0.3 }), x, 0.935, z); put(g, Tor(0.04, 0.012), stdMat(col, { roughness: 0.3 }), x + 0.075, 0.935, z); add(g, Cy(0.056, 0.056, 0.005, 20), stdMat('#5b3a26'), x, 1.003, z, true); }
      function board(x, z, r) { put(g, RB(0.4, 0.025, 0.52, 0.01), stdMat('#5c6b86'), x, 0.88, z, 0, r); put(g, RB(0.34, 0.012, 0.44, 0.004), paper, x, 0.897, z, 0, r); put(g, RB(0.13, 0.03, 0.05, 0.012), steel, x - 0.22 * Math.sin(r), 0.908, z - 0.22 * Math.cos(r), 0, r); }
      function laptop(x, z) { add(g, RB(0.62, 0.022, 0.42, 0.01), steel, x, 0.878, z); put(g, RB(0.62, 0.4, 0.018, 0.008), steel, x, 1.07, z + 0.27, 0.28); put(g, Cy(0.03, 0.03, 0.006, 20), main, x, 1.08, z + 0.286, PI / 2 + 0.28); }
      if (k === 'doctor') { laptop(-0.1, -0.1); board(-0.78, 0.0, 0.15); cup(0.86, 0.12, '#ffffff'); [['#e5533d', 0.46], ['#f2ab35', 0.57], ['#2fb36a', 0.68]].forEach(function (q) { add(g, Cy(0.045, 0.045, 0.13, 20), stdMat(q[0], { roughness: 0.35 }), q[1], 0.93, -0.12); add(g, Cy(0.048, 0.048, 0.04, 20), white, q[1], 1.01, -0.12); }); }
      else if (k === 'predictor') {
        var tex = canvasTex(512, 300, function (x) { var gr = x.createLinearGradient(0, 0, 0, 300); gr.addColorStop(0, '#14244a'); gr.addColorStop(1, '#0b1530'); x.fillStyle = gr; x.fillRect(0, 0, 512, 300); [['#59d8ff', 150], ['#ffd45c', 95], ['#ff86a5', 185], ['#7ff0b2', 130]].forEach(function (b, i) { x.fillStyle = b[0]; x.fillRect(36 + i * 52, 268 - b[1], 34, b[1]); }); x.strokeStyle = '#8fb4ff'; x.lineWidth = 7; x.lineJoin = 'round'; x.beginPath(); [[270, 220], [310, 170], [350, 190], [395, 110], [440, 130], [482, 60]].forEach(function (p, i) { x[i ? 'lineTo' : 'moveTo'](p[0], p[1]); }); x.stroke(); });
        put(g, RB(1.0, 0.62, 0.05, 0.022), dark, 0.05, 1.27, -0.14, -0.08); var sm = new T.Mesh(new T.PlaneGeometry(0.93, 0.545), new T.MeshBasicMaterial({ map: tex.tex })); sm.position.set(0.05, 1.27, -0.112); sm.rotation.x = -0.08; g.add(sm); add(g, Cap(0.03, 0.14, 10), steel, 0.05, 0.95, -0.17); add(g, RB(0.34, 0.02, 0.22, 0.009), steel, 0.05, 0.875, -0.14); add(g, RB(0.62, 0.03, 0.2, 0.013), white, 0.0, 0.88, 0.2); sc(add(g, Sp(0.055, 16, 12), white, 0.46, 0.885, 0.2), 0.8, 0.5, 1.2);
      } else if (k === 'knowledge') {
        [['#d9553f', 0.5], ['#f2b53a', 0.44], ['#3aa77c', 0.52], ['#4d7fd6', 0.4]].forEach(function (b, i) { put(g, RB(b[1], 0.085, 0.34, 0.012), stdMat(b[0], { roughness: 0.6 }), -0.55 + i * 0.02, 0.91 + i * 0.088, 0, 0, i * 0.16 - 0.1); put(g, RB(b[1] - 0.03, 0.06, 0.335, 0.004), paper, -0.55 + i * 0.02 + 0.012, 0.91 + i * 0.088, 0.008, 0, i * 0.16 - 0.1); });
        add(g, Cy(0.13, 0.15, 0.03, 28), dark, 0.66, 0.88, -0.1); add(g, Cap(0.018, 0.4, 8), steel, 0.66, 1.1, -0.1); var shd = add(g, Lathe([[0.21, 0], [0.16, 0.13], [0.09, 0.22]]), stdMat('#ffe9b0', { emissive: '#ffca55', emissiveIntensity: 0.55, side: T.DoubleSide }), 0.66, 1.27, -0.1); shd.castShadow = false;
      } else if (k === 'coach') {
        [[-0.6, '#e5533d', 0.3], [-0.2, '#f2ab35', -0.2]].forEach(function (q) { var d = new T.Group(); d.position.set(q[0], 0.95, 0.06); d.rotation.y = q[2]; g.add(d); put(d, Cap(0.02, 0.26, 10), steel, 0, 0, 0, 0, 0, PI / 2); [-1, 1].forEach(function (s) { put(d, Cy(0.09, 0.09, 0.09, 6), stdMat(q[1], { roughness: 0.45 }), s * 0.13, 0, 0, 0, 0, PI / 2); }); });
        add(g, Cy(0.075, 0.075, 0.24, 24), stdMat('#6cc7ee', { transparent: true, opacity: 0.75, roughness: 0.1 }), 0.36, 0.985, 0); add(g, Cy(0.05, 0.06, 0.07, 20), white, 0.36, 1.14, 0); add(g, Sp(0.09, 20, 16), stdMat('#e2453b', { roughness: 0.35 }), 0.7, 0.955, 0.12); add(g, Cap(0.008, 0.04, 6), stdMat('#5a3a22'), 0.7, 1.05, 0.12);
      } else if (k === 'guardian') {
        add(g, Cy(0.2, 0.23, 0.09, 32), dark, 0.62, 0.91, 0); reg.siren = add(g, Dome(0.18, PI / 2), new T.MeshStandardMaterial({ color: '#ff8f7a', emissive: '#e5342d', emissiveIntensity: 0.1, transparent: true, opacity: 0.92, roughness: 0.15 }), 0.62, 0.955, 0);
        reg.sirenLight = new T.PointLight('#ff3b30', 0, 7, 2); reg.sirenLight.position.set(0.62, 1.5, 0.2); g.add(reg.sirenLight);
        add(g, RB(0.52, 0.32, 0.3, 0.05), white, -0.5, 1.03, 0); put(g, Tor(0.09, 0.018, PI), dark, -0.5, 1.19, 0); var red = stdMat('#e23d3d', { roughness: 0.5 }); add(g, RB(0.17, 0.055, 0.02, 0.008), red, -0.5, 1.03, 0.155); add(g, RB(0.055, 0.17, 0.02, 0.008), red, -0.5, 1.03, 0.155);
      } else if (k === 'critic') {
        var brass = stdMat('#e2b04a', { metalness: 0.75, roughness: 0.28 }); add(g, Cy(0.16, 0.2, 0.045, 32), brass, 0.12, 0.885, -0.06); add(g, Cap(0.02, 0.44, 10), brass, 0.12, 1.12, -0.06); put(g, Cap(0.015, 0.66, 10), brass, 0.12, 1.34, -0.06, 0, 0, PI / 2 + 0.08); add(g, Sp(0.035, 14, 10), brass, 0.12, 1.39, -0.06);
        [[-0.21, 1.1], [0.45, 1.04]].forEach(function (q) { add(g, Lathe([[0.02, -0.035], [0.1, -0.02], [0.15, 0.02]]), brass, q[0], q[1], -0.06).material.side = T.DoubleSide; [-1, 1].forEach(function (s) { put(g, Cap(0.004, 0.24, 5), brass, q[0] + s * 0.06, q[1] + 0.13, -0.06, 0, 0, s * 0.45); }); }); board(-0.7, 0.05, 0.15);
      } else {
        add(g, RB(0.66, 0.24, 0.46, 0.06), white, -0.42, 0.99, -0.06); add(g, RB(0.5, 0.02, 0.05, 0.008), dark, -0.42, 1.0, 0.175); put(g, RB(0.42, 0.012, 0.36, 0.004), paper, -0.42, 0.955, 0.3, 0.12); add(g, Sp(0.018, 10, 8), stdMat('#2fb36a', { emissive: '#2fb36a', emissiveIntensity: 1 }), -0.17, 1.06, 0.17); [0, 1, 2, 3].forEach(function (i) { put(g, RB(0.36, 0.022, 0.28, 0.006), stdMat(i % 2 ? '#ffffff' : shade(c, 0.28)), 0.42, 0.88 + i * 0.024, 0.02, 0, i * 0.12); }); cup(0.82, 0.2, c);
      }
    }

    /* ---------- đồ đạc trong phòng ---------- */
    function plant(g, x, z, s) {
      var p = new T.Group(); p.position.set(x, 0, z); p.scale.setScalar(s); g.add(p); blob(p, 0, 0, 0.65, 0.65, 0.8); add(p, Lathe([[0.2, 0], [0.27, 0.05], [0.34, 0.45], [0.36, 0.56], [0.31, 0.56]]), stdMat('#f4f6f9', { roughness: 0.45, side: T.DoubleSide }), 0, 0, 0); add(p, Cy(0.31, 0.31, 0.02), stdMat('#5b4636', { roughness: 1 }), 0, 0.51, 0);
      var greens = ['#3f9a5a', '#57b56d', '#2f8450'].map(function (c) { return stdMat(c, { roughness: 0.6 }); });
      for (var i = 0; i < 17; i++) { var a = i * 2.4, t = 0.18 + (i % 5) * 0.16, stem = new T.Group(); stem.position.set(0, 0.5, 0); stem.rotation.set(0, a, 0); p.add(stem); var lean = new T.Group(); lean.rotation.x = t; stem.add(lean); var L = 1.15 - t * 0.45; put(lean, Cap(0.012, L * 0.55, 6), greens[2], 0, L * 0.3, 0); sc(put(lean, Sp(0.5, 14, 12), greens[i % 3], 0, L * 0.72, 0.03, 0.22), 0.24, 0.62, 0.05); }
    }
    function furniture(g) {
      var white = stdMat(WHITE, { roughness: 0.4 }), steel = stdMat(STEEL, { metalness: 0.85, roughness: 0.25 }), dark = stdMat(DARK, { roughness: 0.45 }), teal = stdMat('#6aa9bd', { roughness: 0.7 }), grey = stdMat('#dfe6ef', { roughness: 0.5 }), i;
      // giường khám: đầu giường nâng, có gối và bánh xe
      var bed = new T.Group(); bed.position.set(-6.15, 0, -0.35); bed.scale.setScalar(1.12); g.add(bed); blob(bed, 0, 0, 1.0, 1.9, 0.8); add(bed, RB(1.15, 0.14, 2.9, 0.06), white, 0, 0.72, 0); add(bed, RB(1.08, 0.16, 1.9, 0.07), teal, 0, 0.86, 0.46); put(bed, RB(1.08, 0.16, 1.05, 0.07), teal, 0, 1.06, -0.9, 0.42); put(bed, RB(0.8, 0.14, 0.42, 0.065), white, 0, 1.28, -1.1, 0.42);
      add(bed, RB(0.9, 0.34, 2.2, 0.06), grey, 0, 0.45, 0.1); [-1, 1].forEach(function (s) { [-1.2, 1.2].forEach(function (z) { add(bed, Cap(0.03, 0.4, 10), steel, s * 0.46, 0.4, z); put(bed, Cy(0.075, 0.075, 0.05, 20), dark, s * 0.46, 0.09, z, 0, 0, PI / 2); }); put(bed, Cap(0.02, 1.1, 10), steel, s * 0.6, 1.12, 0.35, PI / 2); [-0.15, 0.85].forEach(function (z) { add(bed, Cap(0.016, 0.3, 8), steel, s * 0.6, 0.95, z); }); });
      // cây truyền dịch
      var iv = new T.Group(); iv.position.set(-5.25, 0, -1.55); g.add(iv); blob(iv, 0, 0, 0.4, 0.4, 0.6); for (i = 0; i < 5; i++) put(iv, Cap(0.018, 0.3, 8), steel, Math.sin(i * 1.257) * 0.16, 0.07, Math.cos(i * 1.257) * 0.16, PI / 2, 0, -i * 1.257); add(iv, Cap(0.019, 2.8, 10), steel, 0, 1.5, 0); put(iv, Cap(0.013, 0.36, 8), steel, 0, 2.92, 0, 0, 0, PI / 2); add(iv, RB(0.2, 0.34, 0.07, 0.03), stdMat('#d8f0ff', { transparent: true, opacity: 0.75, roughness: 0.1 }), 0.17, 2.68, 0); add(iv, RB(0.16, 0.16, 0.05, 0.025), stdMat('#8fd3f4', { transparent: true, opacity: 0.8 }), 0.17, 2.6, 0); add(iv, RB(0.2, 0.28, 0.14, 0.03), white, 0, 1.75, 0.07); add(iv, RB(0.13, 0.08, 0.02, 0.008), stdMat('#2f8f7f', { emissive: '#39d3b0', emissiveIntensity: 0.8 }), 0, 1.81, 0.145);
      // bàn xét nghiệm: kính hiển vi, giá ống nghiệm, máy soi đáy mắt (tab Xét nghiệm)
      var lab = new T.Group(); lab.position.set(6.3, 0, -0.45); lab.rotation.y = -PI / 2; g.add(lab); blob(lab, 0, 0, 1.8, 0.65, 0.7); add(lab, RB(3.1, 1.0, 0.9, 0.05), white, 0, 0.6, 0); add(lab, RB(3.2, 0.07, 1.02, 0.03), stdMat('#c9d6e4', { roughness: 0.25 }), 0, 1.14, 0); [-1, 0, 1].forEach(function (x) { add(lab, RB(0.94, 0.86, 0.02, 0.01), grey, x, 0.6, 0.452); add(lab, RB(0.3, 0.022, 0.03, 0.01), steel, x, 0.94, 0.47); });
      var ms = new T.Group(); ms.position.set(-1.0, 1.18, 0.02); ms.rotation.y = -0.5; ms.scale.setScalar(1.25); lab.add(ms); add(ms, RB(0.36, 0.05, 0.46, 0.02), dark, 0, 0.025, 0); put(ms, RB(0.1, 0.5, 0.1, 0.03), white, 0, 0.28, -0.16, 0.12); put(ms, RB(0.12, 0.12, 0.34, 0.04), white, 0, 0.54, -0.02, 0.15); add(ms, RB(0.28, 0.025, 0.26, 0.01), dark, 0, 0.24, 0.05); [-1, 1].forEach(function (s) { put(ms, Cy(0.03, 0.03, 0.2, 16), dark, s * 0.045, 0.66, -0.1, -0.6); put(ms, Cy(0.05, 0.05, 0.05, 18), steel, s * 0.08, 0.22, -0.16, 0, 0, PI / 2); }); put(ms, Cy(0.035, 0.022, 0.16, 16), steel, 0, 0.4, 0.07, -0.12); put(ms, Cy(0.03, 0.02, 0.13, 16), steel, 0.05, 0.41, 0.05, -0.12, 0, 0.5);
      add(lab, RB(0.66, 0.05, 0.24, 0.015), steel, 0.02, 1.38, 0.0); add(lab, RB(0.66, 0.04, 0.24, 0.015), steel, 0.02, 1.2, 0.0); for (i = 0; i < 6; i++) { var tx = -0.23 + i * 0.1; add(lab, Cap(0.026, 0.24, 12), stdMat('#e8f4ff', { transparent: true, opacity: 0.5, roughness: 0.05 }), tx, 1.37, 0); add(lab, Cap(0.021, 0.1 + (i % 3) * 0.04, 10), stdMat(['#c9302c', '#e8a317', '#2589e0'][i % 3], { roughness: 0.3 }), tx, 1.29 + (i % 3) * 0.02, 0); add(lab, Cy(0.031, 0.031, 0.04, 14), stdMat(['#c9302c', '#e8a317', '#2589e0'][i % 3]), tx, 1.53, 0); }
      var fc = new T.Group(); fc.position.set(1.0, 1.18, 0); fc.rotation.y = 0.45; fc.scale.setScalar(1.25); lab.add(fc); add(fc, RB(0.5, 0.06, 0.5, 0.025), dark, 0, 0.03, 0); add(fc, RB(0.2, 0.26, 0.24, 0.04), white, 0, 0.18, 0); add(fc, RB(0.34, 0.3, 0.44, 0.07), white, 0, 0.44, 0); put(fc, Cy(0.09, 0.075, 0.16, 24), dark, 0, 0.45, 0.27, PI / 2); put(fc, Cy(0.055, 0.055, 0.012, 24), stdMat('#ff9a4a', { emissive: '#ff7a2a', emissiveIntensity: 0.9 }), 0, 0.45, 0.352, PI / 2); put(fc, RB(0.36, 0.26, 0.03, 0.012), dark, 0.0, 0.74, -0.08, -0.35); put(fc, RB(0.31, 0.21, 0.012, 0.004), stdMat('#ff8f45', { emissive: '#d9622a', emissiveIntensity: 0.55 }), 0.0, 0.742, -0.062, -0.35);
      // tủ thuốc kính
      var cab = new T.Group(); cab.position.set(6.1, 0, -5.45); g.add(cab); blob(cab, 0, 0.1, 0.95, 0.6, 0.6); add(cab, RB(1.5, 3.0, 0.62, 0.05), white, 0, 1.55, 0); add(cab, RB(1.32, 1.75, 0.04, 0.015), stdMat('#cfe2f2', { roughness: 0.1 }), 0, 2.05, 0.3); [1.3, 1.85, 2.4].forEach(function (y, r) { add(cab, RB(1.3, 0.03, 0.1, 0.01), steel, 0, y, 0.35); for (var j = 0; j < 6; j++) { var ht = 0.2 + ((j * 7 + r * 3) % 4) * 0.035; add(cab, Cy(0.055, 0.055, ht, 16), stdMat(['#f4f7fb', '#7fb2de', '#e9eef5', '#8ccabf', '#dfe7f1', '#e3b574'][(j + r * 2) % 6], { roughness: 0.4 }), -0.5 + j * 0.2, y + 0.02 + ht / 2, 0.36); add(cab, Cy(0.05, 0.05, 0.035, 16), dark, -0.5 + j * 0.2, y + 0.04 + ht, 0.36); } }); add(cab, RB(1.32, 0.85, 0.03, 0.015), grey, 0, 0.65, 0.31); [-1, 1].forEach(function (s) { add(cab, Cap(0.013, 0.2, 8), steel, s * 0.08, 0.8, 0.345); });
      plant(g, -6.3, -5.3, 1.25); plant(g, 6.45, 6.3, 1.1); plant(g, -6.45, 6.2, 1.2);
    }
    function monitor(g, w, y, up) {   // up: độ cao tâm màn hình so với sàn; không có thì là màn hình treo tường
      add(g, RB(w + 0.16, y + 0.16, 0.1, 0.045), stdMat('#1d2740', { roughness: 0.3 }), 0, 0, 0); if (!up) return;
      var steel = stdMat(STEEL, { metalness: 0.85, roughness: 0.25 }); var leg = up - y / 2; add(g, Cap(0.045, leg - 0.12, 14), steel, 0, -y / 2 - leg / 2, -0.03); add(g, Lathe([[0.02, 0.07], [0.12, 0.06], [0.44, 0.02], [0.46, -0.03]]), stdMat('#1d2740', { roughness: 0.4, side: T.DoubleSide }), 0, -up + 0.03, -0.03); blob(g, 0, -0.03, 0.7, 0.7, 0.8).position.y = -up + 0.055;
    }
    /** Gộp các mảnh tĩnh cùng chất liệu thành một lưới để giảm số lần vẽ. stops: các nhóm có chuyển động riêng (đầu, tay...), mỗi nhóm gộp
        trong phạm vi của nó; keep: các mảnh phải giữ riêng (miệng, ăng-ten...); own: chất liệu bị đổi màu lúc chạy nên không gộp chung với chất liệu khác. */
    function bake(root, stops, keep, own) {
      root.updateMatrixWorld(true); var stop = new Set(stops || []), hold = new Set(keep || []), mine = new Set(own || []), bins = new Map(); stop.add(root);
      root.traverse(function (m) {
        if (!m.isMesh || m.isInstancedMesh || hold.has(m) || !m.material.isMeshStandardMaterial || m.material.map) return;
        for (var p = m.parent, q = m; !stop.has(p); p = p.parent) if (hold.has(p) || p.isLight) return;
        if (hold.has(p)) return;                       // thuộc một nhóm phải giữ nguyên (nhân vật đang cử động)
        var k = m.material, key = p.uuid + (mine.has(k) ? k.uuid : [k.color.getHex(), k.roughness, k.metalness, k.emissive.getHex(), k.emissiveIntensity, k.opacity, k.transparent, k.side].join()) + m.castShadow; if (!bins.has(key)) bins.set(key, { home: p, mat: k, list: [], cast: m.castShadow }); bins.get(key).list.push(m);
      });
      bins.forEach(function (b) {
        if (b.list.length < 2) return; var pos = [], nor = [], idx = [], inv = new T.Matrix4().copy(b.home.matrixWorld).invert(), v = new T.Vector3(), M = new T.Matrix4(), N = new T.Matrix3();
        b.list.forEach(function (m) {
          var g = m.geometry, P = g.attributes.position, O = g.attributes.normal, base = pos.length / 3, i; M.multiplyMatrices(inv, m.matrixWorld); N.getNormalMatrix(M);
          for (i = 0; i < P.count; i++) { v.fromBufferAttribute(P, i).applyMatrix4(M); pos.push(v.x, v.y, v.z); v.fromBufferAttribute(O, i).applyMatrix3(N).normalize(); nor.push(v.x, v.y, v.z); }
          if (g.index) for (i = 0; i < g.index.count; i++) idx.push(base + g.index.getX(i)); else for (i = 0; i < P.count; i++) idx.push(base + i); m.parent.remove(m); g.dispose();
        });
        var geo = new T.BufferGeometry(); geo.setAttribute('position', new T.Float32BufferAttribute(pos, 3)); geo.setAttribute('normal', new T.Float32BufferAttribute(nor, 3)); geo.setIndex(idx); var out = new T.Mesh(geo, b.mat); out.castShadow = b.cast; out.receiveShadow = true; b.home.add(out);
      });
    }
    return { bake: bake, buildRobot: buildRobot, buildPatient: buildPatient, setFood: setFood, desk: desk, furniture: furniture, monitor: monitor, RB: RB, Cap: Cap, blob: blob };
  };
})(window);
