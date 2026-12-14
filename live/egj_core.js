/* EGJ live – funzioni di base (senza dipendenze): pre-elaborazione, post-elaborazione, misura.
   Replica la funzione measure(metodo='punti') del notebook EGJ_modello_consenso.
   Uscite del modello: canale 0 = colletto (ellisse), 1 = EGJ, 2 = estremi dell'arco (bordi dell'endoscopio). */
(function (root) {
  'use strict';
  const SIZE = 384, R_PUNTO = 6, SC_MM2 = Math.PI * 4.9 * 4.9;
  const MEAN = [0.485 * 255, 0.456 * 255, 0.406 * 255], STD = [0.229 * 255, 0.224 * 255, 0.225 * 255];

  // RGBA (SIZE x SIZE) -> Float32 CHW normalizzato; flip = specchio orizzontale
  function toTensor(rgba, flip) {
    const n = SIZE * SIZE, out = new Float32Array(3 * n);
    for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) {
      const sx = flip ? SIZE - 1 - x : x, i = (y * SIZE + sx) * 4, o = y * SIZE + x;
      for (let c = 0; c < 3; c++) out[c * n + o] = (rgba[i + c] - MEAN[c]) / STD[c];
    }
    return out;
  }
  // media di due uscite (logit) con sigmoide; la seconda e' specchiata
  function averageProb(l1, l2) {
    const n = SIZE * SIZE, p = new Float32Array(3 * n), sg = v => 1 / (1 + Math.exp(-v));
    for (let c = 0; c < 3; c++) for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) {
      const o = c * n + y * SIZE + x, of = c * n + y * SIZE + (SIZE - 1 - x);
      p[o] = (sg(l1[o]) + (l2 ? sg(l2[of]) : sg(l1[o]))) / 2;
    }
    return p;
  }
  // componenti connesse (8-vicinanza) di una maschera binaria Uint8Array
  function components(mask) {
    const lab = new Int32Array(mask.length), sizes = [0]; let k = 0; const st = [];
    for (let i = 0; i < mask.length; i++) {
      if (!mask[i] || lab[i]) continue;
      k++; let cnt = 0; lab[i] = k; st.push(i);
      while (st.length) {
        const j = st.pop(); cnt++; const y = (j / SIZE) | 0, x = j - y * SIZE;
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          const yy = y + dy, xx = x + dx; if (yy < 0 || xx < 0 || yy >= SIZE || xx >= SIZE) continue;
          const q = yy * SIZE + xx; if (mask[q] && !lab[q]) { lab[q] = k; st.push(q); }
        }
      }
      sizes.push(cnt);
    }
    return { lab, sizes, n: k };
  }
  function morph(mask, r, dilate) {      // dilatazione/erosione con quadrato (2r+1)
    const out = new Uint8Array(mask.length);
    for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) {
      let v = dilate ? 0 : 1;
      for (let dy = -r; dy <= r && (dilate ? !v : v); dy++) for (let dx = -r; dx <= r; dx++) {
        const yy = y + dy, xx = x + dx;
        const m = (yy < 0 || xx < 0 || yy >= SIZE || xx >= SIZE) ? 0 : mask[yy * SIZE + xx];
        if (dilate && m) { v = 1; break; } if (!dilate && !m) { v = 0; break; }
      }
      out[y * SIZE + x] = v;
    }
    return out;
  }
  // contorno esterno (Moore) di una maschera con un'unica componente; punti in pixel (centri)
  function traceContour(mask) {
    let s = -1; for (let i = 0; i < mask.length; i++) if (mask[i]) { s = i; break; }
    if (s < 0) return [];
    const D = [[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]];
    const at = (x, y) => x >= 0 && y >= 0 && x < SIZE && y < SIZE && mask[y * SIZE + x];
    const sx = s % SIZE, sy = (s / SIZE) | 0, pts = [[sx, sy]];
    let x = sx, y = sy, dir = 7, guard = 0;
    while (guard++ < 4 * SIZE * SIZE) {
      let found = false;
      for (let k = 0; k < 8; k++) {
        const d = (dir + 6 + k) % 8, nx = x + D[d][0], ny = y + D[d][1];
        if (at(nx, ny)) { x = nx; y = ny; dir = d; found = true; break; }
      }
      if (!found) break;
      if (x === sx && y === sy) break;
      pts.push([x, y]);
    }
    return pts;
  }
  function polyArea(p) { let a = 0; for (let i = 0; i < p.length; i++) { const q = p[(i + 1) % p.length]; a += p[i][0] * q[1] - q[0] * p[i][1]; } return Math.abs(a) / 2; }
  function rdp(pts, eps) {
    if (pts.length < 3) return pts; const keep = new Uint8Array(pts.length); keep[0] = keep[pts.length - 1] = 1; const st = [[0, pts.length - 1]];
    while (st.length) { const [i, j] = st.pop(); const [ax, ay] = pts[i], [bx, by] = pts[j]; const L = Math.hypot(bx - ax, by - ay); let md = -1, mk = -1;
      for (let k = i + 1; k < j; k++) { const d = L < 1e-6 ? Math.hypot(pts[k][0] - ax, pts[k][1] - ay) : Math.abs((bx - ax) * (ay - pts[k][1]) - (ax - pts[k][0]) * (by - ay)) / L; if (d > md) { md = d; mk = k; } }
      if (md > eps) { keep[mk] = 1; st.push([i, mk], [mk, j]); } }
    return pts.filter((_, k) => keep[k]);
  }
  // ellisse dai momenti della maschera, in coordinate originali (sx, sy)
  function ellipseFromMask(mask, sx, sy) {
    let n = 0, mx = 0, my = 0;
    for (let i = 0; i < mask.length; i++) if (mask[i]) { const y = (i / SIZE) | 0, x = i - y * SIZE; mx += x * sx; my += y * sy; n++; }
    if (n < 5) return null; mx /= n; my /= n; let a = 0, b = 0, c = 0;
    for (let i = 0; i < mask.length; i++) if (mask[i]) { const y = (i / SIZE) | 0, x = i - y * SIZE, dx = x * sx - mx, dy = y * sy - my; a += dx * dx; b += dx * dy; c += dy * dy; }
    a /= n; b /= n; c /= n; const tr = (a + c) / 2, df = Math.sqrt(((a - c) / 2) ** 2 + b * b), l1 = tr + df, l2 = Math.max(tr - df, 0);
    const ang = 0.5 * Math.atan2(2 * b, a - c);
    return { cx: mx, cy: my, major: 4 * Math.sqrt(l1), minor: 4 * Math.sqrt(l2), ang };
  }
  // i due estremi dell'arco: k-means pesato a 2 gruppi sui pixel con prob > thr
  function endpoints(p2, sx, sy, thr) {
    thr = thr || 0.25; const P = [], W = [];
    for (let i = 0; i < p2.length; i++) if (p2[i] > thr) { const y = (i / SIZE) | 0; P.push([i - y * SIZE, y]); W.push(p2[i]); }
    if (P.length < 4) return null;
    let i0 = 0; for (let i = 1; i < W.length; i++) if (W[i] > W[i0]) i0 = i;
    let i1 = 0, best = -1; for (let i = 0; i < P.length; i++) { const d = ((P[i][0] - P[i0][0]) ** 2 + (P[i][1] - P[i0][1]) ** 2) * W[i]; if (d > best) { best = d; i1 = i; } }
    let c = [P[i0].slice(), P[i1].slice()];
    for (let it = 0; it < 20; it++) {
      const s = [[0, 0, 0], [0, 0, 0]];
      for (let i = 0; i < P.length; i++) { const d0 = (P[i][0] - c[0][0]) ** 2 + (P[i][1] - c[0][1]) ** 2, d1 = (P[i][0] - c[1][0]) ** 2 + (P[i][1] - c[1][1]) ** 2, k = d0 <= d1 ? 0 : 1; s[k][0] += P[i][0] * W[i]; s[k][1] += P[i][1] * W[i]; s[k][2] += W[i]; }
      if (!s[0][2] || !s[1][2]) return null;
      c = [[s[0][0] / s[0][2], s[0][1] / s[0][2]], [s[1][0] / s[1][2], s[1][1] / s[1][2]]];
    }
    if (Math.hypot(c[0][0] - c[1][0], c[0][1] - c[1][1]) < 3 * R_PUNTO) return null;
    return c.map(q => [q[0] * sx, q[1] * sy]);
  }
  // misura completa; w,h = dimensioni dell'immagine originale
  function measure(p, w, h) {
    const n = SIZE * SIZE, sx = w / SIZE, sy = h / SIZE, res = { ok: false, motivo: '' };
    const m0 = new Uint8Array(n); for (let i = 0; i < n; i++) m0[i] = p[i] > 0.5 ? 1 : 0;
    const C0 = components(m0); if (!C0.n) { res.motivo = 'nessun colletto'; return res; }
    let kb = 1; for (let k = 2; k <= C0.n; k++) if (C0.sizes[k] > C0.sizes[kb]) kb = k;
    const cm = new Uint8Array(n); for (let i = 0; i < n; i++) cm[i] = C0.lab[i] === kb ? 1 : 0;
    const ell = ellipseFromMask(cm, sx, sy); if (!ell) { res.motivo = 'colletto troppo piccolo'; return res; }
    const m1 = new Uint8Array(n); for (let i = 0; i < n; i++) m1[i] = (p[n + i] > 0.5 || cm[i]) ? 1 : 0;
    const C1 = components(m1), ov = new Float64Array(C1.n + 1);
    for (let i = 0; i < n; i++) if (cm[i] && C1.lab[i]) ov[C1.lab[i]]++;
    let ke = 1; for (let k = 2; k <= C1.n; k++) if (ov[k] > ov[ke]) ke = k;
    let comp = new Uint8Array(n); for (let i = 0; i < n; i++) comp[i] = C1.lab[i] === ke ? 1 : 0;
    comp = morph(morph(comp, 2, true), 2, false);                       // chiusura 5x5
    const CC = components(comp); let kk = 1; for (let k = 2; k <= CC.n; k++) if (CC.sizes[k] > CC.sizes[kk]) kk = k;
    for (let i = 0; i < n; i++) comp[i] = CC.lab[i] === kk ? 1 : 0;
    const cont = traceContour(comp).map(q => [q[0] * sx, q[1] * sy]);
    const egjPx = polyArea(cont);
    const ep = endpoints(p.subarray(2 * n, 3 * n), sx, sy);
    if (!ep) { res.motivo = 'bordi dell\'endoscopio non trovati'; return res; }
    const W = Math.hypot(ep[0][0] - ep[1][0], ep[0][1] - ep[1][1]);
    if (!(egjPx > 0 && W > 0)) { res.motivo = 'misura non valida'; return res; }
    const area = egjPx / (Math.PI / 4 * W * W) * SC_MM2, ratio = W / ell.major;
    // confidenza: frazione del colletto dentro l'EGJ e picco del canale estremi
    let inside = 0, tot = 0; for (let i = 0; i < n; i++) if (cm[i]) { tot++; if (comp[i]) inside++; }
    let pk = 0; for (let i = 2 * n; i < 3 * n; i++) if (p[i] > pk) pk = p[i];
    return Object.assign(res, { ok: true, area_mm2: area, W_px: W, We_px: ell.major, dubbia: !(ratio >= 0.7 && ratio <= 1.3),
      egj: rdp(cont, 1.0), estremi: ep, ellisse: ell, picco_estremi: pk, colletto_in_egj: tot ? inside / tot : 0 });
  }
  // arco anteriore (meta' inferiore dell'ellisse tra i due estremi) + ricostruzione posteriore per simmetria, come lo strumento
  function collarPolys(ell, ep) {
    const E = []; for (let k = 0; k < 72; k++) { const t = k / 72 * 2 * Math.PI, ca = Math.cos(ell.ang), sa = Math.sin(ell.ang), u = ell.major / 2 * Math.cos(t), v = ell.minor / 2 * Math.sin(t); E.push([ell.cx + u * ca - v * sa, ell.cy + u * sa + v * ca]); }
    if (!ep) return { endoscopio: E, arco: null };
    const e = ep[0][0] <= ep[1][0] ? [ep[0], ep[1]] : [ep[1], ep[0]], d = [e[1][0] - e[0][0], e[1][1] - e[0][1]], dd = d[0] * d[0] + d[1] * d[1];
    let nr = [-d[1], d[0]]; if (nr[1] < 0) nr = [-nr[0], -nr[1]];
    const mid = [(e[0][0] + e[1][0]) / 2, (e[0][1] + e[1][1]) / 2];
    const half = E.filter(q => ((q[0] - mid[0]) * nr[0] + (q[1] - mid[1]) * nr[1]) > 0).map(q => [q, ((q[0] - e[0][0]) * d[0] + (q[1] - e[0][1]) * d[1]) / dd]).filter(z => z[1] > 0 && z[1] < 1).sort((a, b) => a[1] - b[1]).map(z => z[0]);
    const arco = [e[0], ...half, e[1]], back = arco.slice(1, -1).map(q => [2 * mid[0] - q[0], 2 * mid[1] - q[1]]);
    return { endoscopio: arco.concat(back), arco };
  }
  // "sembra una retroversione con EGJ"? criteri prudenti
  function isEGJ(r) { return r.ok && r.picco_estremi > 0.5 && r.colletto_in_egj > 0.8 && r.area_mm2 > 20 && r.area_mm2 < 6000; }
  // differenza media tra due miniature (grigio), per riconoscere il freeze
  function frameDiff(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += Math.abs(a[i] - b[i]); return s / a.length; }

  const api = { SIZE, toTensor, averageProb, measure, collarPolys, isEGJ, frameDiff, polyArea, rdp };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.EGJ = api;
})(typeof self !== 'undefined' ? self : this);
