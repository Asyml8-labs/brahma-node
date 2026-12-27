// SPDX-License-Identifier: AGPL-3.0-only
/* Brahma globe: an animated, zoomable night-side Earth drawn on a 2D canvas, no dependencies.
 *
 * Used by the node's /network page (brahma/netmap) and by asyml8.com/insights.html (a copy kept
 * identical by scripts/build_geo_data.py's consumers; tests/test_netmap.py checks they match).
 *
 *   const g = BrahmaGlobe(canvas, geo, {onSelect, onHover, theme, kinds});
 *   g.setPoints([{id, lat, lon, kind, size, label, color}])   // lat null: an orbiting "unknown" satellite
 *   g.setArcs([{a, b, kind, width, dashed, label}])
 *   g.pulse(a, b, {color, ms})                                // a light running along a->b
 *   g.flyTo(lat, lon, zoom) ; g.select(id) ; g.setZoom(z) ; g.setTheme(theme, kinds) ; g.destroy()
 *
 * Without a theme it draws a night sky (stars, atmosphere, glowing lights; insights.html). With
 * one it draws flat, the Brahma stylebook way (no gradients, no glow; the node's /network page):
 *   theme = {bg, sphere, edge, grid, landLo, landHi, coast, ring, labelBg, labelFg, labelLine}
 * colours as CSS strings, except landLo, landHi and coast as [r, g, b]. kinds overrides the
 * colour of each point kind ([r, g, b]).
 *
 * geo is geo.json: equal-area land dots as bitmasks (coarse and fine), coastlines and borders as
 * int16 polylines. Orthographic projection; drag to turn, wheel or pinch to zoom, double-click to
 * dive, click a light to select it.
 */
(function (root) {
  "use strict";
  var D2R = Math.PI / 180, TAU = Math.PI * 2;
  var KIND = {
    self: [255, 214, 120], lan: [92, 220, 160], wan: [96, 170, 255], www: [214, 128, 255],
    unknown: [170, 176, 190], visitor: [255, 190, 90], install: [92, 220, 160], mothership: [255, 120, 110]
  };

  function b64(s) { var bin = atob(s), a = new Uint8Array(bin.length); for (var i = 0; i < bin.length; i++) a[i] = bin.charCodeAt(i); return a; }

  function dots(level) {
    var bits = b64(level.bits), n = 0, i, lat = level.lat0, k = 0, out = [];
    for (var r = 0; r < level.rows.length; r++, lat += level.step) {
      var cols = level.rows[r], cl = Math.cos(lat * D2R), sl = Math.sin(lat * D2R);
      for (var c = 0; c < cols; c++, k++) {
        if (bits[k >> 3] & (1 << (k & 7))) {
          var lon = (-180 + (c + 0.5) * 360 / cols) * D2R;
          out.push(cl * Math.cos(lon), cl * Math.sin(lon), sl); n++;
        }
      }
    }
    return new Float32Array(out);
  }

  function lines(pack) {
    var raw = b64(pack.data), v = new Int16Array(raw.buffer, raw.byteOffset, raw.byteLength >> 1), out = [], cur = [];
    for (var i = 0; i < v.length; i += 2) {
      if (v[i] === pack["break"]) { if (cur.length) out.push(new Float32Array(cur)); cur = []; continue; }
      var lon = v[i] / pack.scale * D2R, lat = v[i + 1] / pack.scale * D2R, cl = Math.cos(lat);
      cur.push(cl * Math.cos(lon), cl * Math.sin(lon), Math.sin(lat));
    }
    if (cur.length) out.push(new Float32Array(cur));
    return out;
  }

  function vec(lat, lon) { var cl = Math.cos(lat * D2R); return [cl * Math.cos(lon * D2R), cl * Math.sin(lon * D2R), Math.sin(lat * D2R)]; }
  function rgba(c, a) { return "rgba(" + c[0] + "," + c[1] + "," + c[2] + "," + a.toFixed(3) + ")"; }
  function ease(t) { return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2; }
  function clamp(x, a, b) { return x < a ? a : x > b ? b : x; }

  function sunVector(date) {
    // subsolar point: declination and hour angle (NOAA approximation; a few tenths of a degree)
    var d = (date - Date.UTC(2000, 0, 1, 12)) / 864e5, g = (357.529 + 0.98560028 * d) * D2R;
    var q = 280.459 + 0.98564736 * d, L = (q + 1.915 * Math.sin(g) + 0.02 * Math.sin(2 * g)) * D2R;
    var e = (23.439 - 3.6e-7 * d) * D2R, dec = Math.asin(Math.sin(e) * Math.sin(L));
    var ra = Math.atan2(Math.cos(e) * Math.sin(L), Math.cos(L)) / D2R;
    var gmst = (18.697374558 + 24.06570982441908 * d) % 24 * 15;
    var lon = ((ra - gmst + 540) % 360) - 180;
    return vec(dec / D2R, lon);
  }

  function BrahmaGlobe(canvas, geo, opts) {
    opts = opts || {};
    var ctx = canvas.getContext("2d");
    var K = Object.assign({}, KIND, opts.kinds || {}), TH = opts.theme || null;
    var coarse = dots(geo.land.coarse), fine = dots(geo.land.fine);
    var coast = lines(geo.coast), border = lines(geo.borders);
    var stars = [];
    for (var s = 0; s < 260; s++) stars.push([Math.random(), Math.random(), Math.random() * 1.2 + 0.2, Math.random()]);

    var view = { lat: 22, lon: -40, zoom: 1, w: 0, h: 0, dpr: 1, R: 1, offsetX: 0, offsetY: 0 };
    var spin = { lon: 0, lat: 0 }, drag = null, idleSince = performance.now(), fly = null;
    var points = [], byId = {}, arcs = [], pulses = [], selected = null, hover = null, raf = 0, dead = false;
    var sun = sunVector(Date.now()), sunAt = Date.now(), M = null;
    var o = { autoRotate: opts.autoRotate !== false, night: opts.night !== false, labels: true };

    function resize() {
      var r = canvas.getBoundingClientRect(), dpr = Math.min(window.devicePixelRatio || 1, 2);
      view.w = r.width; view.h = r.height; view.dpr = dpr;
      canvas.width = Math.round(r.width * dpr); canvas.height = Math.round(r.height * dpr);
    }

    function matrix() {
      var l0 = view.lon * D2R, p0 = view.lat * D2R, sl = Math.sin(l0), cl = Math.cos(l0), sp = Math.sin(p0), cp = Math.cos(p0);
      return [-sl, cl, 0, -sp * cl, -sp * sl, cp, cp * cl, cp * sl, sp];
    }
    function CX() { return view.w / 2 + view.offsetX; }
    function CY() { return view.h / 2 + view.offsetY; }
    function rot(x, y, z, out) {
      out[0] = M[0] * x + M[1] * y; out[1] = M[3] * x + M[4] * y + M[5] * z; out[2] = M[6] * x + M[7] * y + M[8] * z; return out;
    }
    var T = [0, 0, 0];
    function project(v, r) {           // screen x, y, depth z (z<0 is the far side)
      rot(v[0] * r, v[1] * r, v[2] * r, T);
      return [CX() + T[0] * view.R, CY() - T[1] * view.R, T[2], T[0], T[1]];
    }
    function hidden(p) { return p[2] < 0 && p[3] * p[3] + p[4] * p[4] < 1; }

    function unproject(x, y) {          // screen -> lat/lon, or null off the globe
      var nx = (x - CX()) / view.R, ny = -(y - CY()) / view.R, q = nx * nx + ny * ny;
      if (q > 1) return null;
      var nz = Math.sqrt(1 - q);
      var X = M[0] * nx + M[3] * ny + M[6] * nz, Y = M[1] * nx + M[4] * ny + M[7] * nz, Z = M[5] * ny + M[8] * nz;
      return { lat: Math.asin(clamp(Z, -1, 1)) / D2R, lon: Math.atan2(Y, X) / D2R };
    }

    // -- data -----------------------------------------------------------------------------
    function setPoints(list) {
      var next = {};
      var groups = {};
      list.forEach(function (p) {
        var old = byId[p.id] || {};
        var q = Object.assign({ born: old.born || performance.now(), flash: old.flash || 0 }, p);
        q.v = p.lat == null ? null : vec(p.lat, p.lon);
        next[p.id] = q;
        if (q.v) { var key = p.lat.toFixed(2) + "," + p.lon.toFixed(2); (groups[key] = groups[key] || []).push(q); }
      });
      // nodes at one place (a LAN, a city) fan out around it, a fixed number of pixels apart
      Object.keys(groups).forEach(function (k) {
        var g = groups[k];
        g.sort(function (a, b) { return (a.kind === "self" ? -1 : 0) - (b.kind === "self" ? -1 : 0) || String(a.id).localeCompare(String(b.id)); });
        var center = g[0].kind === "self" ? g[0] : null, ring = g.filter(function (q) { return q !== center; });
        g.forEach(function (q) { q.ring = -1; q.ringN = 0; });
        if (g.length > 1) ring.forEach(function (q, i) { q.ring = i; q.ringN = ring.length; });
      });
      var unk = list.filter(function (p) { return p.lat == null; });
      unk.forEach(function (p, i) { next[p.id].orbit = i / Math.max(1, unk.length); });
      points = Object.keys(next).map(function (k) { return next[k]; });
      byId = next;
      if (selected && !byId[selected]) selected = null;
    }
    function setArcs(list) { arcs = list.slice(); }

    // the drawn position of a point this frame: 3D unit-ish vector (radius r)
    function where(p, now) {
      if (!p.v) {                         // unknown place: a satellite on a slow polar-ish orbit
        var a = p.orbit * TAU + now / 24000, tilt = 0.5;
        var x = Math.cos(a), y = Math.sin(a) * Math.cos(tilt), z = Math.sin(a) * Math.sin(tilt);
        var ra = (view.lon + 90) * D2R;   // keep the ring facing the viewer
        return { v: [x * Math.cos(ra) - y * Math.sin(ra), x * Math.sin(ra) + y * Math.cos(ra), z], r: 1.32 };
      }
      if (p.ring < 0) return { v: p.v, r: 1.002 };
      // fan out: rings of 8 around the place, a fixed number of screen pixels out
      var band = Math.floor(p.ring / 8), px = (16 + 14 * band) * clamp(view.zoom * 0.7, 1, 10), n = Math.min(8, p.ringN - band * 8);
      var ang = (p.ring % 8) / Math.max(1, n) * TAU + 0.4 + band * 0.39;
      var e = [-p.v[1], p.v[0], 0], el = Math.hypot(e[0], e[1]) || 1; e = [e[0] / el, e[1] / el, 0];
      var nn = [p.v[1] * e[2] - p.v[2] * e[1], p.v[2] * e[0] - p.v[0] * e[2], p.v[0] * e[1] - p.v[1] * e[0]];
      var d = px / view.R, c = Math.cos(ang) * d, s2 = Math.sin(ang) * d;
      var w = [p.v[0] + e[0] * c + nn[0] * s2, p.v[1] + e[1] * c + nn[1] * s2, p.v[2] + e[2] * c + nn[2] * s2];
      var wl = Math.hypot(w[0], w[1], w[2]);
      return { v: [w[0] / wl, w[1] / wl, w[2] / wl], r: 1.002 };
    }

    function arcPath(A, B, n) {          // great circle from A to B, lifted towards the middle
      var ar = A.r, br = B.r, a = A.v, b = B.v;
      var dot = clamp(a[0] * b[0] + a[1] * b[1] + a[2] * b[2], -1, 1), om = Math.acos(dot), so = Math.sin(om);
      var lift = Math.min(0.3, 0.03 + om * 0.11), pts = [];
      for (var i = 0; i <= n; i++) {
        var t = i / n, k1, k2;
        if (so < 1e-6) { k1 = 1 - t; k2 = t; } else { k1 = Math.sin((1 - t) * om) / so; k2 = Math.sin(t * om) / so; }
        var r = ar + (br - ar) * t + lift * Math.sin(Math.PI * t) * (om > 0.002 ? 1 : 0);
        var v = [a[0] * k1 + b[0] * k2, a[1] * k1 + b[1] * k2, a[2] * k1 + b[2] * k2], l = Math.hypot(v[0], v[1], v[2]) || 1;
        pts.push(project([v[0] / l, v[1] / l, v[2] / l], r));
      }
      return pts;
    }

    // -- drawing ----------------------------------------------------------------------------
    function drawDots(buf, size, now, alphaBase) {
      var w = view.w, h = view.h, R = view.R, cx = CX(), cy = CY(), sx = sun[0], sy = sun[1], sz = sun[2];
      var m0 = M[0], m1 = M[1], m3 = M[3], m4 = M[4], m5 = M[5], m6 = M[6], m7 = M[7], m8 = M[8];
      var BUCK = 7, paths = [];
      for (var b = 0; b < BUCK; b++) paths.push(new Path2D());
      var half = size / 2, any = false;
      for (var i = 0; i < buf.length; i += 3) {
        var x = buf[i], y = buf[i + 1], z = buf[i + 2];
        var Z = m6 * x + m7 * y + m8 * z;
        if (Z <= 0.02) continue;
        var X = cx + (m0 * x + m1 * y) * R, Y = cy - (m3 * x + m4 * y + m5 * z) * R;
        if (X < -4 || Y < -4 || X > w + 4 || Y > h + 4) continue;
        var lit = 1;
        if (o.night) { var d = x * sx + y * sy + z * sz; lit = d > 0.1 ? 1 : d < -0.1 ? 0.38 : 0.38 + (d + 0.1) / 0.2 * 0.62; }
        var bkt = Math.min(BUCK - 1, Math.floor(lit * Math.sqrt(Z) * BUCK));
        paths[bkt].rect(X - half, Y - half, size, size); any = true;
      }
      if (!any) return;
      for (b = 0; b < BUCK; b++) {
        var t = (b + 1) / BUCK;
        if (TH) {
          var lo = TH.landLo, hi = TH.landHi;
          ctx.fillStyle = rgba([Math.round(lo[0] + (hi[0] - lo[0]) * t), Math.round(lo[1] + (hi[1] - lo[1]) * t), Math.round(lo[2] + (hi[2] - lo[2]) * t)], alphaBase * (0.45 + 0.55 * t));
          ctx.fill(paths[b]); continue;
        }
        ctx.fillStyle = "rgba(" + Math.round(70 + 110 * t) + "," + Math.round(120 + 100 * t) + "," + Math.round(150 + 90 * t) + "," + (alphaBase * (0.25 + 0.75 * t)).toFixed(3) + ")";
        ctx.fill(paths[b]);
      }
    }

    function drawLines(list, color, width) {
      var w = view.w, h = view.h, R = view.R, cx = CX(), cy = CY(), path = new Path2D();
      for (var j = 0; j < list.length; j++) {
        var L = list[j], pen = false;
        for (var i = 0; i < L.length; i += 3) {
          rot(L[i], L[i + 1], L[i + 2], T);
          if (T[2] <= 0) { pen = false; continue; }
          var X = cx + T[0] * R, Y = cy - T[1] * R;
          if (pen) path.lineTo(X, Y); else path.moveTo(X, Y);
          pen = true;
        }
      }
      ctx.strokeStyle = color; ctx.lineWidth = width; ctx.stroke(path);
    }

    function graticule() {
      var w = view.w, h = view.h, R = view.R, path = new Path2D(), lat, lon, pen;
      function seg(la, lo) {
        rot(Math.cos(la * D2R) * Math.cos(lo * D2R), Math.cos(la * D2R) * Math.sin(lo * D2R), Math.sin(la * D2R), T);
        if (T[2] <= 0) { pen = false; return; }
        var X = CX() + T[0] * R, Y = CY() - T[1] * R;
        if (pen) path.lineTo(X, Y); else path.moveTo(X, Y); pen = true;
      }
      for (lon = -180; lon < 180; lon += 30) { pen = false; for (lat = -88; lat <= 88; lat += 4) seg(lat, lon); }
      for (lat = -60; lat <= 60; lat += 30) { pen = false; for (lon = -180; lon <= 180; lon += 4) seg(lat, lon); }
      ctx.strokeStyle = TH ? TH.grid : "rgba(120,170,255,0.07)"; ctx.lineWidth = 1; ctx.stroke(path);
    }

    function glow(x, y, r, c, a) {
      if (!isFinite(x + y + r + a) || r <= 0) return;   // one bad value must not abort the whole frame
      if (TH) {                         // flat: a soft disc and a solid core, no gradient
        ctx.fillStyle = rgba(c, a * 0.2); ctx.beginPath(); ctx.arc(x, y, r * 0.55, 0, TAU); ctx.fill();
        ctx.fillStyle = rgba(c, Math.min(1, a + 0.2)); ctx.beginPath(); ctx.arc(x, y, Math.max(1.6, r * 0.27), 0, TAU); ctx.fill();
        return;
      }
      var g = ctx.createRadialGradient(x, y, 0, x, y, r);
      g.addColorStop(0, rgba([255, 255, 255], a)); g.addColorStop(0.18, rgba(c, a * 0.95));
      g.addColorStop(0.45, rgba(c, a * 0.28)); g.addColorStop(1, rgba(c, 0));
      ctx.fillStyle = g; ctx.beginPath(); ctx.arc(x, y, r, 0, TAU); ctx.fill();
    }

    function frame(now) {
      if (dead) return;
      raf = requestAnimationFrame(frame);
      if (Date.now() - sunAt > 60000) { sun = sunVector(Date.now()); sunAt = Date.now(); }
      // motion: fly-to, inertia, idle auto-rotate
      if (fly) {
        var t = clamp((now - fly.t0) / fly.ms, 0, 1), e = ease(t);
        var dl = ((fly.to.lon - fly.from.lon + 540) % 360) - 180;
        view.lon = fly.from.lon + dl * e; view.lat = fly.from.lat + (fly.to.lat - fly.from.lat) * e;
        view.zoom = Math.exp(Math.log(fly.from.zoom) + (Math.log(fly.to.zoom) - Math.log(fly.from.zoom)) * e);
        if (t >= 1) fly = null;
      } else if (!drag) {
        view.lon += spin.lon; view.lat = clamp(view.lat + spin.lat, -85, 85);
        spin.lon *= 0.94; spin.lat *= 0.94;
        if (o.autoRotate && now - idleSince > 4000 && !selected && view.zoom < 1.6) view.lon += 0.025 / Math.sqrt(view.zoom);
      }
      view.lon = ((view.lon + 540) % 360) - 180;
      var dpr = view.dpr, w = view.w, h = view.h;
      view.R = Math.min(w - 2 * Math.abs(view.offsetX), h) * 0.42 * view.zoom;
      M = matrix();
      if (!(view.R > 1)) { frame.hits = []; return; }   // hidden or not laid out yet: nothing to draw
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.globalCompositeOperation = "source-over";
      var cx = CX(), cy = CY(), R = view.R, z = view.zoom;
      if (TH) {                          // flat: page colour, a plain sphere, land, lines
        ctx.fillStyle = TH.bg; ctx.fillRect(0, 0, w, h);
        ctx.fillStyle = TH.sphere; ctx.beginPath(); ctx.arc(cx, cy, R, 0, TAU); ctx.fill();
        graticule();
        if (z < 2.6) drawDots(coarse, clamp(1.3 * Math.sqrt(z) + 0.4, 1.2, 3.2), now, 0.95);
        else drawDots(fine, clamp(0.55 * z / 2.6 + 0.6, 1.1, 2.6), now, 0.9);
        if (z > 1.5) drawLines(coast, rgba(TH.coast, clamp((z - 1.5) * 0.25, 0, 0.5)), 1);
        if (z > 2.2) drawLines(border, rgba(TH.coast, clamp((z - 2.2) * 0.12, 0, 0.3)), 0.8);
        ctx.strokeStyle = TH.edge; ctx.lineWidth = 1; ctx.beginPath(); ctx.arc(cx, cy, R, 0, TAU); ctx.stroke();
      } else {
      // space
      var bg = ctx.createRadialGradient(w * 0.5, h * 0.45, 0, w * 0.5, h * 0.5, Math.max(w, h) * 0.8);
      bg.addColorStop(0, "#0b1426"); bg.addColorStop(1, "#03060d");
      ctx.fillStyle = bg; ctx.fillRect(0, 0, w, h);
      var par = view.lon / 360;
      for (var i = 0; i < stars.length; i++) {
        var st = stars[i], sx = ((st[0] - par * 0.3) % 1 + 1) % 1 * w, sy = st[1] * h;
        ctx.fillStyle = "rgba(220,230,255," + (0.25 + 0.5 * Math.abs(Math.sin(now / 1800 + st[3] * 9))) * st[2] / 1.4 + ")";
        ctx.fillRect(sx, sy, st[2], st[2]);
      }
      // atmosphere
      var at = ctx.createRadialGradient(cx, cy, R * 0.92, cx, cy, R * 1.22);
      at.addColorStop(0, "rgba(80,150,255,0.30)"); at.addColorStop(0.35, "rgba(60,120,255,0.10)"); at.addColorStop(1, "rgba(40,90,255,0)");
      ctx.fillStyle = at; ctx.beginPath(); ctx.arc(cx, cy, R * 1.22, 0, TAU); ctx.fill();
      // ocean
      var oc = ctx.createRadialGradient(cx - R * 0.35, cy - R * 0.4, R * 0.05, cx, cy, R);
      oc.addColorStop(0, "#14305a"); oc.addColorStop(0.7, "#0a1a36"); oc.addColorStop(1, "#060f22");
      ctx.fillStyle = oc; ctx.beginPath(); ctx.arc(cx, cy, R, 0, TAU); ctx.fill();
      graticule();
      // land
      if (z < 2.6) drawDots(coarse, clamp(1.3 * Math.sqrt(z) + 0.4, 1.2, 3.2), now, 0.95);
      else drawDots(fine, clamp(0.55 * z / 2.6 + 0.6, 1.1, 2.6), now, 0.9);
      if (z > 1.5) drawLines(coast, "rgba(150,200,255," + clamp((z - 1.5) * 0.25, 0, 0.5).toFixed(3) + ")", 1);
      if (z > 2.2) drawLines(border, "rgba(150,200,255," + clamp((z - 2.2) * 0.12, 0, 0.3).toFixed(3) + ")", 0.8);
      // night shadow and rim light
      if (o.night) {
        var sp = rot(sun[0], sun[1], sun[2], [0, 0, 0]);
        var gx = cx - sp[0] * R * 0.9, gy = cy + sp[1] * R * 0.9;
        var sh = ctx.createRadialGradient(gx, gy, 0, gx, gy, R * 1.6);
        sh.addColorStop(0, "rgba(0,4,14,0.42)"); sh.addColorStop(0.55, "rgba(0,4,14,0.18)"); sh.addColorStop(1, "rgba(0,4,14,0)");
        ctx.save(); ctx.beginPath(); ctx.arc(cx, cy, R, 0, TAU); ctx.clip(); ctx.fillStyle = sh; ctx.fillRect(0, 0, w, h); ctx.restore();
      }
      var rim = ctx.createRadialGradient(cx, cy, R * 0.86, cx, cy, R);
      rim.addColorStop(0, "rgba(120,180,255,0)"); rim.addColorStop(1, "rgba(120,180,255,0.22)");
      ctx.fillStyle = rim; ctx.beginPath(); ctx.arc(cx, cy, R, 0, TAU); ctx.fill();
      }

      // nodes' positions this frame
      var pos = {};
      points.forEach(function (p) { var q = where(p, now); var s = project(q.v, q.r); pos[p.id] = { p: p, q: q, s: s, hid: hidden(s) }; });

      // arcs
      ctx.globalCompositeOperation = TH ? "source-over" : "lighter";
      var arcLabels = [];
      arcs.forEach(function (a) {
        var A = pos[a.a], B = pos[a.b];
        if (!A || !B) return;
        var c = a.color || K[a.kind] || K.unknown, pts = arcPath(A.q, B.q, 48), heat = clamp(a.heat || 0, 0, 1);
        a._pts = pts;
        var sel = selected && (a.a === selected || a.b === selected);
        ctx.lineWidth = (a.width || 1.2) * (sel ? 1.8 : 1) * (1 + 2.2 * heat);
        ctx.setLineDash(a.dashed ? [3, 5] : []);
        ctx.beginPath();
        var pen = false;
        for (var k = 0; k < pts.length; k++) {
          if (hidden(pts[k])) { pen = false; continue; }
          if (pen) ctx.lineTo(pts[k][0], pts[k][1]); else ctx.moveTo(pts[k][0], pts[k][1]);
          pen = true;
        }
        ctx.strokeStyle = rgba(c, a.dashed ? 0.28 : Math.min(0.95, (sel ? 0.85 : a.faint ? 0.18 : 0.5) + 0.45 * heat)); ctx.stroke();
        ctx.setLineDash([]);
        // travelling glints: one when idle, more and faster the busier the link
        if (!a.dashed && a.live !== false) {
          var nG = 1 + Math.round(heat * 3), period = (2600 + (a.ms || 40) * 12) / (1 + 3 * heat), ph = a._ph || (a._ph = Math.random());
          for (var gi = 0; gi < nG; gi++) {
            var tt = ((now / period) + ph + gi / nG) % 1, pp = pts[Math.floor(tt * (pts.length - 1))];
            if (pp && !hidden(pp)) glow(pp[0], pp[1], 4 + 4 * heat, c, 0.4 + 0.5 * heat);
          }
        }
        var mid = pts[pts.length >> 1];
        if (a.label && mid && !hidden(mid) && (heat > 0.05 || sel)) arcLabels.push({ x: mid[0], y: mid[1], text: a.label, c: c, heat: heat });
      });
      // pulses: a light that runs from a to b
      pulses = pulses.filter(function (u) {
        var A = pos[u.a], B = pos[u.b];
        if (!A || !B) return false;
        var t = (now - u.t0) / u.ms;
        if (t < 0) return true;
        if (t >= 1) { if (byId[u.b]) byId[u.b].flash = now; return false; }
        var pts = arcPath(A.q, B.q, 40), f = t * (pts.length - 1), k = Math.floor(f), p0 = pts[k], p1 = pts[Math.min(k + 1, pts.length - 1)], fr = f - k;
        var x = p0[0] + (p1[0] - p0[0]) * fr, y = p0[1] + (p1[1] - p0[1]) * fr;
        if (!hidden(p0)) { glow(x, y, u.size || 10, u.color, 0.95); }
        return true;
      });

      // nodes
      var hits = [];
      points.forEach(function (p) {
        var P = pos[p.id], s = P.s, c = p.color || K[p.kind] || K.unknown;
        var far = P.hid ? 0.12 : 1, size = (p.size || (p.kind === "self" ? 9 : 6)) * (0.9 + 0.12 * Math.sqrt(view.zoom)) * (p.v ? 1 : 1.25);
        var fl = p.flash ? clamp(1 - (now - p.flash) / 700, 0, 1) : 0;
        var breathe = 0.85 + 0.15 * Math.sin(now / 600 + (p.id.length * 1.7));
        var born = clamp((now - p.born) / 900, 0, 1);
        glow(s[0], s[1], size * (2.8 + fl * 2) * breathe * born, c, (0.75 + fl * 0.25) * far * born);
        if (p.kind === "self" && !P.hid) {          // ripple
          var rr = ((now / 2200) % 1);
          ctx.strokeStyle = rgba(c, (1 - rr) * 0.5); ctx.lineWidth = 1.2;
          ctx.beginPath(); ctx.arc(s[0], s[1], size * (1 + rr * 5), 0, TAU); ctx.stroke();
        }
        if (!P.hid) hits.push({ id: p.id, x: s[0], y: s[1], r: Math.max(10, size * 1.6) });
      });
      ctx.globalCompositeOperation = "source-over";
      // selection ring and labels (greedy: a label is skipped where it would cover another)
      var boxes = [];
      var order = points.slice().sort(function (a, b) {
        function rank(p) { return p.id === selected ? 0 : p.id === hover ? 1 : p.kind === "self" ? 2 : 3; }
        return rank(a) - rank(b);
      });
      order.forEach(function (p) {
        var P = pos[p.id];
        if (P.hid) return;
        var s = P.s, isSel = p.id === selected, isHov = p.id === hover;
        if (isSel) {
          ctx.strokeStyle = TH ? TH.ring : "rgba(255,255,255,0.9)"; ctx.lineWidth = 1.5;
          ctx.beginPath(); ctx.arc(s[0], s[1], 14 + 2 * Math.sin(now / 250), 0, TAU); ctx.stroke();
        }
        var show = o.labels && p.label && (isSel || isHov || p.kind === "self" || view.zoom > 2.5 || points.length <= 6);
        if (show) {
          ctx.font = (isSel ? "600 " : "") + "12px ui-sans-serif,-apple-system,system-ui,sans-serif";
          var tw = ctx.measureText(p.label).width, lx = s[0] + 12, ly = s[1] - 10;
          var box = [lx - 4, ly - 12, lx + tw + 4, ly + 5];
          if (!isSel && !isHov && boxes.some(function (q) { return box[0] < q[2] && box[2] > q[0] && box[1] < q[3] && box[3] > q[1]; })) return;
          boxes.push(box);
          ctx.fillStyle = TH ? TH.labelBg : "rgba(4,10,22,0.72)"; ctx.fillRect(lx - 4, ly - 12, tw + 8, 17);
          if (TH) { ctx.strokeStyle = TH.labelLine; ctx.lineWidth = 1; ctx.strokeRect(lx - 3.5, ly - 11.5, tw + 7, 16); }
          ctx.fillStyle = TH ? TH.labelFg : isSel ? "#fff" : "rgba(230,238,255,0.92)"; ctx.fillText(p.label, lx, ly);
        }
      });
      // labels on busy links (calls per second, latency), the busiest first, never overlapping
      arcLabels.sort(function (p, q) { return q.heat - p.heat; });
      ctx.font = "600 11px ui-sans-serif,-apple-system,system-ui,sans-serif";
      arcLabels.forEach(function (L) {
        var tw = ctx.measureText(L.text).width, bx = [L.x - tw / 2 - 5, L.y - 9, L.x + tw / 2 + 5, L.y + 7];
        if (boxes.some(function (q) { return bx[0] < q[2] && bx[2] > q[0] && bx[1] < q[3] && bx[3] > q[1]; })) return;
        boxes.push(bx);
        ctx.fillStyle = TH ? TH.labelBg : "rgba(4,10,22,0.78)"; ctx.fillRect(bx[0], bx[1], bx[2] - bx[0], bx[3] - bx[1]);
        ctx.strokeStyle = rgba(L.c, 0.6); ctx.lineWidth = 1; ctx.strokeRect(bx[0] + 0.5, bx[1] + 0.5, bx[2] - bx[0] - 1, bx[3] - bx[1] - 1);
        ctx.fillStyle = TH ? TH.labelFg : "#f2f6ff"; ctx.fillText(L.text, L.x - tw / 2, L.y + 3);
      });
      frame.hits = hits;
    }

    // -- interaction ------------------------------------------------------------------------
    function pick(x, y) {
      var best = null, bd = 1e9;
      (frame.hits || []).forEach(function (h) { var d = Math.hypot(h.x - x, h.y - y); if (d < h.r && d < bd) { bd = d; best = h.id; } });
      return best;
    }
    function local(e) { var r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; }
    var ptrs = {}, pinch = null, moved = 0;
    function down(e) {
      canvas.setPointerCapture(e.pointerId); ptrs[e.pointerId] = local(e); fly = null; idleSince = performance.now();
      var ids = Object.keys(ptrs);
      if (ids.length === 2) { var a = ptrs[ids[0]], b = ptrs[ids[1]]; pinch = { d: Math.hypot(a[0] - b[0], a[1] - b[1]), z: view.zoom }; drag = null; }
      else { drag = { x: ptrs[e.pointerId][0], y: ptrs[e.pointerId][1], t: performance.now() }; moved = 0; }
    }
    function move(e) {
      var p = local(e);
      if (!ptrs[e.pointerId]) {
        var h = pick(p[0], p[1]);
        if (h !== hover) { hover = h; canvas.style.cursor = h ? "pointer" : "grab"; if (opts.onHover) opts.onHover(h ? byId[h] : null); }
        return;
      }
      ptrs[e.pointerId] = p; idleSince = performance.now();
      var ids = Object.keys(ptrs);
      if (pinch && ids.length === 2) {
        var a = ptrs[ids[0]], b = ptrs[ids[1]];
        setZoom(pinch.z * Math.hypot(a[0] - b[0], a[1] - b[1]) / pinch.d); return;
      }
      if (!drag) return;
      var dx = p[0] - drag.x, dy = p[1] - drag.y, k = 180 / Math.PI / view.R;
      moved += Math.abs(dx) + Math.abs(dy);
      view.lon -= dx * k; view.lat = clamp(view.lat + dy * k, -85, 85);
      spin.lon = -dx * k * 0.6; spin.lat = dy * k * 0.6;
      drag.x = p[0]; drag.y = p[1]; canvas.style.cursor = "grabbing";
    }
    function up(e) {
      var p = ptrs[e.pointerId]; delete ptrs[e.pointerId];
      if (Object.keys(ptrs).length < 2) pinch = null;
      if (drag && moved < 5 && p) {
        var h = pick(p[0], p[1]);
        select(h, true);
        if (opts.onSelect) opts.onSelect(h ? byId[h] : null);
      }
      drag = null; canvas.style.cursor = "grab";
    }
    function wheel(e) {
      e.preventDefault(); fly = null; idleSince = performance.now();
      setZoom(view.zoom * Math.exp(-e.deltaY * (e.ctrlKey ? 0.01 : 0.0015)));
    }
    function dbl(e) {
      var p = local(e), ll = unproject(p[0], p[1]);
      if (ll) flyTo(ll.lat, ll.lon, view.zoom * 2.2);
    }
    function setZoom(z) { view.zoom = clamp(z, 0.6, 60); }
    function flyTo(lat, lon, zoom, ms) {
      fly = { t0: performance.now(), ms: ms || 1400, from: { lat: view.lat, lon: view.lon, zoom: view.zoom },
              to: { lat: clamp(lat, -80, 80), lon: lon, zoom: clamp(zoom || view.zoom, 0.6, 60) } };
      spin.lon = spin.lat = 0; idleSince = performance.now();
    }
    function select(id, quiet) {
      selected = id && byId[id] ? id : null;
      if (selected && !quiet) { var p = byId[selected]; if (p.v) flyTo(p.lat, p.lon, Math.max(view.zoom, 3)); }
    }
    function pulse(a, b, o2) {
      o2 = o2 || {};
      if (!byId[a] || !byId[b] || pulses.length > 600) return;
      pulses.push({ a: a, b: b, t0: performance.now() + (o2.delay || 0), ms: o2.ms || 900, size: o2.size, color: o2.color || K[byId[b].kind] || K.unknown });
    }

    canvas.style.touchAction = "none"; canvas.style.cursor = "grab";
    canvas.addEventListener("pointerdown", down);
    canvas.addEventListener("pointermove", move);
    canvas.addEventListener("pointerup", up);
    canvas.addEventListener("pointercancel", up);
    canvas.addEventListener("wheel", wheel, { passive: false });
    canvas.addEventListener("dblclick", dbl);
    var ro = new ResizeObserver(resize); ro.observe(canvas); resize();
    raf = requestAnimationFrame(frame);

    return {
      setPoints: setPoints, setArcs: setArcs, pulse: pulse, flyTo: flyTo, select: select, setZoom: setZoom,
      options: o, view: view, kinds: K, unproject: unproject,
      setTheme: function (th, kinds) { TH = th || null; if (kinds) Object.assign(K, kinds); },
      zoomBy: function (f) { flyTo(view.lat, view.lon, view.zoom * f, 500); },
      selected: function () { return selected ? byId[selected] : null; },
      destroy: function () { dead = true; cancelAnimationFrame(raf); ro.disconnect(); }
    };
  }
  root.BrahmaGlobe = BrahmaGlobe;
})(typeof window !== "undefined" ? window : this);
