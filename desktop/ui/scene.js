// SPDX-License-Identifier: AGPL-3.0-only
// The startup screen's background: the egg over a cloud of gold dust, the hero scene of mybrahma.com
// (Asyml8), without the hero text. Needs vendor/three.min.js (three.js r128, MIT).
(function(){
"use strict";
var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
var hero = document.body;   // the site listens on its hero section; here the whole window
function initScene(){
  if (typeof THREE === 'undefined') return;
  var canvas = document.getElementById('scene');
  var renderer;
  try { renderer = new THREE.WebGLRenderer({ canvas: canvas, antialias: true, alpha: true, powerPreference: 'high-performance' }); } catch(e){ return; }
  var mobile = window.innerWidth < 860;
  var DPR = Math.min(window.devicePixelRatio || 1, 2);
  renderer.setPixelRatio(DPR);
  var scene = new THREE.Scene();
  var camera = new THREE.PerspectiveCamera(40, 1, 0.1, 500);
  var EGG = new THREE.Vector3(0, 2.6, 0);
  var calm = reduce ? 0 : 1;

  function texFrom(src, size, cb){
    var im = new Image();
    im.onload = function(){ var c = document.createElement('canvas'); c.width = c.height = size; c.getContext('2d').drawImage(im, 0, 0, size, size); cb(new THREE.CanvasTexture(c)); };
    im.src = src;
  }
  // Soft gaussian light, no visible edge
  function softLight(r, g, b){
    var c = document.createElement('canvas'); c.width = c.height = 256;
    var x = c.getContext('2d'), im = x.createImageData(256, 256);
    for (var j=0;j<256;j++) for (var i=0;i<256;i++){
      var dx = (i - 127.5) / 128, dy = (j - 127.5) / 128, d2 = dx*dx + dy*dy;
      var a = Math.exp(-d2 * 5.5) * (1 - Math.min(1, d2));
      var k = (j*256 + i) * 4; im.data[k] = r; im.data[k+1] = g; im.data[k+2] = b; im.data[k+3] = Math.round(255 * a);
    }
    x.putImageData(im, 0, 0); return new THREE.CanvasTexture(c);
  }
  var candleTex = softLight(255, 214, 150);
  var sparkTex = softLight(255, 244, 220);

  /* Gold dust: a GPU particle cloud in slow orbit around the well */
  var N = mobile ? 16000 : 42000, RAD = 78;
  var aHome = new Float32Array(N*3), aSeed = new Float32Array(N*4), dummy = new Float32Array(N*3);
  for (var i=0;i<N;i++){
    var u = Math.random(), r = 2.5 + RAD * Math.pow(u, 0.9);
    aHome[i*3] = r; aHome[i*3+1] = Math.random() * Math.PI * 2;
    aHome[i*3+2] = (Math.random() - 0.5) * (0.4 + r * 0.035) + (Math.random() < 0.06 ? Math.random() * 5 : 0);
    aSeed[i*4] = 0.45 + Math.pow(Math.random(), 3) * 1.9; aSeed[i*4+1] = Math.random() * 6.2832; aSeed[i*4+2] = 0.4 + Math.random(); aSeed[i*4+3] = Math.random();
  }
  var dg = new THREE.BufferGeometry();
  dg.setAttribute('position', new THREE.BufferAttribute(dummy, 3));
  dg.setAttribute('aHome', new THREE.BufferAttribute(aHome, 3));
  dg.setAttribute('aSeed', new THREE.BufferAttribute(aSeed, 4));
  var RIP = 8, BUR = 6;
  var uni = {
    uTime: { value: 0 }, uCalm: { value: calm }, uEgg: { value: EGG.clone() }, uWell: { value: 3.6 }, uFlicker: { value: 0.6 },
    uRip: { value: [] }, uBurst: { value: [] }, uStir: { value: new THREE.Vector4(0, 0, -99, 0) },
    uSize: { value: (mobile ? 2.3 : 1.9) * DPR }, uEggFlash: { value: 0 }
  };
  for (var q=0;q<RIP;q++) uni.uRip.value.push(new THREE.Vector4(0, 0, -99, 0));
  for (var w=0;w<BUR;w++) uni.uBurst.value.push(new THREE.Vector4(0, 0, -99, 0));
  var vs = [
    'attribute vec3 aHome; attribute vec4 aSeed;',
    'uniform float uTime, uCalm, uWell, uFlicker, uSize, uEggFlash; uniform vec3 uEgg;',
    'uniform vec4 uRip[' + RIP + ']; uniform vec4 uBurst[' + BUR + ']; uniform vec4 uStir;',
    'varying vec3 vCol; varying float vA;',
    'void main(){',
    '  float t = uTime * uCalm;',
    '  float r = aHome.x;',
    '  float om = 0.006 + 0.32 / (r + 7.0);',
    '  float th = aHome.y + t * om;',
    '  vec3 p = vec3(uEgg.x + cos(th) * r * 1.15, 0.0, uEgg.z + sin(th) * r);',
    '  float ph = aSeed.y;',
    '  p.x += 0.9 * sin(p.z * 0.09 + t * 0.05 + ph) + 0.35 * sin(p.z * 0.31 - t * 0.11 + ph * 2.0);',
    '  p.z += 0.9 * cos(p.x * 0.08 - t * 0.045 + ph * 1.3) + 0.35 * cos(p.x * 0.27 + t * 0.09 + ph);',
    '  vec2 d0 = p.xz - uEgg.xz; float r2 = dot(d0, d0);',
    '  float y = -uWell * exp(-r2 / 150.0) + 0.45 * sin(p.x * 0.05 + t * 0.07) * cos(p.z * 0.06 - t * 0.05);',
    '  y += aHome.z + 0.22 * sin(t * 0.25 * aSeed.z + ph) ;',
    '  float bright = 0.32 + 0.35 * exp(-r2 / 900.0);',
    '  for (int k = 0; k < ' + RIP + '; k++){',
    '    vec4 R = uRip[k]; float age = uTime - R.z;',
    '    if (age > 0.0 && age < 8.0){',
    '      float d = distance(p.xz, R.xy); float front = age * 5.5;',
    '      float env = exp(-d * 0.045) * exp(-age * 0.5) * smoothstep(front + 2.5, front - 1.0, d);',
    '      float wv = R.w * sin(d * 0.8 - age * 4.8) * env; y += wv; bright += max(wv, 0.0) * 0.55 + env * R.w * 0.08;',
    '    }',
    '  }',
    '  float sAge = uTime - uStir.z;',
    '  if (sAge > 0.0 && sAge < 4.0){',
    '    vec2 sd = p.xz - uStir.xy; float sdl = length(sd) + 0.001; float push = uStir.w * exp(-sdl * sdl / 18.0) * exp(-sAge * 0.9);',
    '    vec2 dir = sd / sdl; p.xz += (dir * 1.6 + vec2(-dir.y, dir.x) * 1.2) * push; y += push * 0.9; bright += push * 0.35;',
    '  }',
    '  for (int k = 0; k < ' + BUR + '; k++){',
    '    vec4 B = uBurst[k]; float age = uTime - B.z;',
    '    if (age > 0.0 && age < 5.0){ float d = distance(p.xz, B.xy); bright += B.w * exp(-d * d / 16.0) * (exp(-age * 1.1) - exp(-age * 9.0)) * 1.6; }',
    '  }',
    '  bright += (0.35 + 0.65 * uFlicker) * 0.95 * exp(-r2 / 70.0) + uEggFlash * 0.8 * exp(-r2 / 110.0);',
    '  bright *= 0.85 + 0.3 * sin(uTime * (0.6 + aSeed.w * 1.8) + ph * 7.0) * uCalm;',
    '  p.y = y;',
    '  vec4 mv = modelViewMatrix * vec4(p, 1.0);',
    '  float depth = -mv.z;',
    '  gl_PointSize = uSize * aSeed.x * (70.0 / depth) * (1.0 + 0.35 * smoothstep(40.0, 90.0, depth));',
    '  gl_Position = projectionMatrix * mv;',
    '  float fog = 1.0 - smoothstep(55.0, 115.0, depth);',
    '  vec3 gold = vec3(0.85, 0.66, 0.33); vec3 warm = vec3(1.0, 0.9, 0.7);',
    '  vCol = mix(gold, warm, clamp(bright - 0.5, 0.0, 1.0)) * bright;',
    '  vA = fog * (0.55 + 0.45 * smoothstep(0.0, 1.2, aSeed.x));',
    '}'
  ].join('\n');
  var fs = [
    'varying vec3 vCol; varying float vA;',
    'void main(){ vec2 c = gl_PointCoord - 0.5; float d = length(c); float a = smoothstep(0.5, 0.05, d); a = a * sqrt(a); gl_FragColor = vec4(vCol * a * vA, a * vA); }'
  ].join('\n');
  var dust = new THREE.Points(dg, new THREE.ShaderMaterial({ uniforms: uni, vertexShader: vs, fragmentShader: fs, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending }));
  dust.frustumCulled = false;
  scene.add(dust);

  /* Candle light, computed per pixel: no textures, no edges, dithered against banding */
  var glowUni = { uRes: { value: new THREE.Vector2(1, 1) }, uA: { value: new THREE.Vector3() }, uB: { value: new THREE.Vector3() }, uIA: { value: 0.3 }, uIB: { value: 0.25 }, uTint: { value: new THREE.Vector3(1, 0.86, 0.62) }, uT: { value: 0 } };
  var glowMat = new THREE.ShaderMaterial({
    uniforms: glowUni, transparent: true, depthTest: false, depthWrite: false, blending: THREE.AdditiveBlending,
    vertexShader: 'void main(){ gl_Position = vec4(position.xy, 0.0, 1.0); }',
    fragmentShader: [
      'uniform vec2 uRes; uniform vec3 uA, uB, uTint; uniform float uIA, uIB, uT;',
      'float hash(vec2 p){ return fract(sin(dot(p, vec2(12.9898, 78.233)) + uT) * 43758.5453); }',
      'void main(){',
      '  vec2 p = gl_FragCoord.xy;',
      '  vec2 da = (p - uA.xy) / uA.z; float ga = exp(-dot(da, da) * 1.6) * 0.75 + exp(-dot(da, da) * 0.35) * 0.25;',
      '  vec2 db = (p - uB.xy) / vec2(uB.z, uB.z * 0.38); float gb = exp(-dot(db, db) * 1.8) * 0.8 + exp(-dot(db, db) * 0.45) * 0.2;',
      '  vec3 c = uTint * (ga * uIA + gb * uIB);',
      '  c += (hash(p) - 0.5) / 255.0 * 2.0;',
      '  gl_FragColor = vec4(max(c, 0.0), 1.0);',
      '}'
    ].join('\n')
  });
  var glowQuad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), glowMat);
  glowQuad.frustumCulled = false; glowQuad.renderOrder = -10; scene.add(glowQuad);

  /* A gold environment so the metal has something warm to reflect */
  (function(){
    var env = new THREE.Scene();
    var g = new THREE.SphereGeometry(10, 32, 16), cols = [];
    var pos = g.attributes.position;
    for (var i = 0; i < pos.count; i++){
      var y = pos.getY(i) / 10, warm = Math.max(0, -y), top = Math.max(0, y);
      cols.push(0.06 + 0.9 * warm * warm + 0.1 * top, 0.04 + 0.62 * warm * warm + 0.08 * top, 0.02 + 0.28 * warm * warm + 0.07 * top);
    }
    g.setAttribute('color', new THREE.Float32BufferAttribute(cols, 3));
    env.add(new THREE.Mesh(g, new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.BackSide })));
    var soft = new THREE.Mesh(new THREE.PlaneGeometry(6, 3), new THREE.MeshBasicMaterial({ color: 0xfff2d6, side: THREE.DoubleSide }));
    soft.position.set(-5, 6, 4); soft.lookAt(0, 0, 0); env.add(soft);
    var soft2 = soft.clone(); soft2.material = soft.material.clone(); soft2.material.color.set(0x8a6a3c); soft2.position.set(6, 2, -5); soft2.lookAt(0, 0, 0); env.add(soft2);
    try { var pm = new THREE.PMREMGenerator(renderer); scene.environment = pm.fromScene(env, 0.02).texture; } catch(e){}
  })();
  var key = new THREE.DirectionalLight(0xfff0d8, 0.9); key.position.set(-8, 14, 12); scene.add(key);
  var well = new THREE.PointLight(0xffc46e, 2.2, 22, 1.6); scene.add(well);
  var rim = new THREE.PointLight(0xffd9a0, 0.8, 30, 2); scene.add(rim);
  scene.add(new THREE.AmbientLight(0x3a2c1c, 0.6));

  /* The egg in 3D: a gold tube for the shell, extruded petals, a clay bindu */
  var SHELL = mobile ? 5.0 : 6.0, U = SHELL / 100;
  var egg = new THREE.Group(), lotus = new THREE.Group(), body = new THREE.Group();
  egg.add(body); body.add(lotus);
  var gold = new THREE.MeshStandardMaterial({ color: 0xe2bd6a, metalness: 0.92, roughness: 0.26, emissive: 0x4a3410, emissiveIntensity: 0.25, envMapIntensity: 1.2 });
  var petalGold = new THREE.MeshStandardMaterial({ color: 0xf0cf7e, metalness: 0.7, roughness: 0.32, emissive: 0x5a4216, emissiveIntensity: 0.4, envMapIntensity: 1.3 });
  var clay = new THREE.MeshStandardMaterial({ color: 0x5fae45, metalness: 0.25, roughness: 0.35, emissive: 0x1d4a14, emissiveIntensity: 0.35, envMapIntensity: 1.1 });
  function P(x, y){ return new THREE.Vector3((x - 50) * 0.94 * U, -(y - 59) * 0.94 * U, 0); }
  var path = new THREE.CurvePath();
  path.add(new THREE.CubicBezierCurve3(P(50,9), P(73,9), P(85,40), P(85,59)));
  path.add(new THREE.CubicBezierCurve3(P(85,59), P(85,79), P(69,91), P(50,91)));
  path.add(new THREE.CubicBezierCurve3(P(50,91), P(31,91), P(15,79), P(15,59)));
  path.add(new THREE.CubicBezierCurve3(P(15,59), P(15,40), P(27,9), P(50,9)));
  var tube = new THREE.Mesh(new THREE.TubeGeometry(path, 220, 2.6 * U, 24, true), gold);
  body.add(tube);
  var ps = 0.52 * U;
  var petal = new THREE.Shape();
  petal.moveTo(0, 0);
  petal.bezierCurveTo(0 * ps, 20 * ps, 8 * ps, 37 * ps, 28 * ps, 39 * ps);
  petal.bezierCurveTo(28 * ps, 19 * ps, 18 * ps, 5 * ps, 0, 0);
  var pg2 = new THREE.ExtrudeGeometry(petal, { depth: 1.2 * U, bevelEnabled: true, bevelThickness: 1.0 * U, bevelSize: 0.9 * U, bevelSegments: 4, curveSegments: 24 });
  pg2.translate(0, 0, -0.6 * U);
  for (var pi = 0; pi < 6; pi++){
    var m = new THREE.Mesh(pg2, petalGold); m.rotation.z = -pi * Math.PI / 3; lotus.add(m);
  }
  var bindu = new THREE.Mesh(new THREE.SphereGeometry(6 * U, 32, 24), clay); bindu.scale.z = 0.7; lotus.add(bindu);
  egg.position.copy(EGG); scene.add(egg);

  /* Fleeting connections: tokens leave the egg or arrive at it */
  var flashes = [], nextFlash = 2.2, burstIdx = 0, eggFlash = 0;
  function burstAt(x, z, power, el){ var B = uni.uBurst.value[burstIdx++ % BUR]; B.set(x, z, el, power); }
  var eggY = EGG.y;
  function spawnFlash(el){
    var ang = Math.random() * Math.PI * 2, rr = 10 + Math.random() * 26;
    var tx = EGG.x + Math.cos(ang) * rr * 1.15, tz = EGG.z + Math.sin(ang) * rr;
    var ground = -3.6 * Math.exp(-(rr*rr) / 150) + 0.2;
    var eggPt = new THREE.Vector3(EGG.x, eggY - SHELL * 0.3, EGG.z), far = new THREE.Vector3(tx, ground, tz);
    var out = Math.random() < 0.5;
    var a = out ? eggPt : far, b = out ? far : eggPt;
    var mid = a.clone().lerp(b, 0.5); mid.y += 3 + rr * 0.14;
    var curve = new THREE.QuadraticBezierCurve3(a, mid, b);
    var line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(curve.getPoints(60)), new THREE.LineBasicMaterial({ color: 0xf0d08a, transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending }));
    var spark = new THREE.Sprite(new THREE.SpriteMaterial({ map: sparkTex, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, opacity: 0 }));
    spark.scale.set(1.6, 1.6, 1);
    scene.add(line); scene.add(spark);
    if (out) eggFlash = Math.min(1.2, eggFlash + 0.9); else burstAt(tx, tz, 0.8, el);
    flashes.push({ line: line, spark: spark, curve: curve, t0: el, tx: tx, tz: tz, out: out, landed: false });
  }

  /* Touch, drag, mouse and scroll */
  var ripIdx = 0, lastRipple = -9, ray = new THREE.Raycaster(), ndc = new THREE.Vector2(), plane = new THREE.Plane(new THREE.Vector3(0,1,0), 0.5), hit = new THREE.Vector3();
  var spinVel = 0.05, spinAng = 0, clock = new THREE.Clock();
  function worldAt(cx, cy){
    var r = canvas.getBoundingClientRect();
    ndc.set(((cx - r.left) / r.width) * 2 - 1, -((cy - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(ndc, camera);
    return ray.ray.intersectPlane(plane, hit) ? hit.clone() : null;
  }
  function spin(amount){ spinVel = Math.min(1.0, spinVel + amount); }
  function touch(cx, cy, strength){
    if (reduce) return;
    var p = worldAt(cx, cy); if (!p) return;
    var el = clock.elapsedTime;
    uni.uStir.value.set(p.x, p.z, el, Math.min(1.2, strength * 1.2));
    if (el - lastRipple > (strength > 0.6 ? 0.18 : 0.4)){
      uni.uRip.value[ripIdx++ % RIP].set(p.x, p.z, el, 0.35 + 0.6 * strength);
      lastRipple = el;
    }
  }

  // Candle flicker: layered slow waves plus a smoothed random wander
  var flick = 0.6, flickTarget = 0.6, flickNext = 0;
  function candle(el, dt){
    if (el > flickNext){ flickTarget = 0.45 + Math.random() * 0.5; flickNext = el + 0.08 + Math.random() * 0.25; }
    flick += (flickTarget - flick) * Math.min(1, dt * 6);
    var v = flick + 0.07 * Math.sin(el * 2.3) + 0.05 * Math.sin(el * 5.1 + 1.3) + 0.03 * Math.sin(el * 9.7 + 0.4);
    return Math.max(0.2, Math.min(1.1, v));
  }

  var mouse = { x: 0, y: 0 }, scrollF = 0, orbit = 0.6;
  function resize(){
    var w = canvas.clientWidth, h = canvas.clientHeight;
    renderer.setSize(w, h, false); camera.aspect = w / h;
    mobile = w < 860;
    camera.setViewOffset(w, h, 0, h * 0.06, w, h);   // centred: no hero text beside it here
    camera.updateProjectionMatrix();
  }
  window.addEventListener('resize', resize); resize();
  var visible = true;
  if ('IntersectionObserver' in window) new IntersectionObserver(function(es){ visible = es[0].isIntersecting; }).observe(canvas);

  // A machine that can't keep up (no GPU, a virtual machine) gets the scene as a still picture:
  // drawing it in software takes every core the setup and the download need. Under 35 frames a
  // second counts as slow, from the second second on (the first compiles the shaders).
  var still = reduce, slow = 0, last = 0;
  function keepsUp(){
    var now = performance.now(), gap = last ? now - last : 0; last = now;
    if (clock.elapsedTime > 1) slow = gap > 28 ? slow + Math.min(gap / 28, 4) : Math.max(0, slow - 1);
    return slow < 20;
  }
  window.addEventListener('resize', function(){ if (still) frame(); });

  var look = new THREE.Vector3();
  function frame(){
    var dt = Math.min(clock.getDelta(), 0.05), el = clock.elapsedTime;
    uni.uTime.value = el;

    // Egg bobs over its well; the well deepens as it sinks
    var bob = Math.sin(el * 0.5) * calm;
    eggY = EGG.y + 0.55 * bob;
    uni.uWell.value = 3.6 + 0.9 * (-bob);
    var breathe = 0.02 * Math.sin(el * 1.0) * calm, sway = 0.05 * Math.sin(el * 0.37) * calm;
    eggFlash *= Math.exp(-dt * 2.2);
    uni.uEggFlash.value = eggFlash;
    spinVel += (0.05 - spinVel) * Math.min(1, dt * 0.5);
    spinAng += spinVel * dt * calm;
    // Face the camera so the logo reads, with a slow tilt so light moves across the metal
    egg.position.set(EGG.x, eggY, EGG.z);
    egg.quaternion.copy(camera.quaternion);
    body.rotation.set(0.12 * Math.sin(el * 0.31) * calm, 0.22 * Math.sin(el * 0.23 + 1.1) * calm, sway);
    egg.scale.set(1 + breathe, 1 - breathe * 0.8, 1 + breathe * 0.5);
    lotus.rotation.z = -spinAng;
    var fl1 = Math.min(1, eggFlash);
    gold.emissiveIntensity = 0.18 + 1.4 * fl1; petalGold.emissiveIntensity = 0.4 + 1.3 * fl1; clay.emissiveIntensity = 0.25 + 1.2 * fl1;

    // Candle light
    var c = reduce ? 0.6 : candle(el, dt);
    uni.uFlicker.value = c;
    well.position.set(EGG.x, -uni.uWell.value + 1.6, EGG.z);
    well.intensity = 1.4 + 1.6 * c + 3.0 * fl1;
    well.color.setRGB(1, 0.7 + 0.12 * c, 0.38 + 0.12 * c);
    rim.position.set(EGG.x - Math.sin(orbit) * 9, eggY + 4, EGG.z - Math.cos(orbit) * 9);

    // Project the glow centres to the screen
    var W = renderer.domElement.width, Hh = renderer.domElement.height;
    glowUni.uRes.value.set(W, Hh); glowUni.uT.value = el % 10;
    var pv = new THREE.Vector3(EGG.x, eggY, EGG.z).project(camera);
    var dist = camera.position.distanceTo(egg.position);
    var pxPerUnit = (Hh / 2) / Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) / dist;
    glowUni.uA.value.set((pv.x * 0.5 + 0.5) * W, (pv.y * 0.5 + 0.5) * Hh, SHELL * (1.3 + 0.12 * c + 0.3 * fl1) * pxPerUnit);
    var pu = new THREE.Vector3(EGG.x, -uni.uWell.value + 0.4, EGG.z).project(camera);
    glowUni.uB.value.set((pu.x * 0.5 + 0.5) * W, (pu.y * 0.5 + 0.5) * Hh, 11 * pxPerUnit * (1 + 0.08 * c));
    glowUni.uIA.value = 0.07 + 0.11 * c + 0.28 * fl1;
    glowUni.uIB.value = 0.08 + 0.13 * c + 0.22 * fl1;
    glowUni.uTint.value.set(1, 0.78 + 0.1 * c, 0.5 + 0.12 * c);

    // Connections, slow and calm
    if (!reduce && el > nextFlash){ spawnFlash(el); nextFlash = el + 3 + Math.random() * 4; }
    for (var f = flashes.length - 1; f >= 0; f--){
      var fl = flashes[f], age = el - fl.t0, life = 2.4, travel = 0.95;
      var op = age < 0.3 ? age / 0.3 : Math.max(0, 1 - (age - 0.3) / (life - 0.3));
      fl.line.material.opacity = 0.42 * op;
      var tt = Math.min(1, age / travel); tt = tt < .5 ? 2*tt*tt : 1 - Math.pow(-2*tt + 2, 2) / 2;
      fl.spark.position.copy(fl.curve.getPoint(tt)); fl.spark.material.opacity = age < travel ? Math.min(1, age * 5) : Math.max(0, 1 - (age - travel) * 3);
      if (!fl.landed && age > travel){
        fl.landed = true;
        if (fl.out) burstAt(fl.tx, fl.tz, 1.0, el); else eggFlash = Math.min(1.2, eggFlash + 1.0);
      }
      if (age > life){ scene.remove(fl.line); scene.remove(fl.spark); fl.line.geometry.dispose(); fl.line.material.dispose(); fl.spark.material.dispose(); flashes.splice(f, 1); }
    }

    // Camera circles the egg slowly; the pointer nudges it; scroll lifts it
    orbit += dt * (Math.PI * 2 / 140) * calm;
    var ang = orbit + mouse.x * 0.25, R = (mobile ? 36 : 31) + scrollF * 8, H = (mobile ? 8.5 : 7) - mouse.y * 1.2 + scrollF * 10;
    camera.position.set(EGG.x + Math.sin(ang) * R, H, EGG.z + Math.cos(ang) * R);
    look.set(EGG.x, EGG.y - 1.4 + scrollF * 1.5, EGG.z);
    camera.lookAt(look);
    renderer.render(scene, camera);
    if (!still && !keepsUp()) still = true;
    if (still){ document.documentElement.classList.add('still'); return; }
    if (visible) requestAnimationFrame(frame); else setTimeout(function(){ last = 0; requestAnimationFrame(frame); }, 300);
  }
  setTimeout(frame, reduce ? 450 : 0);

  var lastX = null, lastY = null;
  hero.addEventListener('pointermove', function(e){
    var r = hero.getBoundingClientRect();
    mouse.x += (((e.clientX - r.left) / r.width - 0.5) - mouse.x) * 0.15; mouse.y += (((e.clientY - r.top) / r.height - 0.5) - mouse.y) * 0.15;
    var sp = lastX === null ? 0 : Math.min(1, Math.hypot(e.clientX - lastX, e.clientY - lastY) / 40);
    lastX = e.clientX; lastY = e.clientY;
    spin(sp * 0.04);
    touch(e.clientX, e.clientY, e.pointerType === 'mouse' ? 0.3 * sp + 0.08 : 0.85);
  }, { passive: true });
  hero.addEventListener('pointerdown', function(e){ spin(0.3); touch(e.clientX, e.clientY, 1); }, { passive: true });
  hero.addEventListener('touchmove', function(e){ var t = e.touches[0]; if (t){ spin(0.03); touch(t.clientX, t.clientY, 0.85); } }, { passive: true });
  var lastScroll = window.scrollY;
  window.addEventListener('scroll', function(){
    var y = window.scrollY, d = Math.abs(y - lastScroll); lastScroll = y;
    scrollF = Math.min(1, y / (window.innerHeight || 800));
    spin(Math.min(0.2, d / 1000));
  }, { passive: true });
}
initScene();
})();
