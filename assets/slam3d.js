/* CoWTracker2 homepage: SLAM-style replay viewer (three.js r125 classic build, OrbitControls, Line2).
 *   var v = SWSlam3D.mount(container, {base: 'media/slam3d/', scenes: ['sintel_alley_2', ...]});
 * Scene files <base><id>.js set window.SWSLAM[id] (export_slam.py): the map grows frame by frame as the camera moves,
 * moving points show in their own frame only, our trajectory up to frame t in time colours, a frustum per past frame
 * fading with age, frame t's frustum on top, and the chase view of the video replay (drag to orbit, reset to follow).
 * Look and settings follow slamviz_20261108/render_final.py (out_all_nosky_kf1). CSS / icons as camera3d.js.
 */
(function () {
  'use strict';

  var SELF_SRC = (document.currentScript && document.currentScript.src) || '';
  var ASSET_DIR = SELF_SRC ? SELF_SRC.replace(/[^\/]*$/, '') : 'assets/';

  var CSS = [
    '.swslam{--ink:#15161A;--ink2:#5F6368;--ink3:#8A8F98;--acc:#FF5A1F;position:relative;width:100%;height:100%;',
    'font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,"Helvetica Neue",Arial,sans-serif;color:var(--ink);',
    '-webkit-font-smoothing:antialiased;border-radius:14px;overflow:hidden;background:#FFFFFF;isolation:isolate;',
    'box-shadow:inset 0 0 0 1px rgba(21,22,26,.05)}',
    '.swslam *{box-sizing:border-box}',
    '.swslam canvas{position:absolute;inset:0;width:100%!important;height:100%!important;display:block;cursor:grab;outline:none;touch-action:none}',
    '.swslam canvas:active{cursor:grabbing}',
    '.swslam-glass{background:rgba(255,255,255,.80);-webkit-backdrop-filter:blur(12px) saturate(1.2);backdrop-filter:blur(12px) saturate(1.2);',
    'border:1px solid rgba(21,22,26,.06);box-shadow:0 1px 2px rgba(0,0,0,.04),0 4px 14px rgba(0,0,0,.06)}',
    '.swslam-top{position:absolute;left:14px;right:14px;top:14px;display:flex;flex-wrap:wrap;gap:8px;align-items:flex-start;',
    'justify-content:space-between;pointer-events:none;z-index:2}',
    '.swslam-top>*{pointer-events:auto}',
    '.swslam-legend,.swslam-scenes{display:flex;flex-wrap:wrap;gap:2px;align-items:center;padding:3px;border-radius:999px}',
    '.swslam-scenes{margin-left:auto}',
    '.swslam-chip,.swslam-tab{appearance:none;border:0;background:transparent;height:28px;padding:0 10px;border-radius:999px;font:inherit;',
    'font-size:12px;font-weight:550;color:var(--ink2);display:inline-flex;align-items:center;gap:7px;cursor:pointer;white-space:nowrap;',
    'transition:color .15s,background .15s,box-shadow .15s}',
    '.swslam-chip:hover,.swslam-tab:hover{background:rgba(21,22,26,.05);color:var(--ink)}',
    '.swslam-sw{width:16px;height:3px;border-radius:2px;transition:opacity .15s,transform .15s}',
    '.swslam-chip[data-k="ours"] .swslam-sw{height:4px}',
    '.swslam-chip[data-k="gt"] .swslam-sw{height:4px;background:#1FA463!important}',
    '.swslam-chip[aria-pressed="false"]{color:var(--ink3)}',
    '.swslam-chip[aria-pressed="false"] .swslam-sw{opacity:.28;transform:scaleX(.7)}',
    '.swslam-tab{padding:0 10px 0 3px}',
    '.swslam-tab img{width:30px;height:22px;border-radius:999px;object-fit:cover;display:block;filter:saturate(.6);opacity:.8;transition:filter .15s,opacity .15s}',
    '.swslam-tab .swslam-sub{font-weight:450;color:var(--ink3)}',
    '.swslam-tab[aria-selected="true"]{background:#fff;color:var(--ink);box-shadow:0 1px 2px rgba(0,0,0,.08),0 2px 6px rgba(0,0,0,.06)}',
    '.swslam-tab[aria-selected="true"] img{filter:none;opacity:1}',
    '.swslam-hint{position:absolute;left:50%;bottom:68px;transform:translateX(-50%);height:24px;padding:0 10px;border-radius:999px;display:flex;',
    'align-items:center;font-size:11px;color:var(--ink2);pointer-events:none;transition:opacity .6s;z-index:2;white-space:nowrap;background:rgba(255,255,255,.72)}',
    '.swslam-hint.off{opacity:0}',
    '.swslam-inset{position:absolute;right:14px;bottom:14px;width:18%;max-width:200px;border-radius:10px;overflow:hidden;z-index:2;',
    'box-shadow:0 1px 2px rgba(0,0,0,.10),0 6px 18px rgba(0,0,0,.12);background:#1b1c1f;opacity:0;transform:translateY(4px);',
    'transition:opacity .5s,transform .5s;pointer-events:none}',
    '.swslam-inset.on{opacity:1;transform:none}',
    '.swslam-inset-img{width:100%;background-repeat:no-repeat}',
    '.swslam-inset-bar{position:absolute;left:0;bottom:0;height:2px;background:var(--acc);width:0}',
    '.swslam-bar{position:absolute;left:50%;bottom:14px;transform:translateX(-50%);width:min(680px,calc(100% - 28px));height:44px;',
    'display:flex;align-items:center;gap:10px;padding:0 6px;border-radius:999px;z-index:2}',
    '.swslam-btn{appearance:none;border:0;display:grid;place-items:center;flex:none;cursor:pointer;font:inherit;color:var(--ink);',
    'background:transparent;border-radius:999px;transition:background .15s,transform .15s;padding:0}',
    '.swslam-play{width:32px;height:32px;background:var(--ink);color:#fff}',
    '.swslam-play:hover{background:#2B2D33}',
    '.swslam-play:active,.swslam-icon:active{transform:scale(.94)}',
    '.swslam-icon{width:32px;height:32px;color:var(--ink2)}',
    '.swslam-icon:hover{background:rgba(21,22,26,.06);color:var(--ink)}',
    '.swslam-sep{width:1px;height:20px;background:rgba(21,22,26,.10);flex:none}',
    '.swslam-time{font-size:12px;color:var(--ink3);font-variant-numeric:tabular-nums;width:56px;text-align:right;flex:none}','.swslam-psz{flex:0 0 120px}',
    '.swslam-range{-webkit-appearance:none;appearance:none;height:20px;background:transparent;cursor:pointer;margin:0;padding:0;flex:1;min-width:60px}',
    '.swslam-range::-webkit-slider-runnable-track{height:3px;border-radius:3px;background:linear-gradient(to right,var(--acc) 0 var(--p,0%),#DADBD8 var(--p,0%) 100%)}',
    '.swslam-range::-moz-range-track{height:3px;border-radius:3px;background:#DADBD8}',
    '.swslam-range::-moz-range-progress{height:3px;border-radius:3px;background:var(--acc)}',
    '.swslam-range::-webkit-slider-thumb{-webkit-appearance:none;width:14px;height:14px;border-radius:50%;margin-top:-5.5px;background:var(--acc);',
    'border:2px solid #fff;box-shadow:0 0 0 1px rgba(21,22,26,.12),0 1px 3px rgba(0,0,0,.2);transition:transform .12s}',
    '.swslam-range:active::-webkit-slider-thumb{transform:scale(1.15)}',
    '.swslam-range::-moz-range-thumb{width:14px;height:14px;border-radius:50%;background:var(--acc);border:2px solid #fff;box-shadow:0 0 0 1px rgba(21,22,26,.12),0 1px 3px rgba(0,0,0,.2)}',
    '.swslam-load{position:absolute;inset:0;display:grid;place-items:center;z-index:4;background:#FFFFFF;transition:opacity .5s}',
    '.swslam-load.off{opacity:0;pointer-events:none}',
    '.swslam-load div{width:160px;height:2px;border-radius:2px;background:#E2E2DF;overflow:hidden;position:relative}',
    '.swslam-load div::after{content:"";position:absolute;inset:0;width:40%;background:var(--acc);border-radius:2px;animation:swslamload 1.1s ease-in-out infinite}',
    '@keyframes swslamload{0%{transform:translateX(-100%)}100%{transform:translateX(250%)}}',
    '.swslam-err{position:absolute;inset:0;display:grid;place-items:center;font-size:13px;color:var(--ink3);z-index:5}',
    '.swslam-tab:focus-visible,.swslam-btn:focus-visible,.swslam-chip:focus-visible,.swslam-range:focus-visible,.swslam canvas:focus-visible{outline:2px solid var(--acc);outline-offset:2px}',
    '.swslam.narrow .swslam-inset,.swslam.narrow .swslam-hint,.swslam.narrow .swslam-time{display:none}',
    '.swslam.narrow .swslam-top{left:10px;right:10px;top:10px;gap:6px}',
    '.swslam.narrow .swslam-chip,.swslam.narrow .swslam-tab{height:26px;padding:0 8px;font-size:11px;gap:6px}',
    '.swslam-short{display:none}',
    '.swslam.narrow .swslam-chip{padding:0 6px;gap:5px}.swslam.narrow .swslam-sw{width:10px}',
    '.swslam.narrow .swslam-chip .swslam-short{display:inline}',
    '.swslam.narrow .swslam-chip[data-k="gt"] .swslam-long{display:none}',
    '.swslam.narrow .swslam-tab{padding:0 9px}.swslam.narrow .swslam-tab img,.swslam.narrow .swslam-tab .swslam-sub{display:none}',
    '.swslam.narrow .swslam-bar{bottom:10px;width:calc(100% - 20px);height:42px;gap:8px}',
    '.swslam.narrow .swslam-scenes{margin-left:0}',
    '.swslam.mid .swslam-bar{left:14px;transform:none;width:calc(82% - 40px)}.swslam.mid .swslam-tab .swslam-sub{display:none}.swslam.mid .swslam-chip{padding:0 7px;gap:5px;font-size:12px}.swslam.mid .swslam-tab{font-size:12px}.swslam.mid .swslam-top{gap:6px}.swslam.mid .swslam-tab{padding:0 10px 0 3px}',
    '@media (prefers-reduced-motion:reduce){.swslam *{transition:none!important;animation:none!important}}'
  ].join('');


  var ICON = {
    reset: '<svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M2.6 8a5.4 5.4 0 1 0 1.6-3.85"/><path d="M2.4 2.4v3h3"/></svg>',
    play: '<svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true"><path d="M3.5 2.2v9.6c0 .5.5.8.9.5l7.4-4.8c.4-.3.4-.8 0-1.1L4.4 1.7c-.4-.3-.9 0-.9.5z" fill="currentColor"/></svg>',
    pause: '<svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true"><rect x="3" y="2" width="2.8" height="10" rx="1" fill="currentColor"/><rect x="8.2" y="2" width="2.8" height="10" rx="1" fill="currentColor"/></svg>'
  };

  /* ------------------------------------------------------------ helpers */
  function el(tag, cls, html) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (html != null) e.innerHTML = html;
    return e;
  }
  function injectCss() {
    if (document.getElementById('swslam-css')) return;
    var s = el('style'); s.id = 'swslam-css'; s.textContent = CSS; document.head.appendChild(s);
  }
  function b64bytes(b64) {
    var bin = atob(b64), n = bin.length, out = new Uint8Array(n);
    for (var i = 0; i < n; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  var scriptCbs = {};
  function loadScript(src, ok, fail) {
    if (scriptCbs[src] === true) { ok(); return; }
    if (scriptCbs[src]) { scriptCbs[src].push([ok, fail]); return; }
    scriptCbs[src] = [[ok, fail]];
    var s = document.createElement('script'); s.src = src; s.async = false;
    s.onload = function () { var l = scriptCbs[src]; scriptCbs[src] = true; l.forEach(function (f) { f[0](); }); };
    s.onerror = function () { var l = scriptCbs[src]; delete scriptCbs[src]; l.forEach(function (f) { if (f[1]) f[1](); }); };
    document.head.appendChild(s);
  }
  function loadFirst(srcs, ok, fail) {
    if (!srcs.length) { fail(); return; }
    loadScript(srcs[0], ok, function () { loadFirst(srcs.slice(1), ok, fail); });
  }
  function ensureDeps(ok, fail) {
    var V = ASSET_DIR + 'vendor/', L = V + 'three_r125/lines/';
    var steps = [
      [function () { return !!window.THREE; }, [V + 'three.min.js', V + 'three_r125/three.min.js']],
      [function () { return !!window.THREE.OrbitControls; }, [V + 'OrbitControls.js', V + 'three_r125/OrbitControls.js']],
      [function () { return !!window.THREE.LineSegmentsGeometry; }, [L + 'LineSegmentsGeometry.js']],
      [function () { return !!window.THREE.LineGeometry; }, [L + 'LineGeometry.js']],
      [function () { return !!window.THREE.LineMaterial; }, [L + 'LineMaterial.js']],
      [function () { return !!window.THREE.LineSegments2; }, [L + 'LineSegments2.js']],
      [function () { return !!window.THREE.Line2; }, [L + 'Line2.js']]
    ];
    (function next(i) {
      if (i >= steps.length) { ok(); return; }
      if (steps[i][0]()) { next(i + 1); return; }
      loadFirst(steps[i][1], function () { next(i + 1); }, fail);
    })(0);
  }
  var sceneCbs = {};
  function loadScene(key, src, cb) {
    window.SWSLAM = window.SWSLAM || {};
    if (window.SWSLAM[key]) { cb(window.SWSLAM[key]); return; }
    if (sceneCbs[key]) { sceneCbs[key].push(cb); return; }
    sceneCbs[key] = [cb];
    var s = document.createElement('script'); s.src = src; s.async = true;
    s.onload = function () { var l = sceneCbs[key]; delete sceneCbs[key]; l.forEach(function (f) { f(window.SWSLAM[key]); }); };
    s.onerror = function () { delete sceneCbs[key]; console.error('SWSlam3D: failed to load ' + src); };
    document.head.appendChild(s);
  }

  // render_final.time_color / fade: trajectory and frustums from cyan to magenta over the sequence, past frustums
  // fading towards the background with their age (opacity 0.25 .. 1, tau frames)
  var CA = [0, 190, 255], CB = [255, 60, 210], CUR = [230, 140, 0];
  function timeColor(f) { return [CA[0] + (CB[0] - CA[0]) * f, CA[1] + (CB[1] - CA[1]) * f, CA[2] + (CB[2] - CA[2]) * f]; }
  function fade(c, age, tau) {
    var w = 0.25 + 0.75 * Math.exp(-age / tau);
    return [255 + (c[0] - 255) * w, 255 + (c[1] - 255) * w, 255 + (c[2] - 255) * w];
  }

  function pointMaterial(THREE, moving) {
    return new THREE.ShaderMaterial({
      vertexColors: true,
      uniforms: {uScale: {value: 600}, uMaxPx: {value: 24}, uT: {value: 0}, uPx: {value: 3}},
      vertexShader: [
        'uniform float uScale; uniform float uMaxPx; uniform float uT; uniform float uPx;',
        'attribute float psize;',
        moving ? '' : 'attribute float f0;',
        'varying vec3 vColor;',
        'void main(){',
        moving ? '' : '  if (f0 > uT + 0.5) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; return; }',
        '  vec4 mv = modelViewMatrix * vec4(position, 1.0);',
        '  gl_Position = projectionMatrix * mv;',
        // frame t's moving points win depth ties with the map (render_final: the frame closest in time wins)
        moving ? '  gl_Position.z -= 0.004 * gl_Position.w;' : '',
        '  gl_PointSize = uPx;',
        '  vColor = color;',
        '}'].join('\n'),
      fragmentShader: ['varying vec3 vColor;', 'void main(){ gl_FragColor = vec4(vColor, 1.0); }'].join('\n')
    });
  }



  // packed frames (export_slam.py --pack): zlib streams decoded with the browser's DecompressionStream
  function inflate(b64) {
    var ds = new DecompressionStream('deflate');
    return new Response(new Blob([b64bytes(b64)]).stream().pipeThrough(ds)).arrayBuffer().then(function (b) { return new Uint8Array(b); });
  }
  // rebuild the RGBA depth image the shader expects: R/G = 16-bit log depth (12-bit << 4), B = 128 drawn (map) / 255
  // moving / 40 current frame only (a pixel de-duplication dropped from the map; present with export --full_current)
  function unpackFrame(pk, w, h) {
    var parts = [inflate(pk.m), inflate(pk.d), inflate(pk.v)];
    if (pk.k) parts.push(inflate(pk.k));
    return Promise.all(parts).then(function (r) {
      var mb = r[0], dd = new Int16Array(r[1].buffer, r[1].byteOffset, r[1].byteLength >> 1), vb = r[2], kb = r[3];
      var out = new Uint8Array(w * h * 4), q = 0, j = 0;
      for (var i = 0; i < w * h; i++) {
        if (!((mb[i >> 3] >> (7 - (i & 7))) & 1)) continue;
        q += dd[j];
        var q16 = (q << 4) | 8, o = 4 * i;
        out[o] = q16 >> 8; out[o + 1] = q16 & 255;
        var mov = (vb[j >> 3] >> (7 - (j & 7))) & 1, kept = kb ? (kb[j >> 3] >> (7 - (j & 7))) & 1 : 1;
        out[o + 2] = mov ? 255 : (kept ? 128 : 40); out[o + 3] = 255;
        j++;
      }
      return out;
    });
  }

  // render_final's map from the frames' own depth images: every raster pixel unprojected with K and the frame's c2w,
  // B channel 128 = static (key frames every key_stride up to t, and frame t), 255 = moving (frame t only); each point a
  // fixed uPx splat; older frames pushed back by uBias x age so the frame closest in time wins near-equal depths
  function frameMaterial(THREE, tD, tC, c2w, kf) {
    return new THREE.ShaderMaterial({
      uniforms: {tD: {value: tD}, tC: {value: tC}, uC2W: {value: c2w}, uK: {value: new THREE.Vector4(kf.K[0], kf.K[1], kf.K[2], kf.K[3])},
                 uLogD: {value: new THREE.Vector2(kf.logd[0], kf.logd[1])}, uWH: {value: new THREE.Vector2(kf.w, kf.h)},
                 uCur: {value: 0}, uAge: {value: 0}, uPx: {value: 2}, uBias: {value: 0.0001}, uOnly: {value: 0}},
      vertexShader: [
        'attribute vec2 pix;',
        'uniform sampler2D tD; uniform sampler2D tC; uniform mat4 uC2W; uniform vec4 uK; uniform vec2 uLogD; uniform vec2 uWH;',
        'uniform float uCur; uniform float uAge; uniform float uPx; uniform float uBias; uniform float uOnly;',
        'varying vec3 vColor;',
        'void main(){',
        '  vec2 uv = (pix + 0.5) / uWH;',
        '  vec4 d = texture2D(tD, uv);',
        // map points (128) always, moving (255) in frame t, current-frame-only points (40) in frame t when uOnly
        '  bool show = (d.b > 0.3 && (d.b < 0.75 || uCur > 0.5)) || (d.b > 0.08 && d.b <= 0.3 && uCur > 0.5 && uOnly > 0.5);',
        '  if (!show) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; return; }',
        '  float q = (d.r * 65280.0 + d.g * 255.0) / 65535.0;',
        '  float z = exp(mix(uLogD.x, uLogD.y, q));',
        '  vec3 pc = vec3((pix.x - uK.z) / uK.x * z, (pix.y - uK.w) / uK.y * z, z);',
        '  vec4 mv = modelViewMatrix * (uC2W * vec4(pc, 1.0));',
        '  gl_Position = projectionMatrix * mv;',
        '  gl_PointSize = uPx;',
        '  vColor = texture2D(tC, uv).rgb;',
        '}'].join('\n'),
      fragmentShader: ['varying vec3 vColor;', 'void main(){ gl_FragColor = vec4(vColor, 1.0); }'].join('\n')
    });
  }

  /* ---------------------------------------------------------------- viewer */
  function Viewer(root, opts) {
    injectCss();
    opts = opts || {};
    var base = opts.base || 'media/slam3d/';
    if (base && base.slice(-1) !== '/') base += '/';
    this.scenes = (opts.scenes || []).map(function (s) {
      if (typeof s !== 'string') return s;
      return {key: s, label: s, src: base + s + '.js', thumb: base + s + '_thumb.jpg'};
    });
    this.root = root;
    this.reduced = !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
    this.playing = !this.reduced; this.t = 0; this.tf = 0; this.follow = true; this.visible = true; this.dead = false;
    this.build(root);
    var self = this;
    ensureDeps(function () {
      if (self.dead) return;
      try { self.initGL(); } catch (e) { self.fail('3D view unavailable (WebGL)'); console.error(e); return; }
      if (self.scenes.length) self.select(0);
    }, function () { self.fail('3D viewer failed to load'); });
  }

  Viewer.prototype.fail = function (msg) {
    this.load.classList.add('off');
    this.wrap.appendChild(el('div', 'swslam-err', msg));
  };

  Viewer.prototype.build = function (root) {
    var self = this;
    var wrap = this.wrap = el('div', 'swslam');
    var top = el('div', 'swslam-top');
    var leg = el('div', 'swslam-legend swslam-glass');
    leg.appendChild(el('span', 'swslam-chip', '<span class="swslam-sw" style="background:linear-gradient(90deg,rgb(0,190,255),rgb(255,60,210))"></span>Our cameras'));
    leg.appendChild(el('span', 'swslam-chip', '<span class="swslam-sw" style="background:rgb(230,140,0)"></span>Current frame'));
    var gtc = this.gtChip = el('button', 'swslam-chip', '<span class="swslam-sw" style="background:#1FA463;height:4px"></span>Ground truth');
    gtc.type = 'button'; gtc.title = 'Show / hide the ground-truth cameras'; this.showGT = true; gtc.setAttribute('aria-pressed', 'true');
    gtc.addEventListener('click', function () { self.showGT = !self.showGT; gtc.setAttribute('aria-pressed', String(self.showGT)); self.setTime(self.t); });
    leg.appendChild(gtc);
    // accumulated map (default) vs the current frame's own point cloud only
    var acc = this.accChip = el('button', 'swslam-chip', '<span class="swslam-sw" style="background:#9AA0A6"></span>Accumulate points');
    acc.type = 'button'; acc.title = 'On: the map accumulated over past frames. Off: only the current frame\'s point cloud';
    this.onlyCur = false; acc.setAttribute('aria-pressed', 'true');
    acc.addEventListener('click', function () { self.onlyCur = !self.onlyCur; acc.setAttribute('aria-pressed', String(!self.onlyCur)); self.setTime(self.t); });
    leg.appendChild(acc);
    top.appendChild(leg);
    var seg = el('div', 'swslam-scenes swslam-glass');
    seg.setAttribute('role', 'tablist'); seg.setAttribute('aria-label', 'Sequence');
    this.tabBtns = this.scenes.map(function (s, i) {
      var b = el('button', 'swslam-tab', (s.thumb ? '<img alt="" src="' + s.thumb + '">' : '') + '<span>' + (s.sub || s.label) + '</span>');
      if (!s.thumb) b.style.paddingLeft = '10px';
      b.type = 'button'; b.setAttribute('role', 'tab'); b.setAttribute('aria-selected', 'false');
      b.addEventListener('click', function () { if (self.cur !== i) self.select(i); });
      seg.appendChild(b); return b;
    });
    if (this.scenes.length > 1) top.appendChild(seg);
    this.hint = el('div', 'swslam-hint', 'Drag to orbit · Scroll to zoom · Reset to follow the camera');
    this.inset = el('div', 'swslam-inset'); this.insetImg = el('div', 'swslam-inset-img'); this.insetBar = el('div', 'swslam-inset-bar');
    this.inset.appendChild(this.insetImg); this.inset.appendChild(this.insetBar);
    var bar = el('div', 'swslam-bar swslam-glass');
    var play = this.playBtn = el('button', 'swslam-btn swslam-play', this.playing ? ICON.pause : ICON.play); play.type = 'button';
    play.setAttribute('aria-label', this.playing ? 'Pause' : 'Play');
    play.addEventListener('click', function () { self.setPlaying(!self.playing); });
    var range = this.range = el('input', 'swslam-range'); range.type = 'range'; range.min = 0; range.max = 1; range.step = 1; range.value = 0;
    range.setAttribute('aria-label', 'Frame');
    range.addEventListener('input', function () { self.setPlaying(false); self.tf = +range.value; self.setTime(+range.value); });
    this.frameLbl = el('div', 'swslam-time', '');
    // point size slider (x the reference splat; render_final draws 3 x 3 px)
    this.pxScale = 0.25;  // default point size
    var psz = el('input', 'swslam-range swslam-psz'); psz.type = 'range'; psz.min = 0.25; psz.max = 3; psz.step = 0.05; psz.value = this.pxScale;
    psz.setAttribute('aria-label', 'Point size'); psz.title = 'Point size';
    var pszLbl = el('div', 'swslam-time', 'pt ' + this.pxScale.toFixed(2));
    this.pszEl = psz; this.pszLbl = pszLbl;
    psz.addEventListener('input', function () { self.pxScale = +psz.value; pszLbl.textContent = 'pt ' + self.pxScale.toFixed(2); self.updateScale(); });
    var reset = el('button', 'swslam-btn swslam-icon', ICON.reset); reset.type = 'button';
    reset.setAttribute('aria-label', 'Follow the camera'); reset.title = 'Follow the camera';
    reset.addEventListener('click', function () { self.follow = true; });
    [play, range, this.frameLbl, el('div', 'swslam-sep'), psz, pszLbl, el('div', 'swslam-sep'), reset].forEach(function (x) { bar.appendChild(x); });
    this.load = el('div', 'swslam-load', '<div></div>');
    this.top = top; this.bar = bar;
    [top, this.hint, this.inset, bar, this.load].forEach(function (x) { wrap.appendChild(x); });
    root.appendChild(wrap);
    if ((root.clientHeight || 0) < 40) wrap.style.aspectRatio = '16 / 10';
    this.hintTimer = setTimeout(function () { self.hint.classList.add('off'); }, 7000);
  };

  Viewer.prototype.initGL = function () {
    var self = this, THREE = window.THREE;
    this.T = THREE;
    var r = this.renderer = new THREE.WebGLRenderer({antialias: true, alpha: false, powerPreference: 'high-performance'});
    r.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    r.setClearColor(0xffffff, 1);
    r.domElement.tabIndex = 0;
    r.domElement.setAttribute('aria-label', 'Interactive SLAM-style replay: drag to orbit, scroll to zoom');
    this.wrap.insertBefore(r.domElement, this.wrap.firstChild);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(40, 16 / 10, 0.001, 1000);
    this.onStart = function () { self.follow = false; self.hint.classList.add('off'); };
    this.makeControls();
    this.resize();
    if (window.ResizeObserver) { this.ro = new ResizeObserver(function () { self.resize(); }); this.ro.observe(this.wrap); }
    else { this.onWinResize = function () { self.resize(); }; window.addEventListener('resize', this.onWinResize); }
    if (window.IntersectionObserver) {
      this.io = new IntersectionObserver(function (es) { self.visible = es[0].isIntersecting; }, {rootMargin: '120px'});
      this.io.observe(this.wrap);
    }
    this.clock = new THREE.Clock();
    var loop = function () { if (self.dead) return; self.raf = requestAnimationFrame(loop); self.frame(); };
    this.raf = requestAnimationFrame(loop);
  };

  Viewer.prototype.resize = function () {
    if (!this.renderer) return;
    var w = this.wrap.clientWidth || 800, h = this.wrap.clientHeight || 500;
    this.wrap.classList.toggle('narrow', w < 440);  // side-by-side homepage viewers (~556 px) keep the inset
    if (this.inset) this.inset.style.bottom = w < 900 ? '70px' : '';  // above the control bar when the bar spans the width
    this.wrap.classList.toggle('mid', w >= 640 && w < 900);
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
    this.res = new this.T.Vector2(w, h);
    var res = this.res;
    (this.lineMats || []).forEach(function (m) { m.resolution.copy(res); });
    this.updateScale();
  };

  // render_final draws every point as a 3 x 3 px splat on the native-size panel: the same splat here, scaled by the
  // ratio of this canvas's focal length (px) to the reference panel's, for static and moving points alike
  Viewer.prototype.updateScale = function () {
    var h = (this.wrap.clientHeight || 500) * this.renderer.getPixelRatio();
    var s = h / (2 * Math.tan(this.camera.fov * Math.PI / 360)), px = 3;
    if (this.meta) {
      var v = this.meta.views[Math.max(0, Math.min(this.n - 1, this.t || 0))];
      var fref = this.meta.hw[0] / (2 * Math.tan(v[12] * Math.PI / 360));
      px = Math.max(1, (this.pxScale || 0.25) * s / fref);  // slider value x the reference panel's pixel
    }
    [this.smat, this.mmat].forEach(function (m) { if (m) { m.uniforms.uScale.value = s; m.uniforms.uPx.value = px; } });
    (this.frames || []).forEach(function (fr) { fr.mat.uniforms.uPx.value = px; });
  };

  Viewer.prototype.select = function (i) {
    var self = this, s = this.scenes[i];
    this.cur = i;
    this.tabBtns.forEach(function (b, j) { b.setAttribute('aria-selected', String(i === j)); });
    this.load.classList.remove('off'); this.inset.classList.remove('on');
    loadScene(s.key, s.src, function (d) { if (!self.dead && self.cur === i && d) { self.setData(d, s); self.applyDefaults(s); } });
  };

  // per-scene defaults from the scene entry: {px: point size (default 0.25), onlyCur: current frame only (default false)}
  Viewer.prototype.applyDefaults = function (s) {
    var px = s.px || 0.25;
    this.pxScale = px;
    if (this.pszEl) { this.pszEl.value = px; this.pszLbl.textContent = 'pt ' + px.toFixed(2); }
    this.onlyCur = !!s.onlyCur;
    this.zoomK = s.zoom || 1;
    if (this.accChip) this.accChip.setAttribute('aria-pressed', String(!this.onlyCur));
    this.updateScale(); this.setTime(this.t);
  };

  Viewer.prototype.clear = function () {
    if (!this.group) return;
    this.scene.remove(this.group);
    this.group.traverse(function (o) { if (o.geometry) o.geometry.dispose(); if (o.material) o.material.dispose(); });
    this.group = null; this.meta = null; this.smat = this.mmat = null; this.frames = null;
  };

  Viewer.prototype.lineMat = function (width, opt) {
    var THREE = this.T; opt = opt || {};
    var m = new THREE.LineMaterial({color: opt.color != null ? opt.color : 0xffffff, linewidth: width, vertexColors: !!opt.vc,
                                    depthTest: !opt.top, depthWrite: false, transparent: !!opt.top});
    // render_final draws lines that are at most 3 % behind the map in front of it
    if (!opt.top) { m.polygonOffset = true; m.polygonOffsetFactor = -4; m.polygonOffsetUnits = -4; }
    if (this.res) m.resolution.copy(this.res);
    this.lineMats.push(m);
    return m;
  };

  // OrbitControls orbits about camera.up, read once when the controls are built; the chase views are OpenCV-style
  // (scene up = -y of the cameras), so rebuild the controls with the scene's up or the first drag / scroll flips it
  Viewer.prototype.makeControls = function () {
    var THREE = this.T;
    if (this.controls) { this.controls.removeEventListener('start', this.onStart); this.controls.dispose(); }
    var c = this.controls = new THREE.OrbitControls(this.camera, this.renderer.domElement);
    c.enableDamping = true; c.dampingFactor = 0.08; c.rotateSpeed = 0.7; c.zoomSpeed = 0.8; c.panSpeed = 0.7;
    c.screenSpacePanning = true;
    c.addEventListener('start', this.onStart);
  };

  Viewer.prototype.setData = function (d, s) {
    var THREE = this.T, meta = d.meta, n = meta.n, self = this;
    this.clear();
    var g = this.group = new THREE.Group();
    this.lineMats = [];
    this.meta = meta; this.n = n;
    // scene up = mean up (-down axis) of the chase views
    var up = new THREE.Vector3();
    meta.views.forEach(function (v) { up.x -= v[6]; up.y -= v[7]; up.z -= v[8]; });
    if (up.lengthSq() > 1e-12) { this.camera.up.copy(up.normalize()); this.makeControls(); }
    var q = new Uint16Array(b64bytes(d.pts).buffer), rgb = b64bytes(d.rgb), np = q.length / 3;
    var lo = meta.bbox[0], hi = meta.bbox[1], pos = new Float32Array(np * 3);
    for (var k = 0; k < np; k++) for (var a = 0; a < 3; a++) pos[3 * k + a] = lo[a] + q[3 * k + a] / 65535 * (hi[a] - lo[a]);
    var qs = new Uint16Array(b64bytes(d.psz).buffer), psz = new Float32Array(np);
    for (var j = 0; j < np; j++) psz[j] = qs[j] / 65535 * meta.psz_max;
    var frb = b64bytes(d.fr), fr = d.fr16 ? new Uint16Array(frb.buffer) : frb, ns = meta.nstatic;
    var f0 = new Float32Array(ns);
    for (var i = 0; i < ns; i++) f0[i] = fr[i];
    function geo(a0, a1) {
      var pg = new THREE.BufferGeometry();
      pg.setAttribute('position', new THREE.BufferAttribute(pos.subarray(3 * a0, 3 * a1), 3));
      pg.setAttribute('color', new THREE.BufferAttribute(rgb.subarray(3 * a0, 3 * a1), 3, true));
      pg.setAttribute('psize', new THREE.BufferAttribute(psz.subarray(a0, a1), 1));
      return pg;
    }
    var sg = geo(0, ns); sg.setAttribute('f0', new THREE.BufferAttribute(f0, 1));
    this.smat = pointMaterial(THREE, false); this.mmat = pointMaterial(THREE, true);
    var sp = new THREE.Points(sg, this.smat); sp.frustumCulled = false; g.add(sp);
    this.mgeo = geo(ns, np);
    var mp = new THREE.Points(this.mgeo, this.mmat); mp.frustumCulled = false; g.add(mp);
    // video-matched map from per-frame depth images (export_slam.py --depth_images)
    this.frames = null;
    if ((d.kfd || d.kpk) && meta.kf) {
      var kf = meta.kf, W_ = kf.w, H_ = kf.h, pixa = new Float32Array(W_ * H_ * 2);
      for (var yy = 0; yy < H_; yy++) for (var xx = 0; xx < W_; xx++) { var o = 2 * (yy * W_ + xx); pixa[o] = xx; pixa[o + 1] = yy; }
      var fgeo = new THREE.BufferGeometry();
      fgeo.setAttribute('pix', new THREE.BufferAttribute(pixa, 2));
      fgeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(W_ * H_ * 3), 3));
      this.frames = [];
      var self2 = this;
      kf.frames.forEach(function (fi, j) {
        function tex(src) {
          var im = new Image(), t = new THREE.Texture(im);
          t.minFilter = t.magFilter = THREE.NearestFilter; t.generateMipmaps = false; t.flipY = false;
          im.onload = function () { t.needsUpdate = true; };
          im.src = src;
          return t;
        }
        var c = meta.cams[fi], m4 = new THREE.Matrix4();
        m4.set(c[0], c[1], c[2], c[9], c[3], c[4], c[5], c[10], c[6], c[7], c[8], c[11], 0, 0, 0, 1);
        var tD;
        if (d.kpk) {
          tD = new THREE.DataTexture(new Uint8Array(W_ * H_ * 4), W_, H_, THREE.RGBAFormat, THREE.UnsignedByteType);
          tD.minFilter = tD.magFilter = THREE.NearestFilter; tD.generateMipmaps = false; tD.flipY = false;
          unpackFrame(d.kpk[j], W_, H_).then(function (px) { tD.image.data.set(px); tD.needsUpdate = true; });
        } else {
          tD = tex(d.kfd[j]);
        }
        var mat = frameMaterial(THREE, tD, tex(d.kfc[j]), m4, kf);
        var pts = new THREE.Points(fgeo, mat); pts.frustumCulled = false; pts.visible = false;
        g.add(pts);
        self2.frames.push({f: fi, obj: pts, mat: mat});
      });
      this.keyStride = kf.key_stride || 3;
    }
    // trajectory (time colours) up to frame t
    var path = [], pcol = [];
    meta.cams.forEach(function (c, ti) { path.push(c[9], c[10], c[11]); var tc = timeColor(ti / Math.max(n - 2, 1)); pcol.push(tc[0] / 255, tc[1] / 255, tc[2] / 255); });
    var tg = new THREE.LineGeometry(); tg.setPositions(path); tg.setColors(pcol);
    this.traj = new THREE.Line2(tg, this.lineMat(2.4, {vc: true})); this.traj.renderOrder = 4; g.add(this.traj);
    // past frustums (one per frame, re-sized and re-coloured every frame) and frame t's frustum on top
    this.fpos = new Float32Array(n * 8 * 6); this.fcol = new Float32Array(n * 8 * 6);
    var fg = new THREE.LineSegmentsGeometry(); fg.setPositions(this.fpos); fg.setColors(this.fcol);
    this.frus = new THREE.LineSegments2(fg, this.lineMat(1.2, {vc: true})); this.frus.renderOrder = 3; g.add(this.frus);
    var hg = new THREE.LineSegmentsGeometry(); hg.setPositions(new Float32Array(8 * 6));
    this.head = new THREE.LineSegments2(hg, this.lineMat(2.6, {top: true, color: new THREE.Color('rgb(' + CUR.join(',') + ')')}));
    this.head.renderOrder = 5; g.add(this.head);
    // ground truth (Sim(3)-aligned to our cameras by the exporter): path up to frame t and frame t's frustum, green
    this.gtPath = this.gtHead = null;
    if (meta.gt) {
      var gp = [];
      meta.gt.forEach(function (c) { gp.push(c[9], c[10], c[11]); });
      var gg = new THREE.LineGeometry(); gg.setPositions(gp);
      this.gtPath = new THREE.Line2(gg, this.lineMat(5.5, {color: new THREE.Color('#1FA463')})); this.gtPath.renderOrder = 3.5; g.add(this.gtPath);
      var ghg = new THREE.LineSegmentsGeometry(); ghg.setPositions(new Float32Array(8 * 6));
      this.gtHead = new THREE.LineSegments2(ghg, this.lineMat(2.4, {color: new THREE.Color('#1FA463')})); this.gtHead.renderOrder = 4.2; g.add(this.gtHead);
    }
    this.scene.add(g);
    var at = meta.atlas;
    this.insetImg.style.backgroundImage = 'url(' + d.atlas + ')';
    this.insetImg.style.backgroundSize = (at.cols * 100) + '% ' + (at.rows * 100) + '%';
    this.insetImg.style.aspectRatio = at.tw + ' / ' + at.th;
    this.range.max = n - 1;
    this.follow = true;
    this.resize();
    this.tf = this.reduced ? n - 1 : 0;
    this.setTime(this.tf);
    this.applyView(this.tf);
    this.load.classList.add('off');
    this.inset.classList.add('on');
    void self;
  };

  Viewer.prototype.frustumSegs = function (ti, dep, cams) {  // render_slam_video.frustum_lines: apex to 4 corners, 4 edges
    var c = (cams || this.meta.cams)[ti], K = this.meta.corners, pts = [];
    for (var m = 0; m < 4; m++) {
      var x = K[m][0] * dep, y = K[m][1] * dep, z = dep;
      pts.push([c[0] * x + c[1] * y + c[2] * z + c[9], c[3] * x + c[4] * y + c[5] * z + c[10], c[6] * x + c[7] * y + c[8] * z + c[11]]);
    }
    var o = [c[9], c[10], c[11]], segs = [];
    for (var e = 0; e < 4; e++) segs.push(o, pts[e]);
    for (var e2 = 0; e2 < 4; e2++) segs.push(pts[e2], pts[(e2 + 1) % 4]);
    return segs;
  };

  Viewer.prototype.setTime = function (t) {
    var meta = this.meta; if (!meta) return;
    var n = this.n;
    t = Math.max(0, Math.min(n - 1, Math.round(t)));
    this.t = t;
    this.smat.uniforms.uT.value = t;
    if (this.frames) {
      var ks = this.keyStride, only = this.onlyCur;
      this.frames.forEach(function (fr) {
        var on = fr.f === t || (!only && fr.f < t && fr.f % ks === 0);
        fr.obj.visible = on;
        fr.mat.uniforms.uOnly.value = only ? 1 : 0;
        fr.mat.uniforms.uCur.value = fr.f === t ? 1 : 0;
        fr.mat.uniforms.uAge.value = t - fr.f;
      });
    }
    var off = meta.moving_off;
    this.mgeo.setDrawRange(off[t], off[t + 1] - off[t]);
    this.traj.geometry.instanceCount = t;
    this.traj.visible = t > 0;
    var dep = meta.fdepth[t] * (meta.fsize || 1), p = this.fpos, c = this.fcol, w = 0;
    for (var i = 0; i < t; i++) {
      var col = fade(timeColor(i / Math.max(n - 1, 1)), t - i, meta.fade_tau || 15);
      this.frustumSegs(i, dep).forEach(function (v) { p[w] = v[0]; p[w + 1] = v[1]; p[w + 2] = v[2]; c[w] = col[0] / 255; c[w + 1] = col[1] / 255; c[w + 2] = col[2] / 255; w += 3; });
    }
    var fg = this.frus.geometry;
    fg.setPositions(p); fg.setColors(c); fg.instanceCount = 8 * t;
    this.frus.visible = t > 0;
    var hs = [];
    this.frustumSegs(t, meta.fdepth[t]).forEach(function (v) { hs.push(v[0], v[1], v[2]); });
    this.head.geometry.setPositions(hs);
    if (this.gtPath) {
      this.gtPath.geometry.instanceCount = t;
      this.gtPath.visible = this.showGT && t > 0;
      var gs = [];
      this.frustumSegs(t, meta.fdepth[t], meta.gt).forEach(function (v) { gs.push(v[0], v[1], v[2]); });
      this.gtHead.geometry.setPositions(gs);
      this.gtHead.visible = this.showGT;
    }
    this.gtChip.style.display = this.gtPath ? '' : 'none';
    var at = meta.atlas, kk = 0, best = 1e9;
    at.idx.forEach(function (fi, jj) { var dd = Math.abs(fi - t); if (dd < best) { best = dd; kk = jj; } });
    var colA = kk % at.cols, row = Math.floor(kk / at.cols);
    this.insetImg.style.backgroundPosition = (at.cols > 1 ? colA / (at.cols - 1) * 100 : 0) + '% ' + (at.rows > 1 ? row / (at.rows - 1) * 100 : 0) + '%';
    var pct = (100 * t / Math.max(1, n - 1)) + '%';
    this.insetBar.style.width = pct;
    this.range.value = t; this.range.style.setProperty('--p', pct);
    this.frameLbl.textContent = (t + 1) + ' / ' + n;
  };

  // render_final.lookat_views, interpolated between frames: eye, rotation rows (right, down, forward) and the
  // vertical field of view; widened so the reference panel's horizontal extent stays in view on narrower canvases
  Viewer.prototype.applyView = function (tf) {
    var THREE = this.T, V = this.meta.views, n = this.n;
    var t0 = Math.max(0, Math.min(n - 1, Math.floor(tf))), t1 = Math.min(n - 1, t0 + 1), u = Math.max(0, Math.min(1, tf - t0));
    function q(v) {
      var m = new THREE.Matrix4();
      m.makeBasis(new THREE.Vector3(v[3], v[4], v[5]), new THREE.Vector3(-v[6], -v[7], -v[8]), new THREE.Vector3(-v[9], -v[10], -v[11]));
      return new THREE.Quaternion().setFromRotationMatrix(m);
    }
    var a = V[t0], b = V[t1];
    this.camera.position.set(a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u);
    this.camera.quaternion.copy(q(a)).slerp(q(b), u);
    var fv = a[12] + (b[12] - a[12]) * u, hw = this.meta.hw, aspRef = hw[1] / hw[0];
    // per-scene zoom (scene entry "zoom": tan(fov / 2) scale, the factor the videos are rendered with)
    var tv = Math.tan(fv * Math.PI / 360) * (this.zoomK || 1), asp = this.camera.aspect;
    var fov = 2 * Math.atan(Math.max(tv, tv * aspRef / asp)) * 180 / Math.PI;
    if (Math.abs(fov - this.camera.fov) > 1e-3) { this.camera.fov = fov; this.camera.updateProjectionMatrix(); this.updateScale(); }
    // orbit pivot: the look-at point one scene depth ahead, so a drag starts from this view
    var fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(this.camera.quaternion);
    this.controls.target.copy(this.camera.position).add(fwd.multiplyScalar(this.meta.fdepth[t0] / 0.2));
  };

  Viewer.prototype.setPlaying = function (p) {
    this.playing = p;
    this.playBtn.innerHTML = p ? ICON.pause : ICON.play;
    this.playBtn.setAttribute('aria-label', p ? 'Pause' : 'Play');
    if (p && this.t >= this.n - 1) this.tf = 0;
  };

  Viewer.prototype.frame = function () {
    var dt = Math.min(this.clock.getDelta(), 0.1);
    if (!this.visible || !this.meta) return;
    if (this.playing) {
      var fps = this.meta.fps || 10, n = this.n, hold = Math.round(fps * 1.5);
      this.tf += dt * fps;
      if (this.tf > n - 1 + hold) {
        this.tf = 0;
        if (this.scenes.length > 1) { this.select((this.cur + 1) % this.scenes.length); return; }
      }
      var t = Math.min(n - 1, Math.floor(this.tf));
      if (t !== this.t) this.setTime(t);
    }
    if (this.follow) this.applyView(Math.min(this.n - 1, this.playing ? this.tf : this.t));
    else this.controls.update();
    this.renderer.render(this.scene, this.camera);
  };

  Viewer.prototype.destroy = function () {
    if (this.dead) return;
    this.dead = true;
    if (this.raf) cancelAnimationFrame(this.raf);
    clearTimeout(this.hintTimer);
    if (this.ro) this.ro.disconnect();
    if (this.io) this.io.disconnect();
    if (this.onWinResize) window.removeEventListener('resize', this.onWinResize);
    if (this.controls) { this.controls.removeEventListener('start', this.onStart); this.controls.dispose(); }
    if (this.scene) this.clear();
    if (this.renderer) { this.renderer.dispose(); if (this.renderer.forceContextLoss) this.renderer.forceContextLoss(); }
    if (this.wrap && this.wrap.parentNode) this.wrap.parentNode.removeChild(this.wrap);
  };

  window.SWSlam3D = {
    mount: function (root, opts) {
      var v = new Viewer(root, opts);
      return {destroy: function () { v.destroy(); }, select: function (i) { if (v.renderer) v.select(i); }, viewer: v};
    }
  };
})();
