/* CoWTracker2 3D-track viewer (three.js r125, classic build).
 *
 * Usage:
 *   const v = SWViewer3D.mount(containerEl, {base: 'media/viewer3d/', clips: ['car-roundabout', 'camel', 'horsejump-high']});
 *   v.destroy();
 * The viewer fills `containerEl` (the page sizes it, e.g. aspect-ratio 16/10) and builds its whole UI inside it.
 * Clips may also be objects {id, label, js, thumb}. Each data file <base><id>.js sets
 * window.SW3D_DATA[id] = {meta, b64, atlas} and is loaded on demand through a <script> tag (works from file://).
 * three.min.js / OrbitControls.js are used when already on the page, otherwise loaded from ./vendor/ next to
 * this script. Nothing touches WebGL before mount(). No storage APIs, no external URLs.
 *
 * v5 (2026-11-21): when a clip carries the trk_col block (uint8 [n_tracks, 3], export_v5 --track_col rainbow), every
 * object track's ribbon and head dot use its own colour (head full colour, tail lighter and fading), background
 * tracks are white dots with a dark ring, the object cloud keeps its true colours (slight lift, no orange tint) and
 * the legend reads Object tracks / Background / Camera. Clips without trk_col render exactly as before.
 */
(function () {
  'use strict';
  const SCRIPT_SRC = (document.currentScript && document.currentScript.src) || '';
  let THREE = null, ORANGE = null, ORANGE_LT = null, STATIC_COL = null;
  function initThree() {
    if (THREE) return;
    THREE = window.THREE;
    ORANGE = new THREE.Color('#FF5A1F');
    ORANGE_LT = new THREE.Color('#FF8A5C');
    STATIC_COL = new THREE.Color('#9AA4B2');
  }

  const INK = 0x15161a;
  const BG_HEX = '#F3F3F1';
  const BG_GRAD = 'radial-gradient(120% 95% at 50% 30%,#FFFFFF 0%,#F6F6F4 48%,#EAEBE8 100%)';
  const IS_MAC = /Mac|iPhone|iPad/.test(navigator.platform || '');
  const REDUCED = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // ------------------------------------------------------------------ styles
  const CSS = `
.sw3d{--ink:#15161A;--ink2:#5F6368;--ink3:#8A8F98;--line:#E7E7EA;--surf:#F7F7F8;--acc:#FF5A1F;
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,"Helvetica Neue",Arial,sans-serif;color:var(--ink);
  -webkit-font-smoothing:antialiased;position:relative;width:100%;}
.sw3d.sw3d-noh{aspect-ratio:16/10}
@media (max-width:720px){.sw3d.sw3d-noh{aspect-ratio:4/5}}
.sw3d *{box-sizing:border-box}
.sw3d{--row:60px}
.sw3d-tabs{position:absolute;left:0;right:0;bottom:0;height:var(--row);z-index:3;display:flex;align-items:center;
  justify-content:center;background:#fff;border-top:1px solid var(--line);overflow-x:auto;scrollbar-width:none}
.sw3d-tabs::-webkit-scrollbar{display:none}
.sw3d-seg{display:inline-flex;gap:6px;padding:0 10px}
.sw3d-tab{appearance:none;border:0;background:transparent;display:inline-flex;align-items:center;gap:9px;height:42px;
  padding:0 13px 0 5px;border-radius:11px;font:inherit;font-size:13px;white-space:nowrap;font-weight:550;color:var(--ink2);cursor:pointer;
  transition:background .18s,color .18s,box-shadow .18s;}
.sw3d-tab img{width:54px;height:32px;border-radius:7px;object-fit:cover;display:block;filter:saturate(.6);opacity:.8;
  transition:filter .18s,opacity .18s,box-shadow .18s}
.sw3d-tab:hover{color:var(--ink);background:rgba(21,22,26,.04)}
.sw3d-tab:hover img{opacity:1}
.sw3d-tab[aria-selected="true"]{background:rgba(255,90,31,.08);color:var(--ink)}
.sw3d-tab[aria-selected="true"] img{filter:none;opacity:1;box-shadow:0 0 0 2px #fff,0 0 0 3.5px var(--acc)}
.sw3d.sw3d-row .sw3d-stage{bottom:var(--row);border-radius:14px 14px 0 0}
.sw3d-tab:focus-visible,.sw3d-btn:focus-visible,.sw3d-range:focus-visible,.sw3d-stage canvas:focus-visible{
  outline:2px solid var(--acc);outline-offset:2px}
.sw3d-stage{position:absolute;inset:0;border-radius:14px;overflow:hidden;background:${BG_HEX};background:${BG_GRAD};isolation:isolate}
.sw3d-stage canvas{position:absolute;inset:0;width:100%;height:100%;display:block;cursor:grab;outline:none;touch-action:none}
.sw3d-stage canvas.drag{cursor:grabbing}
.sw3d-glass{background:rgba(255,255,255,.78);-webkit-backdrop-filter:blur(14px) saturate(1.3);backdrop-filter:blur(14px) saturate(1.3);
  border:1px solid rgba(21,22,26,.06);box-shadow:0 1px 2px rgba(0,0,0,.05),0 6px 18px rgba(0,0,0,.07)}
.sw3d-legend{position:absolute;left:12px;top:12px;display:flex;gap:11px;align-items:center;height:28px;padding:0 11px;
  border-radius:999px;font-size:11.5px;font-weight:550;color:var(--ink2);pointer-events:none;z-index:2}
.sw3d-legend span{display:inline-flex;align-items:center;gap:6px;white-space:nowrap}
.sw3d-legend svg{display:block}
.sw3d-hint{position:absolute;left:50%;bottom:76px;transform:translateX(-50%);height:28px;display:flex;align-items:center;
  padding:0 12px;border-radius:999px;font-size:12px;color:var(--ink2);pointer-events:none;transition:opacity .6s;z-index:2;
  white-space:nowrap}
.sw3d-hint.off{opacity:0}
.sw3d-toast{position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);padding:10px 16px;border-radius:12px;
  font-size:14px;font-weight:550;color:#fff;background:rgba(21,22,26,.72);pointer-events:none;opacity:0;transition:opacity .25s;z-index:3}
.sw3d-toast.on{opacity:1}
.sw3d-bar{position:absolute;left:50%;bottom:16px;transform:translateX(-50%);width:min(620px,calc(100% - 32px));height:48px;
  display:flex;align-items:center;gap:12px;padding:0 8px 0 8px;border-radius:999px;z-index:2}
.sw3d-btn{appearance:none;border:0;display:grid;place-items:center;flex:none;cursor:pointer;font:inherit;color:var(--ink);
  background:transparent;border-radius:999px;transition:background .15s,transform .15s}
.sw3d-play{width:32px;height:32px;background:var(--ink);color:#fff}
.sw3d-play:hover{background:#2B2D33}
.sw3d-play:active{transform:scale(.94)}
.sw3d-icon{width:32px;height:32px;color:var(--ink2)}
.sw3d-icon:hover{background:rgba(21,22,26,.06);color:var(--ink)}
.sw3d-icon[aria-pressed="true"]{background:rgba(255,90,31,.12);color:var(--acc)}
.sw3d-sep{width:1px;height:20px;background:rgba(21,22,26,.10);flex:none}
.sw3d-lab{font-size:12px;font-weight:550;color:var(--ink2);flex:none}
.sw3d-time{font-size:12px;color:var(--ink3);font-variant-numeric:tabular-nums;width:38px;text-align:right;flex:none}
.sw3d-range{-webkit-appearance:none;appearance:none;height:20px;background:transparent;cursor:pointer;margin:0;padding:0}
.sw3d-range.t{flex:1;min-width:60px}
.sw3d-range.l{width:76px;flex:none}
.sw3d-range::-webkit-slider-runnable-track{height:3px;border-radius:3px;
  background:linear-gradient(to right,var(--fill,var(--acc)) 0 var(--p,0%),#DADDE2 var(--p,0%) 100%)}
.sw3d-range::-moz-range-track{height:3px;border-radius:3px;background:#DADDE2}
.sw3d-range::-moz-range-progress{height:3px;border-radius:3px;background:var(--fill,var(--acc))}
.sw3d-range::-webkit-slider-thumb{-webkit-appearance:none;width:14px;height:14px;border-radius:50%;margin-top:-5.5px;
  background:var(--fill,var(--acc));border:2px solid #fff;box-shadow:0 0 0 1px rgba(21,22,26,.12),0 1px 3px rgba(0,0,0,.2);
  transition:transform .12s}
.sw3d-range:active::-webkit-slider-thumb{transform:scale(1.15)}
.sw3d-range::-moz-range-thumb{width:14px;height:14px;border-radius:50%;background:var(--fill,var(--acc));border:2px solid #fff;
  box-shadow:0 0 0 1px rgba(21,22,26,.12),0 1px 3px rgba(0,0,0,.2)}
.sw3d-range.l{--fill:var(--ink)}
.sw3d-loading{position:absolute;inset:0;display:grid;place-items:center;z-index:4;background:${BG_HEX};transition:opacity .5s}
.sw3d-loading.done{opacity:0;pointer-events:none}
.sw3d-loading div{width:160px;height:2px;border-radius:2px;background:#E2E4E8;overflow:hidden;position:relative}
.sw3d-loading div::after{content:"";position:absolute;inset:0;width:40%;background:var(--acc);border-radius:2px;
  animation:sw3dload 1.1s ease-in-out infinite}
@keyframes sw3dload{0%{transform:translateX(-100%)}100%{transform:translateX(250%)}}
.sw3d-err{font-size:14px;color:var(--ink2)}
@media (max-width:720px){
  .sw3d-hint{display:none}
  .sw3d{--row:54px}
  .sw3d-tabs{justify-content:flex-start}
  .sw3d-seg{gap:2px;padding:0 6px;margin:0 auto}
  .sw3d-tab{padding:0 9px 0 4px;font-size:12px;gap:6px;height:40px;border-radius:10px}
  .sw3d-tab img{width:36px;height:26px;border-radius:6px}
  .sw3d-legend{left:10px;top:10px;gap:9px;padding:0 9px;height:26px;font-size:11px}
  .sw3d-bar{bottom:10px;width:calc(100% - 20px);gap:8px;height:44px}
  .sw3d-lab,.sw3d-range.l,.sw3d-sep.l,.sw3d-time{display:none}
}
@media (max-width:420px){
  .sw3d-seg{padding:0 4px}
  .sw3d-tab{padding:0 7px 0 3px;gap:5px;font-size:11.5px}
  .sw3d-tab img{width:28px;height:22px;border-radius:5px}
}
@media (max-width:340px){.sw3d-tab img{display:none}.sw3d-tab{padding:0 8px}}
@media (prefers-reduced-motion:reduce){.sw3d *{transition:none!important;animation:none!important}}
`;
  function injectCSS() {
    if (document.getElementById('sw3d-css')) return;
    const s = document.createElement('style');
    s.id = 'sw3d-css';
    s.textContent = CSS;
    document.head.appendChild(s);
  }

  const ICON = {
    play: '<svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true"><path d="M3.5 2.2v9.6c0 .5.5.8.9.5l7.4-4.8c.4-.3.4-.8 0-1.1L4.4 1.7c-.4-.3-.9 0-.9.5z" fill="currentColor"/></svg>',
    pause: '<svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true"><rect x="3" y="2" width="2.8" height="10" rx="1" fill="currentColor"/><rect x="8.2" y="2" width="2.8" height="10" rx="1" fill="currentColor"/></svg>',
    camview: '<svg width="17" height="17" viewBox="0 0 17 17" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"><rect x="1.8" y="4.5" width="9.4" height="8" rx="1.8"/><path d="M11.2 7.4 15 5.4v6.2l-3.8-2z"/></svg>',
    reset: '<svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M2.8 8a5.2 5.2 0 1 0 1.6-3.75"/><path d="M2.6 2.6v2.9h2.9"/></svg>',
    moving: '<svg width="26" height="10" viewBox="0 0 26 10" aria-hidden="true"><defs><linearGradient id="sw3dg" x1="0" x2="1"><stop offset="0" stop-color="#FF8A5C" stop-opacity="0"/><stop offset="1" stop-color="#FF5A1F"/></linearGradient></defs><path d="M1 7.5C7 7.5 11 2.5 19 4.2" stroke="url(#sw3dg)" stroke-width="2" fill="none" stroke-linecap="round"/><circle cx="20.5" cy="4.5" r="3.2" fill="#FF5A1F" stroke="#fff" stroke-width="1.2"/></svg>',
    stat: '<svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true"><circle cx="5" cy="5" r="3.4" fill="#9AA4B2" stroke="#fff" stroke-width="1.2"/></svg>',
    cam: '<svg width="16" height="12" viewBox="0 0 16 12" aria-hidden="true" fill="none" stroke="#15161A" stroke-opacity=".75" stroke-width="1.2" stroke-linejoin="round"><path d="M1.5 6 14.5 1.5v9z"/><path d="M14.5 1.5v9"/></svg>',
    objtrk: '<svg width="30" height="10" viewBox="0 0 30 10" aria-hidden="true"><defs><linearGradient id="sw3drb" x1="0" x2="1"><stop offset="0" stop-color="#FF0029"/><stop offset=".2" stop-color="#FFB800"/><stop offset=".4" stop-color="#5CFF00"/><stop offset=".6" stop-color="#00FFB0"/><stop offset=".8" stop-color="#0057FF"/><stop offset="1" stop-color="#FF00BF"/></linearGradient></defs><path d="M1 8C9 8 14 2.5 29 3" stroke="url(#sw3drb)" stroke-width="2.4" fill="none" stroke-linecap="round"/><path d="M1 9.2C9 9.2 15 5 29 6.2" stroke="url(#sw3drb)" stroke-width="1.4" fill="none" stroke-linecap="round" opacity=".8"/></svg>',
    bgdot: '<svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true"><circle cx="5" cy="5" r="3.4" fill="#E9EDF2" stroke="#2A2C33" stroke-width="1"/></svg>',
  };

  // ------------------------------------------------------------------ shaders
  const CLOUD_VS = `
    attribute vec3 acol;
    attribute float asize;
    uniform float uSize, uScale, uMinPx, uMaxPx, uRefPx, uComp, uDesat, uLift, uFogNear, uFogFar, uTint;
    uniform vec3 uTintCol;
    varying vec3 vCol;
    varying float vFog;
    void main() {
      vec4 mv = modelViewMatrix * vec4(position, 1.0);
      gl_Position = projectionMatrix * mv;
      // perspective footprint, compressed above uRefPx (near points grow much slower than 1/z), then capped
      float p = asize * 1e-4 * uSize * uScale / max(-mv.z, 1e-4);
      if (p > uRefPx) p = uRefPx * pow(p / uRefPx, uComp);
      gl_PointSize = clamp(p, uMinPx, uMaxPx);
      vec3 c = acol;
      float l = dot(c, vec3(0.299, 0.587, 0.114));
      c = mix(c, vec3(l), uDesat);
      c = mix(c, vec3(1.0), uLift);
      c = mix(c, uTintCol, uTint);
      vCol = c;
      vFog = smoothstep(uFogNear, uFogFar, -mv.z);
    }`;
  const CLOUD_FS = `
    uniform vec3 uFogColor;
    uniform float uOpacity;
    varying vec3 vCol;
    varying float vFog;
    void main() {
      vec2 d = gl_PointCoord * 2.0 - 1.0;
      float r2 = dot(d, d);
      if (r2 > 1.0) discard;
      vec3 c = vCol * (1.05 - 0.14 * r2);
      gl_FragColor = vec4(mix(c, uFogColor, vFog * 0.55), uOpacity);
    }`;

  // instanced screen-space ribbons; per instance one segment A->B of a track at frame k (B at k+1)
  const RIBBON_VS = `
    attribute vec3 aA;
    attribute vec3 aB;
    attribute float aK;
    uniform float uT, uTail, uWHead, uWTail, uBias, uTimed;
    uniform vec2 uRes;
    varying float vAge;
    varying float vSide;
    varying float vW;
    #ifdef USE_TCOL
    attribute vec3 aC;
    varying vec3 vC;
    #endif
    void main() {
      #ifdef USE_TCOL
      vC = aC;
      #endif
      float f = uTimed > 0.5 ? clamp(uT - aK, 0.0, 1.0) : 1.0;
      vec3 B = mix(aA, aB, f);
      float along = position.x;
      float ageA = uT - aK;
      float ageB = uT - (aK + f);
      float age = uTimed > 0.5 ? mix(ageA, ageB, along) / max(uTail, 1e-3) : 0.0;
      bool vis = uTimed < 0.5 || (uT > aK && ageB < uTail && f > 0.0);
      vec4 a = modelViewMatrix * vec4(aA, 1.0);
      vec4 b = modelViewMatrix * vec4(B, 1.0);
      a.xyz *= (1.0 - uBias);
      b.xyz *= (1.0 - uBias);
      if (a.z > -1e-3 || b.z > -1e-3) vis = false;
      vec4 ca = projectionMatrix * a;
      vec4 cb = projectionMatrix * b;
      vec2 pa = ca.xy / ca.w * uRes * 0.5;
      vec2 pb = cb.xy / cb.w * uRes * 0.5;
      vec2 dir = pb - pa;
      float len = length(dir);
      dir = len > 1e-4 ? dir / len : vec2(1.0, 0.0);
      vec2 nrm = vec2(-dir.y, dir.x);
      float w = mix(uWHead, uWTail, clamp(age, 0.0, 1.0));
      float wd = max(w, 1.0);
      vW = w;
      vAge = age;
      float half_ = 0.5 * wd + 1.0;
      vSide = position.y * half_;
      vec4 c = along < 0.5 ? ca : cb;
      vec2 off = nrm * position.y * half_ + dir * (along < 0.5 ? -0.35 : 0.35);
      c.xy += off / (uRes * 0.5) * c.w;
      gl_Position = vis ? c : vec4(0.0, 0.0, 2.0, 1.0);
    }`;
  const RIBBON_FS = `
    uniform vec3 uColHead, uColTail;
    uniform float uOpacity, uFadePow, uFadeOn;
    varying float vAge;
    varying float vSide;
    varying float vW;
    #ifdef USE_TCOL
    uniform float uTailLift;
    varying vec3 vC;
    #endif
    void main() {
      if (vAge > 1.0) discard;
      float age = clamp(vAge, 0.0, 1.0);
      float wd = max(vW, 1.0);
      float edge = clamp(0.5 * wd + 0.5 - abs(vSide), 0.0, 1.0);
      float thin = clamp(vW, 0.0, 1.0);
      float fade = uFadeOn > 0.5 ? pow(1.0 - age, uFadePow) : 1.0;
      float alpha = fade * edge * thin * uOpacity;
      if (alpha < 0.004) discard;
      #ifdef USE_TCOL
      vec3 col = mix(vC, mix(vC, vec3(1.0), uTailLift), smoothstep(0.0, 0.7, age));
      #else
      vec3 col = mix(uColHead, uColTail, smoothstep(0.0, 0.7, age));
      #endif
      gl_FragColor = vec4(col, alpha);
    }`;

  // round markers with a ring
  const DOT_VS = `
    attribute float aAlpha;
    uniform float uPx, uBias;
    varying float vAlpha;
    #ifdef USE_TCOL
    attribute vec3 aFill;
    varying vec3 vFill;
    #endif
    void main() {
      #ifdef USE_TCOL
      vFill = aFill;
      #endif
      vec4 mv = modelViewMatrix * vec4(position, 1.0);
      mv.xyz *= (1.0 - uBias);
      gl_Position = projectionMatrix * mv;
      gl_PointSize = uPx;
      vAlpha = aAlpha;
      if (aAlpha < 0.01) gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
    }`;
  const DOT_FS = `
    uniform vec3 uFill, uRing;
    uniform float uPx, uRingPx, uOpacity;
    varying float vAlpha;
    #ifdef USE_TCOL
    varying vec3 vFill;
    #endif
    void main() {
      float r = length(gl_PointCoord - 0.5) * uPx;
      float R = 0.5 * uPx - 0.5;
      float outer = clamp(R - r + 0.5, 0.0, 1.0);
      float inner = clamp((R - uRingPx) - r + 0.5, 0.0, 1.0);
      if (outer <= 0.0) discard;
      #ifdef USE_TCOL
      vec3 fill = vFill;
      #else
      vec3 fill = uFill;
      #endif
      gl_FragColor = vec4(mix(uRing, fill, inner), outer * vAlpha * uOpacity);
    }`;

  // ------------------------------------------------------------------ data
  const cache = {};
  function b64ToBuf(b64) {
    const s = atob(b64);
    const n = s.length;
    const u8 = new Uint8Array(n);
    for (let i = 0; i < n; i++) u8[i] = s.charCodeAt(i);
    return u8.buffer;
  }
  function loadScript(src) {
    return new Promise((res, rej) => {
      const el = document.createElement('script');
      el.src = src;
      el.async = true;
      el.onload = () => res();
      el.onerror = () => rej(new Error('failed to load ' + src));
      document.head.appendChild(el);
    });
  }
  function loadClip(c) {
    if (cache[c.id]) return cache[c.id];
    const http = /^https?:$/.test(location.protocol);
    let p;
    if (http && c.bin && c.json) {
      p = Promise.all([fetch(c.json).then(r => r.json()), fetch(c.bin).then(r => r.arrayBuffer())])
        .then(([meta, buf]) => ({meta, buf, atlas: c.atlas}));
    } else {
      const have = () => window.SW3D_DATA && window.SW3D_DATA[c.id];
      p = (have() ? Promise.resolve() : loadScript(c.js)).then(() => {
        const d = have();
        if (!d) throw new Error('no data for ' + c.id);
        const out = {meta: d.meta, buf: b64ToBuf(d.b64), atlas: d.atlas};
        d.b64 = null;  // free the string
        return out;
      });
    }
    cache[c.id] = p.then(decode);
    return cache[c.id];
  }

  function decode(raw) {
    const {meta, buf} = raw;
    const L = {};
    for (const b of meta.layout) L[b.name] = b;
    const arr = (name, C) => new C(buf, L[name].offset, L[name].bytes / C.BYTES_PER_ELEMENT);
    const lo = meta.bbox_lo, hi = meta.bbox_hi;
    const sc = [0, 1, 2].map(i => (hi[i] - lo[i]) / 65534);
    const deq = (q) => {
      const out = new Float32Array(q.length);
      for (let i = 0; i < q.length; i += 3) {
        out[i] = lo[0] + q[i] * sc[0];
        out[i + 1] = lo[1] + q[i + 1] * sc[1];
        out[i + 2] = lo[2] + q[i + 2] * sc[2];
      }
      return out;
    };
    const T = meta.T;
    const trkQ = arr('trk_pos', Uint16Array);
    const kind = arr('trk_kind', Uint8Array);
    const n = kind.length;
    const trk = new Float32Array(n * T * 3);
    const valid = new Uint8Array(n * T);
    for (let i = 0; i < n * T; i++) {
      const q0 = trkQ[3 * i];
      if (q0 === 65535) continue;
      valid[i] = 1;
      trk[3 * i] = lo[0] + q0 * sc[0];
      trk[3 * i + 1] = lo[1] + trkQ[3 * i + 1] * sc[1];
      trk[3 * i + 2] = lo[2] + trkQ[3 * i + 2] * sc[2];
    }
    return {
      meta, T, n, kind, trk, valid,
      bgPos: deq(arr('bg_pos', Uint16Array)), bgRgb: arr('bg_rgb', Uint8Array),
      bgSize: L.bg_size ? arr('bg_size', Uint16Array) : new Uint16Array(L.bg_rgb.bytes / 3).fill(60),
      fgOff: arr('fg_off', Uint32Array), fgPos: deq(arr('fg_pos', Uint16Array)), fgRgb: arr('fg_rgb', Uint8Array),
      fgSize: L.fg_size ? arr('fg_size', Uint16Array) : new Uint16Array(L.fg_rgb.bytes / 3).fill(70),
      cams: arr('cam_c2w', Float32Array), atlasSrc: raw.atlas,
      trkCol: L.trk_col ? arr('trk_col', Uint8Array) : null,
    };
  }

  // ------------------------------------------------------------------ helpers
  function el(tag, cls, html) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (html != null) e.innerHTML = html;
    return e;
  }
  function setRangeFill(r) {
    const p = (r.value - r.min) / (r.max - r.min) * 100;
    r.style.setProperty('--p', p + '%');
  }

  // ------------------------------------------------------------------ viewer
  const LABELS = {'horsejump-high': 'Horse jump', 'car-roundabout': 'Roundabout', 'dogs-jump': 'Dogs jump',
    'motocross-jump': 'Motocross', 'dance-twirl': 'Dance twirl', 'lady-running': 'Running', 'car-shadow': 'Car'};
  // per-clip default-view tweaks (camel: static camera far behind, frame the tracks alone)
  // per-clip default-view tweaks (camel: static camera far behind, keep the walking camel near the centre)
  const VIEWS = {camel: {sceneW: 0.12, sceneQ: 0.55, margin: 0.55, el: 24, az: 34}, 'car-roundabout': {shift: -0.03},
    'horsejump-high': {sceneQ: 0.8, shift: -0.02}};
  // track / dot styling: STYLE_OLD = the original viewer, STYLE_COL = per-track colours (v5)
  // trail 'full' (v5): every object track from frame 0 to the current
  // frame, width tapering linearly from 0 at frame 0 to ribHead at the head, opaque, no head dots
  const STYLE_OLD = {trail: 'tail', fade: true, ribHead: 2.2, ribTail: 0.5, tailLift: 0, headPx: 5.6, headRing: 1.0, ringCol: '#ffffff',
    staPx: 3.6, staRing: 0.8, staOpacity: 0.8, fg: null, bg: null};
  // ribBias < 0 pushes the trails slightly behind the surfaces, so the object cloud covers its own trail
  const STYLE_COL = {trail: 'full', fade: false, ribBias: -0.004, ribHead: 1.6, ribTail: 0.0, tailLift: 0.0, headPx: 0, headRing: 1.0,
    ringCol: '#2A2C33',
    staPx: 3.8, staRing: 0.9, staOpacity: 0.9, staFill: '#E9EDF2',
    fg: {lift: 0.08, tint: 0.0, size: 4.6, minPx: 3.0, maxPx: 7.5, refPx: 4.2}, bg: null};
  function prettify(id) { const s = String(id).replace(/[-_]+/g, ' '); return s.charAt(0).toUpperCase() + s.slice(1); }

  function mountImpl(root, opts) {
    initThree();
    injectCSS();
    const base = opts.base || '';
    const clips = (opts.clips || []).map((c) => (typeof c === 'string' ? {id: c} : Object.assign({}, c)))
      .map((c) => Object.assign({label: LABELS[c.id] || prettify(c.id), js: base + c.id + '.js',
        thumb: base + c.id + '_thumb.jpg'}, c));
    const hadClass = root.classList.contains('sw3d');
    root.classList.add('sw3d');
    root.innerHTML = '';
    if (root.clientHeight < 40) root.classList.add('sw3d-noh');

    // tabs
    const tabsWrap = el('div', 'sw3d-tabs');
    const seg = el('div', 'sw3d-seg');
    seg.setAttribute('role', 'tablist');
    seg.setAttribute('aria-label', 'Scene');
    const tabs = clips.map((c, i) => {
      const b = el('button', 'sw3d-tab');
      b.type = 'button';
      b.setAttribute('role', 'tab');
      b.setAttribute('aria-selected', i === 0 ? 'true' : 'false');
      if (c.thumb) { const im = el('img'); im.src = c.thumb; im.alt = ''; b.appendChild(im); }
      b.appendChild(el('span', null, c.label));
      b.addEventListener('click', () => select(i));
      seg.appendChild(b);
      return b;
    });
    tabsWrap.appendChild(seg);

    // stage
    const stage = el('div', 'sw3d-stage');
    root.appendChild(stage);
    const canvas = el('canvas');
    canvas.tabIndex = 0;
    canvas.setAttribute('aria-label', 'Interactive 3D view of the lifted tracks. Drag to orbit.');
    stage.appendChild(canvas);
    const LEGEND_OLD = `<span>${ICON.moving}Moving</span><span>${ICON.stat}Static</span><span>${ICON.cam}Camera</span>`;
    const LEGEND_COL = `<span>${ICON.objtrk}Object tracks</span><span>${ICON.bgdot}Background</span><span>${ICON.cam}Camera</span>`;
    const legend = el('div', 'sw3d-legend sw3d-glass', LEGEND_OLD);
    stage.appendChild(legend);
    const hint = el('div', 'sw3d-hint sw3d-glass',
      `Drag to orbit · Right-drag to pan · ${IS_MAC ? '⌘' : 'Ctrl'} + scroll to zoom`);
    stage.appendChild(hint);
    const toast = el('div', 'sw3d-toast', `Hold ${IS_MAC ? '⌘' : 'Ctrl'} and scroll to zoom`);
    stage.appendChild(toast);
    const bar = el('div', 'sw3d-bar sw3d-glass');
    const playBtn = el('button', 'sw3d-btn sw3d-play', ICON.pause);
    playBtn.type = 'button';
    playBtn.setAttribute('aria-label', 'Pause');
    const tRange = el('input', 'sw3d-range t');
    Object.assign(tRange, {type: 'range', min: 0, max: 1, step: 0.01, value: 0});
    tRange.setAttribute('aria-label', 'Time');
    const tLab = el('span', 'sw3d-time', '0.0 s');
    const sep = el('span', 'sw3d-sep l');
    const trailLab = el('span', 'sw3d-lab', 'Trail');
    const lRange = el('input', 'sw3d-range l');
    Object.assign(lRange, {type: 'range', min: 0, max: 48, step: 1, value: 18});
    lRange.setAttribute('aria-label', 'Trail length');
    const sep2 = el('span', 'sw3d-sep');
    const resetBtn = el('button', 'sw3d-btn sw3d-icon', ICON.reset);
    resetBtn.type = 'button';
    resetBtn.title = 'Reset view';
    resetBtn.setAttribute('aria-label', 'Reset view');
    const camBtn = el('button', 'sw3d-btn sw3d-icon', ICON.camview);
    camBtn.type = 'button';
    camBtn.title = 'View through the input camera';
    camBtn.setAttribute('aria-label', 'View through the input camera');
    camBtn.setAttribute('aria-pressed', 'false');
    [playBtn, tRange, tLab, sep, trailLab, lRange, sep2, camBtn, resetBtn].forEach(e => bar.appendChild(e));
    stage.appendChild(bar);
    // scene switcher: a row of thumbnails under the canvas (the stage leaves var(--row) free at the bottom)
    if (clips.length > 1) { root.appendChild(tabsWrap); root.classList.add('sw3d-row'); }
    const loading = el('div', 'sw3d-loading', '<div></div>');
    stage.appendChild(loading);
    setRangeFill(lRange);

    // three
    let renderer;
    try {
      renderer = new THREE.WebGLRenderer({canvas, antialias: true, alpha: true, premultipliedAlpha: false, powerPreference: 'high-performance'});
    } catch (e) {
      loading.innerHTML = '<span class="sw3d-err">WebGL is not available in this browser.</span>';
      return null;
    }
    renderer.setClearColor(new THREE.Color(BG_HEX), 0);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(40, 16 / 9, 0.01, 200);
    const controls = new THREE.OrbitControls(camera, canvas);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.rotateSpeed = 0.55;
    controls.zoomSpeed = 0.7;
    controls.panSpeed = 0.7;
    controls.screenSpacePanning = true;
    controls.enableZoom = false;
    controls.enableKeys = false;

    const bgCol = new THREE.Color(BG_HEX);
    const uRes = new THREE.Vector2(1, 1);
    const shared = {uScale: {value: 1}, uRes: {value: uRes}};

    const state = {
      data: null, idx: -1, t: 0, playing: true, tail: 18, fps: 15, holdEnd: 0,
      autorot: !REDUCED, autoT: 0, interacted: false, visible: true, active: false,
      home: null, objs: [], frameShown: -1, scrub: false, wasPlaying: true, dist: 1, loopFade: 1,
    };

    // ---------- scene builders
    function cloudMat(o) {
      return new THREE.ShaderMaterial({
        uniforms: {
          uSize: {value: o.size}, uScale: shared.uScale, uMinPx: {value: o.minPx}, uMaxPx: {value: o.maxPx},
          uRefPx: {value: o.refPx}, uComp: {value: o.comp},
          uDesat: {value: o.desat}, uLift: {value: o.lift}, uTint: {value: o.tint || 0},
          uTintCol: {value: ORANGE.clone()}, uFogColor: {value: bgCol}, uFogNear: {value: 1}, uFogFar: {value: 4},
          uOpacity: {value: 1},
        },
        vertexShader: CLOUD_VS, fragmentShader: CLOUD_FS,
        userData: {px: {minPx: o.minPx, maxPx: o.maxPx, refPx: o.refPx}},
      });
    }
    function ribbonMat(o) {
      return new THREE.ShaderMaterial({
        uniforms: {
          uT: {value: 0}, uTail: {value: 24}, uWHead: {value: o.wHead}, uWTail: {value: o.wTail}, uBias: {value: o.bias || 0},
          uTimed: {value: o.timed ? 1 : 0}, uRes: shared.uRes, uColHead: {value: o.colHead}, uColTail: {value: o.colTail},
          uOpacity: {value: o.opacity}, uFadePow: {value: o.fadePow || 1.3}, uTailLift: {value: o.tailLift || 0},
          uFadeOn: {value: o.fade === false ? 0 : 1},
        },
        defines: o.perCol ? {USE_TCOL: ''} : {},
        vertexShader: RIBBON_VS, fragmentShader: RIBBON_FS, transparent: true, depthWrite: false,
      });
    }
    function ribbonGeo(A, B, K, Cc) {
      const g = new THREE.InstancedBufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(new Float32Array([0, -1, 0, 1, -1, 0, 0, 1, 0, 1, 1, 0]), 3));
      g.setIndex([0, 1, 2, 2, 1, 3]);
      g.setAttribute('aA', new THREE.InstancedBufferAttribute(A, 3));
      g.setAttribute('aB', new THREE.InstancedBufferAttribute(B, 3));
      g.setAttribute('aK', new THREE.InstancedBufferAttribute(K, 1));
      if (Cc) g.setAttribute('aC', new THREE.InstancedBufferAttribute(Cc, 3, true));
      g.instanceCount = K.length;
      return g;
    }
    function dotMat(o) {
      return new THREE.ShaderMaterial({
        uniforms: {
          uPx: {value: o.px}, uRingPx: {value: o.ring}, uFill: {value: o.fill}, uRing: {value: o.ringCol},
          uBias: {value: o.bias || 0}, uOpacity: {value: o.opacity || 1},
        },
        defines: o.perCol ? {USE_TCOL: ''} : {},
        vertexShader: DOT_VS, fragmentShader: DOT_FS, transparent: true, depthWrite: false,
      });
    }

    function clear() {
      for (const o of state.objs) {
        scene.remove(o);
        if (o.geometry) o.geometry.dispose();
        if (o.material) { if (o.material.map) o.material.map.dispose(); o.material.dispose(); }
      }
      state.objs = [];
    }
    function add(o, order) {
      o.frustumCulled = false;
      o.renderOrder = order;
      scene.add(o);
      state.objs.push(o);
      return o;
    }

    function build(d) {
      clear();
      const {meta, T, n, kind, trk, valid} = d;
      const tc = d.trkCol;  // per-track colours (v5) or null (old behaviour)
      const S = tc ? Object.assign({}, STYLE_COL, opts.style || {}) : STYLE_OLD;  // opts.style: tuning overrides
      state.style = S;
      legend.innerHTML = tc ? LEGEND_COL : LEGEND_OLD;
      state.fps = meta.fps || 15;
      // background cloud
      const gb = new THREE.BufferGeometry();
      gb.setAttribute('position', new THREE.BufferAttribute(d.bgPos, 3));
      gb.setAttribute('acol', new THREE.BufferAttribute(d.bgRgb, 3, true));
      gb.setAttribute('asize', new THREE.BufferAttribute(d.bgSize, 1, false));
      state.bgMat = cloudMat(Object.assign({size: 1.9, minPx: 1.4, maxPx: 4.8, refPx: 2.6, comp: 0.35, desat: 0.0, lift: 0.02},
        S.bg || {}));
      add(new THREE.Points(gb, state.bgMat), 0);
      // per-frame moving-object cloud (drawRange per frame)
      const gf = new THREE.BufferGeometry();
      gf.setAttribute('position', new THREE.BufferAttribute(d.fgPos, 3));
      gf.setAttribute('acol', new THREE.BufferAttribute(d.fgRgb, 3, true));
      gf.setAttribute('asize', new THREE.BufferAttribute(d.fgSize, 1, false));
      // moving object: true colour lifted towards white plus an orange tint, so dark objects (black car) read;
      // with per-track colours (v5) the object cloud keeps its true colours (slight lift, no tint)
      state.fgMat = cloudMat(Object.assign({size: 3.4, minPx: 2.6, maxPx: 6.5, refPx: 3.6, comp: 0.5, desat: 0.0, lift: 0.3,
        tint: 0.24}, S.fg || {}));
      state.fg = add(new THREE.Points(gf, state.fgMat), 1);
      gf.setDrawRange(0, 0);

      // moving tracks -> ribbons + head dots; static -> dots
      const segA = [], segB = [], segK = [], segC = [];
      const mov = [], sta = [];
      for (let j = 0; j < n; j++) (kind[j] ? mov : sta).push(j);
      for (const j of mov) {
        for (let t = 0; t < T - 1; t++) {
          const i0 = j * T + t, i1 = i0 + 1;
          if (!valid[i0] || !valid[i1]) continue;
          segA.push(trk[3 * i0], trk[3 * i0 + 1], trk[3 * i0 + 2]);
          segB.push(trk[3 * i1], trk[3 * i1 + 1], trk[3 * i1 + 2]);
          segK.push(t);
          if (tc) segC.push(tc[3 * j], tc[3 * j + 1], tc[3 * j + 2]);
        }
      }
      state.ribMat = ribbonMat({timed: true, wHead: S.ribHead, wTail: S.ribTail, colHead: ORANGE, colTail: ORANGE_LT,
        opacity: 0.95, bias: S.ribBias != null ? S.ribBias : 0.012, fadePow: 1.6, perCol: !!tc, tailLift: S.tailLift,
        fade: S.fade});
      add(new THREE.Mesh(ribbonGeo(new Float32Array(segA), new Float32Array(segB), new Float32Array(segK),
        tc ? new Uint8Array(segC) : null), state.ribMat), 3);

      state.mov = mov;
      state.sta = sta;
      const hg = new THREE.BufferGeometry();
      state.headPos = new Float32Array(mov.length * 3);
      state.headA = new Float32Array(mov.length);
      hg.setAttribute('position', new THREE.BufferAttribute(state.headPos, 3).setUsage(THREE.DynamicDrawUsage));
      hg.setAttribute('aAlpha', new THREE.BufferAttribute(state.headA, 1).setUsage(THREE.DynamicDrawUsage));
      if (tc) {
        const hc = new Uint8Array(mov.length * 3);
        mov.forEach((j, m) => { hc[3 * m] = tc[3 * j]; hc[3 * m + 1] = tc[3 * j + 1]; hc[3 * m + 2] = tc[3 * j + 2]; });
        hg.setAttribute('aFill', new THREE.BufferAttribute(hc, 3, true));
      }
      state.headGeo = hg;
      state.headMat = dotMat({px: S.headPx, ring: S.headRing, fill: ORANGE, ringCol: new THREE.Color(S.ringCol), bias: 0.014,
        perCol: !!tc});
      state.headPts = add(new THREE.Points(hg, state.headMat), 5);
      state.headPts.visible = S.headPx > 0;

      const sg = new THREE.BufferGeometry();
      const sp = new Float32Array(sta.length * 3);
      sta.forEach((j, k) => {
        for (let t = 0; t < T; t++) {
          const i = j * T + t;
          if (valid[i]) { sp.set([trk[3 * i], trk[3 * i + 1], trk[3 * i + 2]], 3 * k); break; }
        }
      });
      state.staA = new Float32Array(sta.length);
      sg.setAttribute('position', new THREE.BufferAttribute(sp, 3));
      sg.setAttribute('aAlpha', new THREE.BufferAttribute(state.staA, 1).setUsage(THREE.DynamicDrawUsage));
      state.staGeo = sg;
      state.staMat = dotMat({px: S.staPx, ring: S.staRing, fill: tc ? new THREE.Color(S.staFill) : STATIC_COL,
        ringCol: new THREE.Color(S.ringCol), bias: 0.01, opacity: S.staOpacity});
      add(new THREE.Points(sg, state.staMat), 4);

      if (S.trail === 'full') { lRange.max = T; state.tail = T; }
      else { lRange.max = 48; if (state.tail > 48) state.tail = 18; }
      lRange.value = state.tail;
      setRangeFill(lRange);
      buildCameras(d);
      state.frameShown = -1;
    }

    function frustumCorners(c2w, wImg, dep, aspect) {
      // camera looks along -z, y up; returns apex + 4 corners (TL, TR, BR, BL) in world
      const h = wImg / aspect;
      const loc = [[0, 0, 0], [-wImg / 2, h / 2, -dep], [wImg / 2, h / 2, -dep], [wImg / 2, -h / 2, -dep], [-wImg / 2, -h / 2, -dep]];
      return loc.map(([x, y, z]) => new THREE.Vector3(
        c2w[0] * x + c2w[1] * y + c2w[2] * z + c2w[3],
        c2w[4] * x + c2w[5] * y + c2w[6] * z + c2w[7],
        c2w[8] * x + c2w[9] * y + c2w[10] * z + c2w[11]));
    }
    function frustumSegs(P, A, B) {
      const e = [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1]];
      for (const [i, j] of e) { A.push(P[i].x, P[i].y, P[i].z); B.push(P[j].x, P[j].y, P[j].z); }
    }

    function buildCameras(d) {
      const {meta, T, cams} = d;
      const [W, H] = meta.img_wh;
      const aspect = W / H;
      // frustum size relative to the scene: image-plane width fixed, depth from the focal length
      const wImg = meta.frustum_w || 0.09 * state.sceneScale(d);
      const dep = wImg * meta.K[0] / W;
      state.fr = {wImg, dep, aspect};
      // camera path
      const A = [], B = [], K = [];
      const c = (t) => [cams[12 * t + 3], cams[12 * t + 7], cams[12 * t + 11]];
      let pathLen = 0;
      for (let t = 0; t < T - 1; t++) {
        const p = c(t), q = c(t + 1);
        A.push(...p); B.push(...q); K.push(t);
        pathLen += Math.hypot(q[0] - p[0], q[1] - p[1], q[2] - p[2]);
      }
      state.camPathMat = ribbonMat({timed: false, wHead: 1.6, wTail: 1.6, colHead: new THREE.Color(INK),
        colTail: new THREE.Color(INK), opacity: 0.32});
      if (A.length) add(new THREE.Mesh(ribbonGeo(new Float32Array(A), new Float32Array(B), new Float32Array(K)), state.camPathMat), 2);
      // ghost frustums along the path, spaced by travelled distance (at most 6)
      const GA = [], GB = [], GK = [];
      const nGhost = Math.min(6, Math.max(2, Math.round(pathLen / (0.6 * wImg))));
      for (let g = 0; g < nGhost; g++) {
        const t = Math.round(g * (T - 1) / Math.max(nGhost - 1, 1));
        frustumSegs(frustumCorners(cams.subarray(12 * t, 12 * t + 12), wImg, dep, aspect), GA, GB);
      }
      for (let i = 0; i < GA.length / 3; i++) GK.push(0);
      state.ghostMat = ribbonMat({timed: false, wHead: 1.1, wTail: 1.1, colHead: new THREE.Color(INK),
        colTail: new THREE.Color(INK), opacity: 0.16});
      add(new THREE.Mesh(ribbonGeo(new Float32Array(GA), new Float32Array(GB), new Float32Array(GK)), state.ghostMat), 2);
      // current frustum (updated per frame)
      state.curA = new Float32Array(8 * 3);
      state.curB = new Float32Array(8 * 3);
      state.curGeo = ribbonGeo(state.curA, state.curB, new Float32Array(8));
      state.curGeo.attributes.aA.setUsage(THREE.DynamicDrawUsage);
      state.curGeo.attributes.aB.setUsage(THREE.DynamicDrawUsage);
      state.curMat = ribbonMat({timed: false, wHead: 1.7, wTail: 1.7, colHead: new THREE.Color(INK),
        colTail: new THREE.Color(INK), opacity: 0.85});
      add(new THREE.Mesh(state.curGeo, state.curMat), 6);
      // image plane with the current frame
      const pg = new THREE.BufferGeometry();
      state.planePos = new Float32Array(12);
      pg.setAttribute('position', new THREE.BufferAttribute(state.planePos, 3).setUsage(THREE.DynamicDrawUsage));
      pg.setAttribute('uv', new THREE.BufferAttribute(new Float32Array([0, 1, 1, 1, 1, 0, 0, 0]), 2));
      pg.setIndex([0, 3, 1, 1, 3, 2]);
      state.planeGeo = pg;
      const pm = new THREE.MeshBasicMaterial({color: 0xffffff, transparent: true, opacity: 0.0, side: THREE.DoubleSide,
        depthWrite: false});
      state.planeMat = pm;
      add(new THREE.Mesh(pg, pm), 5.5);
      if (d.atlasSrc) {
        const img = new Image();
        img.onload = () => {
          if (state.data !== d) return;
          const tex = new THREE.Texture(img);
          tex.minFilter = THREE.LinearFilter;
          tex.magFilter = THREE.LinearFilter;
          tex.generateMipmaps = false;
          tex.encoding = THREE.LinearEncoding;
          const at = meta.atlas;
          tex.repeat.set(1 / at.cols, 1 / at.rows);
          tex.needsUpdate = true;
          pm.map = tex;
          pm.opacity = 0.96;
          pm.needsUpdate = true;
          state.frameShown = -1;
        };
        img.src = d.atlasSrc;
      }
    }

    state.sceneScale = (d) => {
      const v = d.meta.view;
      const dx = v.pos[0] - v.target[0], dy = v.pos[1] - v.target[1], dz = v.pos[2] - v.target[2];
      return Math.hypot(dx, dy, dz) * 0.6 + 0.4;
    };

    // ---------- per-frame updates
    function updateTime() {
      const d = state.data;
      if (!d) return;
      const {T, trk, valid} = d;
      const t = state.t;
      // heads and trails on the frame of the per-frame cloud (it only exists at integer frames): round(t)
      const ts = state.syncFrames === false ? t : Math.min(Math.round(t), T - 1);
      state.ribMat.uniforms.uT.value = ts;
      const full = state.style && state.style.trail === 'full';
      state.ribMat.uniforms.uTail.value = Math.max(full ? Math.min(state.tail, ts) : state.tail, 0.001);
      const lf = state.loopFade * state.loopFade * (3 - 2 * state.loopFade);
      state.ribMat.uniforms.uOpacity.value = state.tail > 0 ? lf : 0;
      state.headMat.uniforms.uOpacity.value = 0.25 + 0.75 * lf;
      const k = Math.min(Math.floor(ts), T - 1), f = ts - k;
      // heads
      const mov = state.mov, hp = state.headPos, ha = state.headA;
      for (let m = 0; m < mov.length; m++) {
        const i0 = mov[m] * T + k;
        const i1 = Math.min(i0 + 1, mov[m] * T + T - 1);
        let a = 0;
        if (valid[i0] && (f < 1e-3 || valid[i1])) {
          const g = valid[i1] ? f : 0;
          hp[3 * m] = trk[3 * i0] + (trk[3 * i1] - trk[3 * i0]) * g;
          hp[3 * m + 1] = trk[3 * i0 + 1] + (trk[3 * i1 + 1] - trk[3 * i0 + 1]) * g;
          hp[3 * m + 2] = trk[3 * i0 + 2] + (trk[3 * i1 + 2] - trk[3 * i0 + 2]) * g;
          a = 1;
        }
        ha[m] = a;
      }
      state.headGeo.attributes.position.needsUpdate = true;
      state.headGeo.attributes.aAlpha.needsUpdate = true;
      // static dots and frame-quantized things
      const kr = Math.min(Math.round(t), T - 1);
      if (kr !== state.frameShown) {
        state.frameShown = kr;
        const sa = state.staA;
        state.sta.forEach((j, s) => { sa[s] = valid[j * T + kr] ? 1 : 0; });
        state.staGeo.attributes.aAlpha.needsUpdate = true;
        const off = d.fgOff;
        state.fg.geometry.setDrawRange(off[kr], off[kr + 1] - off[kr]);
        // current frustum + image
        const P = frustumCorners(d.cams.subarray(12 * kr, 12 * kr + 12), state.fr.wImg, state.fr.dep, state.fr.aspect);
        const A = [], B = [];
        frustumSegs(P, A, B);
        state.curA.set(A);
        state.curB.set(B);
        state.curGeo.attributes.aA.needsUpdate = true;
        state.curGeo.attributes.aB.needsUpdate = true;
        // plane slightly in front of the frustum base
        const pp = state.planePos;
        for (let c = 0; c < 4; c++) {
          const Q = P[c + 1].clone().lerp(P[0], 0.004);
          pp[3 * c] = Q.x; pp[3 * c + 1] = Q.y; pp[3 * c + 2] = Q.z;
        }
        state.planeGeo.attributes.position.needsUpdate = true;
        const map = state.planeMat.map;
        if (map) {
          const at = d.meta.atlas;
          map.offset.set((kr % at.cols) / at.cols, 1 - (Math.floor(kr / at.cols) + 1) / at.rows);
        }
      }
      tRange.value = t;
      setRangeFill(tRange);
      tLab.textContent = (t / state.fps).toFixed(1) + ' s';
    }

    // ---------- camera
    // Default view: orbit offset (az, el in degrees) from the input camera's viewing direction, distance fitted so
    // that the moving tracks (and optionally the camera path) fill the frame.
    function computeHome(d, o) {
      if (o.pos && o.target) return {pos: o.pos, target: o.target, fov: o.fov || 40};
      // portrait canvases (phones): look down more steeply so the ground plane fills the height
      const portrait = (camera.aspect || 1.6) < 1;
      const az = THREE.MathUtils.degToRad(o.az != null ? o.az : 30);
      const el = THREE.MathUtils.degToRad((o.el != null ? o.el : 20) + (portrait ? 16 : 0));
      const fov = o.fov || 40;
      const margin = o.margin || 0.8;
      const {T, n, kind, trk, valid, cams} = d;
      const pts = [];
      const ctr = new THREE.Vector3();
      let cnt = 0;
      for (let j = 0; j < n; j++) {
        if (!kind[j]) continue;
        for (let t = 0; t < T; t += 2) {
          const i = j * T + t;
          if (!valid[i]) continue;
          const v = new THREE.Vector3(trk[3 * i], trk[3 * i + 1], trk[3 * i + 2]);
          pts.push(v);
          ctr.add(v);
          cnt++;
        }
      }
      if (!cnt) return d.meta.view;
      ctr.multiplyScalar(1 / cnt);
      // static cloud sample (robust scene bounds)
      const bgPts = [];
      const nb = d.bgPos.length / 3, step = Math.max(1, Math.floor(nb / 5000));
      for (let i = 0; i < nb; i += step) bgPts.push(new THREE.Vector3(d.bgPos[3 * i], d.bgPos[3 * i + 1], d.bgPos[3 * i + 2]));
      if (o.fit !== 'tracks' && bgPts.length) {
        const med = (k) => bgPts.map((p) => p.getComponent(k)).sort((a, b) => a - b)[Math.floor(bgPts.length / 2)];
        const sc = new THREE.Vector3(med(0), med(1), med(2));
        ctr.lerp(sc, o.sceneW != null ? o.sceneW : 0.45);
      }
      const cam0 = new THREE.Vector3(cams[3], cams[7], cams[11]);
      const camW = o.cam === false ? 0 : (o.camWeight != null ? o.camWeight : 0.0);
      const target = ctr.clone().lerp(cam0, camW);
      if (o.lift) target.y += o.lift;
      if (o.cam === true) for (let t = 0; t < T; t += Math.max(1, Math.floor(T / 12))) pts.push(new THREE.Vector3(cams[12 * t + 3], cams[12 * t + 7], cams[12 * t + 11]));
      const base = cam0.clone().sub(target).normalize();
      const dir = base.clone().applyAxisAngle(new THREE.Vector3(0, 1, 0), az);
      const right = new THREE.Vector3().crossVectors(new THREE.Vector3(0, 1, 0), dir).normalize();
      dir.applyAxisAngle(right, -el).normalize();
      const fwd = dir.clone().negate();
      const up = new THREE.Vector3().crossVectors(right, fwd).normalize();
      const r = new THREE.Vector3().crossVectors(fwd, up).normalize();
      const aspect = camera.aspect || 1.6;
      const tv = Math.tan(THREE.MathUtils.degToRad(fov) / 2) * margin, th = tv * aspect;
      // robust fit: 98th percentile of the required distance over the key points
      const need = pts.map((p) => {
        const q = p.clone().sub(target);
        const x = q.dot(r), y = q.dot(up), z = q.dot(dir);
        return Math.max(Math.abs(x) / th + z, Math.abs(y) / tv + z);
      }).sort((a, b) => a - b);
      let dist = need[Math.min(need.length - 1, Math.floor(0.98 * need.length))];
      if (o.fit !== 'tracks' && bgPts.length) {
        const tvb = Math.tan(THREE.MathUtils.degToRad(fov) / 2) * (o.sceneMargin || 1.0), thb = tvb * aspect;
        const nbd = bgPts.map((p) => {
          const q = p.clone().sub(target);
          const x = q.dot(r), y = q.dot(up), z = q.dot(dir);
          return Math.max(Math.abs(x) / thb + z, Math.abs(y) / tvb + z);
        }).sort((a, b) => a - b);
        dist = Math.max(dist, nbd[Math.min(nbd.length - 1, Math.floor((o.sceneQ || 0.85) * (portrait ? 0.85 : 1) * nbd.length))]);
      }
      dist = Math.max(dist, 0.25 * cam0.distanceTo(target)) * (o.dist || 1);
      const pos = target.clone().addScaledVector(dir, dist);
      const shift = portrait ? 0.04 : o.shift;
      if (shift) target.addScaledVector(up, shift * dist), pos.addScaledVector(up, shift * dist);
      return {pos: pos.toArray(), target: target.toArray(), fov};
    }
    function applyHome(animate) {
      const v = state.home;
      camera.fov = v.fov || 40;
      camera.updateProjectionMatrix();
      camera.position.fromArray(v.pos);
      controls.target.fromArray(v.target);
      camera.up.set(0, 1, 0);
      // the previous clip's orbit limits are still set here: clear them so they cannot clamp this clip's home view
      controls.minAzimuthAngle = -Infinity; controls.maxAzimuthAngle = Infinity;
      controls.minPolarAngle = 0; controls.maxPolarAngle = Math.PI;
      controls.minDistance = 0; controls.maxDistance = Infinity;
      controls.update();
      const off = new THREE.Vector3().subVectors(camera.position, controls.target);
      const dist = off.length();
      state.dist = dist;
      controls.minDistance = 0.18 * dist;
      controls.maxDistance = 3.2 * dist;
      // keep the orbit on the reconstructed side (around the input camera direction)
      const d = state.data;
      const c0 = new THREE.Vector3(d.cams[3], d.cams[7], d.cams[11]).sub(controls.target);
      const az0 = Math.atan2(c0.x, c0.z);
      controls.minAzimuthAngle = az0 - THREE.MathUtils.degToRad(85);
      controls.maxAzimuthAngle = az0 + THREE.MathUtils.degToRad(85);
      controls.minPolarAngle = THREE.MathUtils.degToRad(8);
      controls.maxPolarAngle = THREE.MathUtils.degToRad(115);
      const fogNear = dist * 1.4, fogFar = dist * 5.0;
      for (const m of [state.bgMat, state.fgMat]) { m.uniforms.uFogNear.value = fogNear; m.uniforms.uFogFar.value = fogFar; }
      state.homeAz = Math.atan2(off.x, off.z);
      state.homeOff = off.clone();
      state.autoT = 0;
      if (!animate) controls.update();
    }
    // ---------- input-camera view: fly to the input camera and follow it over time
    function inputPose(t) {
      const d = state.data, T = d.T, c = d.cams;
      const k = Math.min(Math.floor(t), T - 1), k1 = Math.min(k + 1, T - 1), f = t - k;
      const m0 = new THREE.Matrix4(), m1 = new THREE.Matrix4();
      const e0 = c.subarray(12 * k, 12 * k + 12), e1 = c.subarray(12 * k1, 12 * k1 + 12);
      m0.set(e0[0], e0[1], e0[2], e0[3], e0[4], e0[5], e0[6], e0[7], e0[8], e0[9], e0[10], e0[11], 0, 0, 0, 1);
      m1.set(e1[0], e1[1], e1[2], e1[3], e1[4], e1[5], e1[6], e1[7], e1[8], e1[9], e1[10], e1[11], 0, 0, 0, 1);
      const p0 = new THREE.Vector3(), p1 = new THREE.Vector3(), q0 = new THREE.Quaternion(), q1 = new THREE.Quaternion();
      const sc = new THREE.Vector3();
      m0.decompose(p0, q0, sc);
      m1.decompose(p1, q1, sc);
      const pos = p0.lerp(p1, f), q = q0.slerp(q1, f);
      const fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(q), up = new THREE.Vector3(0, 1, 0).applyQuaternion(q);
      const [W, H] = d.meta.img_wh;
      const fov = THREE.MathUtils.radToDeg(2 * Math.atan(H / 2 / d.meta.K[1]));
      return {pos, target: pos.clone().addScaledVector(fwd, state.dist), up, fov};
    }
    function setFov(f) {
      camera.fov = f;
      camera.updateProjectionMatrix();
      shared.uScale.value = uRes.y / (2 * Math.tan(THREE.MathUtils.degToRad(f) / 2));
    }
    function startFly(to, done) {
      state.fly = {t: 0, dur: 0.9, from: {pos: camera.position.clone(), target: controls.target.clone(),
        up: camera.up.clone(), fov: camera.fov}, to, done};
    }
    function stepFly(dt) {
      const F = state.fly;
      if (!F) return false;
      F.t = Math.min(1, F.t + dt / F.dur);
      const e = F.t < 0.5 ? 4 * F.t * F.t * F.t : 1 - Math.pow(-2 * F.t + 2, 3) / 2;
      const to = typeof F.to === 'function' ? F.to() : F.to;
      camera.position.copy(F.from.pos).lerp(to.pos, e);
      controls.target.copy(F.from.target).lerp(to.target, e);
      camera.up.copy(F.from.up).lerp(to.up, e).normalize();
      setFov(F.from.fov + (to.fov - F.from.fov) * e);
      camera.lookAt(controls.target);
      if (F.t >= 1) { state.fly = null; if (F.done) F.done(); }
      return true;
    }
    function setFollow(on) {
      if (!state.data || on === state.follow) return;
      state.follow = on;
      camBtn.setAttribute('aria-pressed', on ? 'true' : 'false');
      if (on) {
        state.interacted = true;
        startFly(() => inputPose(state.t), null);
      } else {
        state.fly = null;
        camera.up.set(0, 1, 0);
        const back = {pos: camera.position.clone(), target: controls.target.clone(), up: new THREE.Vector3(0, 1, 0),
          fov: state.home.fov || 40};
        startFly(back, null);
      }
    }
    function follow() {
      const P = inputPose(state.t);
      camera.position.copy(P.pos);
      controls.target.copy(P.target);
      camera.up.copy(P.up);
      if (Math.abs(camera.fov - P.fov) > 1e-3) setFov(P.fov);
      camera.lookAt(controls.target);
    }

    function sway(dt) {
      if (!state.autorot || state.interacted || !state.home) return;
      state.autoT += dt;
      const a = THREE.MathUtils.degToRad(state.homeOpts && state.homeOpts.sway != null ? state.homeOpts.sway : 14) * Math.sin(state.autoT * 2 * Math.PI / 22);
      const off = state.homeOff.clone().applyAxisAngle(new THREE.Vector3(0, 1, 0), a);
      camera.position.copy(controls.target).add(off);
    }

    // ---------- clip switching
    let token = 0;
    function select(i) {
      if (i === state.idx) return;
      state.idx = i;
      tabs.forEach((b, j) => b.setAttribute('aria-selected', j === i ? 'true' : 'false'));
      const my = ++token;
      loading.classList.remove('done');
      loadClip(clips[i]).then((d) => {
        if (my !== token) return;
        state.data = d;
        state.follow = false; state.fly = null; camBtn.setAttribute('aria-pressed', 'false'); camera.up.set(0, 1, 0);
        build(d);
        state.homeOpts = Object.assign({}, VIEWS[clips[i].id] || {}, opts.view || {}, clips[i].view || {});
        resize();
        state.home = computeHome(d, state.homeOpts);
        applyHome(false);
        tRange.max = d.T - 1;
        state.t = 0;
        state.holdEnd = 0;
        state.interacted = false;
        hint.classList.remove('off');
        clearTimeout(hintTimer);
        hintTimer = setTimeout(() => hint.classList.add('off'), 4000);
        updateTime();
        resize();
        loading.classList.add('done');
        // prefetch the others once idle
        setTimeout(() => clips.forEach((c, j) => { if (j !== i) loadClip(c).catch(() => {}); }), 800);
      }).catch((e) => {
        console.error(e);
        loading.innerHTML = '<span class="sw3d-err">Could not load this scene.</span>';
      });
    }

    // ---------- UI wiring
    function setPlaying(p) {
      state.playing = p;
      playBtn.innerHTML = p ? ICON.pause : ICON.play;
      playBtn.setAttribute('aria-label', p ? 'Pause' : 'Play');
    }
    playBtn.addEventListener('click', () => setPlaying(!state.playing));
    tRange.addEventListener('pointerdown', () => { if (!state.scrub) { state.scrub = true; state.wasPlaying = state.playing; setPlaying(false); } });
    const endScrub = () => { if (state.scrub) { state.scrub = false; if (state.wasPlaying) setPlaying(true); } };
    tRange.addEventListener('pointerup', endScrub);
    tRange.addEventListener('change', endScrub);
    tRange.addEventListener('input', () => { state.t = parseFloat(tRange.value); state.holdEnd = 0; state.loopFade = 1; updateTime(); });
    lRange.addEventListener('input', () => { state.tail = parseFloat(lRange.value); setRangeFill(lRange); updateTime(); });
    camBtn.addEventListener('click', () => setFollow(!state.follow));
    resetBtn.addEventListener('click', () => {
      if (!state.home) return;
      if (state.follow) { state.follow = false; camBtn.setAttribute('aria-pressed', 'false'); }
      state.fly = null;
      camera.up.set(0, 1, 0);
      setFov(state.home.fov || 40);
      state.interacted = false;
      state.autorot = !REDUCED;
      applyHome(false);
      hint.classList.remove('off');
      clearTimeout(hintTimer);
      hintTimer = setTimeout(() => hint.classList.add('off'), 4000);
    });
    let hintTimer = 0;
    function userTouched() {
      if (!state.interacted) {
        state.interacted = true;
        clearTimeout(hintTimer);
        hintTimer = setTimeout(() => hint.classList.add('off'), 2500);
      }
    }
    canvas.addEventListener('pointerdown', () => {
      userTouched(); state.active = true; canvas.classList.add('drag');
      if (state.follow || state.fly) { state.follow = false; state.fly = null; camBtn.setAttribute('aria-pressed', 'false');
        camera.up.set(0, 1, 0); setFov(state.home.fov || 40); }
    });
    const onUp = () => canvas.classList.remove('drag');
    window.addEventListener('pointerup', onUp);
    stage.addEventListener('pointerleave', () => { state.active = false; });
    canvas.addEventListener('contextmenu', (e) => e.preventDefault());
    let toastTimer = 0;
    stage.addEventListener('wheel', (e) => {
      const zoom = e.ctrlKey || e.metaKey || state.active;
      controls.enableZoom = zoom;
      if (zoom) {
        userTouched();
        if (e.ctrlKey || e.metaKey) e.preventDefault();
      } else if (e.target === canvas) {
        toast.classList.add('on');
        clearTimeout(toastTimer);
        toastTimer = setTimeout(() => toast.classList.remove('on'), 1100);
      }
    }, {capture: true, passive: false});
    canvas.addEventListener('keydown', (e) => {
      if (e.key === ' ') { e.preventDefault(); setPlaying(!state.playing); }
    });
    controls.addEventListener('start', userTouched);

    // ---------- sizing / visibility
    function resize() {
      const r = stage.getBoundingClientRect();
      const w = Math.max(1, Math.round(r.width)), h = Math.max(1, Math.round(r.height));
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      renderer.setPixelRatio(dpr);
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      uRes.set(w * dpr, h * dpr);
      shared.uScale.value = (h * dpr) / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2));
      const px = (v) => v * dpr;
      // keep the default view fitted to the container until the user takes over
      if (state.home && state.data && !state.interacted && !state.follow && !state.fly && state.lastAspect &&
          Math.abs(camera.aspect - state.lastAspect) > 0.02) {
        state.home = computeHome(state.data, state.homeOpts || {});
        applyHome(false);
      }
      state.lastAspect = camera.aspect;
      if (state.headMat) {
        const S = state.style || STYLE_OLD;
        state.headMat.uniforms.uPx.value = px(S.headPx);
        state.headMat.uniforms.uRingPx.value = px(S.headRing);
        state.staMat.uniforms.uPx.value = px(S.staPx);
        state.staMat.uniforms.uRingPx.value = px(S.staRing);
        state.ribMat.uniforms.uWHead.value = px(S.ribHead);
        state.ribMat.uniforms.uWTail.value = px(S.ribTail);
        state.camPathMat.uniforms.uWHead.value = state.camPathMat.uniforms.uWTail.value = px(1.4);
        state.ghostMat.uniforms.uWHead.value = state.ghostMat.uniforms.uWTail.value = px(1.0);
        state.curMat.uniforms.uWHead.value = state.curMat.uniforms.uWTail.value = px(1.6);
        for (const m of [state.bgMat, state.fgMat]) {
          const b = m.userData.px;
          m.uniforms.uMinPx.value = px(b.minPx);
          m.uniforms.uMaxPx.value = px(b.maxPx);
          m.uniforms.uRefPx.value = px(b.refPx);
        }
      }
    }
    let ro = null, io = null;
    if (window.ResizeObserver) { ro = new ResizeObserver(resize); ro.observe(stage); }
    else window.addEventListener('resize', resize);
    if (window.IntersectionObserver) {
      io = new IntersectionObserver((ents) => { for (const e of ents) state.visible = e.isIntersecting; },
        {rootMargin: '200px 0px'});
      io.observe(stage);
    }
    select(0);

    // ---------- loop
    let last = performance.now();
    const stats = {frames: 0, t0: performance.now(), fps: 0};
    let raf = 0, dead = false;
    function loop(now) {
      if (dead) return;
      raf = requestAnimationFrame(loop);
      const dt = Math.min((now - last) / 1000, 0.1);
      last = now;
      if (!state.visible || document.hidden || !state.data) return;
      if (state.playing && !state.scrub) {
        const T = state.data.T;
        if (state.holdEnd > 0) {
          state.holdEnd -= dt;
          // trails fade out during the end hold, then the loop restarts
          state.loopFade = Math.max(0, Math.min(1, (state.holdEnd - 0.15) / 0.6));
          if (state.holdEnd <= 0) {
            state.t = 0; state.loopFade = 0;
            // finished: go on to the next clip (keeps looping when there is only one)
            if (clips.length > 1) { select((state.idx + 1) % clips.length); return; }
          }
        } else {
          state.t += dt * state.fps;
          state.loopFade = Math.min(1, state.loopFade + dt / 0.35);
          if (state.t >= T - 1) { state.t = T - 1; state.holdEnd = 1.1; }
        }
        updateTime();
      } else if (state.loopFade < 1) {
        state.loopFade = 1;
        updateTime();
      }
      const following = state.follow && !state.fly;
      if (following) follow();
      else if (!stepFly(dt)) { sway(dt); controls.update(); }
      const hideCur = state.follow ? 1 : 0;
      state.curFade = (state.curFade || 0) + (hideCur - (state.curFade || 0)) * Math.min(1, dt * 6);
      if (state.curMat) {
        state.curMat.uniforms.uOpacity.value = 0.85 * (1 - state.curFade);
        state.planeMat.opacity = state.planeMat.map ? 0.96 * (1 - state.curFade) : 0;
        state.camPathMat.uniforms.uOpacity.value = 0.32 * (1 - state.curFade);
        state.ghostMat.uniforms.uOpacity.value = 0.16 * (1 - state.curFade);
      }
      renderer.render(scene, camera);
      stats.frames++;
      if (now - stats.t0 > 1000) { stats.fps = stats.frames * 1000 / (now - stats.t0); stats.frames = 0; stats.t0 = now; }
    }
    raf = requestAnimationFrame(loop);
    resize();

    const api = {
      select, state, camera, controls, renderer, stats,
      setTime(t) { state.t = t; state.holdEnd = 0; state.loopFade = 1; updateTime(); },
      setPlaying, setTail(v) { state.tail = v; lRange.value = v; setRangeFill(lRange); updateTime(); },
      renderNow() { if (state.follow) follow(); else controls.update(); renderer.render(scene, camera); },
      setFollow, follow() { setFollow(true); state.fly = null; follow(); },
      ready() { return !!state.data && loading.classList.contains('done'); },
      destroy() {
        if (dead) return;
        dead = true;
        token++;
        cancelAnimationFrame(raf);
        clearTimeout(hintTimer);
        clearTimeout(toastTimer);
        if (ro) ro.disconnect(); else window.removeEventListener('resize', resize);
        if (io) io.disconnect();
        window.removeEventListener('pointerup', onUp);
        controls.dispose();
        clear();
        renderer.dispose();
        if (renderer.forceContextLoss) renderer.forceContextLoss();
        root.innerHTML = '';
        root.classList.remove('sw3d-noh', 'sw3d-row');
        if (!hadClass) root.classList.remove('sw3d');
        if (root.swViewer === api) root.swViewer = null;
      },
    };
    root.swViewer = api;
    return api;
  }

  // ------------------------------------------------------------------ dependencies + public API
  function loadOnce(src, test) {
    if (test()) return Promise.resolve();
    const key = '__sw3dLoad_' + src;
    if (!window[key]) window[key] = loadScript(src);
    return window[key];
  }
  function ensureDeps() {
    const v = SCRIPT_SRC ? SCRIPT_SRC.replace(/[^/]*$/, '') + 'vendor/' : 'assets/vendor/';
    return loadOnce(v + 'three.min.js', () => !!window.THREE)
      .then(() => loadOnce(v + 'OrbitControls.js', () => !!(window.THREE && window.THREE.OrbitControls)));
  }
  function mount(root, opts) {
    opts = opts || {};
    if (window.THREE && window.THREE.OrbitControls) return mountImpl(root, opts);
    // deps not on the page yet: return a handle now, mount once they have loaded
    let inner = null, gone = false;
    const handle = {
      destroy() { gone = true; if (inner) inner.destroy(); },
      ready() { return !!inner && inner.ready(); },
      get inner() { return inner; },
    };
    ensureDeps().then(() => { if (!gone) { inner = mountImpl(root, opts); if (inner) Object.assign(handle, inner, {destroy: handle.destroy}); } })
      .catch((e) => console.error('SWViewer3D:', e));
    return handle;
  }
  window.SWViewer3D = {mount};
})();
