/* CoWTracker2 homepage: side-by-side comparison videos (one mp4 per clip, both panels in it) with a clip switcher.
 * Markup: <figure data-sw-pair data-base data-clips data-titles data-aspects> with .pair-stage > video.pair-video.
 * Plays only while on screen and moves on to the next clip when one ends; click toggles pause. Reuses the .swc-thumb / .swc-label styles of compare.css. */
(function () {
  "use strict";

  function el(tag, cls, attrs) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (attrs) for (var k in attrs) e.setAttribute(k, attrs[k]);
    return e;
  }

  function init(root) {
    var base = root.getAttribute("data-base") || "";
    var clips = (root.getAttribute("data-clips") || "").split(",").filter(Boolean);
    var titles = (root.getAttribute("data-titles") || "").split(",");
    var aspects = (root.getAttribute("data-aspects") || "").split(",");
    var stacked = (root.getAttribute("data-stacked") || "").split(",");
    var aspectsV = (root.getAttribute("data-aspects-stacked") || "").split(",");
    var captions = (root.getAttribute("data-captions") || "").split("|");
    var cap = null;
    var mq = window.matchMedia ? window.matchMedia("(max-width: 640px)") : null;
    var stage = root.querySelector(".pair-stage");
    var video = root.querySelector("video.pair-video");
    if (!stage || !video || !clips.length) return;
    var inView = false, userPaused = false, cur = -1, btns = [];
    // several clips: play each once, then move on to the next (wrapping); a single clip keeps looping
    video.loop = clips.length < 2;
    video.addEventListener("ended", function () {
      if (clips.length > 1) select((cur + 1) % clips.length);
    });

    function play() {
      if (!inView || userPaused) return;
      try {
        var p = video.play();
        if (p && p.catch) p.catch(function () {});
      } catch (e) {}
    }

    function select(i, force) {
      if (i === cur && !force) return;
      cur = i;
      var si = stacked.indexOf(clips[i]);
      var v = !!(mq && mq.matches && si >= 0 && aspectsV[si]);
      var a = v ? aspectsV[si] : aspects[i] || "";
      if (cap) cap.textContent = captions[i] || "";
      if (a) stage.style.aspectRatio = a.replace("/", " / ");
      root.classList.toggle("is-stacked", v);
      var name = base + clips[i] + (v ? "_v" : "");
      video.poster = name + ".jpg";
      video.src = name + ".mp4";
      video.load();
      for (var j = 0; j < btns.length; j++) {
        btns[j].classList.toggle("is-active", j === i);
        btns[j].setAttribute("aria-pressed", j === i ? "true" : "false");
      }
      play();
    }

    if (captions.join("")) {
      cap = el("p", "pair-cap", { "aria-live": "polite" });
      root.appendChild(cap);
    }
    if (clips.length > 1) {
      var bar = el("div", "swc-thumbs", { role: "group", "aria-label": "Choose a video" });
      clips.forEach(function (c, i) {
        var b = el("button", "swc-thumb", { type: "button", "aria-pressed": "false", "aria-label": titles[i] || c });
        var img = el("img", "", { src: base + c + "_thumb.jpg", alt: "", loading: "lazy" });
        var cap = el("span", "swc-thumb-title");
        cap.textContent = titles[i] || c;
        b.appendChild(img);
        b.appendChild(cap);
        b.addEventListener("click", function () { userPaused = false; root.classList.remove("is-paused"); select(i); });
        bar.appendChild(b);
        btns.push(b);
      });
      root.appendChild(bar);
    }

    stage.addEventListener("click", function () {
      if (video.paused) {
        userPaused = false;
        root.classList.remove("is-paused");
        play();
      } else {
        userPaused = true;
        root.classList.add("is-paused");
        video.pause();
      }
    });

    if (typeof IntersectionObserver === "function") {
      new IntersectionObserver(function (entries) {
        entries.forEach(function (e) {
          inView = e.isIntersecting;
          if (inView) play();
          else video.pause();
        });
      }, { rootMargin: "80px 0px", threshold: 0.15 }).observe(stage);
    } else {
      inView = true;
    }
    select(0);
    if (mq) {
      var onMq = function () { select(cur, true); };
      if (mq.addEventListener) mq.addEventListener("change", onMq);
      else if (mq.addListener) mq.addListener(onMq);
    }
  }

  function boot() {
    var roots = document.querySelectorAll("[data-sw-pair]");
    for (var i = 0; i < roots.length; i++) {
      try { init(roots[i]); } catch (e) { if (window.console) console.error("pair init failed", e); }
    }
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();
