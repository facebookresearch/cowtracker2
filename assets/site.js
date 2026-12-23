/* CoWTracker2 project page: off-screen video pausing, lazy 3D viewer mounts, BibTeX copy. No storage, no network. */
(function () {
  "use strict";
  var hasIO = typeof IntersectionObserver === "function";

  // Autoplay videos (the comparison slider manages its own): play only while on screen. Videos that have not loaded
  // yet start at most MAX_LOADING at a time, in page order, so a grid coming into view does not open ten downloads
  // at once (each would crawl); a video that already has data just plays.
  function initVideos() {
    var vids = Array.prototype.slice.call(document.querySelectorAll("video.av"));
    if (!hasIO) return;
    var MAX_LOADING = 2, loading = 0, queue = [], visible = new Set();
    function play(v) {
      try { var p = v.play(); if (p && p.catch) p.catch(function () {}); } catch (err) {}
    }
    function pump() {
      queue.sort(function (a, b) { return vids.indexOf(a) - vids.indexOf(b); });
      while (loading < MAX_LOADING && queue.length) {
        var v = queue.shift();
        if (!visible.has(v) || v.__swReady) continue;
        loading++;
        v.__swLoading = true;
        var done = (function (vv) {
          return function () {
            if (!vv.__swLoading) return;
            vv.__swLoading = false; vv.__swReady = true; loading--; pump();
          };
        })(v);
        v.addEventListener("canplay", done, { once: true });
        v.addEventListener("error", done, { once: true });
        setTimeout(done, 8000);  // never let one stalled video block the queue
        play(v);
      }
    }
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        var v = e.target;
        if (e.isIntersecting) {
          visible.add(v);
          if (v.__swReady || v.readyState >= 3) { v.__swReady = true; play(v); }
          else if (!v.__swLoading && queue.indexOf(v) < 0) queue.push(v);
        } else {
          visible.delete(v);
          try { v.pause(); } catch (err) {}
        }
      });
      pump();
    }, { rootMargin: "60px 0px", threshold: 0 });
    for (var i = 0; i < vids.length; i++) io.observe(vids[i]);
  }

  // 3D viewers: mount when the box comes within 300 px of the viewport; the poster stays until then.
  function mountViewer(box) {
    var api = window[box.getAttribute("data-api")];
    var poster = box.querySelector(".viewer-poster");
    var note = poster && poster.querySelector("span");
    if (!api || typeof api.mount !== "function") {
      if (note) note.textContent = "3D viewer unavailable";
      return;
    }
    try {
      var opts = JSON.parse(box.getAttribute("data-opts") || "{}");
      box.__swViewer = api.mount(box, opts);
      if (poster) {
        setTimeout(function () {
          poster.classList.add("is-hidden");
          setTimeout(function () {
            if (poster.parentNode) poster.parentNode.removeChild(poster);
          }, 500);
        }, 400);
      }
    } catch (err) {
      if (note) note.textContent = "3D viewer unavailable";
      if (window.console) console.error("3D viewer mount failed", err);
    }
  }

  function initViewers() {
    var boxes = document.querySelectorAll(".viewer-box[data-api]");
    if (!hasIO) {
      for (var i = 0; i < boxes.length; i++) mountViewer(boxes[i]);
      return;
    }
    var io = new IntersectionObserver(function (entries, obs) {
      entries.forEach(function (e) {
        if (!e.isIntersecting) return;
        obs.unobserve(e.target);
        mountViewer(e.target);
      });
    }, { rootMargin: "300px 0px" });
    for (var j = 0; j < boxes.length; j++) io.observe(boxes[j]);
  }

  // BibTeX copy button.
  function initCopy() {
    var btn = document.getElementById("copyBib");
    var pre = document.getElementById("bibText");
    if (!btn || !pre) return;
    function flash(ok) {
      btn.textContent = ok ? "Copied" : "Select and copy";
      btn.classList.toggle("done", ok);
      setTimeout(function () { btn.textContent = "Copy"; btn.classList.remove("done"); }, 1600);
    }
    function legacy(text) {
      try {
        var ta = document.createElement("textarea");
        ta.value = text;
        ta.setAttribute("readonly", "");
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        var ok = document.execCommand("copy");
        document.body.removeChild(ta);
        return ok;
      } catch (err) {
        return false;
      }
    }
    btn.addEventListener("click", function () {
      var text = pre.textContent;
      try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(text).then(function () { flash(true); }, function () { flash(legacy(text)); });
          return;
        }
      } catch (err) {}
      flash(legacy(text));
    });
  }

  function init() {
    try { initVideos(); } catch (e) {}
    try { initViewers(); } catch (e) {}
    try { initCopy(); } catch (e) {}
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
