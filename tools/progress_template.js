// Generated into assets/progress.js by tools/build_inference_map.py. Do not edit assets/progress.js by hand.
// Keeps written-but-locked topics out of reach until the capstone engine needs them:
// links to a locked topic are disabled, Previous/Next skip over it, and opening one directly shows a cover.
(function () {
  var ORDER = __ORDER__;
  var LOCK_TITLE = "Locked for now. It unlocks when your engine needs it.";
  var locked = {};
  ORDER.forEach(function (t) { if (t.locked) locked[t.file] = true; });

  function fileOf(href) {
    if (!href || /^[a-z]+:/i.test(href)) return "";
    return href.split("#")[0].split("?")[0].split("/").pop();
  }

  var css = document.createElement("style");
  css.textContent =
    ".ll-locked{color:var(--faint);cursor:default;text-decoration:none}" +
    ".ll-cover{position:fixed;inset:0;z-index:50;background:var(--bg);display:flex;align-items:center;justify-content:center;padding:32px}" +
    ".ll-cover div{max-width:520px}" +
    ".ll-cover h2{margin:0 0 10px;font-size:24px;color:var(--ink)}" +
    ".ll-cover p{color:var(--soft);margin:0 0 18px;line-height:1.6}" +
    ".ll-cover a{color:var(--ink)}" +
    ".ll-cover button{background:none;border:none;padding:0;margin-left:18px;color:var(--faint);font:inherit;font-size:14px;text-decoration:underline;cursor:pointer}";
  document.head.appendChild(css);

  var here = fileOf(location.pathname);
  var idx = -1;
  ORDER.forEach(function (t, i) { if (t.file === here) idx = i; });

  // Previous / Next: jump over locked topics.
  var nav = document.querySelector(".next");
  if (nav && idx >= 0) {
    nav.querySelectorAll("a").forEach(function (a) {
      var f = fileOf(a.getAttribute("href"));
      if (!locked[f]) return;
      var forward = a.style.textAlign === "right";
      var j = idx, target = null;
      while (true) {
        j += forward ? 1 : -1;
        if (j < 0 || j >= ORDER.length) break;
        if (!ORDER[j].locked) { target = ORDER[j]; break; }
      }
      var b = a.querySelector("b");
      if (target) {
        a.setAttribute("href", target.file);
        if (b) b.textContent = target.label;
      } else {
        a.setAttribute("href", "../inference.html");
        if (b) b.textContent = "Back to the topic map";
      }
    });
  }

  // Every other link to a locked topic becomes plain text.
  document.querySelectorAll("a[href]").forEach(function (a) {
    if (!locked[fileOf(a.getAttribute("href"))]) return;
    var s = document.createElement("span");
    s.className = "ll-locked";
    s.title = LOCK_TITLE;
    s.innerHTML = a.innerHTML;
    a.replaceWith(s);
  });

  // Opening a locked topic directly shows a cover.
  if (locked[here]) {
    var cover = document.createElement("div");
    cover.className = "ll-cover";
    cover.innerHTML =
      "<div><h2>This topic is locked for now</h2>" +
      "<p>It is written, but your engine doesn't need it yet. It unlocks when you reach the step that uses it, " +
      "so you can stay focused on what you're building right now.</p>" +
      "<a href=\"../inference.html\">Back to the topic map</a><button type=\"button\">Show it anyway</button></div>";
    document.body.appendChild(cover);
    cover.querySelector("button").addEventListener("click", function () { cover.remove(); });
  }
})();
