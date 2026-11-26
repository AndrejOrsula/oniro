// Show the WebGL2 notice when egui cannot create its rendering context.
(function () {
  var ok = false;
  try { ok = !!document.createElement("canvas").getContext("webgl2"); } catch (e) { ok = false; }
  if (!ok) {
    var c = document.getElementById("egui_canvas"); if (c) c.style.display = "none";
    var w = document.getElementById("webgl-warning"); if (w) w.style.display = "flex";
  }
})();
