// Live texture wrap client: capture a frame, POST it, draw the textured frame that comes back.
// One request is in flight at a time, so a slow server makes us skip frames like a live camera.
(() => {
  const $ = (id) => document.getElementById(id);
  const src = $("src"), pip = $("pip"), out = $("out"), octx = out.getContext("2d");
  const cap = document.createElement("canvas"), cctx = cap.getContext("2d");
  const ui = {
    stage: $("stage"), pill: $("pill"), pillText: $("pill-text"), busy: $("busy"), busySub: $("busy-sub"),
    empty: $("empty"), msg: $("msg"), fps: $("fps"), prompt: $("prompt"), next: $("next"),
    texture: $("texture"), scale: $("scale"), scaleVal: $("scale-val"), opacity: $("opacity"),
    opacityVal: $("opacity-val"), mirror: $("mirror"), points: $("points"), showPip: $("show-pip"),
    width: $("width"), depthModel: $("depth-model"), tracker: $("tracker"), demoField: $("demo-field"), demoClip: $("demo-clip"),
  };
  let source = null, stream = null, running = false, status = null, lastShown = 0, fpsEma = 0;
  let pending = false, errorShown = false, inUse = false;
  // one tab drives the server's session; this id tells the server which tab we are
  const clientId = (crypto.randomUUID && crypto.randomUUID()) || String(Math.random()).slice(2);
  const hdr = (extra) => ({ "X-Client": clientId, ...(extra || {}) });

  const fmt = (v) => (v == null || Number.isNaN(v) ? "—" : `${v.toFixed(1)} ms`);
  const post = (url, body) => fetch(url, {
    method: "POST", headers: hdr({ "Content-Type": "application/json" }), body: JSON.stringify(body || {}),
  }).then(async (r) => {
    const data = await r.json().catch(() => ({}));
    if (r.status === 409 && data.in_use) showInUse(true);
    return { ok: r.ok, data };
  });

  function showInUse(on) {
    inUse = on;
    $("in-use").hidden = !on;
    if (on) ui.fps.textContent = "— fps";
  }

  function say(text, isError = false) {
    ui.msg.textContent = text || "";
    ui.msg.classList.toggle("error", !!isError);
  }

  function mirrored() { return source === "webcam" && ui.mirror.checked; }

  function applyMirror() {
    out.classList.toggle("mirror", mirrored());
    pip.classList.toggle("mirror", mirrored());
  }

  // --- sources --------------------------------------------------------------------
  async function useSource(kind) {
    stopSource();
    source = kind;
    document.querySelectorAll(".seg-btn").forEach((b) =>
      b.setAttribute("aria-selected", String(b.dataset.source === kind)));
    ui.demoField.hidden = kind !== "demo";
    try {
      if (kind === "webcam") {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false,
        });
        src.srcObject = stream; pip.srcObject = stream;
      } else {
        const url = `/demo/${encodeURIComponent(ui.demoClip.value || "car-roundabout")}.mp4`;
        say("Preparing the demo clip…");
        src.src = url; pip.src = url; src.loop = pip.loop = true;
      }
      await src.play();
      pip.play().catch(() => {});
      ui.empty.hidden = true;
      applyMirror();
      say(status ? status.message : "");
      if (!running) { running = true; requestAnimationFrame(loop); }
    } catch (e) {
      say(kind === "webcam"
        ? `Could not open the webcam (${e.name}). Allow camera access for this page, or use the demo clip.`
        : `Could not play the demo clip: ${e.message}`, true);
      ui.empty.hidden = false;
      source = null;
    }
  }

  function stopSource() {
    if (stream) stream.getTracks().forEach((t) => t.stop());
    stream = null;
    for (const v of [src, pip]) { v.pause(); v.srcObject = null; v.removeAttribute("src"); v.load(); }
  }

  // --- frame loop -----------------------------------------------------------------
  async function loop() {
    if (!running) return;
    if (!source) ui.fps.textContent = "— fps";
    if (!source || inUse || src.readyState < 2 || pending) { requestAnimationFrame(loop); return; }
    const w = Number(ui.width.value), vw = src.videoWidth, vh = src.videoHeight;
    if (!vw || !vh) { requestAnimationFrame(loop); return; }
    const h = Math.round((w * vh) / vw / 2) * 2;
    if (cap.width !== w || cap.height !== h) { cap.width = w; cap.height = h; }
    cctx.drawImage(src, 0, 0, w, h);
    pending = true;
    const t0 = performance.now();
    try {
      const blob = await new Promise((r) => cap.toBlob(r, "image/jpeg", 0.85));
      const res = await fetch("/frame", { method: "POST", body: blob, headers: hdr({ "Content-Type": "image/jpeg" }) });
      if (res.status === 409) { showInUse(true); return; }
      if (!res.ok) throw new Error(`server said ${res.status}`);
      const st = JSON.parse(res.headers.get("X-Status") || "null");
      const bmp = await createImageBitmap(await res.blob());
      if (out.width !== bmp.width || out.height !== bmp.height) {
        out.width = bmp.width; out.height = bmp.height;
        ui.stage.style.aspectRatio = `${bmp.width} / ${bmp.height}`;
      }
      octx.drawImage(bmp, 0, 0);
      bmp.close();
      const now = performance.now();
      if (lastShown) {
        const inst = 1000 / (now - lastShown);
        fpsEma = fpsEma ? fpsEma * 0.9 + inst * 0.1 : inst;
        ui.fps.textContent = `${fpsEma.toFixed(0)} fps`;
      }
      lastShown = now;
      $("s-rt").textContent = fmt(now - t0);
      if (st) render(st);
      if (errorShown) { errorShown = false; say(status ? status.message : ""); }
    } catch (e) {
      errorShown = true;
      say(`Lost the connection to the server (${e.message}). Is geometry/live/server.py running?`, true);
      await new Promise((r) => setTimeout(r, 800));
    } finally {
      pending = false;
      requestAnimationFrame(loop);
    }
  }

  // --- status ---------------------------------------------------------------------
  function render(st) {
    const prev = status;
    status = st;
    ui.pill.dataset.state = st.state;
    const label = { loading: "Loading models", ready: "Ready", locking: "Locking on",
                    tracking: "Tracking", lost: "Lost", error: "Error" }[st.state] || st.state;
    ui.pillText.textContent = st.prompt && ["tracking", "lost", "locking"].includes(st.state)
      ? `${label} · ${st.prompt}` : label;
    ui.busy.hidden = st.state !== "locking";
    ui.busySub.textContent = st.message;
    if (!errorShown && (!prev || prev.message !== st.message)) say(st.message, st.state === "error");
    $("lock").disabled = st.state === "loading" || st.state === "locking" || st.state === "error";
    ui.next.disabled = !(st.n_candidates > 1) || st.state === "locking";
    if (source === "demo") {
      // let the clip "hold still" while locking on
      if (st.state === "locking" && !src.paused) { src.pause(); pip.pause(); }
      if (st.state !== "locking" && src.paused) { src.play(); pip.play().catch(() => {}); }
    }
    const t = st.timings || {};
    $("s-track").textContent = fmt(t.track_ms);
    $("s-render").textContent = fmt(t.render_ms);
    $("s-update").textContent = fmt(t.update_ms);
    $("s-tex").textContent = fmt(t.texture_ms);
    $("s-pts").textContent = st.state === "tracking" || st.state === "lost" ? `${st.n_points} / ${st.n_inliers}` : "—";
    const L = st.lock_timings || {};
    if (L.total != null) {
      const s = (ms) => `${(ms / 1000).toFixed(2)} s`;
      const parts = L.encode > 0
        ? [`encode ${s(L.encode)}`, `depth ${s(L.depth)}`]
        : ["pre-encoded"];
      $("s-lock").textContent = `${s(L.total)} = ${[...parts, `find ${s(L.decode)}`, `mesh ${s(L.mesh)}`].join(" · ")}`;
    }
    syncTextures(st);
    syncDepthModels(st);
    syncOptions(ui.tracker, st.trackers || {}, st.settings && st.settings.tracker);
    const sf = st.surface || {};
    if (sf.faces != null && ["tracking", "lost"].includes(st.state)) {
      let txt = `${(sf.faces / 1000).toFixed(0)}k faces · ${sf.extensions}/${sf.updates} updates grew it`;
      if (sf.last) txt += ` · last: fit ${sf.last.fitness}, +${(sf.last.faces / 1000).toFixed(1)}k, ${((sf.last.models + sf.last.fit_mesh) / 1000).toFixed(1)} s`;
      $("s-surface").textContent = txt;
    } else {
      $("s-surface").textContent = st.tracker === "anchor0" ? "lock-on surface only" : "—";
    }
  }

  function syncTextures(st) {
    const names = st.textures || [];
    const cur = [...ui.texture.options].map((o) => o.value);
    if (names.join("|") !== cur.join("|")) {
      ui.texture.innerHTML = "";
      for (const n of names) ui.texture.add(new Option(n, n));
    }
    if (st.settings && ui.texture.value !== st.settings.texture) ui.texture.value = st.settings.texture;
  }

  function syncOptions(sel, labels, value) {
    const names = Object.keys(labels);
    if (names.join("|") !== [...sel.options].map((o) => o.value).join("|")) {
      sel.innerHTML = "";
      for (const n of names) sel.add(new Option(labels[n], n));
    }
    if (value && document.activeElement !== sel) sel.value = value;
  }

  function syncDepthModels(st) {
    const models = st.depth_models || {};
    const names = Object.keys(models);
    if (names.join("|") !== [...ui.depthModel.options].map((o) => o.value).join("|")) {
      ui.depthModel.innerHTML = "";
      for (const n of names) ui.depthModel.add(new Option(models[n], n));
    }
    if (st.settings && document.activeElement !== ui.depthModel) ui.depthModel.value = st.settings.depth_model;
  }

  async function refresh() {
    try { render(await (await fetch("/status")).json()); } catch { /* server not up yet */ }
  }

  // --- actions --------------------------------------------------------------------
  async function lock(point) {
    const prompt = ui.prompt.value.trim();
    if (!prompt) { say("Type what to wrap first, e.g. “a mug”.", true); ui.prompt.focus(); return; }
    const { data } = await post("/lock", point ? { prompt, point } : { prompt });
    if (data.error) say(data.error, true); else render(data);
  }

  $("lock-form").addEventListener("submit", (e) => { e.preventDefault(); lock(null); });
  ui.next.addEventListener("click", async () => {
    const { data } = await post("/select", {});
    if (data.error) say(data.error, true); else render(data);
  });
  $("reset").addEventListener("click", async () => {
    const r = await post("/reset", {}); render(r.data);
  });

  ui.stage.addEventListener("click", async (e) => {
    if (!source || !status || inUse || e.target.closest(".empty, .in-use")) return;
    const rect = out.getBoundingClientRect();
    let x = (e.clientX - rect.left) / rect.width, y = (e.clientY - rect.top) / rect.height;
    if (x < 0 || x > 1 || y < 0 || y > 1) return;
    if (mirrored()) x = 1 - x;
    if ((status.state === "tracking" || status.state === "lost") && status.n_candidates > 1) {
      const { data } = await post("/select", { point: [x, y] });
      if (data.error) say(data.error, true); else render(data);
    } else if (status.state === "ready") {
      lock([x, y]);
    }
  });

  document.querySelectorAll("[data-source]").forEach((b) =>
    b.addEventListener("click", () => useSource(b.dataset.source)));
  ui.demoClip.addEventListener("change", () => { if (source === "demo") useSource("demo"); });

  const sendSettings = (body) => post("/settings", body).then((r) => render(r.data));
  ui.texture.addEventListener("change", () => sendSettings({ texture: ui.texture.value }));
  ui.scale.addEventListener("input", () => {
    const s = 2 ** Number(ui.scale.value);
    ui.scaleVal.textContent = `${s.toFixed(2)}×`;
    sendSettings({ scale: s });
  });
  ui.opacity.addEventListener("input", () => {
    ui.opacityVal.textContent = `${Math.round(Number(ui.opacity.value) * 100)}%`;
    sendSettings({ opacity: Number(ui.opacity.value) });
  });
  ui.tracker.addEventListener("change", () => sendSettings({ tracker: ui.tracker.value }));
  ui.depthModel.addEventListener("change", () => sendSettings({ depth_model: ui.depthModel.value }));
  ui.points.addEventListener("change", () => sendSettings({ show_points: ui.points.checked }));
  ui.mirror.addEventListener("change", applyMirror);
  ui.showPip.addEventListener("change", () => { pip.hidden = !ui.showPip.checked; });
  $("upload").addEventListener("change", async (e) => {
    const f = e.target.files[0];
    if (!f) return;
    const fd = new FormData(); fd.append("file", f);
    const r = await fetch("/texture", { method: "POST", body: fd, headers: hdr() });
    if (r.ok) render(await r.json()); else say("Could not use that image as a texture.", true);
    e.target.value = "";
  });

  $("take-over").addEventListener("click", async () => {
    const r = await post("/claim", {});
    showInUse(false);
    render(r.data);
  });

  fetch("/demos").then((r) => r.json()).then((names) => {
    for (const n of names) ui.demoClip.add(new Option(n, n));
    if (names.includes("car-roundabout")) ui.demoClip.value = "car-roundabout";
  }).catch(() => {});

  refresh();
  setInterval(() => { if (!running || !source) refresh(); }, 1000);
})();
