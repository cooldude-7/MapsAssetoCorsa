/* Assetto Corsa Map Generator - "Area (free roam)": pick a box on the map.
 *
 * A classic script loaded before app.js, which creates the tool (`window.acmgArea.create`) and
 * asks it from a few marked places. A click puts down a box of the chosen size; dragging the box
 * moves it, dragging a corner resizes it, and "Draw a box" lets you drag out a new one. The
 * limits are the builder's own (driftmaps/geo/area.py).
 */
"use strict";

(function (root) {
  const LIMITS = { minSide: 400, warnKm2: 4.2, maxKm2: 6.25 };
  const M_PER_DEG = 111320;
  const DRAW_PX = 6; // a shorter drag while drawing is a click

  /** Box {south, west, north, east} of `w` x `h` metres around [lon, lat]. */
  function boxAround(lngLat, w, h) {
    const dLat = (h || w) / 2 / M_PER_DEG;
    const dLon = w / 2 / (M_PER_DEG * Math.cos((lngLat[1] * Math.PI) / 180));
    return { south: lngLat[1] - dLat, north: lngLat[1] + dLat, west: lngLat[0] - dLon, east: lngLat[0] + dLon };
  }

  /** Box with these two opposite corners. */
  function boxOf(a, b) {
    return {
      south: Math.min(a[1], b[1]),
      north: Math.max(a[1], b[1]),
      west: Math.min(a[0], b[0]),
      east: Math.max(a[0], b[0]),
    };
  }

  function boxSize(box) {
    const mid = ((box.south + box.north) / 2) * (Math.PI / 180);
    const w = (box.east - box.west) * M_PER_DEG * Math.cos(mid);
    const h = (box.north - box.south) * M_PER_DEG;
    return { w, h, km2: (w * h) / 1e6 };
  }

  /** {ok, level: "" | "warn" | "error", text} for a box. */
  function checkBox(box) {
    const { w, h, km2 } = boxSize(box);
    if (Math.min(w, h) < LIMITS.minSide - 0.5) {
      return { ok: false, level: "error", text: `Too small: each side needs at least ${LIMITS.minSide} m.` };
    }
    if (km2 > LIMITS.maxKm2 + 0.005) {
      return {
        ok: false,
        level: "error",
        text: `Too large: ${km2.toFixed(1)} km². The most is ${LIMITS.maxKm2} km² (2.5 × 2.5 km).`,
      };
    }
    if (km2 > LIMITS.warnKm2) {
      return {
        ok: true,
        level: "warn",
        text: "That's a big area: everything is loaded at once, so it needs a strong graphics card. 2 × 2 km is safer.",
      };
    }
    return { ok: true, level: "", text: "" };
  }

  function sizeText(box) {
    const { w, h, km2 } = boxSize(box);
    return `${(w / 1000).toFixed(2)} × ${(h / 1000).toFixed(2)} km`.replace(/(\.\d)0/g, "$1") + ` (${km2.toFixed(1)} km²)`;
  }

  function validBox(b) {
    return (
      !!b && ["south", "west", "north", "east"].every((k) => Number.isFinite(b[k])) && b.south < b.north && b.west < b.east
    );
  }

  const EMPTY = { type: "FeatureCollection", features: [] };

  /** `app`: {$, store, key, colour, casing, getMap, changed}: what the tool needs of app.js. */
  function create(app) {
    const { $ } = app;
    const s = { box: null, side: 2000, drawing: false, drag: null, history: [] };

    function features() {
      if (!s.box) return EMPTY;
      const b = s.box;
      const corners = [[b.west, b.south], [b.east, b.south], [b.east, b.north], [b.west, b.north]];
      const bad = !checkBox(b).ok;
      return {
        type: "FeatureCollection",
        features: [
          { type: "Feature", properties: { bad }, geometry: { type: "Polygon", coordinates: [[...corners, corners[0]]] } },
          ...corners.map((c, i) => ({
            type: "Feature",
            properties: { corner: i, bad },
            geometry: { type: "Point", coordinates: c },
          })),
        ],
      };
    }

    function addLayers() {
      const map = app.getMap();
      if (!map) return;
      if (!map.getSource("dm-area")) map.addSource("dm-area", { type: "geojson", data: features() });
      const colour = ["case", ["get", "bad"], "#f05252", app.colour];
      const add = (l) => map.getLayer(l.id) || map.addLayer({ source: "dm-area", ...l });
      const poly = ["==", ["geometry-type"], "Polygon"];
      add({ id: "dm-area-fill", type: "fill", filter: poly, paint: { "fill-color": colour, "fill-opacity": 0.16 } });
      add({ id: "dm-area-casing", type: "line", filter: poly, paint: { "line-color": app.casing, "line-width": 6, "line-opacity": 0.7 } });
      add({ id: "dm-area-line", type: "line", filter: poly, paint: { "line-color": colour, "line-width": 3 } });
      add({
        id: "dm-area-corner",
        type: "circle",
        filter: ["==", ["geometry-type"], "Point"],
        paint: { "circle-radius": 7, "circle-color": "#ffffff", "circle-stroke-color": colour, "circle-stroke-width": 3 },
      });
      draw();
    }

    function active() {
      return app.active();
    }

    function draw() {
      const map = app.getMap();
      const src = map && map.getSource && map.getSource("dm-area");
      if (src) src.setData(active() ? features() : EMPTY);
    }

    function render() {
      const has = !!s.box;
      $("area-size").textContent = has ? sizeText(s.box) : "–";
      $("area-info").hidden = !has;
      const c = has ? checkBox(s.box) : { level: "", text: "" };
      const warn = $("area-warning");
      warn.textContent = c.text;
      warn.hidden = !c.text;
      warn.classList.toggle("error", c.level === "error");
      $("area-draw").setAttribute("aria-pressed", String(s.drawing));
      $("area-hint").textContent = s.drawing
        ? "Press on the map and drag out your box."
        : has
          ? "Drag the box to move it, or a corner to change its size. Every street inside gets built."
          : "Click the map to put down a box. Every street inside gets built, and you can drive them all.";
      for (const btn of document.querySelectorAll("[data-area-side]")) {
        const on = has
          ? Math.abs(boxSize(s.box).w - Number(btn.dataset.areaSide)) < 15 && Math.abs(boxSize(s.box).h - Number(btn.dataset.areaSide)) < 15
          : Number(btn.dataset.areaSide) === s.side;
        btn.setAttribute("aria-pressed", String(on));
      }
      draw();
      app.changed();
    }

    function save() {
      app.store.set(app.key, { box: s.box, side: s.side });
    }

    function setBox(box, remember = true) {
      if (remember) {
        s.history.push(s.box);
        if (s.history.length > 50) s.history.shift();
      }
      s.box = box;
      save();
      render();
    }

    function setSide(side) {
      s.side = side;
      if (s.box) setBox(boxAround([(s.box.west + s.box.east) / 2, (s.box.south + s.box.north) / 2], side));
      else render();
    }

    function setDrawing(on) {
      s.drawing = !!on;
      cursor("");
      render();
    }

    function cursor(kind) {
      const map = app.getMap();
      if (map) map.getCanvas().style.cursor = s.drawing ? "crosshair" : kind;
    }

    /** What is under a screen point: "corner" (with its index), "box" or null. */
    function under(pt) {
      const map = app.getMap();
      if (!map || !s.box || !map.getLayer("dm-area-corner")) return null;
      const near = [[pt.x - 6, pt.y - 6], [pt.x + 6, pt.y + 6]];
      const c = map.queryRenderedFeatures(near, { layers: ["dm-area-corner"] });
      if (c.length) return { what: "corner", corner: Number(c[0].properties.corner) };
      return map.queryRenderedFeatures(pt, { layers: ["dm-area-fill"] }).length ? { what: "box" } : null;
    }

    const isPress = (e) => !e.originalEvent || !(e.originalEvent.button > 0);

    function onDown(e) {
      if (!active() || !isPress(e)) return;
      if (e.points && e.points.length > 1) return; // pinch zoom
      const at = [e.lngLat.lng, e.lngLat.lat];
      const hit = s.drawing ? { what: "draw" } : under(e.point);
      if (!hit) return;
      e.preventDefault(); // the map stays put while the box moves
      const b = s.box;
      const fixed = hit.what === "corner"
        ? [[b.east, b.north], [b.west, b.north], [b.west, b.south], [b.east, b.south]][hit.corner]
        : at;
      s.drag = { ...hit, start: e.point, at, fixed, before: b, moved: false };
    }

    function onMove(e) {
      if (!active()) return;
      const d = s.drag;
      if (!d) {
        const hit = s.drawing ? null : under(e.point);
        cursor(!hit ? "" : hit.what === "box" ? "move" : hit.corner % 2 ? "nwse-resize" : "nesw-resize");
        return;
      }
      if (!d.moved && Math.hypot(e.point.x - d.start.x, e.point.y - d.start.y) <= DRAW_PX) return;
      d.moved = true;
      const to = [e.lngLat.lng, e.lngLat.lat];
      if (d.what === "box") {
        // Keep the size in metres (degrees of longitude shrink going north).
        const { w, h } = boxSize(d.before);
        const mid = [(d.before.west + d.before.east) / 2 + to[0] - d.at[0], (d.before.south + d.before.north) / 2 + to[1] - d.at[1]];
        s.box = boxAround(mid, w, h);
      } else {
        const b = boxOf(d.fixed, to);
        if (b.south < b.north && b.west < b.east) s.box = b;
      }
      render();
    }

    /** End of a drag. True when it was one (the click that follows is not a click). */
    function onUp() {
      const d = s.drag;
      s.drag = null;
      if (!d || !d.moved) return false;
      s.lastDrag = Date.now();
      const box = s.box;
      s.box = d.before;
      s.drawing = false;
      cursor("");
      setBox(box);
      return true;
    }

    function onClick(e) {
      if (Date.now() - (s.lastDrag || 0) < 300) return;
      if (under(e.point) && !s.drawing) return; // a click on the box itself changes nothing
      s.drawing = false;
      cursor("");
      setBox(boxAround([e.lngLat.lng, e.lngLat.lat], s.side));
    }

    function undo() {
      if (s.history.length) setBox(s.history.pop(), false);
    }

    function fit() {
      const map = app.getMap();
      if (map && s.box) map.fitBounds([[s.box.west, s.box.south], [s.box.east, s.box.north]], { padding: 60, duration: 500 });
    }

    function bind() {
      for (const btn of document.querySelectorAll("[data-area-side]")) {
        btn.addEventListener("click", () => setSide(Number(btn.dataset.areaSide)));
      }
      $("area-draw").addEventListener("click", () => setDrawing(!s.drawing));
      $("area-fit").addEventListener("click", fit);
      const map = app.getMap();
      if (!map) return;
      map.on("mousedown", onDown);
      map.on("touchstart", onDown);
      map.on("mousemove", onMove);
      map.on("touchmove", onMove);
      map.on("mouseup", onUp);
      map.on("touchend", onUp);
      window.addEventListener("mouseup", () => setTimeout(onUp, 0));
    }

    const saved = app.store.get(app.key);
    if (saved && validBox(saved.box)) s.box = saved.box;
    if (saved && Number.isFinite(saved.side) && saved.side > 0) s.side = saved.side;

    return {
      state: s,
      addLayers,
      bind,
      fit,
      onClick,
      render,
      undo,
      clear: () => s.box && setBox(null),
      cancel: () => (s.drawing ? (setDrawing(false), true) : false),
      canUndo: () => s.history.length > 0,
      ready: () => !!s.box && checkBox(s.box).ok,
      /** Corners for POST /api/build: [south, west, north, east]. */
      corners: () => (s.box ? [s.box.south, s.box.west, s.box.north, s.box.east] : null),
      hint: () =>
        !s.box
          ? "Click the map to put down your area first."
          : !checkBox(s.box).ok
            ? "Change the size of the area first."
            : "Free roam: drive every street in the box. Takes 10 to 40 minutes, longer the first time.",
    };
  }

  root.acmgArea = { LIMITS, boxAround, boxOf, boxSize, checkBox, sizeText, validBox, create };
})(typeof window !== "undefined" ? window : globalThis);
