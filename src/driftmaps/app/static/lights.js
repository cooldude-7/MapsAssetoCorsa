/* Assetto Corsa Map Generator - "Fix traffic lights": click an intersection, say what stands there.
 *
 * A classic script loaded before app.js, which creates the tool (`window.acmgLights.create`) and
 * gives it the map's clicks first. The app finds the intersection (POST /api/intersections/find)
 * and keeps the answer for every later map (driftmaps/corrections.py).
 */
"use strict";

(function (root) {
  const API = "/api/intersections";
  const CONTROLS = [
    ["signal", "Traffic lights"],
    ["all_way", "All-way stop"],
    ["none", "No traffic lights"],
    ["auto", "Let the app decide"],
  ];
  const LETTERS = { signal: "L", all_way: "S", none: "–" };
  const MIN_ZOOM = 13;

  function controlText(control) {
    const row = CONTROLS.find((c) => c[0] === control);
    return row ? row[1] : CONTROLS[3][1];
  }

  /** `app`: {$, h, api, toast, getMap}: what the tool needs of app.js. */
  function create(app) {
    const { $, h } = app;
    const s = { on: false, fixes: [], markers: [], popup: null, busy: false };

    function closePopup() {
      if (s.popup) s.popup.remove();
      s.popup = null;
    }

    function draw() {
      for (const m of s.markers) m.remove();
      s.markers = [];
      const map = app.getMap();
      if (!s.on || !map || !root.maplibregl) return;
      for (const f of s.fixes) {
        const text = `${f.name || "Intersection"}: ${controlText(f.control)}`;
        const el = h("button", { class: "fix-mark", type: "button", title: text, "aria-label": text, "data-kind": f.control },
          LETTERS[f.control]);
        el.addEventListener("click", (e) => {
          e.stopPropagation();
          ask({ ...f });
        });
        s.markers.push(new root.maplibregl.Marker({ element: el }).setLngLat([f.lon, f.lat]).addTo(map));
      }
    }

    async function load() {
      try {
        s.fixes = (await app.api(API)).intersections;
        draw();
      } catch (err) {
        app.toast(err.message, "bad");
      }
    }

    async function save(at, control) {
      closePopup();
      try {
        const body = { lat: at.lat, lon: at.lon, node: at.node, name: at.name, control };
        s.fixes = (await app.api(API, { method: "POST", body })).intersections;
        draw();
        app.toast(control === "auto" ? "The app decides again." : `Saved: ${controlText(control)}. Your next map uses it.`, "ok");
      } catch (err) {
        app.toast(err.message, "bad");
      }
    }

    function ask(at) {
      closePopup();
      const now = at.control || "auto";
      const box = h("div", { class: "fix-box" },
        h("strong", {}, at.name || "This intersection"),
        h("span", { class: "hint" }, "What is there in real life?"),
        CONTROLS.map(([key, text]) =>
          h("button", { class: "btn small", type: "button", "data-control": key, "aria-pressed": String(key === now), onclick: () => save(at, key) }, text)));
      s.popup = new root.maplibregl.Popup({ closeOnClick: false, maxWidth: "240px", className: "fix-popup" })
        .setLngLat([at.lon, at.lat]).setDOMContent(box).addTo(app.getMap());
    }

    async function onClick(e) {
      const map = app.getMap();
      if (s.busy) return;
      if (map.getZoom() < MIN_ZOOM) {
        app.toast("Zoom in closer, then click the intersection.");
        return;
      }
      s.busy = true;
      try {
        const at = await app.api(`${API}/find`, { method: "POST", body: { lat: e.lngLat.lat, lon: e.lngLat.lng } });
        if (s.on) ask(at);
      } catch (err) {
        app.toast(err.message, "bad");
      } finally {
        s.busy = false;
      }
    }

    function set(on) {
      s.on = on;
      $("fix-lights").setAttribute("aria-pressed", String(on));
      $("fix-lights").textContent = on ? "Done fixing lights" : "Fix traffic lights";
      $("fix-banner").hidden = !on;
      if (on) load();
      else {
        closePopup();
        draw();
      }
    }

    return {
      bind: () => $("fix-lights").addEventListener("click", () => set(!s.on)),
      active: () => s.on,
      onClick,
      /** Escape: closes the question, then the tool. True when there was something to close. */
      cancel() {
        if (s.popup) closePopup();
        else if (s.on) set(false);
        else return false;
        return true;
      },
    };
  }

  root.acmgLights = { create, controlText };
})(typeof window === "undefined" ? globalThis : window);
