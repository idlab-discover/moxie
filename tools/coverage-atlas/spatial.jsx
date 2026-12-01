import React, { useEffect, useRef } from "react";
import {
  Scene,
  PerspectiveCamera,
  Vector3,
  Vector2,
  Color,
  Line,
  LineBasicMaterial,
  BufferGeometry,
  Mesh,
  MeshBasicMaterial,
  SphereGeometry,
  IcosahedronGeometry,
  EdgesGeometry,
  LineSegments,
  Raycaster,
} from "three";
import { SVGRenderer } from "three/addons/renderers/SVGRenderer.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { groups, title } from "./groups.mjs";

export function Spatial({ selected, onSelect, reset }) {
  const host = useRef(null),
    state = useRef({ selected, onSelect }),
    redraw = useRef(null);
  state.current = { selected, onSelect };
  useEffect(() => {
    redraw.current?.();
  }, [selected]);
  useEffect(() => {
    const box = host.current,
      scene = new Scene(),
      camera = new PerspectiveCamera(35, 1, 0.1, 100);
    const renderer = new SVGRenderer();
    renderer.setClearColor(new Color("#101921"), 0);
    renderer.domElement.style.background = "transparent";
    box.append(renderer.domElement);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enablePan = false;
    controls.minDistance = 5;
    controls.maxDistance = 27;
    const point = new SphereGeometry(1, 8, 6),
      pickables = [],
      labels = [],
      families = new Map();
    function line(points, color, opacity) {
      const shape = new Line(
        new BufferGeometry().setFromPoints(points),
        new LineBasicMaterial({ color, opacity, transparent: true }),
      );
      scene.add(shape);
    }
    function facet(pos, size, color) {
      const geometry = new IcosahedronGeometry(size);
      const mesh = new LineSegments(
        new EdgesGeometry(geometry),
        new LineBasicMaterial({ color, transparent: true, opacity: 0.85 }),
      );
      geometry.dispose();
      mesh.position.copy(pos);
      mesh.rotation.set(0.36, 0.28, 0.18);
      scene.add(mesh);
    }
    function tag(pos, text, kind, id) {
      const el = document.createElement(
        kind === "group-label" ? "button" : "span",
      );
      if (kind === "group-label") {
        el.type = "button";
        el.setAttribute("aria-label", "Browse " + text);
        el.addEventListener("click", () => state.current.onSelect(id));
      }
      el.className = "map-label " + kind;
      el.textContent = text;
      box.append(el);
      labels.push({ el, pos, id, kind });
    }
    const zero = new Vector3();
    facet(zero, 0.48, "#d7f0e2");
    tag(zero, "moxie", "core");
    for (let i = 0; i < 3; i++) {
      const points = Array.from({ length: 101 }, (_, j) => {
        const t = (j * Math.PI) / 50,
          r = 0.74 + i * 0.09;
        return new Vector3(
          Math.cos(t) * r,
          Math.sin(t) * r * 0.42,
          Math.sin(t) * r * 0.7,
        ).applyAxisAngle(new Vector3(0, 0, 1), i * 1.03);
      });
      line(points, "#86b4a1", 0.34);
    }
    groups.forEach((g, index) => {
      const a = (2 * Math.PI * index) / groups.length + Math.PI * 0.82;
      const hub = new Vector3(
        3.05 * Math.cos(a),
        1.83 * Math.sin(a),
        0.37 * Math.sin(2 * a),
      );
      line([zero, hub], g.color, 0.49);
      facet(hub, 0.17, g.color);
      tag(hub, g.name, "group-label", g.ids[0]);
      g.ids.forEach((id, j) => {
        const t = (j / g.ids.length) * Math.PI * 2 + 0.38 * index;
        const pos = hub
          .clone()
          .add(
            new Vector3(
              0.83 * Math.cos(t),
              0.67 * Math.sin(t),
              0.42 * Math.cos(t * 2 + 0.5),
            ),
          );
        line([hub, pos], g.color, 0.59);
        const mesh = new Mesh(point, new MeshBasicMaterial({ color: g.color }));
        mesh.position.copy(pos);
        mesh.userData.id = id;
        mesh.scale.setScalar(0.074);
        scene.add(mesh);
        pickables.push(mesh);
        families.set(id, mesh);
        tag(pos, title(id), "family-label", id);
      });
    });
    let hover = null,
      w = 1,
      h = 1;
    const project = new Vector3();
    function draw() {
      if (!w || !h) return;
      for (const [id, m] of families)
        m.scale.setScalar(
          id === state.current.selected ? 0.12 : id === hover ? 0.105 : 0.074,
        );
      renderer.render(scene, camera);
      for (const { el, pos, kind, id } of labels) {
        const show =
          kind !== "family-label" || id === (hover || state.current.selected);
        el.hidden = !show;
        if (!show) continue;
        project.copy(pos).project(camera);
        el.style.left = ((project.x + 1) * w) / 2 + "px";
        el.style.top = ((-project.y + 1) * h) / 2 + "px";
      }
      renderer.domElement.style.background = "transparent";
    }
    function size() {
      w = box.clientWidth;
      h = box.clientHeight;
      camera.aspect = w / h;
      const distance = Math.max(9.8, 14.2 / camera.aspect);
      camera.position.set(0, 0, distance);
      camera.updateProjectionMatrix();
      controls.update();
      renderer.setSize(w, h);
      draw();
    }
    const ray = new Raycaster(),
      cursor = new Vector2();
    function hit(e) {
      const rect = box.getBoundingClientRect();
      cursor.set(
        ((e.clientX - rect.left) / w) * 2 - 1,
        (-(e.clientY - rect.top) / h) * 2 + 1,
      );
      ray.setFromCamera(cursor, camera);
      return ray.intersectObjects(pickables)[0]?.object.userData.id;
    }
    let down;
    function press(e) {
      down = [e.clientX, e.clientY];
    }
    function release(e) {
      if (down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) < 5) {
        const id = hit(e);
        if (id) state.current.onSelect(id);
      }
      down = null;
    }
    function move(e) {
      const next = hit(e);
      if (next !== hover) {
        hover = next;
        box.style.cursor = hover ? "pointer" : "grab";
        draw();
      }
    }
    function leave() {
      hover = null;
      draw();
    }
    box.addEventListener("pointerdown", press);
    box.addEventListener("pointerup", release);
    box.addEventListener("pointermove", move);
    box.addEventListener("pointerleave", leave);
    const resize = new ResizeObserver(size);
    resize.observe(box);
    controls.addEventListener("change", draw);
    redraw.current = draw;
    size();
    return () => {
      resize.disconnect();
      controls.dispose();
      redraw.current = null;
      for (const [name, fn] of [
        ["pointerdown", press],
        ["pointerup", release],
        ["pointermove", move],
        ["pointerleave", leave],
      ])
        box.removeEventListener(name, fn);
      scene.traverse((o) => {
        o.geometry?.dispose();
        o.material?.dispose();
      });
      box.replaceChildren();
    };
  }, [reset]);
  return (
    <div
      ref={host}
      className="space"
      role="img"
      aria-label="Rotatable network of coverage families. Use the family selector for keyboard navigation."
    />
  );
}
