import React, {
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { createRoot } from "react-dom/client";
import { ReactFlow, Background, Controls, Position } from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { marked } from "marked";
import { groups, title } from "./groups.mjs";
import { Spatial } from "./spatial.jsx";
import "./style.css";

const { maps, revision } = JSON.parse(
  document.querySelector("#coverage").textContent,
);
const ids = Object.keys(maps);
const namespace = (id) =>
  ["shared_surface", "cross_family"].includes(id) ? id : "moxie." + id;
const groupOf = (id) => groups.find((g) => g.ids.includes(id));
const escape = (s) =>
  s.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
const base =
  "https://github.com/idlab-discover/moxie/blob/" + revision + "/api-coverage/";
const docs = Object.fromEntries(
  ids.map((id) => {
    const tokens = marked.lexer(maps[id]);
    const sections = tokens
      .filter((t) => t.type === "heading" && t.depth === 2)
      .map((t) => t.text.replaceAll("`", ""));
    const tables = tokens.filter((t) => t.type === "table");
    return [
      id,
      {
        sections,
        tables: tables.length,
        rows: tables.reduce((n, t) => n + t.rows.length, 0),
      },
    ];
  }),
);
const totalTables = ids.reduce((n, id) => n + docs[id].tables, 0);
const route = (view, id, section) =>
  "#" + [view, id, section].filter((x) => x != null).join("/");
function getRoute() {
  const [v, id, s] = location.hash.slice(1).split("/");
  return {
    view: ["read", "index"].includes(v) ? v : "atlas",
    id: ids.includes(id) ? id : "linear_model",
    section: s ?? "",
  };
}
function Glyph({ type }) {
  const paths = {
    atlas: "M3 16 8 6l5 8 7-10M8 6l12-2M3 16l10-2",
    index: "M3 5h17M3 11h17M3 17h17",
    search: "M16 16l5 5M18 10a8 8 0 1 1-16 0 8 8 0 0 1 16 0",
    globe:
      "M2 12a10 10 0 1 0 20 0 10 10 0 0 0-20 0m0 0h20M12 2c-6 5-6 15 0 20 6-5 6-15 0-20",
    flow: "M3 10h5v5H3zM16 2h5v5h-5zM16 17h5v5h-5zM8 12h4V5h4M12 12v8h4",
    file: "M5 2h10l4 4v16H5zM9 10h6M9 14h6M9 18h4",
    reset: "M4 10a8 8 0 1 1 1 7M4 3v7h7",
    layers: "m2 8 10-5 10 5-10 5zM2 12l10 5 10-5M2 16l10 5 10-5",
  };
  return (
    <svg
      aria-hidden="true"
      width="17"
      height="17"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.7"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <path d={paths[type]} />
    </svg>
  );
}
function Flow({ id, select, reset }) {
  const group = groupOf(id);
  const nodes = useMemo(() => {
    const total = Math.max(groups.length, group.ids.length);
    const node = (key, label, x, y, color, active = false) => ({
      id: key,
      data: { label },
      position: { x, y },
      sourcePosition: Position.Right,
      targetPosition: Position.Left,
      style: {
        background: active ? color : "#14232c",
        color: active ? "#101921" : color,
        border: "1px solid " + color,
        width: 165,
        borderRadius: 6,
        fontSize: 15,
        fontWeight: 550,
      },
    });
    return [
      node("root", "moxie", 0, total * 24 - 24, "#d7e8df"),
      ...groups.map((g, i) =>
        node(
          g.name,
          g.name,
          215,
          (total - groups.length) * 24 + i * 48,
          g.color,
          g === group,
        ),
      ),
      ...group.ids.map((v, i) =>
        node(
          v,
          title(v),
          435,
          (total - group.ids.length) * 24 + i * 48,
          group.color,
          v === id,
        ),
      ),
    ];
  }, [id, group]);
  const edges = useMemo(
    () => [
      ...groups.map((g) => ({
        id: "g" + g.name,
        source: "root",
        target: g.name,
        style: { stroke: g.color },
      })),
      ...group.ids.map((v) => ({
        id: "f" + v,
        source: group.name,
        target: v,
        style: { stroke: group.color },
      })),
    ],
    [group],
  );
  return (
    <ReactFlow
      key={group.name + reset}
      nodes={nodes}
      edges={edges}
      fitView
      fitViewOptions={{ padding: 0.13 }}
      nodesDraggable={false}
      nodesConnectable={false}
      minZoom={0.25}
      maxZoom={2.2}
      onNodeClick={(_, n) => {
        if (maps[n.id]) select(n.id);
        else {
          const g = groups.find((g) => g.name === n.id);
          if (g) select(g.ids[0]);
        }
      }}
    >
      <Background color="#3a4b53" gap={20} />
      <Controls showInteractive={false} />
    </ReactFlow>
  );
}
function Search({ q, onChange }) {
  const ref = useRef(null);
  useEffect(() => {
    const f = (e) => {
      if (
        e.key === "/" &&
        !["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)
      ) {
        e.preventDefault();
        ref.current.focus();
      }
    };
    window.addEventListener("keydown", f);
    return () => window.removeEventListener("keydown", f);
  }, []);
  return (
    <label className="search">
      <Glyph type="search" />
      <input
        ref={ref}
        aria-label="Search coverage maps"
        value={q}
        placeholder="Search families, APIs, or gaps"
        onChange={(e) => onChange(e.target.value)}
      />
      {q ? (
        <button aria-label="Clear search" onClick={() => onChange("")}>
          ×
        </button>
      ) : (
        <kbd>/</kbd>
      )}
    </label>
  );
}
function Index({ q, setQ }) {
  const [filter, setFilter] = useState("");
  const query = q.trim().toLowerCase();
  const matches = ids.filter(
    (id) =>
      (!filter || groupOf(id).name === filter) &&
      (!query ||
        title(id).toLowerCase().includes(query) ||
        id.includes(query) ||
        maps[id].toLowerCase().includes(query)),
  );
  return (
    <>
      <div className="index-tools">
        <Search q={q} onChange={setQ} />
        <select
          aria-label="Filter family group"
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
        >
          <option value="">All groups</option>
          {groups.map((g) => (
            <option key={g.name}>{g.name}</option>
          ))}
        </select>
      </div>
      <div className="index-count mono">
        {matches.length} of {ids.length} maps
      </div>
      <div className="index-grid">
        {matches.map((id) => {
          const g = groupOf(id),
            pos = maps[id].toLowerCase().indexOf(query),
            snippet =
              query && pos >= 0
                ? maps[id]
                    .slice(Math.max(0, pos - 35), pos + 110)
                    .replace(/[|`#*\n]/g, " ")
                    .replace(/\s+/g, " ")
                : null;
          return (
            <a className="index-card" key={id} href={route("read", id)}>
              <div className="mini">
                <i style={{ background: g.color }} />
                {g.name}
              </div>
              <h3>{title(id)}</h3>
              <span className="namespace">{namespace(id)}</span>
              {snippet && <p>{snippet}</p>}
              <footer>
                {docs[id].tables} tables <span>·</span>{" "}
                {docs[id].sections.length} sections
              </footer>
            </a>
          );
        })}
      </div>
      {!matches.length && (
        <p>
          No maps match this search. Try an estimator name or clear the group
          filter.
        </p>
      )}
    </>
  );
}
function mapHtml(id) {
  // The committed Markdown supplies content. Render raw HTML as text.
  const renderer = new marked.Renderer();
  renderer.html = (t) => escape(t.text);
  return marked.parse(maps[id], { renderer });
}
function Reader({ id, section }) {
  const panel = useRef(null),
    [find, setFind] = useState(""),
    [count, setCount] = useState(0),
    [match, setMatch] = useState(0);
  const html = useMemo(() => mapHtml(id), [id]);
  useLayoutEffect(() => {
    const el = panel.current;
    el.innerHTML = html;
    el.querySelector("h1")?.remove();
    const headings = [...el.querySelectorAll("h2")];
    headings.forEach((h, i) => (h.id = "section-" + i));
    for (const table of el.querySelectorAll("table")) {
      const wrap = document.createElement("div");
      wrap.className = "table-wrap";
      wrap.tabIndex = 0;
      table.replaceWith(wrap);
      wrap.append(table);
    }
    for (const a of el.querySelectorAll("a[href]")) {
      const href = a.getAttribute("href");
      const local = href.match(/^(?:\.\/)?([\w-]+)\.md(?:#(.*))?$/);
      if (local && maps[local[1]]) {
        const idx = docs[local[1]].sections.findIndex(
          (s) => slug(s) === local[2],
        );
        a.href = route("read", local[1], idx >= 0 ? idx : null);
        continue;
      }
      if (href.startsWith("#")) {
        const idx = docs[id].sections.findIndex(
          (s) => slug(s) === href.slice(1),
        );
        if (idx >= 0) {
          a.href = route("read", id, idx);
          continue;
        }
      }
      try {
        const u = new URL(href, base + id + ".md");
        if (!["http:", "https:"].includes(u.protocol)) throw Error();
        a.href = u.href;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
      } catch {
        a.removeAttribute("href");
      }
    }
    const term = find.trim().toLowerCase();
    let n = 0;
    if (term) {
      const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT),
        texts = [];
      while (walker.nextNode()) texts.push(walker.currentNode);
      for (const node of texts) {
        const text = node.nodeValue,
          lower = text.toLowerCase();
        let pos = lower.indexOf(term);
        if (pos < 0) continue;
        const fragment = document.createDocumentFragment();
        let start = 0;
        while (pos >= 0) {
          fragment.append(text.slice(start, pos));
          const mark = document.createElement("mark");
          mark.textContent = text.slice(pos, pos + term.length);
          fragment.append(mark);
          n++;
          start = pos + term.length;
          pos = lower.indexOf(term, start);
        }
        fragment.append(text.slice(start));
        node.replaceWith(fragment);
      }
    }
    setCount(n);
    setMatch(0);
  }, [html, id, find]);
  useLayoutEffect(() => {
    if (section !== "" && /^\d+$/.test(section))
      document.getElementById("section-" + section)?.scrollIntoView();
    else window.scrollTo(0, 0);
  }, [id, section]);
  function next() {
    const marks = panel.current.querySelectorAll("mark");
    if (marks.length) {
      marks[match % marks.length].scrollIntoView({ block: "center" });
      setMatch((match + 1) % marks.length);
    }
  }
  return (
    <div className="reader">
      <aside>
        <a href={route("atlas", id)}>‹ Back to atlas</a>
        <h2>Contents</h2>
        {docs[id].sections.map((s, i) => (
          <a key={i} href={route("read", id, i)}>
            {s}
          </a>
        ))}
        <a
          className="source"
          href={base + id + ".md"}
          target="_blank"
          rel="noreferrer"
        >
          Source on GitHub ↗
        </a>
      </aside>
      <div className="reader-body">
        <div className="mini">
          <i style={{ background: groupOf(id).color }} />
          {groupOf(id).name}
        </div>
        <h1>{title(id)}</h1>
        <code>{namespace(id)}</code>
        <div className="find">
          <input
            value={find}
            onChange={(e) => setFind(e.target.value)}
            placeholder="Find in this map"
            aria-label="Find in this map"
            onKeyDown={(e) => {
              if (e.key === "Enter") next();
            }}
          />
          {find && (
            <>
              <span>{count} matches</span>
              <button disabled={!count} onClick={next}>
                Next
              </button>
            </>
          )}
        </div>
        <article ref={panel} />
      </div>
    </div>
  );
}
function slug(s) {
  return s
    .toLowerCase()
    .replace(/[^\w\s-]/g, "")
    .trim()
    .replace(/\s+/g, "-");
}
function Inspector({ id, select }) {
  const g = groupOf(id),
    d = docs[id];
  return (
    <aside className="inspector">
      <div className="kicker">
        <Glyph type="file" /> Map inspector
      </div>
      <label className="sr" htmlFor="family">
        Select family
      </label>
      <select id="family" value={id} onChange={(e) => select(e.target.value)}>
        {groups.map((g) => (
          <optgroup key={g.name} label={g.name}>
            {g.ids.map((v) => (
              <option value={v} key={v}>
                {title(v)}
              </option>
            ))}
          </optgroup>
        ))}
      </select>
      <div className="namespace">{namespace(id)}</div>
      <div className="mini inspector-group">
        <i style={{ background: g.color }} />
        {g.name}
      </div>
      <div className="map-stats">
        <div>
          <strong>{d.tables}</strong>
          <span>Tables</span>
        </div>
        <div>
          <strong>{d.rows}</strong>
          <span>Table rows</span>
        </div>
      </div>
      <h3>In this map</h3>
      <div className="contents">
        {d.sections.map((s, i) => (
          <a key={i} href={route("read", id, i)}>
            {s}
          </a>
        ))}
      </div>
      <a className="primary" href={route("read", id)}>
        <Glyph type="file" />
        Read coverage map
      </a>
    </aside>
  );
}
function App() {
  const [r, setR] = useState(getRoute),
    [mode, setMode] = useState("Spatial"),
    [reset, setReset] = useState(0),
    [q, setQ] = useState("");
  useEffect(() => {
    const f = () => setR(getRoute());
    window.addEventListener("hashchange", f);
    return () => window.removeEventListener("hashchange", f);
  }, []);
  useEffect(() => {
    if (r.view !== "read") window.scrollTo(0, 0);
  }, [r.view]);
  function select(id) {
    location.hash = route("atlas", id);
  }
  return (
    <>
      <header>
        <div className="bar">
          <a className="brand" href="#atlas" aria-label="Moxie atlas">
            <b aria-hidden="true">m</b>moxie
          </a>
          <span className="bar-divider" />
          <span className="project">API reference</span>
          <nav>
            <a
              className={r.view === "atlas" ? "active" : ""}
              href={route("atlas", r.id)}
            >
              <Glyph type="atlas" />
              Atlas
            </a>
            <a
              className={r.view === "index" ? "active" : ""}
              href={route("index", r.id)}
            >
              <Glyph type="index" />
              Family index
            </a>
          </nav>
        </div>
      </header>
      <main>
        {r.view === "read" ? (
          <Reader key={r.id} id={r.id} section={r.section} />
        ) : (
          <>
            <div className="intro">
              <div className="kicker mint">
                <span className="line" />
                scikit-learn compatibility
              </div>
              <h1>{r.view === "atlas" ? "Coverage atlas" : "Family index"}</h1>
              <p>
                {r.view === "atlas"
                  ? "Explore native Mojo APIs, compatibility gaps, and validation evidence by family."
                  : "Search the complete text of the family coverage maps."}
              </p>
            </div>
            {r.view === "index" ? (
              <Index q={q} setQ={setQ} />
            ) : (
              <>
                <div className="metrics">
                  <div>
                    <Glyph type="file" />
                    <b>{ids.length}</b> coverage maps
                  </div>
                  <div>
                    <Glyph type="layers" />
                    <b>{totalTables}</b> comparison tables
                  </div>
                  <div className="pin">
                    Reference <code>4358542a</code>
                  </div>
                </div>
                <div className="workspace">
                  <section className="network">
                    <div className="net-head">
                      <h2>Family network</h2>
                      <div className="toggle">
                        {["Spatial", "Flow"].map((m) => (
                          <button
                            key={m}
                            aria-pressed={mode === m}
                            onClick={() => setMode(m)}
                          >
                            <Glyph type={m === "Flow" ? "flow" : "globe"} />
                            {m}
                          </button>
                        ))}
                      </div>
                    </div>
                    <div className="canvas">
                      {mode === "Spatial" ? (
                        <Spatial
                          selected={r.id}
                          onSelect={select}
                          reset={reset}
                        />
                      ) : (
                        <Flow id={r.id} select={select} reset={reset} />
                      )}
                      <button
                        className="reset"
                        title="Reset view"
                        aria-label="Reset view"
                        onClick={() => setReset((n) => n + 1)}
                      >
                        <Glyph type="reset" />
                      </button>
                    </div>
                    <div className="net-foot">
                      <span>
                        {mode === "Spatial" ? "Drag to rotate" : "Drag to pan"}{" "}
                        · Scroll to zoom
                      </span>
                      <span>
                        {mode === "Spatial" ? "Three.js" : "React Flow"}
                      </span>
                    </div>
                  </section>
                  <Inspector id={r.id} select={select} />
                </div>
                <div className="legend">
                  <span>Browse by group</span>
                  {groups.map((g) => (
                    <button
                      key={g.name}
                      aria-pressed={g === groupOf(r.id)}
                      onClick={() => select(g.ids[0])}
                    >
                      <i style={{ background: g.color }} />
                      {g.name}
                    </button>
                  ))}
                </div>
              </>
            )}
          </>
        )}
      </main>
      <footer className="page-foot">
        <span>Moxie / API coverage</span>
        <span>
          Source revision <code>{revision.slice(0, 8)}</code>
        </span>
      </footer>
    </>
  );
}
createRoot(document.getElementById("root")).render(<App />);
