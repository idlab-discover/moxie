import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { execFileSync } from "node:child_process";
import { build } from "esbuild";
import { groups } from "./groups.mjs";

const dir = path.dirname(fileURLToPath(import.meta.url));
process.chdir(dir);
const dest = "../../api-coverage";
const files = (await fs.readdir(dest))
  .filter((name) => name.endsWith(".md"))
  .sort();
const ids = groups.flatMap((g) => g.ids);
if (
  ids.length !== files.length ||
  new Set(ids).size !== ids.length ||
  files.some((f) => !ids.includes(f.slice(0, -3)))
)
  throw Error(
    "Assign each coverage map to exactly one navigation group in groups.mjs.",
  );
const maps = Object.fromEntries(
  await Promise.all(
    files.map(async (f) => [
      f.slice(0, -3),
      await fs.readFile(path.join(dest, f), "utf8"),
    ]),
  ),
);
const revision = execFileSync(
  "git",
  ["log", "-1", "--format=%H", "--", "../../api-coverage/*.md"],
  { encoding: "utf8" },
).trim();
const { outputFiles, metafile } = await build({
  entryPoints: ["app.jsx"],
  bundle: true,
  minify: true,
  write: false,
  outdir: "out",
  format: "iife",
  target: "es2022",
  supported: { "template-literal": false },
  metafile: true,
  define: { "process.env.NODE_ENV": '"production"' },
});
const js = outputFiles.find((f) => f.path.endsWith(".js")).text;
const css = outputFiles.find((f) => f.path.endsWith(".css")).text;
const notices = [];
const packages = new Set(
  Object.keys(metafile.inputs)
    .filter((k) => k.startsWith("node_modules/"))
    .map((k) => k.match(/^node_modules\/(?:@[^/]+\/)?[^/]+/)[0]),
);
for (const pkg of [...packages].sort()) {
  const names = await fs.readdir(pkg);
  const files = names.filter((f) =>
    /^(licen[cs]e|copying|notice)(\.|$)/i.test(f),
  );
  for (const name of files)
    notices.push(
      pkg.slice(13) + "\n" + (await fs.readFile(pkg + "/" + name, "utf8")),
    );
}
const escape = (s) => s.replaceAll("&", "&amp;").replaceAll("<", "&lt;");
const html =
  '<!doctype html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="color-scheme" content="light"><title>Moxie · API coverage atlas</title><style>' +
  css +
  '</style></head><body><div id="root"></div><noscript>Enable JavaScript to explore the coverage atlas.</noscript><script id="coverage" type="application/json">' +
  JSON.stringify({ revision, maps }).replaceAll("<", "\\u003c") +
  '</script><template id="licenses"><pre>' +
  escape(notices.join("\n\n")) +
  "</pre></template><script>" +
  js.replace(/<\/script/gi, "<\\/script") +
  "</script></body></html>\n";
await fs.writeFile(path.join(dest, "index.html"), html);
console.log(
  "Embedded " +
    files.length +
    " maps and " +
    packages.size +
    " runtime packages.",
);
