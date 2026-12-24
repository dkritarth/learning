// Builds docs/ from notes/. Each folder in notes/ with a manifest.json is one topic. Math is rendered here, so the pages need no JavaScript.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import MarkdownIt from "markdown-it";
import texmath from "markdown-it-texmath";
import katex from "katex";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.join(here, "..");
const docs = path.join(root, "docs");
const escape = MarkdownIt().utils.escapeHtml;

const engine = {
  renderToString: (tex, options) => katex.renderToString(tex, { ...options, throwOnError: true, strict: "error" }),
};
const md = new MarkdownIt({ html: false, typographer: false }).use(texmath, { engine, delimiters: "dollars" });

const slug = (text) => text.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
md.renderer.rules.heading_open = (tokens, i) => `<${tokens[i].tag} id="${slug(tokens[i + 1].content)}">`;
md.renderer.rules.table_open = () => '<div class="table"><table>';
md.renderer.rules.table_close = () => "</table></div>";
md.renderer.rules.link_open = (tokens, i, options, env, self) => {
  const href = tokens[i].attrGet("href");
  const note = href.match(/^(?:\.\.\/)?([\w-]+)\/README\.md$/);
  if (note) tokens[i].attrSet("href", `${note[1]}.html`);
  return self.renderToken(tokens, i, options);
};

// GitHub also accepts display math in a ```math block, which is safer inside lists.
const fence = md.renderer.rules.fence;
md.renderer.rules.fence = (tokens, i, ...rest) =>
  tokens[i].info.trim() === "math"
    ? `<section>${engine.renderToString(tokens[i].content, { displayMode: true })}</section>`
    : fence(tokens, i, ...rest);

const site = "Learning";
const read = (...parts) => fs.readFileSync(path.join(root, "notes", ...parts), "utf8");
const title = (source) => source.match(/^# (.+)$/m)[1];

// A topic has papers (listed in its manifest, one folder each) and loose pages (any other .md file).
const topics = fs
  .readdirSync(path.join(root, "notes"))
  .filter((dir) => fs.existsSync(path.join(root, "notes", dir, "manifest.json")))
  .map((dir) => {
    const manifest = JSON.parse(read(dir, "manifest.json"));
    const loose = fs
      .readdirSync(path.join(root, "notes", dir))
      .filter((f) => f.endsWith(".md") && f !== "README.md")
      .map((f) => ({ file: f.replace(/\.md$/, ".html"), name: title(read(dir, f)), source: f }));
    const papers = (manifest.papers ?? []).filter((p) => !p.standin);
    const notes = papers.map((p) => ({
      file: `${p.id}.html`,
      name: `${p.label}. ${p.authors.split(",")[0].split(" ").pop()}`,
      source: `${p.id}/README.md`,
    }));
    return { dir, ...manifest, papers, loose, pages: [{ file: "index.html", name: "Overview" }, ...loose, ...notes] };
  });

function layout({ up = "", heading, body, topic, file }) {
  const at = topic ? topic.pages.findIndex((p) => p.file === file) : -1;
  const links = topic
    ? topic.pages
        .map((p) => `<a href="${p.file}"${p.file === file ? ' aria-current="page"' : ""}>${escape(p.name)}</a>`)
        .join("\n")
    : "";
  const sections = [...body.matchAll(/<h2 id="([^"]+)">([\s\S]*?)<\/h2>/g)].map((m) => `<a href="#${m[1]}">${m[2]}</a>`);
  const menu = topic
    ? `<details><summary>Contents</summary><div class="menu">
<div><b>${escape(topic.title)}</b>
${links}</div>
${sections.length ? `<div><b>On this page</b>\n${sections.join("\n")}</div>` : ""}
</div></details>`
    : "";
  const step = (p, word) => (p ? `<a href="${p.file}"><small>${word}</small>${escape(p.name)}</a>` : "<span></span>");
  const footer = topic ? `<footer>${step(topic.pages[at - 1], "Previous")}${step(topic.pages[at + 1], "Next")}</footer>` : "";
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${escape(heading === site ? site : `${heading} | ${site}`)}</title>
<link rel="icon" href="${up}assets/icon.svg">
<link rel="stylesheet" href="${up}assets/katex/katex.min.css">
<link rel="stylesheet" href="${up}assets/style.css">
</head>
<body>
<header><a class="site" href="${up}index.html"><img src="${up}assets/icon.svg" alt="" width="26" height="26">${site}</a>
${menu}</header>
<main>
${body}
</main>
${footer}
</body>
</html>
`;
}

function home() {
  const cards = topics
    .map((t) => {
      const done = t.papers.filter((p) => p.status === "summarized").length;
      const progress = t.papers.length ? `${t.papers.length} notes, ${done} finished` : `${t.loose.length} pages`;
      return `<a class="card" href="${t.dir}/index.html"><strong>${escape(t.title)}</strong><span>${escape(t.description)}</span><small>${progress}</small></a>`;
    })
    .join("\n");
  return `<h1>${site}</h1>
<p>Kritarth Dandapat's working notes: things I am reading, learning, and building.</p>
<h2 id="topics">Topics</h2>
${cards}`;
}

function overview(topic) {
  const rows = topic.papers
    .map(
      (p) => `<li><span class="number">${escape(p.label)}</span><div>
<a class="paper" href="${p.id}.html">${escape(p.title)}</a> <span class="status">${escape(p.status)}</span>
<p class="meta">${escape(p.authors)}, ${p.year}. ${escape(p.venue)}. <a href="${escape(p.page)}">Paper page</a></p>
<p>${escape(p.blurb)}</p>
</div></li>`,
    )
    .join("\n");
  const loose = topic.loose.map((p) => `<li><a href="${p.file}">${escape(p.name)}</a></li>`).join("\n");
  const backups = (topic.backups ?? [])
    .map(
      (b) =>
        `<li>${escape(b.authors)}, ${b.year}. <a href="${b.page}">${escape(b.title)}</a>. ${escape(b.venue)}. <a href="${b.free_page}">Free version</a></li>`,
    )
    .join("\n");
  const part = (id, heading, html) => (html ? `<h2 id="${id}">${heading}</h2>\n${html}` : "");
  return `<h1>${escape(topic.title)}</h1>
<p>${escape(topic.description)}</p>
${part("start-here", "Start here", loose && `<ul>\n${loose}\n</ul>`)}
${part("reading-order", "Reading order", rows && `<ol class="papers">\n${rows}\n</ol>`)}
${part("more-papers", "More papers", backups && `<ul>\n${backups}\n</ul>`)}`;
}

function render(dir, source) {
  const html = md.render(read(dir, source));
  // The math plugin turns a KaTeX error into page text, so look for it here.
  const error = html.match(/(?:ParseError|KaTeX parse error)[^<]*/);
  if (error) throw new Error(`notes/${dir}/${source}: ${error[0]}`);
  return html;
}

fs.rmSync(docs, { recursive: true, force: true });
fs.mkdirSync(path.join(docs, "assets/katex/fonts"), { recursive: true });
fs.writeFileSync(path.join(docs, "index.html"), layout({ heading: site, body: home() }));
let count = 1;
for (const topic of topics) {
  fs.mkdirSync(path.join(docs, topic.dir));
  for (const { file, source } of topic.pages) {
    const heading = source ? title(read(topic.dir, source)) : topic.title;
    const body = source ? render(topic.dir, source) : overview(topic);
    fs.writeFileSync(path.join(docs, topic.dir, file), layout({ up: "../", heading, body, topic, file }));
    count += 1;
  }
}

const dist = path.join(here, "node_modules/katex/dist");
const css = fs
  .readFileSync(path.join(dist, "katex.min.css"), "utf8")
  .replace(/,url\([^)]*\.(?:woff|ttf)\) format\("[^"]*"\)/g, "");
fs.writeFileSync(path.join(docs, "assets/katex/katex.min.css"), css);
for (const font of fs.readdirSync(path.join(dist, "fonts")).filter((f) => f.endsWith(".woff2")))
  fs.copyFileSync(path.join(dist, "fonts", font), path.join(docs, "assets/katex/fonts", font));
fs.copyFileSync(path.join(here, "node_modules/katex/LICENSE"), path.join(docs, "assets/katex/LICENSE"));
fs.copyFileSync(path.join(here, "style.css"), path.join(docs, "assets/style.css"));
fs.copyFileSync(path.join(root, "assets/icon.svg"), path.join(docs, "assets/icon.svg"));
fs.writeFileSync(path.join(docs, ".nojekyll"), "");
console.log(`Built ${count} pages in docs/`);
