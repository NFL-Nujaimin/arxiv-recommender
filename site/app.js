"use strict";

const DATA = "data";
const LS_SAVED = "axr.saved";
const LS_HIDDEN = "axr.hidden";
const N_RECS = 30;
const N_POPULAR = 10;
const EXAMPLES = {
  "Large language models": ["1706.03762", "2005.14165", "2203.02155"],
  "Computer vision": ["1512.03385", "2010.11929", "2103.00020"],
  "Generative models": ["2006.11239", "2112.10752", "1312.6114"],
  "Reinforcement learning": ["1707.06347", "1801.01290", "1509.02971"],
  "Quantum computing": ["1801.00862", "quant-ph/9707021"],
  "Cosmology": ["1807.06209", "astro-ph/9805201"],
};

const state = {
  catalog: [], byId: new Map(), topics: [], shards: new Map(), feedLoaded: false,
  saved: load(LS_SAVED), hidden: load(LS_HIDDEN),
};

const $ = (sel) => document.querySelector(sel);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g,
  (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const short = (t, n = 50) => (t.length > n ? t.slice(0, n - 2) + "…" : t);

function load(key) {
  try { return JSON.parse(localStorage.getItem(key)) || []; } catch { return []; }
}
function store() {
  localStorage.setItem(LS_SAVED, JSON.stringify(state.saved));
  localStorage.setItem(LS_HIDDEN, JSON.stringify(state.hidden));
}

function shardOf(id) {
  let h = 0;
  for (const c of id) h = (Math.imul(h, 31) + c.charCodeAt(0)) >>> 0;
  return h % 256;
}

async function getJSON(path) {
  const r = await fetch(`${DATA}/${path}`);
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return r.json();
}

async function related(id) {
  const s = shardOf(id);
  if (!state.shards.has(s)) {
    const p = getJSON(`related/${s}.json`);
    p.catch(() => state.shards.delete(s));
    state.shards.set(s, p);
  }
  const shard = await state.shards.get(s);
  return shard[id] || [];
}

// Rendering
function card(p, why = []) {
  const saved = state.saved.includes(p.id);
  const inCatalog = state.byId.has(p.id);
  const year = (p.date || "").slice(0, 4);
  return `<article class="card" data-id="${esc(p.id)}">
    <a class="title" href="https://arxiv.org/abs/${esc(p.id)}" target="_blank" rel="noopener">${esc(p.title)}</a>
    <div class="meta">${esc(p.authors)} · ${esc(year)} · <span class="chip">${esc(p.topic)}</span>
      · ${Number(p.citations || 0).toLocaleString()} citations</div>
    ${p.abstract ? `<p class="abstract">${esc(p.abstract)}…</p>` : ""}
    ${why.length ? `<ul class="why">${why.map((w) => `<li>${esc(w)}</li>`).join("")}</ul>` : ""}
    <div class="actions">
      ${inCatalog ? `<button data-act="save" ${saved ? "disabled" : ""}>${saved ? "Saved" : "Save"}</button>` : ""}
      ${inCatalog ? `<button data-act="related">Related papers</button>` : ""}
      <button data-act="hide" class="quiet">Not interested</button>
    </div>
  </article>`;
}

function fixWhy(w) {
  return w.replace(/cited by 1 of your saved papers/, "cited by that paper")
          .replace(/of your saved papers/, "of the source papers");
}

function relatedTo(from) {
  const names = from.slice(0, 2).map((id) => `“${short(state.byId.get(id)?.t || id)}”`);
  const more = from.length > 2 ? ` and ${from.length - 2} more of your papers` : "";
  return `related to ${names.join(" and ")}${more}`;
}

function renderSaved() {
  const box = $("#saved");
  if (!state.saved.length) { box.innerHTML = ""; return; }
  box.innerHTML = `<h3>Saved (${state.saved.length}) <button data-act="clear" class="quiet">Clear all</button></h3><ul class="saved-list">` +
    state.saved.map((id) => {
      const p = state.byId.get(id);
      return `<li data-id="${esc(id)}"><span>${esc(p ? short(p.t, 90) : id)}${p ? ` <span class="muted">(${p.y})</span>` : ""}</span>
        <button data-act="unsave" class="quiet" title="Remove">×</button></li>`;
    }).join("") + `</ul>`;
}

function renderSearch() {
  const q = $("#search").value.trim().toLowerCase();
  const box = $("#search-results");
  if (q.length < 2) { box.innerHTML = ""; return; }
  const tokens = q.split(/\s+/);
  const hits = state.catalog.filter((p) => p.id === q || tokens.every((t) => p.hay.includes(t)))
    .sort((a, b) => b.c - a.c).slice(0, 12);
  box.innerHTML = hits.length
    ? `<ul class="results">` + hits.map((p) => {
        const saved = state.saved.includes(p.id);
        return `<li data-id="${esc(p.id)}"><span><b>${esc(short(p.t, 100))}</b>
          <span class="muted">${esc(short(p.a, 60))} · ${p.y} · ${p.c.toLocaleString()} citations</span></span>
          <button data-act="save" ${saved ? "disabled" : ""}>${saved ? "Saved" : "Save"}</button></li>`;
      }).join("") + `</ul>`
    : `<p class="muted">No match among the ${state.catalog.length.toLocaleString()} papers in the demo catalog.</p>`;
}

async function renderRecs() {
  const box = $("#recs");
  if (!state.saved.length) {
    const examples = `<div class="empty"><p>Save a few papers above to get recommendations, or start from a field:</p>` +
      Object.keys(EXAMPLES).map((k) => `<button data-example="${esc(k)}">${esc(k)}</button>`).join(" ") + `</div>`;
    box.innerHTML = examples;
    try {
      const feed = await getJSON("feeds/all.json");
      const hidden = new Set(state.hidden);
      const items = feed.trending.filter((p) => !hidden.has(p.id)).slice(0, N_POPULAR);
      if (!state.saved.length) {
        box.innerHTML = examples + `<h2>Popular across arXiv right now</h2>` + items.map((p) => card(p, p.why)).join("");
      }
    } catch {}
    return;
  }
  box.innerHTML = `<p class="muted">Loading…</p>`;
  const lists = await Promise.all(state.saved.map((id) => related(id).then((l) => [id, l])));
  const excluded = new Set([...state.saved, ...state.hidden]);
  const agg = new Map();
  for (const [src, list] of lists) {
    list.forEach((p, rank) => {
      if (excluded.has(p.id)) return;
      const e = agg.get(p.id) || { p, score: 0, from: [] };
      e.score += 1 / Math.log2(rank + 2);
      e.from.push(src);
      agg.set(p.id, e);
    });
  }
  const explore = Number($("#explore").value);
  const decay = 1 - 0.6 * explore;
  const pool = [...agg.values()];
  const picked = [];
  const perTopic = new Map();
  while (picked.length < N_RECS && pool.length) {
    let best = 0, bestVal = -Infinity;
    pool.forEach((e, i) => {
      const v = e.score * decay ** (perTopic.get(e.p.topic) || 0);
      if (v > bestVal) { bestVal = v; best = i; }
    });
    const [e] = pool.splice(best, 1);
    picked.push(e);
    perTopic.set(e.p.topic, (perTopic.get(e.p.topic) || 0) + 1);
  }
  box.innerHTML = `<h2>For you</h2>` + (picked.length
    ? picked.map((e) => card(e.p, [relatedTo(e.from),
        ...(e.p.why || []).filter((w) => !w.includes("your saved")).slice(0, 1)])).join("")
    : `<p class="muted">Nothing left to show. Try “Reset hidden papers”.</p>`);
}

async function renderFeed() {
  const topic = $("#topic").value;
  const box = $("#feed");
  box.innerHTML = `<p class="muted">Loading…</p>`;
  try {
    const feed = await getJSON(`feeds/${topic}.json`);
    const hidden = new Set(state.hidden);
    const section = (title, items) => items?.length
      ? `<h2>${title}</h2>` + items.filter((p) => !hidden.has(p.id)).map((p) => card(p, p.why)).join("") : "";
    box.innerHTML = section("Trending: most cited in the last year", feed.trending) +
                    section("Newest in this topic", feed.recent);
  } catch (err) {
    box.innerHTML = `<p class="error">Could not load this feed (${esc(err.message)}).</p>`;
  }
}

async function openRelated(id) {
  const dlg = $("#related-dialog");
  $("#related-title").textContent = `Related to “${short(state.byId.get(id)?.t || id, 80)}”`;
  $("#related-list").innerHTML = `<p class="muted">Loading…</p>`;
  if (!dlg.open) dlg.showModal();
  const list = await related(id);
  $("#related-list").innerHTML = list.length
    ? list.map((p) => card(p, (p.why || []).map(fixWhy))).join("")
    : `<p class="muted">No related list for this paper.</p>`;
}

// Actions
function refresh() { store(); renderSaved(); renderSearch(); renderRecs(); }

document.addEventListener("click", (ev) => {
  const ex = ev.target.closest("[data-example]");
  if (ex) {
    state.saved = EXAMPLES[ex.dataset.example].filter((id) => state.byId.has(id));
    refresh();
    return;
  }
  const btn = ev.target.closest("[data-act]");
  if (!btn) return;
  if (btn.dataset.act === "clear") {
    state.saved = [];
    refresh();
    return;
  }
  const id = btn.closest("[data-id]")?.dataset.id;
  if (!id) return;
  const act = btn.dataset.act;
  if (act === "save" && !state.saved.includes(id)) {
    state.saved.push(id);
    btn.textContent = "Saved";
    btn.disabled = true;
    refresh();
  } else if (act === "unsave") {
    state.saved = state.saved.filter((x) => x !== id);
    refresh();
  } else if (act === "hide") {
    if (!state.hidden.includes(id)) state.hidden.push(id);
    store();
    btn.closest(".card")?.remove();
    if (btn.closest("#recs")) renderRecs();
  } else if (act === "related") {
    openRelated(id);
  }
});

function showTab(name) {
  document.querySelectorAll("nav button").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll("main > section").forEach((s) => { s.hidden = s.id !== `tab-${name}`; });
  if (name === "trending" && !state.feedLoaded) { state.feedLoaded = true; renderFeed(); }
  if (name === "map") window.initMap?.();
}

// Start
async function init() {
  document.querySelectorAll("nav button").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
  $("#related-close").addEventListener("click", () => $("#related-dialog").close());
  let timer;
  $("#search").addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(renderSearch, 150); });
  $("#explore").addEventListener("change", renderRecs);
  $("#topic").addEventListener("change", renderFeed);
  $("#reset-hidden").addEventListener("click", () => { state.hidden = []; refresh(); });

  const [meta, catalog, topics] = await Promise.all(
    [getJSON("meta.json"), getJSON("catalog.json"), getJSON("topics.json")]);
  $("#snapshot").textContent =
    `${meta.n_papers.toLocaleString()} papers · demo catalog ${meta.n_catalog.toLocaleString()} · data as of ${meta.snapshot_date}`;
  state.catalog = catalog;
  for (const p of catalog) {
    p.hay = `${p.t} ${p.a} ${p.id}`.toLowerCase();
    state.byId.set(p.id, p);
  }
  state.topics = topics;
  $("#topic").innerHTML = `<option value="all">All topics</option>` +
    [...topics].sort((a, b) => a.label.localeCompare(b.label))
      .map((t) => `<option value="${t.id}">${esc(t.label)}</option>`).join("");
  state.saved = state.saved.filter((id) => state.byId.has(id));
  renderSaved();
  renderRecs();
}

init().catch((err) => {
  $("main").insertAdjacentHTML("afterbegin", `<p class="error">Could not load the demo data: ${esc(err.message)}</p>`);
});
