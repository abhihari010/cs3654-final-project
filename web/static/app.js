// Draft board for the live-draft recommender. Series state lives here; /api/recommend ranks the next slot.
"use strict";

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const norm = (s) => s.toLowerCase().replace(/[^a-z0-9]/g, "");
const STORE = "draftSeries.v1";

let META = null;          // {champions, slots, none_id, roles}
let byId = new Map();     // id -> champion
let img = new Map();      // norm(name) -> Data Dragon image url
let suggestions = [];
let reqSeq = 0;
let roleFilter = null;

const fresh = () => ({ teams: ["Team 1", "Team 2"], fearless: true, swapNext: true, games: [{ blue: 0, red: 1, draft: [] }] });
let S = load() || fresh();
// Replay of a real series: RP = {series, g, k, ranks, playing}. S is then rebuilt from the real drafts up to game g,
// slot k (so the board, history and fearless locks work unchanged); the live series waits in LIVE.
let RP = null, LIVE = null;

function load() {
  try { const s = JSON.parse(localStorage.getItem(STORE)); return s && Array.isArray(s.games) ? s : null; } catch { return null; }
}
function save() {
  if (RP) return;  // a replay is never saved over the live series
  try { localStorage.setItem(STORE, JSON.stringify(S)); } catch { /* private mode: state just isn't kept */ }
}

const game = () => S.games[S.games.length - 1];
const slotOf = () => game().draft.length;
const done = () => slotOf() >= META.slots.length;

// Champions picked in earlier games: [id, 1 if picked by the team on BLUE in this game, else 2].
// In a normal (non-fearless) series earlier games don't constrain anything, so nothing is sent.
function used() {
  if (!S.fearless) return [];
  const cur = game(), out = [];
  for (const g of S.games.slice(0, -1)) {
    g.draft.forEach((id, k) => {
      const s = META.slots[k];
      if (s.ban || id === META.none_id) return;
      const team = s.side === "blue" ? g.blue : g.red;
      out.push([id, team === cur.blue ? 1 : 2]);
    });
  }
  return out;
}

function portrait(c, cls = "") {
  const url = c && img.get(norm(c.name));
  if (url) return `<img class="${cls}" src="${url}" alt="${esc(c.name)}" loading="lazy">`;
  const initials = c ? c.name.replace(/[^A-Za-z ]/g, "").split(" ").map((w) => w[0]).join("").slice(0, 2) : "";
  return `<div class="ph ${cls}">${esc(initials)}</div>`;
}

// ---------- rendering ----------
function render() {
  const g = game(), slot = slotOf(), lockedIds = new Set(used().map(([id]) => id));
  document.body.classList.toggle("replaying", !!RP);
  document.body.classList.toggle("first-red", !!RP && RP.series.games[RP.g].first_on === "red");
  $("replayBar").hidden = !RP;
  const notes = document.querySelectorAll(".side-note");
  if (RP) {
    const rg = RP.series.games[RP.g], other = rg.first_on === "blue" ? "red" : "blue";
    notes[0].textContent = `Drafts first · plays on the ${rg.first_on} side`;
    notes[1].textContent = `Drafts second · plays on the ${other} side`;
    renderReplay();
  } else {
    notes[0].textContent = "Drafts first: first ban, first pick";
    notes[1].textContent = "Drafts second";
  }
  $("fearless").checked = S.fearless;
  $("swapSides").checked = S.swapNext;
  for (const side of ["blue", "red"]) {
    const team = g[side];
    const input = $(side + "Name");
    if (document.activeElement !== input) input.value = S.teams[team];
    let bans = "", picks = "";
    META.slots.forEach((s, k) => {
      if (s.side !== side) return;
      const id = g.draft[k], c = byId.get(id), active = k === slot ? " active" : "";
      if (s.ban) {
        const skipped = id === META.none_id ? " skipped" : "";
        bans += `<div class="ban${active}${skipped}" title="${esc(s.label)}">${c ? portrait(c) : ""}</div>`;
      } else {
        picks += `<div class="pick${active}"><div class="portrait">${c ? portrait(c) : ""}</div>
          <div><div class="label">${esc(s.label)}</div><div class="name">${c ? esc(c.name) : ""}</div></div></div>`;
      }
    });
    $(side + "Bans").innerHTML = bans;
    $(side + "Picks").innerHTML = picks;
  }

  const n = S.games.length;
  $("seriesInfo").innerHTML = `<b>Game ${n}</b> · ${esc(S.teams[g.blue])} drafts first · ${S.fearless ? "Fearless" : "Normal"} series`;

  const turn = $("turn");
  if (done()) {
    turn.className = "turn done";
    turn.textContent = "Draft complete";
  } else {
    const s = META.slots[slot];
    turn.className = "turn " + s.side;
    turn.textContent = `${S.teams[g[s.side]]} · ${s.label}  (${slot + 1}/20)`;
  }
  $("skipBan").disabled = done() || !META.slots[slot].ban;
  $("undo").disabled = slot === 0 && n === 1;
  $("complete").hidden = !done();
  $("search").disabled = done();

  renderSuggestions();
  renderGrid(lockedIds);
  renderHistory(lockedIds.size);
}

function renderSuggestions() {
  const row = $("suggestions");
  if (done()) { row.innerHTML = `<div class="empty">No more slots in this game.</div>`; $("suggestHint").textContent = ""; return; }
  $("suggestHint").textContent = S.fearless && S.games.length > 1 ? "earlier games used as input · locked champions removed" : "";
  const top = suggestions[0]?.prob || 1, actual = replayTarget();
  row.innerHTML = suggestions.map((s, i) => {
    const c = byId.get(s.id), cls = s.id === actual ? " actual-pick" : "";
    return `<div class="card${cls}" data-id="${s.id}" title="${RP ? esc(c.name) : "Choose " + esc(c.name)}">
      <span class="rank">${i + 1}</span>${portrait(c)}
      <div class="cname">${esc(c.name)}</div>
      <div class="bar"><i style="width:${Math.max(4, (100 * s.prob) / top)}%"></i></div>
      <div class="pct">${(100 * s.prob).toFixed(1)}%</div></div>`;
  }).join("");
}

function visibleChamps() {
  const q = norm($("search").value);
  return META.champions.filter((c) => (!q || norm(c.name).includes(q)) && (!roleFilter || c.roles.includes(roleFilter)));
}

function renderGrid(lockedIds) {
  const taken = new Set(game().draft), topIds = new Set(suggestions.map((s) => s.id));
  $("grid").innerHTML = visibleChamps().map((c) => {
    const locked = lockedIds.has(c.id), off = done() || taken.has(c.id) || locked;
    const cls = ["champ", locked ? "locked" : "", !off && topIds.has(c.id) ? "top" : ""].join(" ");
    const why = locked ? " (picked earlier in the series)" : taken.has(c.id) ? " (already in this draft)" : "";
    return `<button class="${cls}" data-id="${c.id}" ${off ? "disabled" : ""} title="${esc(c.name + why)}">
      ${portrait(c)}<span>${esc(c.name)}</span></button>`;
  }).join("") || `<div class="empty">No champion matches.</div>`;
}

function renderHistory(nLocked) {
  const past = S.games.slice(0, -1);
  $("lockedCount").textContent = S.fearless && nLocked ? `· ${nLocked} champions locked for this game` : "";
  if (!past.length) { $("history").innerHTML = `<div class="empty">None yet. Finish this draft and press Next game to continue the series.</div>`; return; }
  $("history").innerHTML = past.map((g, i) => {
    const team = (side) => {
      const ids = g.draft.filter((id, k) => !META.slots[k].ban && META.slots[k].side === side);
      return `<div class="team ${side}"><b>${esc(S.teams[g[side]])}</b>${ids.map((id) => portrait(byId.get(id))).join("")}</div>`;
    };
    return `<div class="game-row"><span class="gtitle">Game ${i + 1}</span>${team("blue")}<span class="vs">vs</span>${team("red")}</div>`;
  }).join("");
}

// ---------- actions ----------
async function refresh() {
  render();
  if (done()) { suggestions = []; render(); return; }
  const mine = ++reqSeq, target = replayTarget(), key = RP && `${RP.g}:${RP.k}`;
  $("suggestions").style.opacity = .5;
  try {
    const body = { draft: game().draft, used: used(), fearless: S.fearless, n: 5 };
    if (target !== null && target !== META.none_id) body.target = target;
    const r = await fetch("/api/recommend", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
    const data = await r.json();
    if (mine !== reqSeq) return;          // a newer request is in flight
    suggestions = data.suggestions;
    if (RP && target !== null && target !== META.none_id) RP.ranks.set(key, { rank: data.target_rank, prob: data.target_prob });
  } catch (e) {
    if (mine !== reqSeq) return;
    suggestions = [];
    $("suggestions").innerHTML = `<div class="empty">Could not get suggestions: ${esc(e.message)}</div>`;
    $("suggestions").style.opacity = 1;
    return;
  }
  $("suggestions").style.opacity = 1;
  render();
}

// ---------- replay ----------
function replayTarget() {   // the champion actually played at the current replay step (null when not replaying)
  if (!RP) return null;
  const d = RP.series.games[RP.g].draft;
  return RP.k < d.length ? d[RP.k] : null;
}

function buildReplayState() {
  const { series, g, k } = RP, teams = series.teams;
  return {
    teams: [...teams], fearless: true, swapNext: false,
    games: series.games.slice(0, g + 1).map((x, i) => ({
      blue: teams.indexOf(x.first), red: teams.indexOf(x.second),
      draft: i < g ? x.draft.slice() : x.draft.slice(0, k),
    })),
  };
}

function renderReplay() {
  const { series, g, k } = RP, rg = series.games[g], target = replayTarget();
  $("replayTitle").textContent = `${series.stage}: ${series.teams.join(" vs ")} · Game ${g + 1} of ${series.games.length}`;
  const last = g === series.games.length - 1 && k >= rg.draft.length;
  $("rpBack").disabled = g === 0 && k === 0;
  $("rpNext").disabled = last;
  $("rpPlay").textContent = RP.playing ? "❚❚ Pause" : "▶ Play";
  $("rpPlay").disabled = last && !RP.playing;
  let html;
  if (target === null) html = `Game ${g + 1} complete · winner <b>${esc(rg.winner)}</b>`;
  else if (target === META.none_id) html = `Actually played: <b>skipped ban</b>`;
  else {
    const c = byId.get(target), r = RP.ranks.get(`${g}:${k}`);
    const badge = !r ? "" : r.rank === 1 ? `<span class="rk hit1">model's #1 pick</span>`
      : r.rank <= 5 ? `<span class="rk hit5">model's #${r.rank}</span>` : `<span class="rk miss">model's #${r.rank ?? "–"}</span>`;
    html = `Actually played: ${portrait(c)} <b>${esc(c.name)}</b> ${badge}`;
  }
  $("rpActual").innerHTML = html;
  const vals = [...RP.ranks.values()].filter((r) => r.rank);
  const t1 = vals.filter((r) => r.rank === 1).length, t5 = vals.filter((r) => r.rank <= 5).length, n = vals.length;
  $("rpTally").innerHTML = n ? `So far: top-1 <b>${t1}/${n}</b> (${Math.round(100 * t1 / n)}%) · top-5 <b>${t5}/${n}</b> (${Math.round(100 * t5 / n)}%)` : "";
}

async function replayStep(dir) {
  const games = RP.series.games;
  if (dir > 0) {
    if (RP.k < games[RP.g].draft.length) RP.k++;
    else if (RP.g < games.length - 1) { RP.g++; RP.k = 0; }
    else return false;
  } else {
    if (RP.k > 0) RP.k--;
    else if (RP.g > 0) { RP.g--; RP.k = games[RP.g].draft.length; }
    else return false;
  }
  S = buildReplayState();
  await refresh();
  return true;
}

async function startReplay(id) {
  const r = await fetch("/api/series/" + encodeURIComponent(id).replace(/%2F/g, "/"));
  if (!r.ok) return;
  if (!RP) LIVE = S;
  RP = { series: await r.json(), g: 0, k: 0, ranks: new Map(), playing: false };
  S = buildReplayState();
  refresh();
}

function exitReplay() {
  if (!RP) return;
  RP.playing = false;
  RP = null;
  S = LIVE || fresh();
  $("replayPick").value = "";
  refresh();
}

async function togglePlay() {
  if (!RP) return;
  RP.playing = !RP.playing;
  renderReplay();
  const me = RP;
  while (RP === me && RP.playing) {
    await new Promise((res) => setTimeout(res, 1400));
    if (RP !== me || !RP.playing) break;
    if (!(await replayStep(1))) { RP.playing = false; renderReplay(); }
  }
}

function choose(id) {
  if (done() || RP) return;
  const taken = new Set(game().draft), locked = new Set(used().map(([x]) => x));
  if (id !== META.none_id && (taken.has(id) || locked.has(id))) return;
  game().draft.push(id);
  $("search").value = "";
  save();
  refresh();
}

function undo() {
  if (RP) return;
  if (game().draft.length) game().draft.pop();
  else if (S.games.length > 1) { S.games.pop(); game().draft.pop(); }
  save();
  refresh();
}

function nextGame() {
  const g = game();
  S.games.push(S.swapNext ? { blue: g.red, red: g.blue, draft: [] } : { blue: g.blue, red: g.red, draft: [] });
  save();
  refresh();
}

// ---------- wiring ----------
function wire() {
  $("grid").addEventListener("click", (e) => { const b = e.target.closest(".champ"); if (b && !b.disabled) choose(+b.dataset.id); });
  $("suggestions").addEventListener("click", (e) => { const c = e.target.closest(".card"); if (c) choose(+c.dataset.id); });
  $("skipBan").onclick = () => choose(META.none_id);
  $("rpNext").onclick = () => { if (RP) { RP.playing = false; replayStep(1); } };
  $("rpBack").onclick = () => { if (RP) { RP.playing = false; replayStep(-1); } };
  $("rpPlay").onclick = togglePlay;
  $("rpExit").onclick = exitReplay;
  $("replayPick").onchange = (e) => { if (e.target.value) startReplay(e.target.value); else exitReplay(); };
  $("undo").onclick = undo;
  $("nextGame").onclick = nextGame;
  $("swapSides").onchange = (e) => { S.swapNext = e.target.checked; save(); };
  $("fearless").onchange = (e) => { S.fearless = e.target.checked; save(); refresh(); };
  $("resetSeries").onclick = () => { const t = S.teams; S = fresh(); S.teams = t; save(); refresh(); };
  for (const side of ["blue", "red"]) {
    $(side + "Name").oninput = (e) => { S.teams[game()[side]] = e.target.value || (side === "blue" ? "Blue" : "Red"); save(); render(); };
  }
  $("search").addEventListener("input", () => renderGrid(new Set(used().map(([id]) => id))));
  $("search").addEventListener("keydown", (e) => {
    if (e.key !== "Enter") return;
    const first = $("grid").querySelector(".champ:not(:disabled)");
    if (first) choose(+first.dataset.id);
  });
  document.addEventListener("keydown", (e) => {   // start typing anywhere to search; arrows/space drive a replay
    if (RP && !/INPUT|SELECT/.test(document.activeElement.tagName)) {
      if (e.key === "ArrowRight") { e.preventDefault(); $("rpNext").click(); return; }
      if (e.key === "ArrowLeft") { e.preventDefault(); $("rpBack").click(); return; }
      if (e.key === " ") { e.preventDefault(); togglePlay(); return; }
      if (e.key === "Escape") { exitReplay(); return; }
    }
    if (RP) return;
    if (e.key.length === 1 && !e.ctrlKey && !e.metaKey && !e.altKey && !/INPUT|TEXTAREA/.test(document.activeElement.tagName)) $("search").focus();
    if (e.key === "z" && (e.ctrlKey || e.metaKey) && document.activeElement.tagName !== "INPUT") { e.preventDefault(); undo(); }
  });
  const roles = $("roles");
  roles.innerHTML = ["All", ...META.roles].map((r) => `<button data-role="${r}" class="${r === "All" ? "on" : ""}">${r}</button>`).join("");
  roles.hidden = !META.champions.some((c) => c.roles.length);   // no role data yet
  roles.onclick = (e) => {
    const b = e.target.closest("button"); if (!b) return;
    roleFilter = b.dataset.role === "All" ? null : b.dataset.role;
    roles.querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
    renderGrid(new Set(used().map(([id]) => id)));
  };
}

// Champion portraits from Riot's Data Dragon CDN; the board still works (initials) if it can't be reached.
async function loadImages() {
  try {
    const v = (await (await fetch("https://ddragon.leagueoflegends.com/api/versions.json")).json())[0];
    const data = (await (await fetch(`https://ddragon.leagueoflegends.com/cdn/${v}/data/en_US/champion.json`)).json()).data;
    for (const c of Object.values(data)) img.set(norm(c.name), `https://ddragon.leagueoflegends.com/cdn/${v}/img/champion/${c.image.full}`);
    render();
  } catch { /* offline: initials placeholders */ }
}

(async function init() {
  META = await (await fetch("/api/meta")).json();
  byId = new Map(META.champions.map((c) => [c.id, c]));
  // drop a saved series that no longer fits this vocabulary
  const ok = (id) => id === META.none_id || byId.has(id);
  if (!S.games.every((g) => g.draft.every(ok) && g.draft.length <= META.slots.length)) S = fresh();
  wire();
  refresh();
  loadImages();
  try {
    const list = await (await fetch("/api/series")).json();
    $("replayPick").innerHTML += list.map((s) =>
      `<option value="${esc(s.id)}">${esc(s.stage)}: ${esc(s.teams.join(" vs "))} (${s.n_games} game${s.n_games > 1 ? "s" : ""})</option>`).join("");
  } catch { $("replayPick").hidden = true; }
})();
