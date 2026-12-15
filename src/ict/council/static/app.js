"use strict";
{
const COLORS = ["#1f6f8b", "#a8551b", "#6d4c9f", "#0e7c86", "#b23a48", "#7a6a1f", "#3b5ba5", "#8c4f7d"];
const LAB = { openai: "O", anthropic: "A", google: "G", "x-ai": "X", deepseek: "D", qwen: "Q", "meta-llama": "M", mistralai: "M", moonshotai: "K", "z-ai": "Z" };
const MODES = {
  chat: { place: "Message the council…", sys: null },
  debate: { place: "Optional note to steer this debate round…", sys: "Debate round · each member read the others’ latest positions" },
  synthesis: { place: "Optional note for the moderator’s plan…", sys: "Consensus plan · written by the moderator" },
  review: { place: "Optional note for the reviewers…", sys: "Review · each member scores the latest plan" },
};
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const money = (x) => "$" + (x || 0).toFixed(2);
const kfmt = (n) => (n >= 1000 ? (n / 1000).toFixed(1) + "k" : String(n));

let defaults = null, models = [], debate = null, es = null;
let mode = "chat", targets = new Set();
const expanded = new Set(), dirty = new Set();
let refreshTimer = null, estTimer = null, estSeq = 0;

// ------------------------------------------------------------ markdown with math
const MATH_RE = /\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\)|\$(?![\s\d])[^$\n]+?(?<!\s)\$(?!\d)/g;
function tex(src) {
  let display = false, t = src;
  if (src.startsWith("$$") || src.startsWith("\\[")) { display = true; t = src.slice(2, -2); }
  else if (src.startsWith("\\(")) t = src.slice(2, -2);
  else t = src.slice(1, -1);
  try { return katex.renderToString(t, { displayMode: display, throwOnError: false }); } catch { return esc(src); }
}
function md(text) {
  if (!window.marked || !window.DOMPurify) return `<p>${esc(text)}</p>`;
  const math = [];
  const parts = String(text || "").split(/(```[\s\S]*?(?:```|$))/g);
  const prot = parts.map((p, i) => (i % 2 ? p : p.replace(MATH_RE, (m) => { math.push(m); return `@@M${math.length - 1}@@`; }))).join("");
  let html = DOMPurify.sanitize(marked.parse(prot, { gfm: true }));
  html = html.replace(/<table>/g, '<div class="tbl"><table>').replace(/<\/table>/g, "</table></div>");
  return html.replace(/@@M(\d+)@@/g, (_, i) => (window.katex ? tex(math[+i]) : esc(math[+i])));
}

// ------------------------------------------------------------ api
async function api(path, opts = {}) {
  const r = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  const ct = r.headers.get("content-type") || "";
  const body = ct.includes("json") ? await r.json() : await r.text();
  if (!r.ok) { const e = new Error(body?.detail || r.statusText); e.status = r.status; e.body = body; throw e; }
  return body;
}
const post = (path, data) => api(path, { method: "POST", body: JSON.stringify(data || {}) });

// ------------------------------------------------------------ helpers
const nameOf = (m) => debate?.names?.[m] || m.split("/").pop();
const colorOf = (m) => COLORS[Math.max(0, debate.panel.indexOf(m)) % COLORS.length];
const labInitial = (m) => LAB[m.split("/")[0]] || m.split("/")[0][0].toUpperCase();
function avatar(c, cls = "av") {
  if (c.label === "Moderator") return `<span class="${cls} mod" title="Moderator">M</span>`;
  return `<span class="${cls}" style="background:${colorOf(c.model)}" title="${esc(c.model)}">${esc(labInitial(c.model))}</span>`;
}
const latest = () => debate.rounds.at(-1);
const pendingList = () => latest().contributions.filter((c) => ["queued", "error", "stopped"].includes(c.status));
const hasPlan = () => debate.rounds.some((r) => r.kind === "synthesis" && r.contributions[0]?.status === "done");
function latestPlan() {
  for (const r of [...debate.rounds].reverse()) if (r.kind === "synthesis" && r.contributions[0]?.status === "done") return { r, c: r.contributions[0] };
  return null;
}
function find(cid) {
  for (const r of debate.rounds) for (const c of r.contributions) if (c.id === cid) return { r, c };
  return null;
}
function nearBottom() { const t = $("#thread"); return t.scrollHeight - t.scrollTop - t.clientHeight < 140; }
function toBottom() { const t = $("#thread"); t.scrollTop = t.scrollHeight; }

// ------------------------------------------------------------ conversations list
async function loadList() {
  const list = await api("/api/debates");
  $("#convos").innerHTML = list.map((d) => `<li data-id="${esc(d.id)}" aria-current="${debate?.id === d.id}">${esc(d.title)}<small>${new Date(d.created * 1000).toLocaleDateString()} · ${money(d.spent)}${d.busy ? " · working" : ""}</small></li>`).join("")
    || `<li style="cursor:default;color:var(--ink3)">None yet</li>`;
  document.querySelectorAll("#convos li[data-id]").forEach((li) => (li.onclick = () => { closeDrawers(); open(li.dataset.id); }));
}

async function open(id) {
  if (es) { es.close(); es = null; }
  debate = await api(`/api/debates/${id}`);
  location.hash = id;
  targets = new Set(debate.panel);
  setMode("chat", false);
  render();
  toBottom();
  connect();
  loadList();
  estimate();
}

function connect() {
  es = new EventSource(`/api/debates/${debate.id}/events?since=${debate.event_seq || 0}`);
  es.onmessage = (m) => onEvent(JSON.parse(m.data));
}

function onEvent(ev) {
  if (!debate) return;
  debate.event_seq = ev.seq + 1;
  const hit = ev.cid ? find(ev.cid) : null;
  if (ev.type === "delta") {
    if (!hit) return scheduleRefresh();
    const start = ev.end - ev.text.length;
    if (hit.c.content.length === start) hit.c.content += ev.text;
    else if (hit.c.content.length < start) return scheduleRefresh();
    hit.c.status = "running"; dirty.add(ev.cid);
  } else if (ev.type === "reasoning") {
    if (hit) { hit.c.reasoning_n = ev.n; hit.c.status = "running"; dirty.add(ev.cid); }
  } else if (ev.type === "status") {
    if (hit) { hit.c.status = ev.status; dirty.add(ev.cid); }
    if (ev.status !== "running") scheduleRefresh(300);
  } else if (ev.type === "refresh") scheduleRefresh();
}

function scheduleRefresh(ms = 150) { clearTimeout(refreshTimer); refreshTimer = setTimeout(refresh, ms); }
async function refresh() {
  if (!debate) return;
  const stick = nearBottom();
  debate = await api(`/api/debates/${debate.id}`);
  render();
  if (stick) toBottom();
  loadList();
  estimate();
}

setInterval(() => {
  if (!dirty.size || !debate) return;
  const stick = nearBottom();
  for (const cid of dirty) {
    const hit = find(cid), el = document.querySelector(`[data-cid="${cid}"]`);
    if (hit && el) el.replaceWith(msgEl(hit.c, hit.r));
  }
  dirty.clear();
  renderCouncil();
  if (stick) toBottom();
}, 250);

// ------------------------------------------------------------ rendering
function render() {
  const on = !!debate;
  $("#welcome").hidden = on;
  $("#composer").hidden = $("#meter").hidden = $("#export").hidden = !on;
  if (!on) return;
  $("#title").textContent = debate.title;
  $("#subtitle").textContent = `${debate.panel.length} panelists · moderator ${nameOf(debate.moderator)} · ${debate.rounds.length} rounds`;
  const frac = debate.spent / debate.budget_usd;
  $("#meter-text").textContent = `${money(debate.spent)} of ${money(debate.budget_usd)}`;
  $("#meter-fill").style.width = Math.min(100, frac * 100) + "%";
  $("#meter-fill").classList.toggle("over", frac > 1);
  $("#export").href = `/api/debates/${debate.id}/export`;

  const t = $("#thread");
  [...t.children].forEach((n) => { if (n.id !== "welcome") n.remove(); });
  const frag = document.createDocumentFragment();
  const brief = document.createElement("div");
  brief.className = "sys";
  brief.innerHTML = `<span><b>Research brief</b> · ${kfmt(debate.brief.length)} characters · <button class="more" type="button" style="padding:0;min-height:0">read it</button></span>`;
  brief.querySelector("button").onclick = () => showBrief();
  frag.appendChild(brief);
  debate.rounds.forEach((r) => roundEls(r).forEach((el) => frag.appendChild(el)));
  t.appendChild(frag);
  renderPending();
  renderComposer();
  renderCouncil();
  renderPlan();
  $("#pane-brief").innerHTML = md(debate.brief);
}

function sysEl(html) { const d = document.createElement("div"); d.className = "sys"; d.innerHTML = `<span>${html}</span>`; return d; }

function roundEls(r) {
  const out = [];
  const cost = r.contributions.reduce((s, c) => s + (c.cost || 0), 0);
  const costTxt = cost ? ` · ${money(cost)}` : "";
  if (r.kind === "opening") out.push(sysEl(`<b>Opening statements</b> · each member answered the brief independently${costTxt}`));
  if (r.pi_note) {
    const you = document.createElement("div");
    you.className = "you";
    let to;
    if (r.kind === "chat") {
      const t = r.targets || debate.panel;
      const allPanel = debate.panel.every((m) => t.includes(m));
      const mod = t.includes("moderator");
      to = allPanel ? (mod ? "to everyone and the moderator" : "to everyone")
        : "to " + t.map((x) => (x === "moderator" ? "the moderator" : nameOf(x))).join(", ");
    } else {
      to = `note for the ${r.kind === "synthesis" ? "plan" : r.kind === "review" ? "review" : "debate round"}`;
    }
    you.innerHTML = `<div class="bubble"><span class="tag">You · ${esc(to)}</span>${esc(r.pi_note)}</div>`;
    out.push(you);
  }
  if (MODES[r.kind]?.sys) out.push(sysEl(`<b>${esc(MODES[r.kind].sys.split(" · ")[0])}</b> · ${esc(MODES[r.kind].sys.split(" · ")[1])}${costTxt}`));
  else if (r.kind === "chat" && cost) out.push(sysEl(`${r.contributions.length} ${r.contributions.length === 1 ? "reply" : "replies"}${costTxt}`));
  if (r.kind === "review") {
    const s = document.createElement("div");
    s.className = "scores";
    s.innerHTML = r.contributions.filter((c) => c.review).map((c) => `<span class="score">${avatar(c)}${esc(nameOf(c.model))} <span class="verdict ${c.review.verdict}">${c.review.verdict === "endorse_with_amendments" ? "amend" : c.review.verdict}${c.review.score != null ? " · " + c.review.score : ""}</span></span>`).join("");
    if (s.innerHTML) out.push(s);
  }
  r.contributions.filter((c) => c.status !== "skipped").forEach((c) => out.push(msgEl(c, r)));
  return out;
}

function msgEl(c, r) {
  const el = document.createElement("div");
  el.className = "msg" + (r.kind === "synthesis" ? " plan" : "");
  el.dataset.cid = c.id;
  const isPlan = r.kind === "synthesis";
  const version = isPlan ? debate.rounds.filter((x) => x.kind === "synthesis" && x.index <= r.index).length : 0;
  const title = isPlan ? `Consensus plan v${version}` : esc(nameOf(c.model));
  const who = isPlan ? `by ${esc(nameOf(c.model))}` : c.label === "Moderator" ? "Moderator" : esc(c.label);
  let state = "", stateCls = "state";
  if (c.status === "running") { state = c.content ? "writing…" : "thinking…"; stateCls += " live"; }
  else if (c.status === "queued") state = "waiting to run";
  else if (c.status === "error" || c.status === "stopped") { state = c.status === "error" ? "failed" : "stopped"; stateCls += " bad"; }
  const verdict = c.review ? `<span class="verdict ${c.review.verdict}">${c.review.verdict.replaceAll("_", " ")}${c.review.score != null ? " · " + c.review.score + "/10" : ""}</span>` : "";

  let body = "";
  if (c.content) body = md(c.content);
  else if (c.status === "running") {
    const n = c.reasoning_n || (c.reasoning || "").length;
    body = `<p class="thinking">${n ? `Reasoning… ${kfmt(n)} characters so far` : "Waiting for the model…"}</p>`;
  } else if (c.status === "queued") body = `<p class="thinking">Not run yet.</p>`;
  const long = c.content.length > 1800 && c.status !== "running";
  const open = expanded.has(c.id) || (isPlan && r === latestPlan()?.r);
  const u = c.usage || {};
  const secs = c.started && c.finished ? Math.round(c.finished - c.started) : null;
  const facts = [
    c.seeded_from ? "from saved answer" : null,
    u.completion_tokens ? `${kfmt(u.completion_tokens)} tokens${u.completion_tokens_details?.reasoning_tokens ? ` (${kfmt(u.completion_tokens_details.reasoning_tokens)} reasoning)` : ""}` : null,
    c.cost ? money(c.cost) : null,
    secs != null ? `${secs} s` : null,
    c.served_by ? `via ${esc(c.served_by)}` : null,
  ].filter(Boolean);

  el.innerHTML = `${avatar(c)}
    <div class="msg-main">
      <div class="msg-head"><span class="name">${title}</span><span class="who">${who}</span>${verdict}<span class="${stateCls}">${state}</span></div>
      <div class="body md ${long && !open ? "clamp" : ""}">${body}</div>
      ${long ? `<button class="more" type="button" data-act="toggle">${open ? "Show less" : "Show the full reply"}</button>` : ""}
      ${c.error ? `<p class="err">${esc(c.error)}</p>` : ""}
      ${c.status === "queued" ? "" : `<div class="foot">${facts.map((f) => `<span>${f}</span>`).join("")}<span class="gap"></span>
        <button type="button" data-act="prompt">What it saw</button>
        ${(c.reasoning || "").length ? `<button type="button" data-act="reasoning">Reasoning</button>` : ""}
        ${c.content ? `<button type="button" data-act="read">Open</button>` : ""}</div>`}
    </div>`;
  el.addEventListener("click", (e) => {
    const act = e.target.closest("[data-act]")?.dataset.act;
    if (!act) return;
    if (act === "toggle") { expanded.has(c.id) ? expanded.delete(c.id) : expanded.add(c.id); el.replaceWith(msgEl(c, r)); }
    if (act === "read") reader(`${title} · ${who}`, md(c.content));
    if (act === "reasoning") reader(`${title} · reasoning`, `<pre class="raw">${esc(c.reasoning)}</pre>`);
    if (act === "prompt") showPrompt(c, title);
  });
  return el;
}

function renderPending() {
  const box = $("#pending");
  const pend = pendingList();
  if (debate.busy || !pend.length) { box.hidden = true; return; }
  const names = pend.map((c) => (c.label === "Moderator" ? "the moderator" : nameOf(c.model))).join(", ");
  box.hidden = false;
  box.innerHTML = `<span>${esc(names)} ${pend.length === 1 ? "hasn't" : "haven't"} answered yet.</span>
    <button class="btn small primary" type="button" id="run-pending">Run now</button>
    <button class="btn small ghost" type="button" id="skip-pending">Skip</button>`;
  $("#run-pending").onclick = runPending;
  $("#skip-pending").onclick = async () => { await post(`/api/debates/${debate.id}/skip`); refresh(); };
}

function renderComposer() {
  const busy = debate.busy, pend = pendingList().length > 0;
  document.querySelectorAll(".modes button").forEach((b) => {
    b.disabled = b.dataset.mode === "review" && !hasPlan();
  });
  if (mode === "review" && !hasPlan()) setMode("chat", false);
  $("#msg").placeholder = MODES[mode].place;
  const to = $("#to");
  if (mode === "chat") {
    const all = debate.panel.every((m) => targets.has(m));
    to.innerHTML = `<span>To</span><button type="button" class="chip text" data-t="__all" aria-pressed="${all}">Everyone</button>` +
      debate.panel.map((m) => `<button type="button" class="chip" data-t="${esc(m)}" aria-pressed="${targets.has(m)}"><span class="dot" style="background:${colorOf(m)}">${esc(labInitial(m))}</span>${esc(nameOf(m))}</button>`).join("") +
      `<button type="button" class="chip" data-t="moderator" aria-pressed="${targets.has("moderator")}"><span class="dot" style="background:var(--brown)">M</span>Moderator</button>`;
    to.querySelectorAll(".chip").forEach((b) => (b.onclick = () => {
      const t = b.dataset.t;
      if (t === "__all") { const all = debate.panel.every((m) => targets.has(m)); debate.panel.forEach((m) => (all ? targets.delete(m) : targets.add(m))); }
      else targets.has(t) ? targets.delete(t) : targets.add(t);
      renderComposer(); estimate();
    }));
  } else {
    const who = mode === "synthesis" ? `The moderator, ${esc(nameOf(debate.moderator))}, writes the plan from everyone’s latest positions.`
      : mode === "debate" ? `All ${debate.panel.length} panelists answer. Each sees the others’ latest positions, labelled Panelist A–${"ABCDEFGHIJ"[debate.panel.length - 1]}.`
      : `All ${debate.panel.length} panelists score the latest plan.`;
    to.innerHTML = `<span>${who}</span>`;
  }
  const send = $("#send");
  if (busy) { send.textContent = "Stop"; send.className = "btn stop send"; send.disabled = false; }
  else { send.textContent = "Send"; send.className = "btn primary send"; send.disabled = pend || (mode === "chat" && !targets.size); }
}

function setMode(m, rerender = true) {
  mode = m;
  document.querySelectorAll(".modes button").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.mode === m)));
  if (rerender && debate) { renderComposer(); estimate(); }
}
document.querySelectorAll(".modes button").forEach((b) => (b.onclick = () => setMode(b.dataset.mode)));

function renderCouncil() {
  if (!debate) return;
  const spend = {}, live = {};
  for (const r of debate.rounds) for (const c of r.contributions) {
    const key = c.label === "Moderator" ? "__mod" : c.model;
    spend[key] = (spend[key] || 0) + (c.cost || 0);
    if (c.status === "running") live[key] = c.content ? "writing…" : "thinking…";
  }
  const row = (key, model, label, av) => `<div class="member">${av}<div><div class="nm">${esc(nameOf(model))}</div>
    <div class="sub">${esc(label)} · ${esc(model)}</div></div>
    <div class="spend">${live[key] ? `<span class="live">${live[key]}</span>` : money(spend[key])}</div></div>`;
  const conv = debate.convergence;
  $("#pane-council").innerHTML =
    debate.panel.map((m, i) => row(m, m, `Panelist ${"ABCDEFGHIJKLMNOPQRSTUVWXYZ"[i]}`, avatar({ model: m, label: "" }))).join("") +
    row("__mod", debate.moderator, "Moderator", `<span class="av mod">M</span>`) +
    `<h4>Agreement on the plan</h4>` +
    (conv.length ? conv.map((v, i) => {
      const n = Math.max(1, v.endorse + v.amend + v.reject);
      return `<div class="conv-row"><span>Review ${i + 1}</span><span class="stack-bar">
        <i style="width:${(v.endorse / n) * 100}%;background:var(--ok)"></i><i style="width:${(v.amend / n) * 100}%;background:var(--warn)"></i><i style="width:${(v.reject / n) * 100}%;background:var(--bad)"></i></span>
        <span>${v.mean_score != null ? v.mean_score.toFixed(1) : "–"}/10</span></div>`;
    }).join("") + `<p class="empty-pane" style="font-size:12.5px">Green endorse · amber amend · red reject</p>`
      : `<p class="empty-pane">No reviews yet. Write a plan, then ask the panel to review it.</p>`) +
    `<h4>How it works</h4><ul class="how">
      <li><b>Chat</b> sends your message to the members you pick. Each sees the brief, the recent conversation, the latest plan and its own full position, and replies briefly.</li>
      <li><b>Debate round</b>: everyone reads everyone else’s latest full position and concedes, contests and revises.</li>
      <li><b>Write plan</b>: the moderator turns the positions into one plan, marking what is unanimous, majority or contested.</li>
      <li><b>Review plan</b>: each member endorses, amends or rejects it with a score.</li>
      <li>Members see each other only as Panelist A, B, …, never by model name. “What it saw” under any reply shows its exact prompt.</li></ul>
    <h4>Settings</h4><div class="settings">
      <label>Reasoning effort for chat <select id="s-ceffort">${["low", "medium", "high"].map((x) => `<option ${x === debate.chat_effort ? "selected" : ""}>${x}</option>`).join("")}</select></label>
      <label>Reasoning effort for rounds <select id="s-effort">${["low", "medium", "high", "xhigh"].map((x) => `<option ${x === debate.effort ? "selected" : ""}>${x}</option>`).join("")}</select></label></div>`;
  const patch = async (body) => { debate = { ...debate, ...(await api(`/api/debates/${debate.id}`, { method: "PATCH", body: JSON.stringify(body) })) }; estimate(); };
  $("#s-ceffort").onchange = (e) => patch({ chat_effort: e.target.value });
  $("#s-effort").onchange = (e) => patch({ effort: e.target.value });
}

function renderPlan() {
  const p = latestPlan();
  $("#pane-plan").innerHTML = p ? `<p class="empty-pane" style="margin-top:0">Consensus plan v${debate.rounds.filter((x) => x.kind === "synthesis" && x.index <= p.r.index).length} · by ${esc(nameOf(p.c.model))}</p>` + md(p.c.content)
    : `<p class="empty-pane">No plan yet. Choose <b>Write plan</b> below when the panel has said enough.</p>`;
}

// ------------------------------------------------------------ reader views
function reader(title, html) {
  $("#reader-title").innerHTML = `<b>${title}</b>`;
  $("#reader-body").innerHTML = html;
  $("#reader").showModal();
  $("#reader-body").scrollTop = 0;
}
$("#reader-close").onclick = () => $("#reader").close();
function showBrief() { reader("Research brief", `<div class="md">${md(debate.brief)}</div>`); }
async function showPrompt(c, title) {
  reader(`What ${title} saw`, `<p class="thinking">Loading…</p>`);
  try {
    const p = await api(`/api/debates/${debate.id}/contributions/${c.id}/prompt`);
    $("#reader-body").innerHTML = (p.note ? `<p class="err" style="color:var(--warn)">${esc(p.note)}</p>` : "") +
      `<p class="label">About ${kfmt(p.approx_tokens)} tokens in total</p>
       <p class="label">System prompt</p><pre class="raw">${esc(p.system)}</pre>
       <p class="label">User message</p><pre class="raw">${esc(p.user)}</pre>`;
  } catch (e) { $("#reader-body").innerHTML = `<p class="err">${esc(e.message)}</p>`; }
}

// ------------------------------------------------------------ sending
function ask(title, html, ok = "Continue") {
  return new Promise((resolve) => {
    $("#confirm-title").textContent = title;
    $("#confirm-text").innerHTML = html;
    $("#confirm-ok").textContent = ok;
    const d = $("#confirm");
    d.returnValue = "";
    d.onclose = () => resolve(d.returnValue === "ok");
    d.showModal();
  });
}

function payload(force = false) {
  return { kind: mode, message: $("#msg").value.trim() || null, targets: mode === "chat" ? [...targets] : null, force };
}

async function estimate() {
  if (!debate) return;
  clearTimeout(estTimer);
  estTimer = setTimeout(async () => {
    const seq = ++estSeq, hint = $("#hint");
    if (debate.busy) { hint.textContent = "The council is working. Replies appear as they are written."; return; }
    if (pendingList().length) { hint.textContent = ""; return; }
    if (mode === "chat" && !targets.size) { hint.textContent = "Pick at least one member to talk to."; return; }
    try {
      const q = await post(`/api/debates/${debate.id}/estimate`, payload());
      if (seq !== estSeq) return;
      hint.textContent = `About ${money(q.estimate_usd)} for ${q.calls} ${q.calls === 1 ? "reply" : "replies"} · ${money(q.spent_usd)} of ${money(q.budget_usd)} spent · Enter to send, Shift+Enter for a new line`;
    } catch (e) { if (seq === estSeq) hint.textContent = e.message; }
  }, 400);
}

async function send(force = false) {
  const body = payload(force);
  if (mode === "chat" && !body.message) { $("#msg").focus(); return; }
  try {
    await post(`/api/debates/${debate.id}/send`, body);
    $("#msg").value = ""; autosize();
    debate.busy = true;
    renderComposer();
    toBottom();
  } catch (e) {
    if (e.status === 402) {
      const q = e.body.quote;
      const ok = await ask("This would go over budget", `It should cost about <b>${money(q.estimate_usd)}</b>, and ${money(q.spent_usd)} of your ${money(q.budget_usd)} budget is already spent.`, "Send anyway");
      if (ok) return send(true);
    } else ask("Couldn't send", esc(e.message), "OK");
  }
}

async function runPending(force = false) {
  try {
    await post(`/api/debates/${debate.id}/run`, { force });
    debate.busy = true; renderPending(); renderComposer();
  } catch (e) {
    if (e.status === 402) {
      const q = e.body.quote;
      if (await ask("This would go over budget", `About <b>${money(q.estimate_usd)}</b>; ${money(q.spent_usd)} of ${money(q.budget_usd)} spent.`, "Run anyway")) runPending(true);
    } else ask("Couldn't run", esc(e.message), "OK");
  }
}

$("#composer").onsubmit = async (e) => {
  e.preventDefault();
  if (debate.busy) { await post(`/api/debates/${debate.id}/stop`); $("#hint").textContent = "Stopping…"; return; }
  send();
};
$("#msg").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("#composer").requestSubmit(); }
});
function autosize() { const t = $("#msg"); t.style.height = "auto"; t.style.height = Math.min(t.scrollHeight, window.innerHeight * 0.4) + "px"; }
$("#msg").addEventListener("input", () => { autosize(); if (mode !== "chat") estimate(); });

$("#meter").onclick = async () => {
  const v = prompt("Budget in USD", debate.budget_usd);
  if (!v || isNaN(parseFloat(v))) return;
  debate = await api(`/api/debates/${debate.id}`, { method: "PATCH", body: JSON.stringify({ budget_usd: parseFloat(v) }) });
  render(); estimate();
};

// ------------------------------------------------------------ side tabs, drawers
document.querySelectorAll(".tabs button").forEach((b) => (b.onclick = () => {
  document.querySelectorAll(".tabs button").forEach((x) => x.setAttribute("aria-selected", String(x === b)));
  ["council", "plan", "brief"].forEach((t) => ($(`#pane-${t}`).hidden = t !== b.dataset.tab));
}));
function closeDrawers() { $("#rail").classList.remove("open"); $("#side").classList.remove("open"); $("#scrim").hidden = true; }
$("#rail-btn").onclick = () => { $("#rail").classList.add("open"); $("#scrim").hidden = false; };
$("#side-btn").onclick = () => { $("#side").classList.add("open"); $("#scrim").hidden = false; };
$("#scrim").onclick = closeDrawers;

// ------------------------------------------------------------ new conversation
const price = (id) => { const m = models.find((x) => x.id === id); return m ? `$${(m.in * 1e6).toFixed(2)} in · $${(m.out * 1e6).toFixed(2)} out` : ""; };
function addPick(id) {
  const box = $("#picks");
  if ([...box.querySelectorAll("input")].some((i) => i.value === id)) return;
  const l = document.createElement("label");
  l.innerHTML = `<input type="checkbox" value="${esc(id)}" checked> ${esc(id)} <span class="price">${price(id)}</span>`;
  l.querySelector("input").onchange = syncMod;
  box.appendChild(l);
  syncMod();
}
function syncMod() {
  const sel = $("#f-mod"), cur = sel.value || defaults.moderator;
  const ids = [...new Set([...[...$("#picks").querySelectorAll("input")].map((i) => i.value), defaults.moderator])];
  sel.innerHTML = ids.map((id) => `<option ${id === cur ? "selected" : ""}>${esc(id)}</option>`).join("");
}
function openNew() {
  closeDrawers();
  $("#f-brief").value = defaults.brief || "";
  $("#f-seeddir").value = defaults.seed_dir || "";
  $("#picks").innerHTML = "";
  defaults.panel.forEach(addPick);
  $("#model-list").innerHTML = models.map((m) => `<option value="${esc(m.id)}">${esc(m.name)}</option>`).join("");
  $("#new-dialog").showModal();
}
$("#new-btn").onclick = openNew;
$("#welcome-new").onclick = openNew;
$("#add-btn").onclick = () => {
  const id = $("#f-add").value.trim();
  if (!id) return;
  if (models.length && !models.some((m) => m.id === id)) { ask("Unknown model", `OpenRouter has no model called <code>${esc(id)}</code>.`, "OK"); return; }
  addPick(id); $("#f-add").value = "";
};
$("#new-dialog").onclose = async () => {
  if ($("#new-dialog").returnValue !== "ok") return;
  const f = $("#new-form");
  try {
    const d = await post("/api/debates", {
      title: f.title.value, brief: f.brief.value, moderator: f.moderator.value,
      panel: [...$("#picks").querySelectorAll("input:checked")].map((i) => i.value),
      budget_usd: parseFloat(f.budget.value), effort: f.effort.value, chat_effort: f.chat_effort.value,
      max_tokens: parseInt(f.max_tokens.value, 10),
      seed_dir: f.seed.checked && f.seed_dir.value.trim() ? f.seed_dir.value.trim() : null,
    });
    open(d.id);
  } catch (e) { ask("Couldn't create it", esc(e.message), "OK"); }
};

// ------------------------------------------------------------ boot
(async () => {
  defaults = await api("/api/defaults");
  api("/api/models").then((m) => (models = m)).catch(() => {});
  await loadList();
  const id = location.hash.slice(1);
  if (id) await open(id).catch(() => render()); else render();
})();
}
