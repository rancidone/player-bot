// Core Studio state, HTTP helpers, tab switching, and UI layout persistence.
let STATE = null;
let MAIN_VIEW = 'analytics';
let ACTIVE_INTEGRATION = localStorage.getItem('playerbot_integration') || '';
let ROLES = {}; // run.path -> 'train' | 'valid' | 'test' | 'off'
let ACTIVE_RUN = null; // run name
let RUN_DATA = null;   // {info, rows}
let IDX = 0;
let PLAYING = false;
let PLAY_TIMER = null;
let SPAN_START = null;
let SPAN_END = null;   // out point for a new bookmark or span edit (null = current frame)
let SEL_BM = null;     // the bookmark being edited with i / o
let EDIT_KEYS = new Set();
let EDIT_AIM = [0.5, 0.5];
let IMG_CACHE = new Map();
let CURRENT_JOB = null;
let JOB_EVENTS = null;
let openRequest = 0;

function actionLabel(action) {
  const custom = STATE?.action_labels?.[action];
  if (custom) return custom;
  return action.replaceAll(/[_-]/g, ' ').replace(/^./, char => char.toUpperCase());
}

function availableIntegrations() {
  const ordered = [];
  const add = id => { if (id && !ordered.includes(id)) ordered.push(id); };
  for (const id of (STATE?.live_integrations || [])) add(id);
  const rest = new Set();
  for (const r of (STATE?.runs || [])) if (r.action_schema?.id) rest.add(r.action_schema.id);
  for (const m of (STATE?.models || [])) if (m.action_schema?.id) rest.add(m.action_schema.id);
  for (const id of [...rest].sort()) add(id);
  return ordered;
}

function renderIntegrationSwitch() {
  const host = document.getElementById('integrationSwitch');
  if (!host) return;
  const list = availableIntegrations();
  if (!list.length) {
    ACTIVE_INTEGRATION = '';
    host.hidden = true;
    return;
  }
  if (!list.includes(ACTIVE_INTEGRATION)) {
    ACTIVE_INTEGRATION = list[0];
    try { localStorage.setItem('playerbot_integration', ACTIVE_INTEGRATION); } catch {}
  }
  host.hidden = list.length < 2;
  host.replaceChildren(...list.map(id => {
    const btn = document.createElement('button');
    btn.textContent = id;
    btn.className = id === ACTIVE_INTEGRATION ? 'active' : '';
    btn.setAttribute('aria-pressed', id === ACTIVE_INTEGRATION ? 'true' : 'false');
    btn.onclick = () => setActiveIntegration(id);
    return btn;
  }));
}

function setActiveIntegration(id) {
  if (ACTIVE_INTEGRATION === id) return;
  ACTIVE_INTEGRATION = id;
  try { localStorage.setItem('playerbot_integration', id); } catch {}
  renderIntegrationSwitch();
  if (typeof renderLiveControls === 'function') renderLiveControls();
  if (typeof renderModels === 'function') renderModels();
  if (typeof renderRuns === 'function') renderRuns();
  if (typeof updateTrainGuard === 'function') updateTrainGuard();
}

function sameSchema(left, right) {
  return Boolean(left && right) && JSON.stringify(left) === JSON.stringify(right);
}

function toast(msg, err=false) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.className = 'toast' + (err ? ' err' : '');
  el.style.display = 'block';
  clearTimeout(el._t);
  // Errors stay until clicked or replaced, long enough to read.
  el.onclick = err ? () => { el.style.display = 'none'; } : null;
  el._t = setTimeout(() => el.style.display = 'none', err ? 12000 : 3200);
}

async function api(url, body=null) {
  const opts = body ? { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body) } : {};
  const res = await fetch(url, opts);
  const text = await res.text();
  let data;
  try { data = JSON.parse(text); } catch { throw new Error(res.statusText || `HTTP ${res.status}`); }
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

// Resizable left sidebar (saved in localStorage)
(() => {
  const layout = document.querySelector('.layout');
  const splitter = document.getElementById('splitter');
  const saved = Number(localStorage.getItem('player_bot_sidebar_w'));
  if (saved >= 260 && saved <= 800) layout.style.setProperty('--sidebar-w', saved + 'px');
  let dragging = false;
  splitter.addEventListener('mousedown', ev => {
    dragging = true;
    splitter.classList.add('dragging');
    document.body.style.userSelect = 'none';
    ev.preventDefault();
  });
  window.addEventListener('mousemove', ev => {
    if (!dragging) return;
    const w = Math.max(260, Math.min(window.innerWidth - 360, ev.clientX));
    layout.style.setProperty('--sidebar-w', w + 'px');
    localStorage.setItem('player_bot_sidebar_w', String(Math.round(w)));
  });
  window.addEventListener('mouseup', () => {
    if (!dragging) return;
    dragging = false;
    splitter.classList.remove('dragging');
    document.body.style.userSelect = '';
  });
})();

function escHtml(s) {
  return String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}


function toggleHints(force) {
  const pop = document.getElementById('hintsPop');
  const open = force ?? pop.hidden;
  pop.hidden = !open;
  document.getElementById('hintsBtn').setAttribute('aria-expanded', String(open));
  document.getElementById('hintsReviewer').classList.toggle('current', MAIN_VIEW === 'reviewer');
}

document.addEventListener('keydown', ev => {
  if (ev.target.closest?.('input, select, textarea, [contenteditable]')) return;
  if (ev.key === '?') { ev.preventDefault(); toggleHints(); }
  else if (ev.key === 'Escape' && !document.getElementById('hintsPop').hidden) toggleHints(false);
});
document.addEventListener('click', ev => {
  if (!ev.target.closest('#hintsPop, #hintsBtn') && !document.getElementById('hintsPop').hidden) toggleHints(false);
});
