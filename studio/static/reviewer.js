// --- Frame Reviewer ---
let EDIT_FRAME = -1;   // the frame EDIT_KEYS / EDIT_AIM belong to
let annotating = false; // a frame/span annotation is in flight
let UNDO = [];          // [{label, run, revert}] newest last

// One frame rate everywhere: the run's own, then Studio's default.
function runFps() {
  return RUN_DATA?.info?.fps || STATE?.fps || 12;
}

async function openRun(name, keepIdx=0) {
  const sameRun = name === ACTIVE_RUN && RUN_DATA;
  if (!sameRun && editDirty() && !confirm(`Discard the unsaved edit on frame ${EDIT_FRAME + 1}?`)) {
    syncUrl();
    return;
  }
  const request = ++openRequest;
  stopPlayTimer();
  let data;
  try { data = await api(`/api/runs/${encodeURIComponent(name)}`); }
  catch (e) { if (request === openRequest) toast(e.message, true); return; }
  if (request !== openRequest) return;
  if (!sameRun) { UNDO = []; EDIT_FRAME = -1; renderUndo(); }
  ACTIVE_RUN = name;
  IMG_CACHE.clear();
  clearSpan();
  SEL_BM = null;
  renderRuns();
  RUN_DATA = data;
  reviewerTimeline.invalidate();
  const hasPolicy = runHasPolicy();
  document.getElementById('rvJumpDisagree').hidden = !hasPolicy;
  document.getElementById('rvLegendDisagree').hidden = !hasPolicy;
  tagInput.value = '';
  closeTagChoices();
  renderBookmarks();
  resetSuggestions();
  document.getElementById('eventReview').open = false;
  document.getElementById('autoBookmarks').open = false;
  eventFilter.value = "";
  eventLimit = 20;
  renderEventQueue();
  setMainView('reviewer');
  placeEditor();
  document.getElementById('revTitle').textContent = name;
  const scrub = document.getElementById('scrubber');
  scrub.max = Math.max(0, RUN_DATA.rows.length - 1);
  // A reload of the same run (a job finished) keeps an edit in progress on this frame.
  const target = Math.min(keepIdx, RUN_DATA.rows.length - 1);
  goTo(target, { force: true, reset: !(sameRun && target === EDIT_FRAME) });
}

function allBookmarks() {
  return RUN_DATA ? RUN_DATA.bookmarks.concat(RUN_DATA.auto_bookmarks) : [];
}

function updateReviewData(data, result) {
  data.bookmarks = result.bookmarks;
  data.auto_bookmarks = result.auto_bookmarks;
  data.event_queue = result.event_queue;
  if (data === RUN_DATA) reviewerTimeline.invalidate();
  renderEventQueue();
}

// --- Model vs you ---
// Model-played runs log row.policy, what the model itself chose for each picture,
// even while a human coached. On coached frames that is what it would have done.
const AIM_DISAGREE = 0.15;   // aims further apart than this, in frame heights, disagree
const DISAGREE_COLOR = '#ffd166';

function policyOf(r) {
  const p = r?.policy;
  return p && Array.isArray(p.keys) && Array.isArray(p.aim) && p.aim.length === 2 ? p : null;
}

function isCoached(r) {
  return r.teacher === true || Boolean(r.edited);
}

// How the model's choice differs from the row's keys and aim; null without one.
function modelDiff(r) {
  const p = policyOf(r);
  if (!p) return null;
  const mine = new Set(r.keys), theirs = new Set(p.keys);
  const modelOnly = p.keys.filter(k => !mine.has(k));
  const youOnly = r.keys.filter(k => !theirs.has(k));
  const ratio = STATE?.runs.find(run => run.name === ACTIVE_RUN)?.aspect_ratio ?? 1;
  const aimDist = Math.hypot((p.aim[0] - r.aim[0]) * ratio, p.aim[1] - r.aim[1]);
  const keysDiffer = [...modelOnly, ...youOnly].some(k => RUN_DATA.action_schema.actions.includes(k));
  const aimOff = aimDist > AIM_DISAGREE;
  return { policy: p, modelOnly, youOnly, aimDist, aimOff, keysDiffer, disagree: keysDiffer || aimOff };
}

function disagrees(r) {
  return isCoached(r) && Boolean(modelDiff(r)?.disagree);
}

function runHasPolicy() {
  return Boolean(RUN_DATA?.rows.some(r => isCoached(r) && policyOf(r)));
}

const KEY_SHORT = { move_up: 'W', move_left: 'A', move_down: 'S', move_right: 'D', select: 'Select' };
function keyNames(keys) {
  return keys.length ? keys.map(k => KEY_SHORT[k] || actionLabel(k)).join(' + ') : 'idle';
}

function controlName(r) {
  if (r.edited) return 'edited';
  if (r.teacher === true) return 'coached';
  if (r.teacher === false) return 'model';
  return 'recorded';
}

const reviewerTimeline = ReviewerTimeline.attach({
  canvas: document.getElementById('timelineCanvas'),
  tooltip: document.getElementById('tlTip'),
  readRun: () => RUN_DATA,
  readOverlay() {
    let selection = null;
    if (SEL_BM) {
      selection = { start: SEL_BM.start, end: SEL_BM.end, bookmark: true };
    } else if (SPAN_START !== null) {
      const [start, end] = bookmarkBounds();
      selection = { start, end, bookmark: false };
    }
    return { index: IDX, selection };
  },
  modelMark: row => isCoached(row) ? (modelDiff(row)?.disagree ?? null) : null,
  disagreementColor: DISAGREE_COLOR,
  describeFrame(run, index) {
    const row = run.rows[index];
    const tags = [...new Set(run.bookmarks.concat(run.auto_bookmarks)
      .filter(bookmark => bookmark.start <= index && index <= bookmark.end).map(bookmark => bookmark.tag))];
    const parts = [`#${index + 1} · ${row.time.toFixed(2)}s`, `${keyNames(row.keys)} · ${controlName(row)}`];
    const diff = isCoached(row) ? modelDiff(row) : null;
    if (diff) parts.push(`model: ${keyNames(diff.policy.keys)} · ${diff.disagree ? 'disagreed' : 'agreed'}`);
    if (row.bad || row.skip) parts.push(row.bad ? 'flagged bad' : 'skipped');
    if (tags.length) parts.push('tags: ' + tags.join(', '));
    if (row.events?.length) parts.push('events: ' + row.events.join(', '));
    return parts;
  },
  seek(index) {
    stopPlayTimer();
    goTo(index);
  },
});

function loadImage(url) {
  if (IMG_CACHE.has(url)) return Promise.resolve(IMG_CACHE.get(url));
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      if (IMG_CACHE.size > 160) IMG_CACHE.delete(IMG_CACHE.keys().next().value);
      IMG_CACHE.set(url, img);
      resolve(img);
    };
    img.onerror = reject;
    img.src = url;
  });
}

function frameUrl(r) {
  return `/api/runs/${encodeURIComponent(ACTIVE_RUN)}/frame/${r.frame}`;
}

// --- Unsaved edits ---
function sameKeys(a, b) {
  return a.size === b.length && b.every(k => a.has(k));
}

function editDirty() {
  if (!RUN_DATA || EDIT_FRAME < 0 || EDIT_FRAME >= RUN_DATA.rows.length) return false;
  const r = RUN_DATA.rows[EDIT_FRAME];
  return !sameKeys(EDIT_KEYS, r.keys)
    || Math.abs(EDIT_AIM[0] - r.aim[0]) > 1e-4 || Math.abs(EDIT_AIM[1] - r.aim[1]) > 1e-4;
}

function confirmLeaveEdit() {
  if (!editDirty()) return true;
  stopPlayTimer();
  return confirm(`Discard the unsaved edit on frame ${EDIT_FRAME + 1}?`);
}

window.addEventListener('beforeunload', ev => {
  if (editDirty()) { ev.preventDefault(); ev.returnValue = ''; }
});

function revertEdit() {
  if (!RUN_DATA) return;
  goTo(IDX, { reset: true });
}

function renderEditState() {
  const dirty = editDirty();
  document.getElementById('rvDirty').hidden = !dirty;
  document.getElementById('rvDiscard').hidden = !dirty;
  document.getElementById('rvSave').classList.toggle('rv-dirty', dirty);
  document.getElementById('rvEditor').classList.toggle('rv-editing', dirty);
  const r = RUN_DATA?.rows[IDX];
  const info = document.getElementById('rvAimInfo');
  if (!r) { info.textContent = ''; return; }
  const moved = Math.abs(EDIT_AIM[0] - r.aim[0]) > 1e-4 || Math.abs(EDIT_AIM[1] - r.aim[1]) > 1e-4;
  info.textContent = `Aim ${EDIT_AIM[0].toFixed(3)}, ${EDIT_AIM[1].toFixed(3)}`
    + (moved ? ` · was ${r.aim[0].toFixed(3)}, ${r.aim[1].toFixed(3)}` : '');
}

async function goTo(index, opts={}) {
  if (!RUN_DATA || !RUN_DATA.rows.length) return;
  const target = Math.max(0, Math.min(RUN_DATA.rows.length - 1, index));
  const scrub = document.getElementById('scrubber');
  if (target !== IDX && !opts.force && !confirmLeaveEdit()) {
    scrub.value = IDX;
    syncUrl();
    return;
  }
  // Staying on the frame keeps an edit in progress (e.g. after toggling Bad).
  const keepEdit = !opts.reset && target === IDX && EDIT_FRAME === target;
  IDX = target;
  scrub.value = IDX;
  const r = RUN_DATA.rows[IDX];
  scrub.setAttribute('aria-valuetext', `Frame ${IDX + 1} of ${RUN_DATA.rows.length}, ${r.time.toFixed(2)} seconds`);
  updateBookmarkRange();
  if (!keepEdit) {
    EDIT_KEYS = new Set(r.keys);
    EDIT_AIM = [...r.aim];
  }
  EDIT_FRAME = IDX;
  renderKeyChips();
  updateHeader(r);
  renderModelPanel(r);
  reviewerTimeline.draw();
  syncUrl();
  let img;
  try { img = await loadImage(frameUrl(r)); }
  catch (e) { return; }
  if (RUN_DATA?.rows[IDX] !== r) return;
  drawFrame(img, r);
  // Preload next 2 frames for smooth playback
  for (let k = 1; k <= 2; k++) {
    if (IDX + k < RUN_DATA.rows.length) loadImage(frameUrl(RUN_DATA.rows[IDX + k])).catch(()=>{});
  }
}

function updateHeader(r) {
  const badge = document.getElementById('revBadge');
  if (r.skip) { badge.textContent = 'Skipped'; badge.className = 'pill'; }
  else if (r.bad) { badge.textContent = 'Flagged Bad'; badge.className = 'pill red'; }
  else if (r.edited) { badge.textContent = 'Edited (Teach)'; badge.className = 'pill mint'; }
  else if (r.teacher === true) { badge.textContent = 'Coached'; badge.className = 'pill mint'; }
  else if (r.teacher === false) { badge.textContent = 'Model'; badge.className = 'pill orange'; }
  else { badge.textContent = 'Recorded'; badge.className = 'pill blue'; }
  document.getElementById('revFrameInfo').textContent =
    `Frame ${IDX + 1} / ${RUN_DATA.rows.length} · ${r.time.toFixed(2)}s · ${r.keys.length ? r.keys.join(' + ') : 'IDLE'}`;
  const totalTime = RUN_DATA.rows[RUN_DATA.rows.length - 1]?.time ?? 0;
  const timeEl = document.getElementById('scrubberTime');
  if (timeEl) timeEl.textContent = `${r.time.toFixed(2)}s / ${totalTime.toFixed(2)}s`;
}

// --- Viewer size and layout ---
let VIEWER_ZOOM = (() => {
  try {
    const saved = localStorage.getItem('player_bot_viewer_zoom');
    if (saved === '1' || saved === '2' || saved === 'fit') return saved;
  } catch (e) {}
  return '2';
})();

// Wide screens put the editor beside the frame, so finding and fixing a moment
// needs no scrolling; narrower ones keep it as a card under Bookmarks.
const WIDE_REVIEWER = window.matchMedia('(min-width: 1300px)');
function placeEditor() {
  const editor = document.getElementById('rvEditor');
  const stage = document.getElementById('rvStage');
  const reviewer = document.getElementById('reviewer');
  if (WIDE_REVIEWER.matches) { if (editor.parentElement !== stage) stage.append(editor); }
  else if (editor.parentElement !== reviewer) reviewer.append(editor);
  stage.classList.toggle('with-editor', WIDE_REVIEWER.matches);
}
WIDE_REVIEWER.addEventListener('change', () => { placeEditor(); applyViewerZoom(); });
placeEditor();

function applyViewerZoom(c) {
  const canvas = c || document.getElementById('frameCanvas');
  if (!canvas || !canvas.width) return;
  const wrap = canvas.parentElement;
  const card = document.getElementById('rvViewer');
  const main = card.closest('main');
  if (wrap.clientWidth) {
    let maxHeight = window.innerHeight * 0.42;
    if (VIEWER_ZOOM === 'fit' && main) {
      // Fit fills the height the rest of the card leaves free.
      const stage = document.getElementById('rvStage');
      const chrome = card.offsetHeight - stage.offsetHeight;
      maxHeight = main.clientHeight - chrome - 34;
    }
    maxHeight = Math.max(160, maxHeight);
    const wanted = VIEWER_ZOOM === 'fit' ? wrap.clientWidth : canvas.width * Number(VIEWER_ZOOM);
    const width = Math.min(wanted, wrap.clientWidth, maxHeight * canvas.width / canvas.height);
    canvas.style.width = `${Math.floor(width)}px`;
  }
  // A sticky card that leaves little room would hide the Bookmarks under it.
  if (main && card.offsetHeight) {
    card.classList.toggle('rv-unstick', main.clientHeight - card.offsetHeight < 240);
  }
  const seg = document.getElementById('zoomSeg');
  if (seg) {
    for (const btn of seg.querySelectorAll('button')) {
      btn.classList.toggle('active', btn.dataset.zoom === VIEWER_ZOOM);
      btn.setAttribute('aria-pressed', String(btn.dataset.zoom === VIEWER_ZOOM));
    }
  }
}

window.addEventListener('resize', () => applyViewerZoom());

function setViewerZoom(mode) {
  VIEWER_ZOOM = mode;
  try { localStorage.setItem('player_bot_viewer_zoom', mode); } catch (e) {}
  applyViewerZoom();
}

// --- Frame overlays ---
let OVERLAYS = (() => {
  const fallback = { keys: true, trail: false, model: true };
  try {
    const saved = JSON.parse(localStorage.getItem('player_bot_rv_overlays') || 'null');
    if (saved && typeof saved === 'object') return { ...fallback, ...saved };
  } catch (e) {}
  return fallback;
})();

function renderOverlayButtons() {
  for (const btn of document.querySelectorAll('#overlaySeg button')) {
    const on = Boolean(OVERLAYS[btn.dataset.overlay]);
    btn.classList.toggle('active', on);
    btn.setAttribute('aria-pressed', String(on));
  }
}

for (const btn of document.querySelectorAll('#overlaySeg button')) {
  btn.onclick = () => {
    OVERLAYS[btn.dataset.overlay] = !OVERLAYS[btn.dataset.overlay];
    try { localStorage.setItem('player_bot_rv_overlays', JSON.stringify(OVERLAYS)); } catch (e) {}
    renderOverlayButtons();
    redrawFrame();
  };
}
renderOverlayButtons();

function redrawFrame() {
  if (!RUN_DATA) return;
  const r = RUN_DATA.rows[IDX];
  const img = IMG_CACHE.get(frameUrl(r));
  if (img) drawFrame(img, r);
}

// Highlight held actions. An orange outline marks edits and a yellow dot marks a model choice.
function drawKeyCluster(ctx, w, h, r, u, model) {
  const s = 22 * u, g = 3 * u, x0 = 10 * u;
  const { actions, movement } = RUN_DATA.action_schema;
  const extra = actions.filter(key => !movement.includes(key));
  const offset = movement.length ? 3.3 : 0;
  const cellWidth = 3;
  const columns = Math.max(1, Math.floor((w - 2 * x0 - offset * (s + g)) / (cellWidth * (s + g))));
  const rows = Math.max(movement.length ? 2 : 0, Math.ceil(extra.length / columns));
  const y0 = h - 10 * u - rows * (s + g);
  const cells = movement.map((key, i) => [
    key, ['↑', '←', '↓', '→'][i], [1, 0, 1, 2][i], i === 0 ? 0 : 1, 1,
  ]);
  for (const [i, key] of extra.entries()) {
    cells.push([key, actionLabel(key), offset + cellWidth * (i % columns), Math.floor(i / columns), cellWidth]);
  }
  ctx.font = `600 ${11 * u}px ui-monospace, Menlo, monospace`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  for (const [key, label, cx, cy, cw] of cells) {
    const x = x0 + cx * (s + g), y = y0 + cy * (s + g), bw = cw * s + (cw - 1) * g;
    const on = EDIT_KEYS.has(key);
    const changed = on !== r.keys.includes(key);
    ctx.fillStyle = on ? 'rgba(120,252,215,0.85)' : 'rgba(15,17,26,0.65)';
    ctx.fillRect(x, y, bw, s);
    ctx.lineWidth = (changed ? 2 : 1) * u;
    ctx.strokeStyle = changed ? '#ffad63' : 'rgba(230,235,255,0.35)';
    ctx.strokeRect(x, y, bw, s);
    ctx.fillStyle = on ? '#0f111a' : 'rgba(230,235,255,0.7)';
    ctx.fillText(label, x + bw / 2, y + s / 2 + u, bw - 8 * u);
    if (model?.includes(key)) {
      // The model pressed this key: a dot in the corner, lit cell or not.
      ctx.fillStyle = DISAGREE_COLOR;
      ctx.strokeStyle = '#0f111a';
      ctx.lineWidth = 1.5 * u;
      ctx.beginPath(); ctx.arc(x + bw - 4 * u, y + 4 * u, 3.5 * u, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    }
  }
}

// The model's own aim on a coached frame: an × apart from your crosshair.
function drawModelAim(ctx, w, h, r, p, u) {
  const mx = p.aim[0] * w, my = p.aim[1] * h;
  const ux = r.aim[0] * w, uy = r.aim[1] * h;
  ctx.strokeStyle = 'rgba(255,209,102,0.55)';
  ctx.lineWidth = 1.5 * u;
  ctx.setLineDash([3 * u, 3 * u]);
  ctx.beginPath(); ctx.moveTo(ux, uy); ctx.lineTo(mx, my); ctx.stroke();
  ctx.setLineDash([]);
  for (const [color, width] of [['rgba(15,17,26,0.8)', 5], [DISAGREE_COLOR, 2.5]]) {
    ctx.strokeStyle = color;
    ctx.lineWidth = width * u;
    ctx.beginPath();
    ctx.moveTo(mx - 9 * u, my - 9 * u); ctx.lineTo(mx + 9 * u, my + 9 * u);
    ctx.moveTo(mx + 9 * u, my - 9 * u); ctx.lineTo(mx - 9 * u, my + 9 * u);
    ctx.stroke();
  }
  ctx.font = `600 ${10 * u}px ui-monospace, Menlo, monospace`;
  ctx.textAlign = mx > w - 60 * u ? 'right' : 'left';
  ctx.textBaseline = 'middle';
  const tx = mx + (ctx.textAlign === 'right' ? -13 : 13) * u;
  ctx.lineWidth = 3 * u;
  ctx.strokeStyle = 'rgba(15,17,26,0.85)';
  ctx.strokeText('model', tx, my);
  ctx.fillStyle = DISAGREE_COLOR;
  ctx.fillText('model', tx, my);
}

function drawCrosshair(ctx, x, y, color, u, dashed) {
  ctx.strokeStyle = color;
  ctx.lineWidth = 3 * u;
  if (dashed) ctx.setLineDash([5 * u, 4 * u]);
  ctx.beginPath();
  ctx.arc(x, y, 16 * u, 0, Math.PI * 2);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(x - 24 * u, y); ctx.lineTo(x + 24 * u, y);
  ctx.moveTo(x, y - 24 * u); ctx.lineTo(x, y + 24 * u);
  ctx.stroke();
  ctx.setLineDash([]);
}

function drawFrame(img, r) {
  const c = document.getElementById('frameCanvas');
  if (c.width !== img.naturalWidth || c.height !== img.naturalHeight) {
    c.width = img.naturalWidth;
    c.height = img.naturalHeight;
  }
  applyViewerZoom(c);
  const ctx = c.getContext('2d');
  const w = c.width, h = c.height;
  // Marker sizes are in on-screen pixels, whatever the frame's resolution or zoom.
  const shown = c.getBoundingClientRect().width;
  const u = shown ? w / shown : w / 1152;
  ctx.drawImage(img, 0, 0);
  if (OVERLAYS.trail) {
    // Aim over the last second, fading out with age.
    const rows = RUN_DATA.rows;
    const first = Math.max(0, IDX - runFps());
    ctx.lineWidth = 2 * u;
    for (let i = first + 1; i <= IDX; i++) {
      const a = rows[i - 1].aim, b = i === IDX ? r.aim : rows[i].aim;
      ctx.strokeStyle = `rgba(106,168,255,${0.15 + 0.7 * (i - first) / (IDX - first + 1)})`;
      ctx.beginPath(); ctx.moveTo(a[0] * w, a[1] * h); ctx.lineTo(b[0] * w, b[1] * h); ctx.stroke();
    }
  }
  const x = EDIT_AIM[0] * w;
  const y = EDIT_AIM[1] * h;
  const moved = Math.abs(EDIT_AIM[0] - r.aim[0]) > 1e-4 || Math.abs(EDIT_AIM[1] - r.aim[1]) > 1e-4;
  if (moved) {
    // The recorded aim stays visible as a ghost while you move it.
    const ox = r.aim[0] * w, oy = r.aim[1] * h;
    drawCrosshair(ctx, ox, oy, 'rgba(230,235,255,0.45)', u, true);
    ctx.strokeStyle = 'rgba(230,235,255,0.45)';
    ctx.lineWidth = 1.5 * u;
    ctx.beginPath(); ctx.moveTo(ox, oy); ctx.lineTo(x, y); ctx.stroke();
  }
  const shownPolicy = OVERLAYS.model && isCoached(r) ? policyOf(r) : null;
  if (shownPolicy) drawModelAim(ctx, w, h, r, shownPolicy, u);
  const color = r.bad ? '#ff6b7a' : moved ? '#ffad63' : (r.teacher === false ? '#ffad63' : '#78fcd7');
  drawCrosshair(ctx, x, y, color, u, false);
  if (OVERLAYS.keys) drawKeyCluster(ctx, w, h, r, u, shownPolicy?.keys);
  if (r.skip) {
    ctx.fillStyle = 'rgba(15,17,26,0.55)';
    ctx.fillRect(0, 0, w, h);
  }
}

function keyChip(k, cls) {
  const chip = document.createElement('span');
  chip.className = 'rv-mkey ' + cls;
  chip.textContent = KEY_SHORT[k] || actionLabel(k);
  return chip;
}

// Probabilities of the keys the model decides one by one, likeliest first.
function probText(p) {
  return Object.entries(p.p || {}).filter(([, v]) => v >= 0.05).sort((a, b) => b[1] - a[1]).slice(0, 5)
    .map(([k, v]) => `${KEY_SHORT[k] || actionLabel(k)} ${Math.round(v * 100)}%`).join(' · ');
}

function renderModelPanel(r) {
  const box = document.getElementById('rvModel');
  const p = policyOf(r);
  const coached = isCoached(r);
  // Only rows the model ran on: coached frames, and its own frames.
  if (!p || !(coached || r.teacher === false)) { box.hidden = true; return; }
  box.hidden = false;
  const line = (label, ...content) => {
    const div = document.createElement('div');
    div.className = 'rv-model-line';
    const name = document.createElement('span');
    name.className = 'rv-model-label';
    name.textContent = label;
    div.append(name, ...content);
    return div;
  };
  const text = t => document.createTextNode(t);
  const head = document.createElement('div');
  head.className = 'rv-model-head';
  const title = document.createElement('strong');
  const out = [head];
  const probs = probText(p);
  if (coached) {
    const diff = modelDiff(r);
    title.textContent = 'Model vs you';
    const verdict = document.createElement('span');
    verdict.className = 'pill ' + (diff.disagree ? 'rv-model-pill' : 'mint');
    verdict.textContent = diff.disagree ? 'Disagreed' : 'Agreed';
    head.append(title, verdict);
    out.push(line('Model', ...(p.keys.length ? p.keys.map(k => keyChip(k, r.keys.includes(k) ? 'same' : 'model')) : [text('idle')])));
    if (diff.modelOnly.length) out.push(line('Only model', ...diff.modelOnly.map(k => keyChip(k, 'model'))));
    if (diff.youOnly.length) out.push(line('Only you', ...diff.youOnly.map(k => keyChip(k, 'you'))));
    const aim = text(`${p.aim[0].toFixed(3)}, ${p.aim[1].toFixed(3)} · ${diff.aimDist.toFixed(2)} from yours`);
    const aimLine = line('Model aim', aim);
    if (diff.aimOff) aimLine.classList.add('off');
    out.push(aimLine);
  } else {
    title.textContent = 'Model';
    const note = document.createElement('span');
    note.className = 'rv-model-note';
    note.textContent = 'played this frame';
    head.append(title, note);
    const same = p.keys.length === r.keys.length && p.keys.every(k => r.keys.includes(k));
    if (!same) out.push(line('Network chose', text(keyNames(p.keys))));
  }
  if (probs) out.push(line('Key odds', text(probs)));
  box.replaceChildren(...out);
}

function renderKeyChips() {
  const grid = document.getElementById('keysGrid');
  grid.innerHTML = '';
  const recorded = RUN_DATA?.rows[IDX]?.keys || [];
  for (const k of RUN_DATA.action_schema.actions) {
    const btn = document.createElement('button');
    btn.type = 'button';
    const on = EDIT_KEYS.has(k);
    btn.className = 'key-chip' + (on ? ' on' : '') + (on !== recorded.includes(k) ? ' changed' : '');
    btn.setAttribute('aria-pressed', String(on));
    btn.textContent = actionLabel(k);
    btn.onclick = () => {
      stopPlayTimer();
      if (EDIT_KEYS.has(k)) EDIT_KEYS.delete(k); else EDIT_KEYS.add(k);
      renderKeyChips();
      redrawFrame();
    };
    grid.appendChild(btn);
  }
  renderEditState();
}

document.getElementById('frameCanvas').addEventListener('click', ev => {
  if (!RUN_DATA) return;
  stopPlayTimer();
  const rect = ev.target.getBoundingClientRect();
  EDIT_AIM = [
    Math.min(1, Math.max(0, (ev.clientX - rect.left) / rect.width)),
    Math.min(1, Math.max(0, (ev.clientY - rect.top) / rect.height)),
  ];
  renderEditState();
  redrawFrame();
});

// --- Annotation writes ---
// Mirrors catalog.annotate_run so the open run matches what the server saved.
function applyAnnotation(rows, body) {
  const flags = row => {
    if ('bad' in body) { if (body.bad) { row.bad = true; delete row.skip; } else delete row.bad; }
    if ('skip' in body) { if (body.skip) { row.skip = true; delete row.bad; } else delete row.skip; }
  };
  if ('start' in body && 'end' in body) {
    const lo = Math.max(0, Math.min(body.start, body.end));
    const hi = Math.min(rows.length - 1, Math.max(body.start, body.end));
    for (let i = lo; i <= hi; i++) {
      if (body.clear) { delete rows[i].bad; delete rows[i].skip; }
      else flags(rows[i]);
    }
    return;
  }
  const row = rows[body.index];
  if ('keys' in body) row.keys = [...new Set(body.keys)].filter(k => RUN_DATA.action_schema.actions.includes(k)).sort();
  if ('aim' in body) row.aim = body.aim.map(v => Math.round(Math.min(1, Math.max(0, v)) * 1e5) / 1e5);
  if ('teacher' in body) {
    if (body.teacher === null) delete row.teacher;
    else row.teacher = Boolean(body.teacher);
  }
  if ('edited' in body) { if (body.edited) row.edited = true; else delete row.edited; }
  flags(row);
}

// Posts one annotation; false when the run changed underneath it.
async function postAnnotation(body) {
  const data = RUN_DATA, run = ACTIVE_RUN;
  const result = await api(`/api/runs/${encodeURIComponent(run)}/annotate`, body);
  if (RUN_DATA !== data) return false;
  updateReviewData(data, result);
  applyAnnotation(data.rows, body);
  reviewerTimeline.invalidate();
  return true;
}

function setEditorBusy(busy) {
  annotating = busy;
  for (const btn of document.querySelectorAll('#rvEditor button')) {
    if (btn.id !== 'rvUndo') btn.disabled = busy;
  }
  renderUndo();
}

function refreshCatalog() {
  refreshState().catch(e => console.warn('State refresh failed:', e));
}

const UNDO_KEY = /Mac|iPhone|iPad/.test(navigator.platform) ? '⌘Z' : 'Ctrl+Z';

function pushUndo(label, revert) {
  UNDO.push({ label, run: ACTIVE_RUN, revert });
  if (UNDO.length > 50) UNDO.shift();
  renderUndo();
}

function renderUndo() {
  const last = UNDO[UNDO.length - 1];
  const btn = document.getElementById('rvUndo');
  btn.disabled = !last || annotating || savingBookmark;
  btn.title = last ? `Undo ${last.label} (${UNDO_KEY})` : 'Nothing to undo';
  document.getElementById('rvUndoLabel').textContent = last ? last.label : '';
}

async function undoLast() {
  const item = UNDO[UNDO.length - 1];
  if (!item || annotating || savingBookmark || !RUN_DATA) return;
  if (item.run !== ACTIVE_RUN) { UNDO = []; renderUndo(); return; }
  stopPlayTimer();
  setEditorBusy(true);
  try {
    await item.revert();
    UNDO.pop();
    toast(`Undid ${item.label}`);
    goTo(IDX, { reset: true });
    refreshCatalog();
  } catch (e) { toast(`Undo failed: ${e.message}`, true); }
  finally { setEditorBusy(false); }
}

function flagState(r) {
  return { bad: Boolean(r.bad), skip: Boolean(r.skip) };
}

async function saveCorrection() {
  if (!RUN_DATA || annotating) return;
  const index = IDX;
  const prev = RUN_DATA.rows[index];
  const before = { keys: [...prev.keys], aim: [...prev.aim], teacher: prev.teacher ?? null, edited: Boolean(prev.edited), ...flagState(prev) };
  const payload = { index, keys: [...EDIT_KEYS], aim: EDIT_AIM, teacher: true, edited: true, bad: false, skip: false };
  setEditorBusy(true);
  try {
    if (!await postAnnotation(payload)) return;
    pushUndo(`correction on #${index + 1}`, () => postAnnotation({ index, ...before }));
    toast(`Saved correction on frame ${index + 1} · ${UNDO_KEY} to undo`);
    goTo(IDX, { reset: true });
    refreshCatalog();
  } catch (e) { toast(`Couldn't save the correction: ${e.message}`, true); }
  finally { setEditorBusy(false); }
}

async function toggleFlag(field) {
  if (!RUN_DATA || annotating) return;
  const index = IDX;
  const r = RUN_DATA.rows[index];
  const before = flagState(r);
  const next = !r[field];
  setEditorBusy(true);
  try {
    if (!await postAnnotation({ index, [field]: next })) return;
    const name = field === 'bad' ? 'Bad' : 'Skip';
    pushUndo(`${name} ${next ? 'on' : 'off'} #${index + 1}`, () => postAnnotation({ index, ...before }));
    goTo(IDX);
    refreshCatalog();
  } catch (e) { toast(`Couldn't change the ${field} flag: ${e.message}`, true); }
  finally { setEditorBusy(false); }
}

function clearSpan() {
  SPAN_START = null;
  SPAN_END = null;
  reviewedSuggestion = null;
  bookmarkUse.value = 'practice';
  document.getElementById('saveBookmark').textContent = 'Save bookmark';
  document.getElementById('spanInfo').textContent = '';
}

function showSpan() {
  const parts = [];
  if (SPAN_START !== null) parts.push(`In #${SPAN_START + 1}`);
  if (SPAN_END !== null) parts.push(`Out #${SPAN_END + 1}`);
  document.getElementById('spanInfo').textContent = parts.join(' · ');
}

function markSpanStart() {
  stopPlayTimer();
  SPAN_START = IDX;
  if (SPAN_END !== null && SPAN_END < IDX) SPAN_END = null;
  showSpan();
  updateBookmarkRange();
  reviewerTimeline.draw();
}

function markSpanEnd() {
  stopPlayTimer();
  if (SPAN_START === null) { toast('Press i to mark the in point first.', true); return; }
  SPAN_END = IDX;
  if (SPAN_START > IDX) SPAN_START = IDX;
  showSpan();
  updateBookmarkRange();
  reviewerTimeline.draw();
}

function sameBookmark(a, b) {
  return Boolean(a && b) && a.start === b.start && a.end === b.end && a.tag === b.tag && a.event === b.event && a.event_frame === b.event_frame;
}

// sessions.bookmark_key, for finding what the server stored.
function bookmarkKey(b) {
  const tag = String(b.tag || '').toLowerCase().split(/\s+/).filter(Boolean).join(' ');
  return b.source === 'game_event' ? `event|${b.event}|${b.event_frame}` : `span|${b.start}|${b.end}|${tag}`;
}

function selectBookmark(b) {
  stopPlayTimer();
  clearSpan();
  SEL_BM = sameBookmark(SEL_BM, b) ? null : b;
  tagInput.value = SEL_BM?.tag || '';
  bookmarkUse.value = SEL_BM?.use || 'practice';
  document.getElementById('saveBookmark').textContent = SEL_BM ? 'Save changes' : 'Save bookmark';
  renderBookmarks();
  reviewerTimeline.draw();
  if (SEL_BM) goTo(b.start);
  else updateBookmarkRange();
}

// Reversals the bookmarks API can express exactly; null when it can't.
function bookmarkUndo(sent, remove, result) {
  const run = ACTIVE_RUN;
  const post = body => api(`/api/runs/${encodeURIComponent(run)}/bookmarks`, body).then(res => {
    if (RUN_DATA && ACTIVE_RUN === run) {
      updateReviewData(RUN_DATA, res);
      if (SEL_BM && !RUN_DATA.bookmarks.some(b => sameBookmark(b, SEL_BM))) { SEL_BM = null; clearSpan(); tagInput.value = ''; }
      renderBookmarks();
      if (suggestions !== null) renderSuggestions();
      updateBookmarkRange();
    }
  });
  const fields = b => {
    const out = { start: b.start, end: b.end, tag: b.tag, use: b.use || 'practice', source: b.source };
    if (b.source === 'game_event') { out.event = b.event; out.event_frame = b.event_frame; }
    return out;
  };
  if (remove) {
    // Legacy bookmarks can be removed but not re-created through the API.
    if (!['manual', 'learned', 'game_event'].includes(sent.source)) return null;
    return () => post(fields(sent));
  }
  const stored = result.bookmarks.find(b => bookmarkKey(b) === bookmarkKey(sent));
  if (!stored) return null;
  if (sent.replace) {
    const old = sent.replace;
    return () => post({ start: old.start, end: old.end, tag: old.tag, use: old.use || 'practice', replace: stored });
  }
  return () => post({ ...stored, remove: true });
}

// i / o: move the selected bookmark's in or out point to this frame, and save it.
async function setBookmarkEdge(edge) {
  if (!SEL_BM) { edge === 'in' ? markSpanStart() : markSpanEnd(); return; }
  stopPlayTimer();
  const original = SEL_BM;
  const next = { ...original };
  if (edge === 'in') { next.start = IDX; if (next.end < IDX) next.end = IDX; }
  else { next.end = IDX; if (next.start > IDX) next.start = IDX; }
  if (sameBookmark(next, SEL_BM)) return;
  if (savingBookmark) return;
  savingBookmark = true;
  renderUndo();
  const data = RUN_DATA;
  try {
    const result = await api(`/api/runs/${encodeURIComponent(ACTIVE_RUN)}/bookmarks`, { ...next, replace: SEL_BM });
    if (RUN_DATA !== data) return;
    updateReviewData(data, result);
    const revert = bookmarkUndo({ ...next, replace: original }, false, result);
    if (revert) pushUndo(`${next.tag} ${edge} point`, revert);
    if (sameBookmark(SEL_BM, original)) SEL_BM = result.bookmarks.find(b => sameBookmark(b, next));
    renderBookmarks();
    if (suggestions !== null) renderSuggestions();
    updateBookmarkRange();
    reviewerTimeline.draw();
    toast(`${next.tag}: ${edge === 'in' ? 'in' : 'out'} at #${IDX + 1} · ${spanTime(next.start, next.end)}`);
  } catch (e) { toast(e.message, true); }
  finally { savingBookmark = false; renderUndo(); }
}

function bookmarkBounds() {
  if (SPAN_START !== null) {
    const end = SPAN_END ?? IDX;
    return [Math.min(SPAN_START, end), Math.max(SPAN_START, end)];
  }
  const rows = RUN_DATA.rows;
  let start = IDX;
  while (start > 0 && rows[start - 1].time >= rows[IDX].time - 2) start--;
  return [start, IDX];
}

function spanTime(start, end) {
  const rows = RUN_DATA.rows;
  return `${rows[start].time.toFixed(2)}–${rows[end].time.toFixed(2)}s`;
}

// "#40–#63 · 3.25–5.17s", or one frame when the span is a single frame.
function spanLabel(start, end) {
  const rows = RUN_DATA.rows;
  return start === end ? `#${start + 1} · ${rows[start].time.toFixed(2)}s`
    : `#${start + 1}–#${end + 1} · ${spanTime(start, end)}`;
}

// What the Span → buttons act on: the selected bookmark, else the in / out span.
function actionSpan() {
  if (SEL_BM) return { start: SEL_BM.start, end: SEL_BM.end, what: `"${SEL_BM.tag}"` };
  if (SPAN_START !== null) {
    const [start, end] = bookmarkBounds();
    return { start, end, what: SPAN_END === null ? 'in point → this frame' : 'in / out span' };
  }
  return null;
}

function updateBookmarkRange() {
  const bounds = bookmarkBounds();
  const tags = allBookmarks().filter(b => b.start <= IDX && IDX <= b.end).map(b => b.tag);
  const active = tags.length ? ' · here: ' + [...new Set(tags)].join(', ') : '';
  const evidence = reviewedSuggestion || SEL_BM;
  const eventNote = evidence?.source === 'game_event' ? ` · ${evidence.event} at #${evidence.event_frame + 1}` : '';
  const shown = SEL_BM ? [SEL_BM.start, SEL_BM.end] : bounds;
  let mode;
  if (SEL_BM) mode = `Editing "${SEL_BM.tag}" (i / o move its in / out, Esc to stop)`;
  else if (SPAN_START !== null) mode = 'New bookmark covers the selected span';
  else if (shown[0] === shown[1]) mode = 'New bookmark covers this frame only (no earlier frames yet)';
  else mode = 'New bookmark covers the last 2 seconds';
  document.getElementById('bookmarkRange').textContent = `${mode} · ${spanLabel(...shown)}${eventNote}${active}`;
  const target = actionSpan();
  document.getElementById('spanTarget').textContent = target
    ? `Span: ${target.what} · ${spanLabel(target.start, target.end)}`
    : 'Span: select a bookmark, or mark in (i) / out (o)';
  for (const btn of document.querySelectorAll('#rvEditor [data-span]')) btn.classList.toggle('rv-muted', !target);
  updateQuickTagHighlights(new Set(tags));
}

const DEFAULT_BOOKMARK_TAGS = ['switched_targets', 'escaped a corner'];
let QUICK_TAGS = [];

function commonTags() {
  const counts = new Map();
  for (const r of STATE?.runs || []) {
    if (r.name === ACTIVE_RUN && RUN_DATA) continue;
    if (r.tag_counts) {
      for (const [tag, n] of Object.entries(r.tag_counts)) {
        counts.set(tag, (counts.get(tag) || 0) + Number(n || 0));
      }
    } else {
      for (const tag of r.tags || []) counts.set(tag, (counts.get(tag) || 0) + 1);
    }
  }
  for (const b of allBookmarks()) {
    counts.set(b.tag, (counts.get(b.tag) || 0) + 1);
  }
  for (const tag of DEFAULT_BOOKMARK_TAGS) {
    if (!counts.has(tag)) counts.set(tag, 0);
  }
  return [...counts.entries()]
    .map(([tag, count]) => ({ tag, count }))
    .sort((a, b) => (b.count - a.count) || a.tag.localeCompare(b.tag));
}

function saveQuickBookmark(tag) {
  if (!RUN_DATA) return;
  stopPlayTimer();
  if (SPAN_START !== null && SPAN_END === null) {
    SPAN_END = IDX;
    showSpan();
  }
  const [start, end] = bookmarkBounds();
  saveNewBookmark(start, end, tag);
}

function updateQuickTagHighlights(activeSet) {
  const active = activeSet || new Set(
    allBookmarks().filter(b => b.start <= IDX && IDX <= b.end).map(b => b.tag)
  );
  const selectedTag = tagInput ? tagInput.value.trim().toLowerCase() : '';
  const wrap = document.getElementById('quickTags');
  if (wrap) {
    for (const btn of wrap.querySelectorAll('.tag-chip')) {
      btn.classList.toggle('in-tag', active.has(btn.dataset.tag));
      btn.classList.toggle('selected', Boolean(selectedTag) && btn.dataset.tag === selectedTag);
    }
  }
  const list = document.getElementById('bookmarkList');
  if (list) {
    for (const btn of list.querySelectorAll('button[data-start]')) {
      const s = Number(btn.dataset.start), e = Number(btn.dataset.end);
      btn.classList.toggle('bm-active', s <= IDX && IDX <= e);
    }
  }
}

function renderQuickTags() {
  const wrap = document.getElementById('quickTags');
  if (!wrap) return;
  wrap.replaceChildren();
  const items = commonTags().slice(0, 12);
  QUICK_TAGS = items.map(x => x.tag);
  if (!items.length) return;
  const label = document.createElement('span');
  label.className = 'quick-tags-label';
  label.textContent = 'Quick tag:';
  wrap.append(label);
  items.forEach(({ tag, count }, i) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'tag-chip';
    btn.dataset.tag = tag;
    const shortcut = i < 9 ? ` (or press ${i + 1})` : '';
    btn.title = `Bookmark current span as "${tag}"${shortcut}`;
    if (i < 9) {
      const k = document.createElement('span');
      k.className = 'tag-key';
      k.textContent = String(i + 1);
      btn.append(k);
    }
    const name = document.createElement('span');
    name.textContent = tag;
    btn.append(name);
    if (count > 0) {
      const c = document.createElement('span');
      c.className = 'tag-count';
      c.textContent = String(count);
      btn.append(c);
    }
    btn.onclick = () => saveQuickBookmark(tag);
    wrap.append(btn);
  });
  updateQuickTagHighlights();
}

function renderBookmarks() {
  renderQuickTags();
  const list = document.getElementById('bookmarkList');
  list.replaceChildren();
  const filter = document.getElementById('tagFilter').value;
  for (const b of RUN_DATA.bookmarks) {
    if (filter && filter !== b.tag) continue;
    const row = document.createElement('div');
    row.className = 'span-item';
    const jump = document.createElement('button');
    jump.dataset.start = String(b.start);
    jump.dataset.end = String(b.end);
    jump.textContent = `${b.tag} · ${spanTime(b.start, b.end)} · ${b.use === 'analysis' ? 'Analysis only' : 'Practice'}`;
    if (b.source === 'game_event') jump.textContent += ` · ${b.event} #${b.event_frame + 1}`;
    else if (b.source) jump.textContent += ` · ${b.source}`;
    jump.title = 'Select to edit its span: i sets the in point, o the out point';
    if (sameBookmark(b, SEL_BM)) { jump.classList.add('primary'); jump.textContent = '✎ ' + jump.textContent; }
    if (b.start <= IDX && IDX <= b.end) jump.classList.add('bm-active');
    jump.onclick = () => selectBookmark(b);
    const remove = document.createElement('button');
    remove.textContent = '×';
    remove.title = 'Remove bookmark';
    remove.setAttribute('aria-label', 'Remove ' + jump.textContent);
    remove.onclick = () => changeBookmark(b, true);
    row.append(jump, remove);
    list.append(row);
  }
}

const bookmarkUse = document.getElementById('bookmarkUse');

function saveNewBookmark(start, end, tag) {
  if (!bookmarkUse.reportValidity()) return;
  const suggestion = reviewedSuggestion;
  const bookmark = { start, end, tag, use: bookmarkUse.value, source: suggestion?.source || 'manual' };
  if (bookmark.source === 'game_event') {
    bookmark.event = suggestion.event;
    bookmark.event_frame = suggestion.event_frame;
  }
  changeBookmark(bookmark);
}

let savingBookmark = false;
async function changeBookmark(bookmark, remove=false) {
  if (savingBookmark || !RUN_DATA) return;
  savingBookmark = true;
  renderUndo();
  const data = RUN_DATA;
  const reviewed = reviewedSuggestion;
  try {
    const result = await api(`/api/runs/${encodeURIComponent(ACTIVE_RUN)}/bookmarks`, { ...bookmark, remove });
    if (RUN_DATA !== data) return;
    updateReviewData(data, result);
    const revert = bookmarkUndo(bookmark, remove, result);
    const verb = remove ? 'removal of' : bookmark.replace ? 'edit to' : 'new';
    if (revert) pushUndo(`${verb} "${bookmark.tag}"`, revert);
    if (remove && sameBookmark(bookmark, SEL_BM)) {
      SEL_BM = null;
      clearSpan();
      tagInput.value = '';
    }
    closeTagChoices();
    if (!remove && reviewed && suggestions?.includes(reviewed)) {
      suggestions = suggestions.filter(item => item !== reviewed);
    }
    if (!remove && reviewedSuggestion === reviewed) {
      SEL_BM = null;
      clearSpan();
      tagInput.value = '';
    }
    renderBookmarks();
    if (suggestions !== null) renderSuggestions();
    updateBookmarkRange();
    reviewerTimeline.draw();
    toast((remove ? 'Bookmark removed' : 'Bookmark saved') + (revert ? ` · ${UNDO_KEY} to undo` : ''));
  } catch (e) { toast(e.message, true); }
  finally { savingBookmark = false; renderUndo(); }
}

const suggestBookmarksButton = document.getElementById('suggestBookmarks');
const suggestionTag = document.getElementById('suggestionTag');
const suggestionStatus = document.getElementById('suggestionStatus');
const suggestionList = document.getElementById('suggestionList');
let suggestions = null;
let reviewedSuggestion = null;
const rejectingSuggestions = new Set();

function resetSuggestions() {
  const previousTag = suggestionTag.value;
  const tags = Object.entries(RUN_DATA.suggestion_tags)
    .sort(([a, aCount], [b, bCount]) => bCount - aCount || a.localeCompare(b));
  suggestionTag.replaceChildren(new Option('Choose a tag', ''));
  for (const [tag, count] of tags) {
    suggestionTag.add(new Option(`${tag} (${count})`, tag));
  }
  if (tags.some(([tag]) => tag === previousTag)) suggestionTag.value = previousTag;
  suggestionTag.disabled = !tags.length;
  suggestBookmarksButton.disabled = !suggestionTag.value;
  clearSuggestions();
  if (!tags.length) {
    suggestionStatus.textContent = `Visual matching needs ${RUN_DATA.suggestion_min_examples} bookmarks with the same tag in other recordings.`;
  }
}

function clearSuggestions() {
  suggestions = null;
  suggestionStatus.textContent = '';
  suggestionList.replaceChildren();
}

suggestionTag.onchange = () => {
  clearSuggestions();
  suggestBookmarksButton.disabled = !suggestionTag.value;
};

function renderSuggestions() {
  suggestBookmarksButton.disabled = suggestions.some(suggestion => rejectingSuggestions.has(suggestion));
  const pending = suggestions.filter(suggestion => !RUN_DATA.bookmarks.some(bookmark =>
    bookmark.tag === suggestion.tag && bookmark.start <= suggestion.end && suggestion.start <= bookmark.end
  ));
  suggestionStatus.textContent = pending.length
    ? `${pending.length} to review · strongest matches first`
    : 'No suggestions to review';
  suggestionList.replaceChildren();
  for (const suggestion of pending) {
    suggestionList.append(suggestionRow(suggestion));
  }
}

const eventFilter = document.getElementById('eventFilter');
let eventLimit = 20;
eventFilter.onchange = () => { eventLimit = 20; renderEventQueue(); };
document.getElementById('moreEvents').onclick = () => { eventLimit += 20; renderEventQueue(); };

function renderEventQueue() {
  const auto = RUN_DATA.auto_bookmarks;
  const practice = auto.filter(b => b.use === 'practice').length;
  document.getElementById('autoBookmarks').hidden = !auto.length;
  document.getElementById('autoSummary').textContent =
    `Auto-tagged clips · ${practice} practice · ${auto.length - practice} analysis only`;
  const filter = document.getElementById('tagFilter').value;
  const shown = auto.filter(b => !filter || b.tag === filter);
  document.getElementById('autoList').replaceChildren(...shown.map(b => suggestionRow({
    ...b, source: 'game_event', count: b.event_count, focus: b.event_frame,
  })));
  const queue = RUN_DATA.event_queue.filter(s => !auto.some(b => b.event_frame === s.event_frame && b.event === s.event));
  const previous = eventFilter.value;
  const counts = new Map();
  for (const s of queue) counts.set(s.event, (counts.get(s.event) || 0) + 1);
  eventFilter.replaceChildren(new Option(`All events (${queue.length})`, ''));
  for (const [event, count] of [...counts].sort(([a], [b]) => a.localeCompare(b))) {
    eventFilter.add(new Option(`${event} (${count})`, event));
  }
  if (counts.has(previous)) eventFilter.value = previous;
  const pending = queue.filter(s => !eventFilter.value || s.event === eventFilter.value);
  document.getElementById('eventReview').hidden = !queue.length;
  document.getElementById('eventStatus').textContent = pending.length ? `${pending.length} occurrences` : '';
  document.getElementById('eventList').replaceChildren(...pending.slice(0, eventLimit).map(suggestionRow));
  document.getElementById('moreEvents').hidden = pending.length <= eventLimit;
}

function suggestionRow(suggestion) {
  const isEvent = suggestion.source === 'game_event';
  const row = document.createElement('div');
  row.className = 'span-item';
  const review = document.createElement('button');
  const name = isEvent ? `${suggestion.event}${suggestion.count > 1 ? ' ×' + suggestion.count : ''} · ` : '';
  review.textContent = name + spanTime(suggestion.start, suggestion.end);
  if (suggestion.use) review.textContent += ` · ${suggestion.use === 'practice' ? 'Practice' : 'Analysis only'} · ${suggestion.reason}`;
  review.title = isEvent ? `Play through event at frame #${suggestion.event_frame + 1}` : 'Review this suggested span';
  review.onclick = () => {
    stopPlayTimer();
    SEL_BM = null;
    clearSpan();
    reviewedSuggestion = suggestion;
    SPAN_START = suggestion.start;
    SPAN_END = suggestion.end;
    showSpan();
    bookmarkUse.value = suggestion.use || '';
    tagInput.value = suggestion.tag;
    closeTagChoices();
    renderBookmarks();
    goTo(isEvent ? suggestion.start : suggestion.focus);
    if (isEvent && suggestion.start < suggestion.event_frame) playThrough(suggestion.event_frame);
  };
  const reject = document.createElement('button');
  reject.textContent = '×';
  reject.title = isEvent ? 'Dismiss this logged occurrence' : 'Use this span as a negative example for the tag';
  reject.setAttribute('aria-label', reject.title + ' · ' + review.textContent);
  reject.disabled = rejectingSuggestions.has(suggestion);
  reject.onclick = async () => {
    const data = RUN_DATA;
    rejectingSuggestions.add(suggestion);
    if (!isEvent) suggestBookmarksButton.disabled = true;
    reject.disabled = true;
    try {
      const result = await api(`/api/runs/${encodeURIComponent(ACTIVE_RUN)}/reject-suggestion`, suggestion);
      if (RUN_DATA !== data) return;
      if (reviewedSuggestion === suggestion || (isEvent && reviewedSuggestion?.event === suggestion.event
          && reviewedSuggestion?.event_frame === suggestion.event_frame)) {
        stopPlayTimer();
        clearSpan();
        tagInput.value = '';
        closeTagChoices();
        updateBookmarkRange();
        reviewerTimeline.draw();
      }
      if (isEvent) {
        updateReviewData(data, result);
        renderBookmarks();
        updateBookmarkRange();
        reviewerTimeline.draw();
      } else if (suggestions?.includes(suggestion)) {
        const index = [...suggestionList.children].indexOf(row);
        suggestions = suggestions.filter(item => item !== suggestion);
        renderSuggestions();
        const next = suggestionList.children[index] || suggestionList.lastElementChild;
        (next?.firstElementChild || suggestBookmarksButton).focus();
      }
      toast(isEvent ? 'Event dismissed' : 'Rejection saved for future scans');
    } catch (e) {
      if (RUN_DATA === data) toast(e.message, true);
    } finally {
      rejectingSuggestions.delete(suggestion);
      reject.disabled = false;
      if (RUN_DATA === data && suggestions !== null) {
        suggestBookmarksButton.disabled = suggestions.some(item => rejectingSuggestions.has(item));
      }
    }
  };
  row.append(review, reject);
  return row;
}

suggestBookmarksButton.onclick = async () => {
  if (!RUN_DATA || !suggestionTag.value) return;
  const data = RUN_DATA;
  const tag = suggestionTag.value;
  clearSuggestions();
  suggestBookmarksButton.disabled = true;
  suggestionTag.disabled = true;
  suggestionStatus.textContent = 'Scanning frames…';
  try {
    const result = await api(`/api/runs/${encodeURIComponent(ACTIVE_RUN)}/suggestions?tag=${encodeURIComponent(tag)}`);
    if (RUN_DATA !== data) return;
    suggestions = result.suggestions;
    renderSuggestions();
  } catch (e) {
    if (RUN_DATA === data) suggestionStatus.textContent = e.message;
  } finally {
    if (RUN_DATA === data) {
      suggestBookmarksButton.disabled = false;
      suggestionTag.disabled = false;
    }
  }
};

const tagInput = document.getElementById('bookmarkTag');
const tagChoices = document.getElementById('tagChoices');

function closeTagChoices() {
  tagChoices.hidden = true;
  tagInput.setAttribute('aria-expanded', 'false');
  tagInput.removeAttribute('aria-activedescendant');
}

function chooseTag(option) {
  tagInput.value = option.textContent;
  closeTagChoices();
  updateQuickTagHighlights();
}

function showTagChoices() {
  const query = tagInput.value.trim().toLowerCase();
  const candidates = commonTags().map(x => x.tag);
  const matches = candidates.filter(tag => tag.includes(query));
  closeTagChoices();
  tagChoices.replaceChildren();
  for (const tag of matches) {
    const option = document.createElement('li');
    option.id = 'tag-choice-' + tagChoices.childElementCount;
    option.setAttribute('role', 'option');
    option.setAttribute('aria-selected', 'false');
    option.textContent = tag;
    option.onmousedown = ev => ev.preventDefault();
    option.onclick = () => chooseTag(option);
    tagChoices.append(option);
  }
  if (matches.length) {
    tagChoices.hidden = false;
    tagChoices.scrollTop = 0;
    tagInput.setAttribute('aria-expanded', 'true');
  }
}

tagInput.onfocus = () => { stopPlayTimer(); showTagChoices(); };
tagInput.onclick = () => { if (tagChoices.hidden) showTagChoices(); };
tagInput.oninput = () => { showTagChoices(); updateQuickTagHighlights(); };
tagInput.onblur = closeTagChoices;
tagInput.onkeydown = ev => {
  if (ev.isComposing) return;
  const selected = document.getElementById(tagInput.getAttribute('aria-activedescendant'));
  if (ev.key === 'ArrowDown' || ev.key === 'ArrowUp') {
    if (tagChoices.hidden) showTagChoices();
    if (tagChoices.hidden) return;
    ev.preventDefault();
    const next = ev.key === 'ArrowDown'
      ? selected?.nextElementSibling || tagChoices.firstElementChild
      : selected?.previousElementSibling || tagChoices.lastElementChild;
    selected?.setAttribute('aria-selected', 'false');
    next.setAttribute('aria-selected', 'true');
    tagInput.setAttribute('aria-activedescendant', next.id);
    next.scrollIntoView({ block: 'nearest' });
  } else if (ev.key === 'Enter' && selected) {
    ev.preventDefault();
    chooseTag(selected);
  } else if (ev.key === 'Escape' && !tagChoices.hidden) {
    ev.preventDefault();
    closeTagChoices();
  }
};

document.getElementById('bookmarkForm').onsubmit = ev => {
  ev.preventDefault();
  if (!RUN_DATA) return;
  stopPlayTimer();
  if (SEL_BM) {
    changeBookmark({ ...SEL_BM, tag: tagInput.value, use: bookmarkUse.value, replace: SEL_BM });
  } else {
    const [start, end] = bookmarkBounds();
    saveNewBookmark(start, end, tagInput.value);
  }
};

async function applySpan(opts) {
  if (!RUN_DATA || annotating) return;
  const target = actionSpan();
  if (!target) {
    toast('No span to change: select a bookmark, or mark in (i) and out (o) first.', true);
    return;
  }
  const { start: lo, end: hi } = target;
  // Undo restores each stretch of frames that shared the same flags before.
  const groups = [];
  for (let i = lo; i <= hi; i++) {
    const r = RUN_DATA.rows[i];
    const state = r.bad ? 'bad' : r.skip ? 'skip' : 'clear';
    const last = groups[groups.length - 1];
    if (last && last.state === state) last.end = i;
    else groups.push({ start: i, end: i, state });
  }
  const action = opts.clear ? 'Cleared' : opts.bad ? 'Bad on' : 'Skip on';
  setEditorBusy(true);
  try {
    if (!await postAnnotation({ start: lo, end: hi, ...opts })) return;
    pushUndo(`${action.toLowerCase()} ${spanLabel(lo, hi).split(' · ')[0]}`, async () => {
      for (const g of groups) await postAnnotation({ start: g.start, end: g.end, [g.state]: true });
    });
    if (!SEL_BM) clearSpan();
    toast(`${action} frames ${lo + 1}–${hi + 1} (${target.what}) · ${UNDO_KEY} to undo`);
    goTo(IDX);
    refreshCatalog();
  } catch (e) { toast(`Couldn't update the span: ${e.message}`, true); }
  finally { setEditorBusy(false); }
}

const JUMP_NAMES = { idle: 'idle frames', bad: 'bad frames', coached: 'coached frames', disagree: 'coached frames where the model disagreed' };
function jumpNext(kind, dir=1) {
  if (!RUN_DATA) return;
  const rows = RUN_DATA.rows;
  const match = r =>
    kind === 'idle' ? r.keys.length === 0 :
    kind === 'bad' ? Boolean(r.bad) :
    kind === 'disagree' ? disagrees(r) :
    isCoached(r);
  for (let offset = 1; offset <= rows.length; offset++) {
    const i = ((IDX + dir * offset) % rows.length + rows.length) % rows.length;
    if (match(rows[i])) { stopPlayTimer(); goTo(i); return; }
  }
  toast(`No ${JUMP_NAMES[kind]} in this run`);
}

function step(delta) { stopPlayTimer(); goTo(IDX + delta); }
function stepSeconds(sec) { step(Math.round(sec * runFps())); }

function stopPlayTimer() {
  PLAYING = false;
  clearInterval(PLAY_TIMER);
  document.getElementById('playPauseBtn').textContent = 'Play';
}

function togglePlay() {
  if (!RUN_DATA) return;
  if (PLAYING) { stopPlayTimer(); return; }
  if (!confirmLeaveEdit()) return;
  goTo(IDX, { reset: true });
  playThrough(RUN_DATA.rows.length - 1);
}

function playThrough(lastFrame) {
  PLAYING = true;
  document.getElementById('playPauseBtn').textContent = 'Pause';
  PLAY_TIMER = setInterval(() => {
    if (IDX >= lastFrame) { stopPlayTimer(); return; }
    goTo(IDX + 1);
  }, 1000 / runFps());
}

// app.js closes the shortcut list on Escape before our listener runs, so note
// whether it was open when the key went down.
let hintsWereOpen = false;
window.addEventListener('keydown', () => {
  hintsWereOpen = !document.getElementById('hintsPop').hidden;
}, true);

document.addEventListener('keydown', ev => {
  // Only on the Reviewer: the other tabs have their own keys.
  if (MAIN_VIEW !== 'reviewer' || !RUN_DATA || ev.isComposing) return;
  const isTextInput = ['SELECT', 'TEXTAREA'].includes(ev.target.tagName)
    || (ev.target.tagName === 'INPUT' && ev.target.type !== 'range')
    || ev.target.isContentEditable;
  if (isTextInput) return;
  if (ev.metaKey || ev.ctrlKey) {
    if (ev.key.toLowerCase() === 'z' && !ev.shiftKey && !ev.altKey) { ev.preventDefault(); undoLast(); }
    return;
  }
  const key = ev.key.length === 1 ? ev.key.toLowerCase() : ev.key;
  if (ev.code === 'Space') {
    if (ev.target === suggestBookmarksButton || suggestionList.contains(ev.target) || ev.target.closest('#eventReview, #autoBookmarks')) return;
    ev.preventDefault();
    togglePlay();
  }
  else if (key === 'ArrowRight') { ev.preventDefault(); (ev.altKey || ev.shiftKey) ? stepSeconds(1) : step(1); }
  else if (key === 'ArrowLeft') { ev.preventDefault(); (ev.altKey || ev.shiftKey) ? stepSeconds(-1) : step(-1); }
  else if (ev.altKey) return;
  else if (key === 'b') { if (!ev.repeat) toggleFlag('bad'); }
  else if (key === 'x') { if (!ev.repeat) toggleFlag('skip'); }
  else if (key === 'i') { setBookmarkEdge('in'); }
  else if (key === 'o') { setBookmarkEdge('out'); }
  else if (key === 'n') { jumpNext('bad', ev.shiftKey ? -1 : 1); }
  else if (key === 'm') { jumpNext('idle', ev.shiftKey ? -1 : 1); }
  else if (key === 'c') { jumpNext('coached', ev.shiftKey ? -1 : 1); }
  else if (key === 'd') { jumpNext('disagree', ev.shiftKey ? -1 : 1); }
  else if (key >= '1' && key <= '9' && !ev.shiftKey) {
    const tag = QUICK_TAGS[Number(key) - 1];
    if (tag) { ev.preventDefault(); saveQuickBookmark(tag); }
  }
  else if (key === 'Enter' && editDirty() && !ev.target.closest('button, a, summary')) {
    ev.preventDefault();
    saveCorrection();
  }
  else if (key === 'Escape') {
    if (hintsWereOpen) return; // that Escape closed the shortcut list
    if (editDirty()) revertEdit();
    else if (SEL_BM || SPAN_START !== null) {
      SEL_BM = null; clearSpan(); tagInput.value = ''; renderBookmarks(); updateBookmarkRange(); reviewerTimeline.draw();
    }
  }
});

// --- Empty Reviewer: recent runs and runs with bad frames to open ---
function runButton(r) {
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = 'rv-run';
  const name = document.createElement('strong');
  name.textContent = r.name;
  const meta = document.createElement('span');
  meta.className = 'rv-run-meta';
  meta.textContent = `${r.frames}f · ${r.duration}s · ${r.source}${r.build ? ` · ${r.build}` : ''}`;
  btn.append(name, meta);
  if (r.bad) {
    const bad = document.createElement('span');
    bad.className = 'pill red';
    bad.textContent = `${r.bad} bad`;
    btn.append(bad);
  }
  btn.onclick = () => openRun(r.name);
  return btn;
}

function renderEmptyRuns() {
  const box = document.getElementById('rvRecent');
  const runs = STATE?.runs || [];
  const recent = [...runs].sort((a, b) => b.mtime - a.mtime).slice(0, 8);
  const flagged = runs.filter(r => r.bad > 0 && !recent.includes(r)).sort((a, b) => b.bad - a.bad).slice(0, 8);
  const section = (title, list) => {
    if (!list.length) return [];
    const head = document.createElement('div');
    head.className = 'a-sub rv-recent-head';
    head.textContent = title;
    const grid = document.createElement('div');
    grid.className = 'rv-run-grid';
    grid.append(...list.map(runButton));
    return [head, grid];
  };
  box.replaceChildren(...section('Recent runs', recent), ...section('More runs with bad frames', flagged));
}

// setMainView (analytics.js) shows the empty state; refresh the list whenever it
// appears or the catalog re-renders the sidebar.
(() => {
  const empty = document.getElementById('emptyState');
  const refresh = () => { if (empty.style.display !== 'none') renderEmptyRuns(); };
  new MutationObserver(refresh).observe(empty, { attributes: true, attributeFilter: ['style'] });
  new MutationObserver(refresh).observe(document.getElementById('runList'), { childList: true });
})();
