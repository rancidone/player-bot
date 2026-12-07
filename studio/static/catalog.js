// Runs and models catalog, role assignments, holdouts, and training details.
// Roles survive a refresh. Runs seen for the first time get defaultRole().
const ROLES_KEY = 'player_bot_roles';
try { Object.assign(ROLES, JSON.parse(localStorage.getItem(ROLES_KEY)) || {}); } catch (e) {}
// A browser with no saved split takes the preselected model's runs on first load.
let ROLES_FROM_MODEL_PENDING = Object.keys(ROLES).length === 0;

function saveRoles() {
  try { localStorage.setItem(ROLES_KEY, JSON.stringify(ROLES)); } catch (e) {}
}

function defaultRole(r) {
  return r.source === 'human' || r.coached > 0 ? 'train' : 'off';
}

function initRoles(runs) {
  const known = new Set(runs.map(r => r.path));
  for (const path of Object.keys(ROLES)) if (!known.has(path)) delete ROLES[path];
  let hasValid = Object.values(ROLES).includes('valid');
  for (const r of runs) {
    if (ROLES[r.path]) continue;
    if (!hasValid && r.name.includes('held-out')) {
      ROLES[r.path] = 'valid';
      hasValid = true;
    } else {
      ROLES[r.path] = defaultRole(r);
    }
  }
  saveRoles();
}

function rolesChanged() {
  saveRoles();
  renderRuns();
  renderTrainNote();
}

function setRole(path, role, ev) {
  ev.stopPropagation();
  ROLES[path] = role;
  rolesChanged();
}

// Bulk roles for the shown runs. Runs held out from this model go to Test, not Train.
function setShownRoles(role) {
  for (const r of shownRuns()) {
    ROLES[r.path] = role === 'train' && blockingModels(r).length ? 'test' : role;
  }
  rolesChanged();
}

// Reuse a model's split: its latest training record says which runs it trained,
// validated, and tested on. Runs it never saw get their usual default, or Test
// when held out from the model.
function useModelRuns(path, quiet = false) {
  const model = STATE?.models.find(m => m.path === path);
  const record = model?.training_history?.at(-1);
  if (!record?.sessions?.length || !record.validation_runs?.length) {
    if (!quiet) toast(`${modelShortName(path)} has no recorded runs to reuse.`, true);
    return;
  }
  const train = new Set(record.sessions);
  const valid = new Set(record.validation_runs);
  const test = new Set(record.test_runs || []);
  let unseen = 0;
  for (const r of STATE.runs) {
    if (valid.has(r.path)) ROLES[r.path] = 'valid';
    else if (test.has(r.path)) ROLES[r.path] = 'test';
    else if (train.has(r.path)) ROLES[r.path] = blockingModels(r).length ? 'test' : 'train';
    else {
      const role = blockingModels(r).length ? 'test' : defaultRole(r);
      ROLES[r.path] = role;
      if (role === 'train') unseen++;
    }
  }
  rolesChanged();
  if (!quiet) toast(`Using ${modelShortName(path)}'s runs` + (unseen ? `, plus ${unseen} new run(s) to Train` : ''));
}

async function deleteRun(name, path, ev) {
  ev.stopPropagation();
  if (!confirm(`Delete "${name}" permanently?`)) return;
  try {
    await api(`/api/runs/${encodeURIComponent(name)}/delete`, {});
    delete ROLES[path];
    saveRoles();
    if (ACTIVE_RUN === name) {
      stopPlayTimer();
      ACTIVE_RUN = null;
      RUN_DATA = null;
      document.getElementById('reviewer').style.display = 'none';
      document.getElementById('emptyState').style.display = 'block';
      history.replaceState(null, '', currentUrl());
    }
    toast(`Deleted ${name}`);
    refreshState();
  } catch (e) { toast(e.message, true); }
}

// The model the Train tab would write, by name (models/target-policy.pt -> target-policy).
function trainModelName() {
  const raw = (document.getElementById('trainOut')?.value || '').trim();
  return raw.replace(/^models\//, '').replace(/\.pt$/, '');
}

// Models whose training must skip a run: the one being trained and the one it continues.
function blockingModels(run) {
  const from = (document.getElementById('trainFrom')?.value || '').replace(/^models\//, '').replace(/\.pt$/, '');
  return (run.holdout || []).filter(m => m === trainModelName() || (from && m === from));
}

// The server names a model by Path(model).stem, which cuts "target-policy-0.9" to
// "target-policy-0". Sending the file name keeps dotted names whole.
async function setHoldout(run, model, held) {
  run.holdout = (await api(`/api/runs/${encodeURIComponent(run.name)}/holdout`, { model: model + '.pt', held })).holdout;
  if (held && model === trainModelName() && ROLES[run.path] === 'train') ROLES[run.path] = 'test';
}

async function toggleHoldout(name, ev) {
  ev.stopPropagation();
  const model = trainModelName();
  if (!model) { toast('Type a model name in Train → Model name first.', true); return; }
  const run = STATE.runs.find(r => r.name === name);
  const held = !(run.holdout || []).includes(model);
  try {
    await setHoldout(run, model, held);
    toast(held ? `${name} is held out from ${model}.` : `${name} can train ${model} again.`);
    rolesChanged();
  } catch (e) { toast(e.message, true); }
}

function runsWithRole(role) {
  return Object.entries(ROLES).filter(([,v]) => v === role).map(([k]) => k);
}

function renderTrainNote() {
  const trains = runsWithRole('train');
  const valid = runsWithRole('valid');
  const test = runsWithRole('test');
  document.getElementById('tvSplit').textContent =
    `${trains.length} Train · ${valid.length} Valid · ${test.length} Test · ${(STATE?.runs || []).length - trains.length - valid.length - test.length} Off`;
  document.getElementById('trainSelectionNote').textContent =
    `Train: ${trains.length} run(s) · Valid (picks the epoch): ${valid.length ? valid.map(v => v.replace('runs/','')).join(', ') : 'none selected'}`
    + ` · Test (scored once): ${test.length ? test.map(v => v.replace('runs/','')).join(', ') : 'none'}`;
  const blocked = (STATE?.runs || []).filter(r => ROLES[r.path] === 'train' && blockingModels(r).length);
  if (blocked.length) {
    document.getElementById('trainSelectionNote').textContent +=
      ` · ⚠ Held out but set to Train: ${blocked.map(r => r.name).join(', ')}. Training will refuse unless "Allow held-out runs" is ticked.`;
  }
  // Guard the Train button: say why it can't start instead of failing on the server.
  const problems = [];
  const selected = (STATE?.runs || []).filter(run => ['train', 'valid', 'test'].includes(ROLES[run.path]));
  const schema = selected[0]?.action_schema;
  if (selected.some(run => !sameSchema(run.action_schema, schema))) {
    problems.push('choose runs with the same integration and action schema');
  }
  const fromModel = STATE?.models.find(model => model.path === document.getElementById('trainFrom').value);
  if (schema && fromModel && !sameSchema(fromModel.action_schema, schema)) {
    problems.push('choose a starting checkpoint for this integration');
  }
  if (!trains.length) problems.push('set at least one run to Train');
  if (!valid.length) problems.push('set at least one run to Valid');
  if (blocked.length && !document.getElementById('trainAllowHoldout').checked) {
    problems.push(`${blocked.length} held-out run${blocked.length > 1 ? 's are' : ' is'} set to Train`);
  }
  const guard = document.getElementById('trainGuard');
  guard.textContent = problems.length ? `Can't train yet: ${problems.join('; ')}.`
    : `${trains.length} Train · ${valid.length} Valid · ${test.length} Test`;
  guard.classList.toggle('bad', problems.length > 0);
  const btn = document.getElementById('trainBtn');
  btn.disabled = problems.length > 0;
  btn.title = problems.length ? `Can't train yet: ${problems.join('; ')}` : '';
  const select = document.getElementById('trainTag');
  const previous = select.value;
  const tags = new Set(STATE.runs.filter(r => trains.includes(r.path)).flatMap(r => r.practice_tags || []));
  select.replaceChildren(new Option('Normal sampling', ''));
  if (tags.size) select.add(new Option('All practice bookmarks', 'all'));
  for (const tag of [...tags].sort()) select.add(new Option(tag, 'tag:' + tag));
  if ([...select.options].some(o => o.value === previous)) select.value = previous;
}

function modelShortName(path) {
  return String(path || '').replace(/^models\//, '').replace(/\.pt$/, '');
}

function onTrainFromChange() {
  const fromVal = document.getElementById('trainFrom').value;
  const outEl = document.getElementById('trainOut');
  if (fromVal) {
    outEl.value = modelShortName(fromVal);
    useModelRuns(fromVal);
  } else if (STATE) {
    outEl.value = modelShortName(STATE.next_model);
  }
  renderRuns();
  renderTrainNote();
  showTrainDefaults();
}

// Blank Steps / Learn rate fields use the server's defaults; show which apply.
function showTrainDefaults() {
  const from = document.getElementById('trainFrom').value;
  document.getElementById('trainUseRuns').style.display = from ? '' : 'none';
  const vision = document.getElementById('trainVisionResolution');
  const model = STATE?.models.find(entry => entry.path === from);
  if (model) vision.value = model.vision_resolution || model.size?.join('x') || '240x160';
  vision.disabled = Boolean(from);
  const defaults = STATE?.train_defaults;
  if (!defaults) return;
  const { steps, lr } = from ? defaults.tune : defaults.fresh;
  document.getElementById('trainSteps').placeholder = `${steps} (default)`;
  document.getElementById('trainLr').placeholder = `${lr} (default)`;
}

function modelTrainingDetails(model) {
  const details = document.createElement('details');
  details.className = 'model-history';
  details.dataset.path = model.path;
  details.onclick = ev => ev.stopPropagation();
  const title = document.createElement('summary');
  title.textContent = 'Training details';
  details.append(title);
  const architecture = [
    model.size?.join(' × '), model.vision_resolution === '480x320-fine' ? '30 × 20 aim grid' : '',
    model.width, model.gru_dim ? `GRU ${model.gru_dim}` : '',
    // memory holds frame offsets (e.g. [1, 0] = this frame and the one before).
    model.memory ? `lookback ${model.memory.length} frames (offsets ${model.memory.join(', ')})` : '',
  ].filter(Boolean);
  if (architecture.length) {
    const p = document.createElement('p');
    p.textContent = architecture.join(' · ');
    details.append(p);
  }
  const history = model.training_history?.length ? model.training_history : [model];
  for (let i = history.length - 1; i >= 0; i--) {
    const run = history[i];
    const heading = document.createElement('h4');
    heading.textContent = `Revision ${run.revision}`;
    const fields = document.createElement('dl');
    const add = (label, value) => {
      const term = document.createElement('dt');
      const definition = document.createElement('dd');
      term.textContent = label;
      definition.textContent = value;
      fields.append(term, definition);
    };
    details.append(heading, fields);
    if (run.parent) add('Started from', run.parent);
    if (Array.isArray(run.sessions) && run.sessions.length) {
      // The runs the previous revision (or the parent model) trained on, to show what changed.
      const parentModel = run.parent && run.parent !== model.path
        ? STATE?.models.find(m => m.path === run.parent) : null;
      const before = i > 0 ? history[i - 1].sessions : parentModel?.training_history?.at(-1)?.sessions;
      const term = el('dt', '', 'Training runs');
      const dd = el('dd');
      dd.append(trainingRunList(run.sessions, Array.isArray(before) ? before : null));
      fields.append(term, dd);
    }
    if (!run.started_at) {
      add('Settings', 'This checkpoint predates detailed training records.');
      continue;
    }
    add('Started', new Date(run.started_at).toLocaleString());
    add('Execution', `${run.device} · ${run.duration_seconds}s`);
    add('Validation run', `${run.validation} (${run.validation_frames} scored frames)`);
    if (run.test_runs?.length) add('Test runs', `${run.test_runs.join('\n')} (${run.test_frames} scored frames)`);
    add('Training', `${run.epochs} epochs · ${run.examples_per_epoch} examples per epoch`);
    add('Batch', `${run.batch_size} examples · ${run.seq_len} frames per example`);
    add('Optimizer', `${run.optimizer} · weight decay ${run.weight_decay}`);
    add('Learning rate', `${run.lr} → ${run.min_lr} (${run.scheduler})`);
    add('Weights', `Aim ${run.aim_weight} · coaching ×${run.coach_weight}`);
    const practice = run.all_practice ? 'All practice bookmarks' : run.focus_tag;
    add('Practice tag', practice ? `${practice} (${run.focus_examples} extra per epoch)` : 'None');
    if (run.see_frames && run.see_weight) {
      const f1 = run.see_f1 ? ' · ' + Object.entries(run.see_f1).map(([k, v]) => `${k} ${v.toFixed(2)}`).join(' ') : '';
      add('Legacy object detection', `Weight ${run.see_weight} on ${run.see_frames} frames with logged positions${f1}`);
    }
    if (run.progress_weight !== undefined) {
      add('Progress practice', run.progress_weight
        ? `×${run.progress_weight} for the ${run.progress_seconds}s before progress (${run.progress_examples} extra per epoch)`
        : 'Off');
    }
    add('Color jitter', run.augment ? 'On' : 'Off');
    add('Random seed', run.seed);
    add('Saved weights', `Epoch ${run.saved_epoch} · validation loss ${run.validation_loss.toFixed(4)}`);
    add('Validation scores', (run.validation_report || run.validation_summary).split(' | ').join('\n'));
    if (run.test_report) add('Test scores (never picked the epoch)', run.test_report.split(' | ').join('\n'));
    else if (run.selection) add('Test scores', 'None: the validation scores above picked this epoch, so they run high.');
  }
  return details;
}

let SEL_MODEL = null; // the model whose details the Train view shows
let MODEL_SORT = { key: 'trained', dir: -1 };
// 'tree' groups each model under the one it was trained from; sorting a column switches to 'flat'.
let MODEL_VIEW = 'tree';
let MODEL_COLLAPSED = new Set();
try {
  if (localStorage.getItem('player_bot_model_view') === 'flat') MODEL_VIEW = 'flat';
  MODEL_COLLAPSED = new Set(JSON.parse(localStorage.getItem('player_bot_model_collapsed')) || []);
} catch (e) {}

function setModelView(view) {
  MODEL_VIEW = view;
  if (view === 'tree') MODEL_SORT = { key: 'trained', dir: -1 };
  try { localStorage.setItem('player_bot_model_view', view); } catch (e) {}
  renderModels();
}

function toggleModelGroup(path, ev) {
  ev.stopPropagation();
  if (MODEL_COLLAPSED.has(path)) MODEL_COLLAPSED.delete(path); else MODEL_COLLAPSED.add(path);
  try { localStorage.setItem('player_bot_model_collapsed', JSON.stringify([...MODEL_COLLAPSED])); } catch (e) {}
  renderModels();
}

// Models in lineage order: newest root first, each followed by what was trained
// from it (oldest first, so a line reads like its history). Returns [{m, depth, kids}].
function modelTree(models) {
  const byPath = new Map(models.map(m => [m.path, m]));
  const parentOf = m => (m.parent && m.parent !== m.path && byPath.has(m.parent) ? m.parent : null);
  const kids = new Map();
  for (const m of models) {
    const p = parentOf(m);
    if (p) { if (!kids.has(p)) kids.set(p, []); kids.get(p).push(m); }
  }
  const when = m => modelSortValue(m, 'trained') || 0;
  const out = [];
  const seen = new Set();
  const count = m => (kids.get(m.path) || []).reduce((n, k) => n + 1 + count(k), 0);
  const walk = (m, depth, hidden) => {
    if (seen.has(m.path)) return;
    seen.add(m.path);
    if (!hidden) out.push({ m, depth, kids: count(m) });
    const fold = hidden || MODEL_COLLAPSED.has(m.path);
    for (const k of (kids.get(m.path) || []).sort((a, b) => when(a) - when(b))) walk(k, depth + 1, fold);
  };
  for (const root of models.filter(m => !parentOf(m)).sort((a, b) => when(b) - when(a))) walk(root, 0, false);
  for (const m of models) walk(m, 0, false); // a parent loop leaves no root; still list them
  return out;
}

// A collapsed list of a revision's training runs, each opening in the Reviewer,
// marked against the runs the revision before it used.
function trainingRunList(sessions, before) {
  const box = el('details', 'tv-runlist');
  const prev = before ? new Set(before) : null;
  const now = new Set(sessions);
  const added = prev ? sessions.filter(p => !prev.has(p)) : [];
  const removed = prev ? before.filter(p => !now.has(p)) : [];
  let summary = `${sessions.length} run${sessions.length === 1 ? '' : 's'}`;
  if (prev && (added.length || removed.length)) summary += ` · +${added.length} / −${removed.length} vs before`;
  else if (prev) summary += ' · same as before';
  box.append(el('summary', '', summary));
  const known = new Set((STATE?.runs || []).map(r => r.path));
  const list = el('ul');
  const item = (path, mark) => {
    const li = el('li', mark ? 'tv-' + mark : '');
    const name = path.replace(/^runs\//, '');
    if (known.has(path)) {
      const a = el('a', '', name);
      a.href = `/reviewer/${encodeURIComponent(name)}`;
      a.onclick = ev => { ev.preventDefault(); openRun(name); };
      li.append(a);
    } else {
      li.append(el('span', 'tv-dim', name));
    }
    if (mark === 'added') li.append(el('span', 'tv-mark', ' added'));
    if (mark === 'removed') li.append(el('span', 'tv-mark', ' removed'));
    list.append(li);
  };
  const addedSet = new Set(added);
  for (const p of sessions) item(p, addedSet.has(p) ? 'added' : '');
  for (const p of removed) item(p, 'removed');
  box.append(list);
  return box;
}

// The record of the revision a model grew from: its own earlier revision, or its parent model's latest.
function parentRecord(m) {
  if (m.parent && m.parent !== m.path) return STATE.models.find(x => x.path === m.parent)?.training_history?.at(-1) || null;
  return m.training_history?.at(-2) || null;
}

function modelSortValue(m, key) {
  const last = m.training_history?.at(-1) || {};
  switch (key) {
    case 'name': return modelShortName(m.path).toLowerCase();
    case 'from': return m.parent && m.parent !== m.path ? modelShortName(m.parent).toLowerCase() : '';
    case 'runs': return m.sessions.length;
    case 'valid': return last.key_f1;
    case 'test': return last.test_key_f1;
    case 'aim': return last.aim_error_pct;
    default: return last.started_at ? Date.parse(last.started_at) / 1000 : m.mtime;
  }
}

function setModelSort(key) {
  MODEL_VIEW = 'flat';
  try { localStorage.setItem('player_bot_model_view', 'flat'); } catch (e) {}
  MODEL_SORT = MODEL_SORT.key === key ? { key, dir: -MODEL_SORT.dir }
    : { key, dir: ['name', 'from', 'aim'].includes(key) ? 1 : -1 };
  renderModels();
}

document.querySelectorAll('#modelHead th[data-sort]').forEach(th => {
  th.tabIndex = 0;
  th.onclick = () => setModelSort(th.dataset.sort);
  th.onkeydown = ev => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); setModelSort(th.dataset.sort); } };
});

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}

function fmtScore(v, digits = 2) {
  return Number.isFinite(v) ? v.toFixed(digits) : '—';
}

function fmtWhen(iso, mtime) {
  const d = iso ? new Date(iso) : mtime ? new Date(mtime * 1000) : null;
  if (!d || Number.isNaN(d.getTime())) return '—';
  return d.toLocaleString([], { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' });
}

// Run path -> names of the models whose latest revision trained on it.
function runUsage() {
  const used = new Map();
  for (const m of STATE?.models || []) {
    const sessions = m.training_history?.at(-1)?.sessions || m.sessions || [];
    for (const path of Array.isArray(sessions) ? sessions : []) {
      if (!used.has(path)) used.set(path, []);
      used.get(path).push(modelShortName(m.path));
    }
  }
  return used;
}

function renderModels() {
  const list = document.getElementById('modelList');
  const fromSel = document.getElementById('trainFrom');
  const prevFrom = fromSel.value;
  const hadModels = fromSel.options.length > 1;
  const visibleModels = STATE.models.filter(m => !ACTIVE_INTEGRATION || !m.action_schema || m.action_schema.id === ACTIVE_INTEGRATION);
  document.getElementById('modelCount').textContent = visibleModels.length;
  fromSel.innerHTML = '<option value="">Fresh network (viewport pixels)</option>';
  for (const m of visibleModels) {
    // Offer supported checkpoints as starting points.
    if (!m.action_schema) continue;
    const rev = m.revision || 1;
    fromSel.add(new Option(`New revision of ${m.name} (r${rev} → r${rev + 1}) · ${m.action_schema.id}`, m.path));
  }
  if (prevFrom && [...fromSel.options].some(o => o.value === prevFrom)) {
    fromSel.value = prevFrom;
  } else if (!hadModels) {
    const latest = visibleModels.find(m => Boolean(m.action_schema));
    if (latest) {
      fromSel.value = latest.path;
      document.getElementById('trainOut').value = modelShortName(latest.path);
      // A browser with no saved split starts from the preselected model's runs.
      if (ROLES_FROM_MODEL_PENDING) useModelRuns(latest.path, true);
    }
  }
  ROLES_FROM_MODEL_PENDING = false;
  if (!visibleModels.some(m => m.path === SEL_MODEL)) {
    SEL_MODEL = fromSel.value || visibleModels[0]?.path || null;
  }

  // Old-format models won't load; hide them unless asked.
  const oldCount = visibleModels.filter(m => !m.action_schema).length;
  const showOld = document.getElementById('modelShowOld').checked;
  document.getElementById('modelOldWrap').style.display = oldCount ? '' : 'none';
  document.getElementById('modelOldLabel').textContent = `Show ${oldCount} old-format`;

  const query = document.getElementById('modelSearch').value.trim().toLowerCase();
  const shown = visibleModels.filter(m => {
    const parent = m.parent && m.parent !== m.path ? modelShortName(m.parent) : '';
    if (!m.action_schema && !showOld) return false;
    return !query || `${m.name} ${parent}`.toLowerCase().includes(query);
  });
  // A search shows matches flat; the tree would hide their context anyway.
  const tree = MODEL_VIEW === 'tree' && !query;
  document.querySelectorAll('#modelViewSeg button').forEach(b => {
    const on = b.dataset.view === MODEL_VIEW;
    b.classList.toggle('active', on);
    b.setAttribute('aria-pressed', String(on));
  });
  const { key, dir } = MODEL_SORT;
  if (!tree) shown.sort((x, y) => {
    const a = modelSortValue(x, key), b = modelSortValue(y, key);
    const missA = a === undefined || a === null || Number.isNaN(a), missB = b === undefined || b === null || Number.isNaN(b);
    if (missA || missB) return missA - missB; // blanks last
    return (a < b ? -1 : a > b ? 1 : 0) * dir;
  });
  document.querySelectorAll('#modelHead th[data-sort]').forEach(th => {
    const on = !tree && th.dataset.sort === key;
    th.classList.toggle('sorted', on);
    th.setAttribute('aria-sort', on ? (dir > 0 ? 'ascending' : 'descending') : 'none');
    th.dataset.arrow = on ? (dir > 0 ? ' ▲' : ' ▼') : '';
  });

  // The best score in each column, among loadable models.
  const supported = shown.filter(m => m.action_schema);
  const singleSchema = supported.every(m => sameSchema(m.action_schema, supported[0].action_schema));
  const lasts = singleSchema ? supported.map(m => m.training_history?.at(-1) || {}) : [];
  const best = (field, pick) => {
    const vals = lasts.map(l => l[field]).filter(Number.isFinite);
    return vals.length > 1 ? pick(...vals) : null;
  };
  const bestValid = best('key_f1', Math.max), bestTest = best('test_key_f1', Math.max), bestAim = best('aim_error_pct', Math.min);

  list.replaceChildren();
  const rows = tree ? modelTree(shown) : shown.map(m => ({ m, depth: 0, kids: 0 }));
  for (const { m, depth, kids } of rows) {
    const parent = m.parent && m.parent !== m.path ? modelShortName(m.parent) : '';
    const usable = Boolean(m.action_schema);
    const last = m.training_history?.at(-1) || {};
    const tr = el('tr', 'tv-row' + (m.path === SEL_MODEL ? ' selected' : '') + (usable ? '' : ' unusable') + (tree && depth ? ' tv-child' : ''));
    tr.tabIndex = 0;
    tr.setAttribute('aria-selected', String(m.path === SEL_MODEL));
    tr.onclick = () => { SEL_MODEL = m.path; renderModels(); };
    tr.onkeydown = ev => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); tr.onclick(); } };
    const name = el('td', 'tv-tree-name');
    if (tree) {
      name.style.paddingLeft = `${8 + depth * 18}px`;
      if (kids) {
        const open = !MODEL_COLLAPSED.has(m.path);
        const fold = el('button', 'tv-fold', open ? '▾' : '▸');
        fold.setAttribute('aria-expanded', String(open));
        fold.title = `${open ? 'Hide' : 'Show'} the ${kids} model${kids > 1 ? 's' : ''} trained from ${modelShortName(m.path)}`;
        fold.onclick = ev => toggleModelGroup(m.path, ev);
        name.append(fold);
      } else {
        name.append(el('span', 'tv-fold-gap', depth ? '└' : ''));
      }
    }
    name.append(el('strong', '', modelShortName(m.path)), el('span', 'tv-dim', ` r${m.revision || 1}`));
    if (tree && kids && MODEL_COLLAPSED.has(m.path)) name.append(el('span', 'pill tv-kids', `+${kids}`));
    const arch = el('td');
    arch.append(el('span', 'pill ' + (usable ? 'mint' : 'orange'),
      usable ? `${m.width || 'medium'}${m.gru_dim ? ' · GRU' : ''}` : `old v${m.format} · won't load`));
    const scoreCell = (v, bestV, text) => {
      const td = el('td', 'a-num' + (bestV !== null && v === bestV ? ' tv-best' : ''), text);
      if (bestV !== null && v === bestV) td.title = 'Best in this column';
      return td;
    };
    const test = scoreCell(last.test_key_f1, bestTest, fmtScore(last.test_key_f1));
    const prevTest = parentRecord(m)?.test_key_f1;
    if (Number.isFinite(last.test_key_f1) && Number.isFinite(prevTest)) {
      const d = last.test_key_f1 - prevTest;
      const delta = el('span', 'tv-delta ' + (d > 0.005 ? 'up' : d < -0.005 ? 'down' : ''),
        ` ${d >= 0 ? '+' : '−'}${Math.abs(d).toFixed(2)}`);
      delta.title = `Test F1 change from ${parent || 'the previous revision'} (${prevTest.toFixed(2)})`;
      test.append(delta);
    }
    tr.append(
      name, arch,
      el('td', 'tv-dim', parent || '—'),
      el('td', 'a-num', m.sessions.length),
      el('td', 'tv-dim', fmtWhen(last.started_at, m.mtime)),
      scoreCell(last.key_f1, bestValid, fmtScore(last.key_f1)),
      test,
      scoreCell(last.aim_error_pct, bestAim, Number.isFinite(last.aim_error_pct) ? `${last.aim_error_pct.toFixed(1)}%` : '—'),
    );
    list.appendChild(tr);
  }
  if (!list.children.length) {
    const tr = el('tr');
    const td = el('td', 'tv-dim', query ? 'No models match.' : 'No models yet.');
    td.colSpan = 8;
    tr.append(td);
    list.append(tr);
  }
  renderModelDetail();
}

function renderModelDetail() {
  const box = document.getElementById('modelDetail');
  const m = STATE.models.find(x => x.path === SEL_MODEL);
  const scroll = box.scrollTop;
  box.replaceChildren();
  if (!m) { box.append(el('div', 'tv-dim', 'Select a model to see its details.')); return; }
  const usable = Boolean(m.action_schema);
  const last = m.training_history?.at(-1) || {};

  const head = el('div', 'tv-detail-head');
  head.append(el('div', 'a-title', `${modelShortName(m.path)} · r${m.revision || 1}`));
  box.append(head);
  if (usable) box.append(el('div', 'run-meta', `Integration: ${m.action_schema.id}`));

  // Lineage: the revisions it grew from, and the models built on it.
  const byPath = new Map(STATE.models.map(x => [x.path, x]));
  const chain = [];
  const seen = new Set([m.path]);
  for (let p = m.parent; p && !seen.has(p); p = byPath.get(p)?.parent) {
    seen.add(p);
    chain.push(modelShortName(p));
  }
  const children = STATE.models.filter(x => x.parent === m.path && x.path !== m.path).map(x => modelShortName(x.path));
  if (chain.length) box.append(el('div', 'run-meta', `From ${chain.join(' ← ')}`));
  if (children.length) box.append(el('div', 'run-meta', `Continued as ${children.join(', ')}`));

  if (usable) {
    const actions = el('div', 'tv-actions');
    const cont = el('button', 'primary', 'Train new revision');
    cont.title = 'Start the training form from this model and reuse its runs';
    cont.onclick = () => {
      document.getElementById('trainFrom').value = m.path;
      onTrainFromChange();
      document.getElementById('tvFormCard').scrollIntoView({ behavior: 'smooth', block: 'start' });
    };
    const runs = el('button', '', 'Use its runs');
    runs.title = 'Set Train / Valid / Test to the runs this model was trained with';
    runs.onclick = () => useModelRuns(m.path);
    actions.append(cont, runs);
    if (STATE.live_integrations?.includes(m.action_schema.id)) {
      const play = el('button', '', 'Play & Coach');
      play.onclick = () => {
        document.getElementById('playModel').value = m.path;
        setMainView('play');
      };
      actions.append(play);
    }
    box.append(actions);
  }

  if (last.started_at) {
    const stats = el('div', 'tv-stats');
    const stat = (label, value, title) => {
      const s = el('div', 'tv-stat');
      if (title) s.title = title;
      s.append(el('div', 'tv-stat-v', value), el('div', 'tv-stat-l', label));
      stats.append(s);
    };
    stat('Valid key F1', fmtScore(last.key_f1), 'Picked the epoch, so it runs high');
    stat('Test key F1', fmtScore(last.test_key_f1), 'Scored once with the saved weights');
    stat('Aim error', Number.isFinite(last.aim_error_pct) ? `${last.aim_error_pct.toFixed(1)}%` : '—');
    stat('Epochs', last.epochs_run ?? last.epochs ?? '—');
    box.append(stats);
  }

  const details = modelTrainingDetails(m);
  details.open = true;
  details.querySelector('summary').textContent = 'Training record';
  box.append(details);
  box.scrollTop = scroll;
}

function runBadges(r) {
  const badges = [];
  const pill = (cls, text, title) => {
    const p = el('span', 'pill' + (cls ? ' ' + cls : ''), text);
    if (title) p.title = title;
    badges.push(p);
  };
  pill('blue', r.action_schema.id, 'Integration');
  if (r.build) pill('', r.build, 'Recorded build');
  if (r.coached > 0) pill('mint', `${r.coached} coached`);
  if (r.bad > 0) pill('red', `${r.bad} bad`);
  if (r.skipped > 0) pill('', `${r.skipped} skip`);
  if (r.bookmarks) pill('', `${r.bookmarks} bookmarked`, (r.tags || []).join(', '));
  if ((r.holdout || []).length) {
    const existing = new Set((STATE?.models || []).map(m => modelShortName(m.path)));
    const p = el('span', 'pill purple', 'held out: ');
    p.title = 'Never trained on by these models';
    r.holdout.forEach((name, i) => {
      if (i) p.append(', ');
      if (existing.has(name)) p.append(name);
      else {
        const gone = el('span', 'tv-gone', `${name} (deleted)`);
        gone.title = 'No model with this name exists any more';
        p.append(gone);
      }
    });
    badges.push(p);
  }
  return badges;
}

function deleteRunButton(r) {
  const del = el('button', 'role-btn tv-icon danger-text', '×');
  del.title = 'Delete run';
  del.setAttribute('aria-label', `Delete ${r.name}`);
  del.onclick = ev => deleteRun(r.name, r.path, ev);
  return del;
}

// The sidebar list: a quick way to open runs in the Reviewer.
function sidebarRuns() {
  const tag = document.getElementById('tagFilter').value;
  const query = document.getElementById('runSearch').value.trim().toLowerCase();
  return (STATE?.runs || []).filter(r =>
    (!ACTIVE_INTEGRATION || r.action_schema.id === ACTIVE_INTEGRATION)
    && (!tag || r.tags.includes(tag))
    && (!query || r.name.toLowerCase().includes(query))
  );
}

// The Train view's table, after its filters and sort.
function shownRuns() {
  const query = document.getElementById('trainRunSearch').value.trim().toLowerCase();
  const tag = document.getElementById('trainRunTag').value;
  const role = document.getElementById('trainRunRole').value;
  const integration = ACTIVE_INTEGRATION;
  const source = document.getElementById('trainRunSource').value;
  const sort = document.getElementById('trainRunSort').value;
  const used = runUsage();
  const model = trainModelName();
  const runs = (STATE?.runs || []).filter(r => {
    if (query && !r.name.toLowerCase().includes(query)) return false;
    if (tag && !r.tags.includes(tag)) return false;
    if (integration && r.action_schema.id !== integration) return false;
    if (role === 'unused') { if (used.has(r.path)) return false; }
    else if (role === 'held') { if (!model || !(r.holdout || []).includes(model)) return false; }
    else if (role && (ROLES[r.path] || 'off') !== role) return false;
    if (source === 'coached' ? !r.coached : source && source !== r.source) return false;
    return true;
  });
  const by = {
    new: (a, b) => b.mtime - a.mtime,
    old: (a, b) => a.mtime - b.mtime,
    name: (a, b) => a.name.localeCompare(b.name),
    long: (a, b) => b.duration - a.duration,
    coached: (a, b) => b.coached - a.coached,
  }[sort];
  return by ? runs.sort(by) : runs;
}

function fillTagSelect(select, tags, allLabel) {
  const previous = select.value;
  select.replaceChildren(new Option(allLabel, ''));
  for (const tag of tags) select.add(new Option(tag, tag));
  if (tags.includes(previous)) select.value = previous;
}

function renderRuns() {
  renderIntegrationSwitch();
  const scoped = (STATE.runs || []).filter(r => !ACTIVE_INTEGRATION || r.action_schema.id === ACTIVE_INTEGRATION);
  const tags = [...new Set(scoped.flatMap(r => r.tags || []))].sort();
  fillTagSelect(document.getElementById('tagFilter'), tags, 'All runs');
  fillTagSelect(document.getElementById('trainRunTag'), tags, 'Any tag');
  document.getElementById('tagFilterRow').style.display = tags.length ? 'flex' : 'none';
  document.getElementById('trainRunTag').style.display = tags.length ? '' : 'none';
  renderSidebarRuns();
  renderTrainRuns();
  renderHoldouts();
}

function renderSidebarRuns() {
  const list = document.getElementById('runList');
  const runs = sidebarRuns();
  document.getElementById('runCount').textContent = runs.length;
  list.replaceChildren();
  for (const r of runs) {
    const role = ROLES[r.path] || 'off';
    const item = el('div', 'run-item' + (ACTIVE_RUN === r.name ? ' selected' : ''));
    item.tabIndex = 0;
    item.setAttribute('role', 'button');
    item.setAttribute('aria-label', `Open ${r.name} in the Reviewer`);
    if (ACTIVE_RUN === r.name) item.setAttribute('aria-current', 'true');
    item.onclick = () => openRun(r.name);
    item.onkeydown = ev => {
      if (ev.target === item && (ev.key === 'Enter' || ev.key === ' ')) { ev.preventDefault(); openRun(r.name); }
    };
    const img = el('img');
    img.src = r.thumb;
    img.loading = 'lazy';
    const body = el('div');
    body.style.minWidth = '0';
    const top = el('div', 'run-top');
    const name = el('span', 'run-name', r.name);
    name.title = r.name;
    const right = el('span', 'tv-inline');
    if (role !== 'off') {
      const tagEl = el('span', `role-btn ${role} tv-role-tag`, role[0].toUpperCase() + role.slice(1));
      tagEl.title = `Role in the next training job (change it in the Train tab)`;
      right.append(tagEl);
    }
    right.append(deleteRunButton(r));
    top.append(name, right);
    const meta = el('div', 'run-meta');
    meta.append(el('span', '', `${r.frames}f (${r.duration}s)`), el('span', '', `${r.idle_pct}% idle`), el('span', '', r.source));
    const badges = el('div', 'run-meta');
    badges.append(...runBadges(r));
    body.append(top, meta, badges);
    item.append(img, body);
    list.appendChild(item);
  }
}

function renderTrainRuns() {
  const body = document.getElementById('trainRunList');
  const runs = shownRuns();
  const used = runUsage();
  const model = trainModelName();
  document.getElementById('trainRunCount').textContent =
    runs.length === STATE.runs.length ? runs.length : `${runs.length} of ${STATE.runs.length}`;
  body.replaceChildren();
  for (const r of runs) {
    const role = ROLES[r.path] || 'off';
    const tr = el('tr', 'tv-row' + (ACTIVE_RUN === r.name ? ' selected' : ''));

    const thumb = el('td', 'tv-thumb');
    const img = el('img');
    img.src = r.thumb;
    img.loading = 'lazy';
    thumb.append(img);

    const nameCell = el('td', 'tv-name');
    const link = el('a', '', r.name);
    link.href = `/reviewer/${encodeURIComponent(r.name)}`;
    link.title = 'Open in the Reviewer';
    link.onclick = ev => { ev.preventDefault(); openRun(r.name); };
    nameCell.append(link);
    if (r.resolution) nameCell.append(el('div', 'tv-dim', r.resolution));

    const labels = el('td', 'tv-labels');
    labels.append(...runBadges(r));

    const models = used.get(r.path) || [];
    const usedCell = el('td', 'tv-dim tv-usedby',
      models.length ? models.slice(0, 2).join(', ') + (models.length > 2 ? ` +${models.length - 2}` : '') : '—');
    usedCell.title = models.length ? `Latest revisions trained on it: ${models.join(', ')}` : 'No model\'s latest revision trained on it';

    const roleCell = el('td');
    const group = el('span', 'role-group');
    for (const [value, label, title] of [
      ['train', 'Train'], ['valid', 'Valid', 'Picks the saved epoch'],
      ['test', 'Test', 'Scored once with the saved weights; never picks the epoch'], ['off', 'Off'],
    ]) {
      const b = el('button', 'role-btn' + (role === value && value !== 'off' ? ' ' + value : role === value ? ' off-on' : ''), label);
      if (title) b.title = title;
      b.setAttribute('aria-pressed', String(role === value));
      b.setAttribute('aria-label', `${label} role for ${r.name}`);
      b.onclick = ev => setRole(r.path, value, ev);
      group.append(b);
    }
    roleCell.append(group);

    const actions = el('td', 'tv-inline-cell');
    const heldHere = Boolean(model) && (r.holdout || []).includes(model);
    const hold = el('button', 'role-btn tv-hold' + (heldHere ? ' held' : ''), heldHere ? 'Held out' : 'Hold out');
    hold.setAttribute('aria-pressed', String(heldHere));
    hold.disabled = !model;
    hold.title = !model ? 'Hold out from a model: type its name in Model name first'
      : heldHere ? `Held out from ${model}: click to allow training on it` : `Hold out from ${model}: it will never be trained on for that model`;
    hold.onclick = ev => toggleHoldout(r.name, ev);
    actions.append(hold, deleteRunButton(r));

    tr.append(thumb, nameCell, el('td', 'a-num', `${r.duration}s`), el('td', 'tv-dim', r.source), labels, usedCell, roleCell, actions);
    body.appendChild(tr);
  }
  if (!runs.length) {
    const tr = el('tr');
    const td = el('td', 'tv-dim', 'No runs match these filters.');
    td.colSpan = 8;
    tr.append(td);
    body.append(tr);
  }
}

// --- Hold-outs: which runs each model must never train on ---

// Model names for the matrix: every model file, plus names that only survive in
// hold-out lists (their model was deleted or renamed).
function holdoutModels() {
  const live = STATE.models.map(m => modelShortName(m.path));
  const known = new Set(live);
  const gone = [...new Set(STATE.runs.flatMap(r => r.holdout || []))].filter(n => !known.has(n)).sort();
  return { live, gone };
}

function renderHoldouts() {
  const card = document.getElementById('holdoutCard');
  if (!card || !STATE) return;
  const { live, gone } = holdoutModels();
  const heldCount = STATE.runs.reduce((n, r) => n + (r.holdout || []).length, 0);
  document.getElementById('holdoutSummary').textContent =
    `${heldCount} hold-out${heldCount === 1 ? '' : 's'} across ${STATE.runs.filter(r => (r.holdout || []).length).length} runs`
    + (gone.length ? ` · ${gone.length} for models that no longer exist` : '');
  const clear = document.getElementById('holdoutClear');
  clear.hidden = !gone.length;
  clear.textContent = `Clear ${gone.length} deleted model${gone.length === 1 ? '' : 's'} from hold-outs`;
  if (!card.open) return; // build the grid only when someone looks at it

  const byName = new Map(STATE.models.map(m => [modelShortName(m.path), m]));
  const use = name => {
    const last = byName.get(name)?.training_history?.at(-1) || {};
    const sessions = last.sessions || byName.get(name)?.sessions || [];
    return {
      train: new Set(Array.isArray(sessions) ? sessions : []),
      valid: new Set(last.validation_runs || []),
      test: new Set(last.test_runs || []),
    };
  };
  const cols = [...live.map(n => ({ name: n, gone: false, use: use(n) })), ...gone.map(n => ({ name: n, gone: true, use: null }))];
  const current = trainModelName();

  const head = document.getElementById('holdoutHead');
  const hr = el('tr');
  hr.append(el('th', 'ho-corner', 'Run'));
  for (const c of cols) {
    const th = el('th', 'ho-col' + (c.gone ? ' gone' : '') + (c.name === current ? ' current' : ''));
    th.append(el('span', '', c.name + (c.gone ? ' (deleted)' : '')));
    th.title = c.gone ? `${c.name}: no model file has this name any more`
      : c.name === current ? `${c.name}: the model the training form would write` : c.name;
    hr.append(th);
  }
  head.replaceChildren(hr);

  const body = document.getElementById('holdoutBody');
  body.replaceChildren();
  const runs = shownRuns();
  for (const r of runs) {
    const tr = el('tr');
    const nameCell = el('th', 'ho-run');
    nameCell.scope = 'row';
    const link = el('a', '', r.name);
    link.href = `/reviewer/${encodeURIComponent(r.name)}`;
    link.onclick = ev => { ev.preventDefault(); openRun(r.name); };
    nameCell.append(link);
    tr.append(nameCell);
    for (const c of cols) {
      const held = (r.holdout || []).includes(c.name);
      const td = el('td', 'ho-cell' + (c.name === current ? ' current' : ''));
      let mark = '', kind = '', what = 'not used';
      if (held) { mark = '●'; kind = 'held'; what = 'held out: never trained on'; }
      else if (c.use?.train.has(r.path)) { mark = '✓'; kind = 'trained'; what = 'its latest revision trained on it'; }
      else if (c.use?.valid.has(r.path)) { mark = 'V'; kind = 'valid'; what = 'validation run for its latest revision'; }
      else if (c.use?.test.has(r.path)) { mark = 'T'; kind = 'test'; what = 'test run for its latest revision'; }
      // A deleted model's column can only be cleared, never newly held.
      if (c.gone && !held) { td.append(el('span', 'ho-mark', '')); tr.append(td); continue; }
      const b = el('button', 'ho-mark ' + kind, mark);
      b.setAttribute('aria-pressed', String(held));
      b.setAttribute('aria-label', `${r.name} · ${c.name}: ${what}`);
      b.title = `${r.name} · ${c.name}: ${what}. Click to ${held ? 'allow training on it again' : 'hold it out'}`
        + (!held && kind === 'trained' ? ' (it already trained on it; this applies to later revisions)' : '') + '.';
      b.onclick = () => flipHoldout(r, c.name, !held, b);
      td.append(b);
      tr.append(td);
    }
    body.appendChild(tr);
  }
  if (!runs.length) {
    const tr = el('tr');
    const td = el('td', 'tv-dim', 'No runs match the Runs filters.');
    td.colSpan = cols.length + 1;
    tr.append(td);
    body.append(tr);
  }
}

async function flipHoldout(run, model, held, button) {
  button.disabled = true;
  try {
    await setHoldout(run, model, held);
    rolesChanged();
  } catch (e) {
    toast(e.message, true);
    button.disabled = false;
  }
}

async function clearDeletedHoldouts() {
  const { gone } = holdoutModels();
  if (!gone.length) return;
  const pairs = STATE.runs.flatMap(r => (r.holdout || []).filter(n => gone.includes(n)).map(n => [r, n]));
  if (!confirm(`Remove ${pairs.length} hold-out entr${pairs.length === 1 ? 'y' : 'ies'} for ${gone.join(', ')}? No model file has ${gone.length === 1 ? 'that name' : 'those names'}.`)) return;
  let failed = 0;
  for (const [run, name] of pairs) {
    try { await setHoldout(run, name, false); } catch (e) { failed++; }
  }
  rolesChanged();
  toast(failed ? `Cleared ${pairs.length - failed}; ${failed} failed.` : `Cleared ${pairs.length} hold-out entries.`, Boolean(failed));
}
