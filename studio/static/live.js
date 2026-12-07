// --- Live job view: the main surface while something runs ---
let LIVE = null;          // parsed output of CURRENT_JOB
let HOVER_EP = null;      // epoch under the pointer on any live chart or table row
let COMPARE_ID = 'auto';  // 'auto' | 'none' | job id
let COMPARE_SIG = '';
let LIVE_RAF = 0;
let ANY_JOB_RUNNING = false;
// The header follows the running job (else the latest), whatever Live is showing.
let HEADER_JOB = null;
let HDR = null;           // parsed output of HEADER_JOB when Live shows another job
let HDR_EVENTS = null;
let HDR_ID = null;
let LAST_JOBS = [];

const PROGRESS_LINE_RE = /^\s*Epoch\s+(\d+)\s+\.\.\.\s+(\d+)\/(\d+)\s+\((\d+)%\)\s*$/;
const EPOCH_HEAD_RE = /^(Before learning|Epoch\s+(\d+))\s*\|/;
const STEPS_HEADER_RE = /(\d+)\s+steps per epoch,\s+(\d+)\s+in all/;
const SUMMARY_LINE_RE = /^(Saved epoch\b|Test\s*\(|Saved\s+)/;
const MUTED_LINE_RE = /^(Training on |The valid score picked)/;
const ERROR_LINE_RE = /(Traceback|\bError\b|error:|Exception)/;
// What to show for a failed job: the first line naming a cause (often before any
// traceback), else the final exception line.
const CAUSE_LINE_RE = /^(fatal|error)\b|\berror:|timed out|Connection (refused|reset)|Permission denied|No such file|unrecognized arguments|out of memory|\[Errno \d+\]/i;
const EXCEPTION_LINE_RE = /^[A-Za-z_][\w.]*(Error|Exception|Interrupt)\b/;

function newLive() {
  return {
    header: null, schema: null, base: null, epochs: [], progress: null, totalEpochs: null,
    savedEpoch: null, savedLine: null, saved: null, testLine: null, test: null, lineCount: 0,
    cause: null, exception: null,
  };
}
LIVE = newLive();
HDR = newLive();

function jobStatus(job) {
  if (!job) return 'idle';
  if (job.exit_code === null) return job.stopping ? 'stopping' : 'running';
  return job.stopping ? 'stopped' : job.exit_code === 0 ? 'done' : 'failed';
}

function parseCommand(command) {
  const toks = String(command || '').trim().split(/\s+/).filter(Boolean);
  const out = { kind: toks[0] || '', positional: [], flags: {} };
  let key = null;
  for (const t of toks.slice(1)) {
    if (t.startsWith('--')) {
      const eq = t.indexOf('=');
      if (eq > 0) { out.flags[t.slice(2, eq)] = [t.slice(eq + 1)]; key = null; }
      else { key = t.slice(2); out.flags[key] = []; }
    } else if (key) out.flags[key].push(t);
    else out.positional.push(t);
  }
  return out;
}
const flag = (cmd, name) => cmd.flags[name]?.[0];
const shortRun = p => String(p).replace(/^runs\//, '').split('/').slice(-2).join('/');
const baseName = p => String(p).split('/').pop().replace(/\.pt$/, '');

function jobName(job, cmd = parseCommand(job?.command)) {
  const out = flag(cmd, 'out');
  if (!job) return 'Nothing running';
  if (job.kind === 'lesson') return baseName(out || 'first-lesson');
  if (out) return baseName(out);
  return job.kind;
}

// Jobs record their start time; older ones only have it in a timestamped --out run name.
function jobDate(job) {
  if (job?.created_at) return new Date(job.created_at * 1000);
  if (job?.kind === 'train') return null;  // its command names training runs, not itself
  const m = String(flag(parseCommand(job?.command), 'out') || '').match(/(20\d\d)(\d\d)(\d\d)-(\d\d)(\d\d)(\d\d)/);
  return m ? new Date(+m[1], +m[2] - 1, +m[3], +m[4], +m[5], +m[6]) : null;
}

// "Dec 3 09:10": compact enough for a dropdown label or a table cell.
function fmtShortDate(d) {
  if (!d || Number.isNaN(d.getTime())) return '';
  const pad = n => String(n).padStart(2, '0');
  return `${d.toLocaleString([], { month: 'short' })} ${d.getDate()} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

function jobLabel(job) {
  const when = fmtShortDate(jobDate(job));
  return [`#${job.id}`, job.kind, jobName(job), when, jobStatus(job)].filter(Boolean).join(' · ');
}

function parseEpochLine(line) {
  const head = line.match(EPOCH_HEAD_RE);
  if (!head) return null;
  const e = { epoch: head[2] ? Number(head[2]) : 0, f1: null, move: null, aim: null, pick: null,
              secs: null, best: line.includes('★'), tags: [],
              trainLoss: null, validLoss: null, trainParts: null, validParts: null };
  for (const raw of line.split(' | ').slice(1)) {
    const p = raw.trim();
    let m;
    if ((m = p.match(/^key F1\s+([0-9.]+)(?:\s*\(move\s+([0-9.]+)\))?/))) {
      e.f1 = +m[1];
      if (m[2] != null) e.move = +m[2];
    } else if ((m = p.match(/^mean aim error\s+([0-9.]+)%/))) e.aim = +m[1];
    else if ((m = p.match(/^\[(.+)\]\s+(\d+) frames,(?: movement match\s+([0-9.]+)%,)? aim error\s+([0-9.]+)%/))) {
      e.tags.push({ tag: m[1], frames: +m[2], move: m[3] == null ? null : +m[3], aim: +m[4] });
    } else if ((m = p.match(/^\[(.+)\]\s+0 eligible/))) e.tags.push({ tag: m[1], frames: 0, move: null, aim: null });
    else if ((m = p.match(/^\[(.+)\]\s+(\S+) in (\d+)\/(\d+) events, outside ([0-9.]+)% \(you ([0-9.]+)%\)/))) {
      // Event-level key score; belongs to the tag's row printed just before it.
      const row = e.tags.find(t => t.tag === m[1]);
      if (row) (row.keys ||= []).push({ key: m[2], hit: +m[3], of: +m[4], outside: +m[5], yours: +m[6] });
    }
    else if ((m = p.match(/^pick\s+(-?[0-9.]+)/))) e.pick = +m[1];
    else if (p.startsWith('loss ')) Object.assign(e, parseLossPart(p.slice(5)));
  }
  const d = line.match(/\(([0-9.]+)s\)\s*$/);
  if (d) e.secs = +d[1];
  return e.f1 == null || e.aim == null ? null : e;
}

// "train 1.23 (keys 0.5 move 0.3 aim 0.43) valid 1.4 (keys …)": the epoch's mean
// training loss and its valid loss, with their terms (logged since losses were added).
const LOSS_NUM = '-?[0-9.]+(?:e[-+]?\\d+)?';
function parseLossPart(text) {
  const out = {};
  for (const m of text.matchAll(new RegExp(`\\b(train|valid)\\s+(${LOSS_NUM})(?:\\s*\\(([^)]*)\\))?`, 'g'))) {
    const parts = {};
    for (const [, name, v] of (m[3] || '').matchAll(new RegExp(`([A-Za-z_]+)\\s+(${LOSS_NUM})`, 'g'))) parts[name] = +v;
    out[m[1] + 'Loss'] = +m[2];
    out[m[1] + 'Parts'] = parts;
  }
  return out;
}

function parseScores(text) {
  if (!text) return null;
  const R = '(?:\\s*\\[([0-9.]+)-([0-9.]+)\\])?';
  const grab = re => {
    const m = text.match(re);
    return m ? { v: +m[1], lo: m[2] != null ? +m[2] : null, hi: m[3] != null ? +m[3] : null } : null;
  };
  return {
    f1: grab(new RegExp('key F1\\s+([0-9.]+)' + R)),
    move: grab(new RegExp('\\(move\\s+([0-9.]+)' + R)),
    aim: grab(new RegExp('mean aim error\\s+([0-9.]+)%' + R)),
    frames: Number(text.match(/(\d+) frames\)/)?.[1]) || null,
  };
}

// Folds one output line into a job tracker (see newLive). Returns the log row's
// class, or null for progress ticks, which only update the bar.
function trackEpoch(T, ep) {
  if (ep.epoch === 0) T.base = ep;
  else { T.epochs.push(ep); T.progress = null; }
  return ep.best ? 'best' : 'epoch';
}

function trackTrainingEvent(T, line, event) {
  if (event.kind === 'progress') {
    const { epoch, step, total, pct } = event;
    T.progress = { epoch, step, total, pct };
    return null;
  }
  T.lineCount++;
  if (event.kind === 'plan') {
    T.header = line;
    T.schema = event.action_schema;
    T.totalEpochs = event.epochs;
    return 'muted';
  }
  if (event.kind === 'epoch' && event.metrics) {
    const { train_loss, valid_loss, train_loss_parts, valid_loss_parts, ...point } = event.metrics;
    return trackEpoch(T, { ...point, trainLoss: train_loss, validLoss: valid_loss,
                           trainParts: train_loss_parts, validParts: valid_loss_parts });
  }
  if (event.kind === 'saved') {
    T.savedLine = line;
    T.savedEpoch = event.epoch || null;
    T.saved = event.scores;
  } else if (event.kind === 'test') {
    T.testLine = line;
    T.test = event.scores;
  }
  return 'summary';
}

function trackLine(T, line, event) {
  if (event) return trackTrainingEvent(T, line, event);
  const pm = line.match(PROGRESS_LINE_RE);
  if (pm) {
    T.progress = { epoch: +pm[1], step: +pm[2], total: +pm[3], pct: +pm[4] };
    return null;
  }
  T.lineCount++;
  const ep = parseEpochLine(line);
  if (ep) return trackEpoch(T, ep);
  if (line.startsWith('Training on ')) T.header = line;
  const hm = line.match(STEPS_HEADER_RE);
  if (hm && +hm[1] > 0) T.totalEpochs = Math.round(+hm[2] / +hm[1]);
  if (line.startsWith('Saved epoch ')) {
    T.savedLine = line;
    T.savedEpoch = Number(line.match(/^Saved epoch (\d+)/)?.[1]) || null;
    T.saved = parseScores(line.split(' on valid | ')[1] || line);
  }
  if (line.startsWith('Test (')) { T.testLine = line; T.test = parseScores(line); }
  if (SUMMARY_LINE_RE.test(line)) return 'summary';
  if (MUTED_LINE_RE.test(line)) return 'muted';
  const top = !/^\s/.test(line) && !line.startsWith('Traceback');
  if (top && EXCEPTION_LINE_RE.test(line)) T.exception = line;
  else if (top && !T.cause && CAUSE_LINE_RE.test(line)) { T.cause = line; return 'error'; }
  return ERROR_LINE_RE.test(line) ? 'error' : '';
}

function ingestLines(lines, events = {}) {
  const log = document.getElementById('lvLog');
  const atBottom = log.scrollHeight - log.scrollTop <= log.clientHeight + 4;
  const frag = document.createDocumentFragment();
  for (const [index, line] of lines.entries()) {
    const cls = trackLine(LIVE, line, events[index]);
    if (cls === null) continue;
    const row = document.createElement('div');
    row.className = 'log-line' + (cls ? ' ' + cls : '');
    row.textContent = line;
    frag.append(row);
  }
  log.append(frag);
  if (atBottom) log.scrollTop = log.scrollHeight;
  scheduleLiveRender();
}

function scheduleLiveRender() {
  if (LIVE_RAF) return;
  LIVE_RAF = requestAnimationFrame(() => { LIVE_RAF = 0; renderLive(); });
}

function fmtDur(s) {
  if (!Number.isFinite(s) || s < 0) return '—';
  s = Math.round(s);
  if (s < 60) return `${s}s`;
  if (s < 3600) return `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, '0')}s`;
  return `${Math.floor(s / 3600)}h ${String(Math.floor((s % 3600) / 60)).padStart(2, '0')}m`;
}

// Everything the hero, the header strip and the tiles agree on, for one job
// and its parsed output (LIVE for the job Live shows).
function liveSummary(job = CURRENT_JOB, T = LIVE) {
  const cmd = parseCommand(job?.command);
  const st = jobStatus(job);
  const out = flag(cmd, 'out');
  const lesson = job?.kind === 'lesson' ? out || 'runs/first-lesson' : null;
  const eps = T.epochs;
  const last = eps[eps.length - 1] || null;
  const done = last?.epoch || 0;
  const target = Number(flag(cmd, 'epochs')) || T.totalEpochs || done;
  const running = st === 'running' || st === 'stopping';
  const prog = running && T.progress && T.progress.epoch === done + 1 ? T.progress : null;
  const frac = prog ? prog.step / Math.max(1, prog.total) : 0;
  const secs = eps.map(e => e.secs).filter(Number.isFinite);
  // Epoch 1 carries initialization, so leave it out of the pace once there's more.
  const pace = secs.length > 2 ? secs.slice(1).slice(-4) : secs.slice(-4);
  const avg = pace.length ? pace.reduce((a, b) => a + b, 0) / pace.length : null;
  const remaining = avg != null && target ? Math.max(0, target - done - frac) * avg : null;
  const trained = secs.reduce((a, b) => a + b, 0);
  const leaderEp = T.savedEpoch ?? [...eps].reverse().find(e => e.best)?.epoch ?? null;
  const leader = eps.find(e => e.epoch === leaderEp) || null;
  const name = jobName(job, cmd);
  return { job, cmd, st, out: lesson ? lesson + '/practice.pt' : out, lesson, eps, last, done, target, running, prog, frac, avg, remaining, trained, leader, name };
}

function renderJob(job) {
  const live = job && job.exit_code === null;
  const lvStop = document.getElementById('lvStop');
  lvStop.style.display = live ? 'inline-block' : 'none';
  lvStop.disabled = Boolean(job?.stopping);
  lvStop.textContent = job?.stopping ? 'Stopping…' : 'Stop job';
  const lvFinish = document.getElementById('lvFinish');
  lvFinish.style.display = live && job.kind === 'train' && !job.stopping ? 'inline-block' : 'none';
  if (!live || job.id !== FINISHING_ID) { lvFinish.disabled = false; lvFinish.textContent = 'Finish & save'; }
  document.getElementById('liveDot').classList.toggle('on', ANY_JOB_RUNNING);
  scheduleLiveRender();
}

// Output for the header job: Live's own when it shows that job, else a second
// stream, opened only while that job runs (a finished one needs just its status).
function headerTracker() {
  return HEADER_JOB && HEADER_JOB.id === CURRENT_JOB?.id ? LIVE : HDR;
}

function syncHeaderStream() {
  const want = HEADER_JOB && HEADER_JOB.exit_code === null && HEADER_JOB.id !== CURRENT_JOB?.id ? HEADER_JOB.id : null;
  if (want === HDR_ID) return;
  HDR_EVENTS?.close();
  HDR_EVENTS = null;
  HDR_ID = want;
  HDR = newLive();
  if (!want) return;
  const es = new EventSource(`/api/events?job=${want}`);
  HDR_EVENTS = es;
  // A reconnect replays the output from the start.
  es.addEventListener('open', () => { HDR = newLive(); });
  es.addEventListener('output', ev => {
    const { id, lines, training_events: events = {} } = JSON.parse(ev.data);
    if (id !== HDR_ID) return;
    for (const [index, line] of lines.entries()) trackLine(HDR, line, events[index]);
    renderJobStrip();
  });
}

function openHeaderJob() {
  if (!HEADER_JOB) return;
  if (HEADER_JOB.id !== CURRENT_JOB?.id) {
    selectLiveJob(HEADER_JOB.id === LAST_JOBS[0]?.id ? null : HEADER_JOB.id);
    connectEvents();
  }
  setMainView('live');
}

function renderJobStrip() {
  const strip = document.getElementById('jobStrip');
  const pill = document.getElementById('jobPill');
  const stopBtn = document.getElementById('stopBtn');
  const job = HEADER_JOB;
  const st = jobStatus(job);
  const labels = { running: 'Running', stopping: 'Stopping', stopped: 'Stopped', done: 'Done', failed: 'Failed' };
  pill.textContent = job ? `${labels[st]}${st === 'failed' ? ` (${job.exit_code})` : ''}` : 'Idle';
  pill.className = 'pill ' + ({ running: 'mint', stopping: 'orange', done: 'blue', failed: 'red' }[st] || '');
  pill.title = job ? `#${job.id} · ${job.command}` : '';
  stopBtn.style.display = job && job.exit_code === null ? 'inline-block' : 'none';
  stopBtn.disabled = Boolean(job?.stopping);
  stopBtn.title = job ? `Stop job #${job.id}` : '';
  if (!job) { strip.style.display = 'none'; return; }
  const S = liveSummary(job, headerTracker());
  const shown = MAIN_VIEW === 'live' && job.id === CURRENT_JOB?.id;
  strip.style.display = 'flex';
  document.getElementById('jsOpen').style.display = shown ? 'none' : '';
  strip.title = shown ? `Job #${job.id}` : `Open job #${job.id} in Live`;
  let text = `${S.running ? '● ' : ''}${job.kind} · ${S.name}`;
  // Progress only when its output was read (a finished job elsewhere isn't streamed).
  const read = headerTracker().lineCount > 0;
  if (read && S.target) text += ` · ep ${S.done}/${S.target}`;
  if (S.running && S.remaining != null) text += ` · ~${fmtDur(S.remaining)} left`;
  if (!S.running) text += ` · ${st}`;
  document.getElementById('jsLabel').textContent = text;
  const pct = read && S.target ? S.done / S.target : (S.running ? 0 : 1);
  document.getElementById('jsFill').style.width = `${pct * 100}%`;
  const cur = document.getElementById('jsFillCur');
  cur.style.left = `${pct * 100}%`;
  cur.style.width = S.target ? `${(S.frac / S.target) * 100}%` : '0%';
}

function compareCandidates() {
  const jobs = ANALYTICS?.jobs || [];
  const schema = LIVE.schema || jobs.find(j => j.id === CURRENT_JOB?.id)?.action_schema || STATE?.default_schema;
  return jobs.filter(j => j.id !== CURRENT_JOB?.id && sameSchema(j.action_schema, schema)
    && (j.points || []).some(p => p.epoch > 0));
}

function compareJob(S) {
  if (COMPARE_ID === 'none') return null;
  const jobs = compareCandidates();
  if (COMPARE_ID !== 'auto') return jobs.find(j => String(j.id) === COMPARE_ID) || null;
  const earlier = jobs.filter(j => !j.running && j.id < (S.job?.id ?? Infinity));
  return earlier.find(j => j.out && j.out === S.out) || earlier[0] || null;
}

function renderCompareSelect(S, ghost) {
  const sel = document.getElementById('lvCompare');
  const jobs = compareCandidates();
  const sig = JSON.stringify([COMPARE_ID, ghost?.id, jobs.map(j => j.id)]);
  if (sig === COMPARE_SIG) return;
  COMPARE_SIG = sig;
  sel.replaceChildren(
    new Option(ghost && COMPARE_ID === 'auto' ? `Auto (#${ghost.id} ${ghost.label})` : 'Auto: previous run', 'auto'),
    new Option('Nothing', 'none'),
    ...jobs.slice(0, 15).map(j => new Option(`#${j.id} ${j.label}`, String(j.id))),
  );
  sel.value = COMPARE_ID;
}

function renderLive() {
  renderJobStrip();
  if (MAIN_VIEW !== 'live') return;
  const S = liveSummary();
  const { job, cmd, st } = S;
  const isTrain = job?.kind === 'train';
  const isTrainingJob = isTrain || job?.kind === 'lesson';

  // Hero
  const eyebrow = document.getElementById('lvEyebrow');
  const verbs = { train: 'Training', lesson: 'Synthetic lesson', replay: 'Replay export' };
  const stText = { running: 'live', stopping: 'stopping…', stopped: 'stopped', done: 'finished',
                   failed: `failed (exit ${job?.exit_code})`, idle: '' }[st];
  eyebrow.className = 'lv-eyebrow ' + (S.running ? 'run' : st === 'done' ? 'done' : st === 'failed' ? 'fail' : '');
  eyebrow.innerHTML = job
    ? `${S.running ? '<span class="live-dot on"></span>' : ''}${escHtml(verbs[job.kind] || job.kind)} · ${escHtml(stText)} · job #${job.id}`
    : 'No job selected';
  document.getElementById('lvTitle').textContent = job ? S.name : 'Nothing running';
  let sub = 'Start a training job to follow its progress here.';
  if (isTrain) {
    const parts = [`${cmd.positional.length} train run${cmd.positional.length === 1 ? '' : 's'}`];
    if (cmd.flags.valid?.length) parts.push(`valid ${cmd.flags.valid.map(shortRun).join(', ')}`);
    if (cmd.flags.test?.length) parts.push(`test ${cmd.flags.test.map(shortRun).join(', ')}`);
    parts.push(flag(cmd, 'from-model') ? `continues ${modelShortName(flag(cmd, 'from-model'))}` : 'fresh network');
    sub = parts.join(' · ');
  } else if (job) sub = job.command;
  const subEl = document.getElementById('lvSub');
  // A failed job leads with why it failed; the full log is still below.
  const why = st === 'failed' ? (LIVE.cause || LIVE.exception) : null;
  if (why) {
    const other = LIVE.cause && LIVE.exception ? LIVE.exception : '';
    subEl.innerHTML = `<span class="ia-sub-err" title="${escHtml(other)}">${escHtml(why.length > 220 ? why.slice(0, 217) + '…' : why)}</span>` +
      `<span class="ia-sub-rest">${escHtml(sub)}</span>`;
  } else subEl.textContent = sub;

  const prog = document.getElementById('lvProgress');
  if (isTrainingJob && S.target) {
    prog.style.display = 'block';
    document.getElementById('lvFillDone').style.width = `${(S.done / S.target) * 100}%`;
    const cur = document.getElementById('lvFillCur');
    cur.style.left = `${(S.done / S.target) * 100}%`;
    cur.style.width = `${(S.frac / S.target) * 100}%`;
    let left, right;
    if (S.running) {
      if (!LIVE.header) left = 'Loading frames…';
      else if (!LIVE.base) left = 'Scoring the untrained network on the valid run…';
      else {
        left = `<strong>Epoch ${Math.min(S.done + 1, S.target)}</strong> of ${S.target}`;
        left += S.prog ? ` · step ${S.prog.step}/${S.prog.total} (${S.prog.pct}%)` : S.done ? ' · training…' : '';
      }
      right = S.remaining != null
        ? `<strong>~${fmtDur(S.remaining)}</strong> left · ${fmtDur(S.trained)} so far`
        : (S.done ? '' : 'estimating time after the first epoch');
    } else {
      left = `<strong>${S.done}</strong> of ${S.target} epochs${S.done < S.target && st !== 'done' ? ` (${st})` : ''}`;
      right = `${fmtDur(S.trained)} of training${LIVE.savedEpoch ? ` · saved epoch ${LIVE.savedEpoch}` : ''}`;
    }
    document.getElementById('lvProgLeft').innerHTML = left;
    document.getElementById('lvProgRight').innerHTML = right;
  } else prog.style.display = 'none';

  const hasScores = isTrainingJob && (LIVE.base || S.eps.length);
  const ghost = hasScores ? compareJob(S) : null;
  document.getElementById('lvCompareField').style.display = hasScores ? 'flex' : 'none';
  if (hasScores) renderCompareSelect(S, ghost);

  const trainOnly = document.getElementById('lvTrainOnly');
  trainOnly.style.display = hasScores ? 'flex' : 'none';
  const logCard = document.getElementById('lvLogCard');
  document.getElementById('lvLogCount').textContent = `${LIVE.lineCount} line${LIVE.lineCount === 1 ? '' : 's'}`;
  // Keep the raw log open for jobs without charts; once scores exist, fold it away
  // (only on the first transition, so a manual toggle sticks).
  if (logCard.dataset.mode !== String(Boolean(hasScores))) {
    logCard.dataset.mode = String(Boolean(hasScores));
    logCard.open = !hasScores;
  }
  if (!hasScores) return;

  renderTiles(S);
  renderLiveCharts(S, ghost);
  renderEpochTable(S);
  renderLiveTags(S);
  renderSetup(S);
  renderResults(S);
}

new ResizeObserver(() => { if (MAIN_VIEW === 'live') scheduleLiveRender(); })
  .observe(document.getElementById('liveView'));

let LAST_CATALOG_SIG = '';

function applyCatalog(data) {
  STATE = { ...(STATE || {}), ...data };
  initRoles(data.runs);
  const sig = JSON.stringify({ r: data.runs, m: data.models, l: data.live_integrations });
  const trainOut = document.getElementById('trainOut');
  const fromVal = document.getElementById('trainFrom').value;
  if (!trainOut.value) {
    trainOut.value = modelShortName(fromVal || data.next_model);
  }
  if (sig !== LAST_CATALOG_SIG) {
    LAST_CATALOG_SIG = sig;
    renderModels();
    renderLiveControls();
    renderRuns();
    if (RUN_DATA) renderBookmarks();
    renderTrainNote();
    showTrainDefaults();
    if (!tagChoices.hidden) showTagChoices();
  }
}

function clearJobOutput() {
  LIVE = newLive();
  HOVER_EP = null;
  document.getElementById('lvLog').replaceChildren();
  scheduleLiveRender();
}

let LATEST_JOB_SEEN = null;
let JOBS_LOADED = false;

// The job list only carries the last 20 jobs; an older train job (opened from
// the Analytics registry or a /live?job= link) comes from the analytics payload.
function jobFromAnalytics(id) {
  const a = (ANALYTICS?.jobs || []).find(j => j.id === id);
  return a ? { id: a.id, kind: a.kind, command: a.command, exit_code: a.exit_code,
               stopping: a.stopping, created_at: a.created_at } : null;
}

function resolveJob(jobs, selectedId) {
  if (!selectedId) return jobs[0] || null;
  const id = Number(selectedId);
  return jobs.find(j => j.id === id) || jobFromAnalytics(id);
}

// Point the Job dropdown at a job, adding an option for one older than the list.
function selectLiveJob(id) {
  const select = document.getElementById('jobSelect');
  const value = id ? String(id) : '';
  if (value && ![...select.options].some(o => o.value === value)) {
    const known = resolveJob(LAST_JOBS, value);
    select.add(new Option(known ? jobLabel(known) : `#${value}`, value));
  }
  select.value = value;
}

function openJobInLive(id) {
  selectLiveJob(id);
  connectEvents();
  setMainView('live');
}

// Analytics arrived after the job list: adopt an older selected job now.
function adoptSelectedJob() {
  const selectedId = document.getElementById('jobSelect').value;
  if (!selectedId || CURRENT_JOB?.id === Number(selectedId)) return;
  const job = jobFromAnalytics(Number(selectedId));
  if (!job) return;
  CURRENT_JOB = job;
  const opt = [...document.getElementById('jobSelect').options].find(o => o.value === selectedId);
  if (opt) opt.textContent = jobLabel(job);
  syncHeaderStream();
  renderJob(job);
}

function applyJobs(jobs, selectedId) {
  const select = document.getElementById('jobSelect');
  const prevRunning = new Set(LAST_JOBS.filter(j => j.exit_code === null).map(j => j.id));
  LAST_JOBS = jobs;
  select.replaceChildren(new Option('Latest job', ''));
  for (const job of jobs) select.add(new Option(jobLabel(job), job.id));
  selectLiveJob(selectedId);
  const job = resolveJob(jobs, selectedId);
  if (job?.id !== CURRENT_JOB?.id) clearJobOutput();
  CURRENT_JOB = job;
  // Any job that just ended (not only the one Live shows) refreshes what it touched.
  const finished = jobs.find(j => prevRunning.has(j.id) && j.exit_code !== null);
  ANY_JOB_RUNNING = jobs.some(j => j.exit_code === null);
  HEADER_JOB = jobs.find(j => j.exit_code === null) || jobs[0] || null;
  syncHeaderStream();
  // Bring the live view forward when a job is running at load, or a new one
  // starts (from the Studio or the CLI), unless you're busy in the Reviewer.
  // A page loaded at a specific URL stays where it was asked to be.
  const latest = jobs[0];
  const explicitRoute = !JOBS_LOADED && LOADED_AT_ROUTE;
  if (latest && latest.exit_code === null && latest.id !== LATEST_JOB_SEEN && MAIN_VIEW !== 'reviewer' && !explicitRoute) {
    setMainView('live');
  }
  JOBS_LOADED = true;
  LATEST_JOB_SEEN = latest?.id ?? null;
  renderJob(job);
  if (finished) {
    const trainOut = document.getElementById('trainOut');
    const fromVal = document.getElementById('trainFrom').value;
    if (!fromVal && STATE.next_model) trainOut.value = modelShortName(STATE.next_model);
    toast(finished.stopping ? `${finished.kind} stopped` :
      finished.exit_code === 0 ? `${finished.kind} finished` : `${finished.kind} failed`,
      finished.exit_code !== 0 && !finished.stopping);
    if (ACTIVE_RUN) openRun(ACTIVE_RUN, IDX);
    loadAnalytics();
  }
}

async function refreshState() {
  applyCatalog(await api('/api/state'));
}

function connectEvents() {
  JOB_EVENTS?.close();
  const selectedId = document.getElementById('jobSelect').value;
  const es = new EventSource(selectedId ? `/api/events?job=${selectedId}` : '/api/events');
  JOB_EVENTS = es;
  es.addEventListener('open', () => {
    clearJobOutput();
    renderJob(CURRENT_JOB);
  });
  es.addEventListener('catalog', ev => applyCatalog(JSON.parse(ev.data)));
  es.addEventListener('jobs', ev => applyJobs(JSON.parse(ev.data), selectedId));
  es.addEventListener('reports', ev => applyReportsList(JSON.parse(ev.data).reports || []));
  es.addEventListener('output', ev => {
    const { id, lines, training_events: events } = JSON.parse(ev.data);
    // An older selected job may not be resolved yet; its lines still belong to it.
    if (id !== (selectedId ? Number(selectedId) : CURRENT_JOB?.id)) return;
    ingestLines(lines, events);
  });
}

function showLatestJob() {
  const select = document.getElementById('jobSelect');
  if (select.value) {
    select.value = '';
    connectEvents();
  }
}

function renderLiveControls() {
  const integrations = STATE.live_integrations || [];
  const available = integrations.length > 0;
  const models = STATE.models.filter(model => integrations.includes(model.action_schema?.id));
  document.getElementById('viewBtnPlay').hidden = !available;
  document.getElementById('playUnavailable').hidden = available;
  document.getElementById('recordLaunch').disabled = !available;
  document.getElementById('playLaunch').disabled = models.length === 0;
  document.getElementById('benchLaunch').disabled = models.length === 0;
  const picker = document.getElementById('playModel');
  const current = picker.value;
  picker.replaceChildren(...models.map(model => new Option(model.name, model.path)));
  if (models.some(model => model.path === current)) picker.value = current;
  const recIntegration = document.getElementById('recIntegration');
  const currentIntegration = recIntegration.value;
  recIntegration.replaceChildren(...integrations.map(id => new Option(id, id)));
  if (integrations.includes(currentIntegration)) recIntegration.value = currentIntegration;
  document.getElementById('recIntegrationRow').hidden = integrations.length < 2;
}

async function startLiveRun(action) {
  const record = action === 'record';
  const bench = action === 'bench';
  const prefix = record ? 'rec' : 'play';
  const value = suffix => document.getElementById(prefix + suffix).value;
  const body = {
    seconds: Number(bench ? document.getElementById('benchSeconds').value : value('Seconds')),
    out: value('Out').trim(),
    window: value('Window'),
    fresh: document.getElementById(prefix + 'Fresh').checked,
    video: document.getElementById(prefix + 'Video').checked,
  };
  if (record) {
    body.mode = value('Mode');
    if (value('Integration')) body.integration = value('Integration');
  } else Object.assign(body, { model: value('Model'), threshold: Number(value('Thresh')) });
  if (bench) body.episodes = Number(document.getElementById('benchEpisodes').value);
  try {
    await api(`/api/jobs/${action}`, body);
    setMainView('live');
    showLatestJob();
  } catch (e) { toast(e.message, true); }
}

async function startTrain() {
  const runs = runsWithRole('train');
  const valid = runsWithRole('valid');
  const test = runsWithRole('test');
  const vision = document.getElementById('trainVisionResolution');
  try {
    await api('/api/jobs/train', {
      runs, valid, test,
      all_practice: document.getElementById('trainTag').value === 'all',
      focus_tag: document.getElementById('trainTag').value.slice(4) || null,
      out: document.getElementById('trainOut').value.trim(),
      from_model: document.getElementById('trainFrom').value || null,
      overwrite: true,
      allow_holdout: document.getElementById('trainAllowHoldout').checked,
      steps: Number(document.getElementById('trainSteps').value) || null,
      coach_weight: optionalNumber('trainCoachWeight'),
      memory: document.getElementById('trainMemory').value,
      width: document.getElementById('trainWidth').value,
      vision_resolution: vision.disabled ? null : vision.value,
      gru_dim: Number(document.getElementById('trainGru').value),
      seq_len: optionalNumber('trainSeqLen'),
      lr: Number(document.getElementById('trainLr').value) || null,
      aim_weight: optionalNumber('trainAimWeight'),
      progress_weight: optionalNumber('trainProgressWeight'),
      augment: document.getElementById('trainAugment').checked,
    });
    toast('Training started');
    setMainView('live');
    showLatestJob();
  } catch (e) { toast(e.message, true); }
}

// A number input's value, or null when blank, so 0 still counts as a choice.
function optionalNumber(id) {
  const raw = document.getElementById(id).value.trim();
  return raw === '' || !Number.isFinite(Number(raw)) ? null : Number(raw);
}

let FINISHING_ID = null;
async function finishJob() {
  if (!CURRENT_JOB) return;
  const btn = document.getElementById('lvFinish');
  btn.disabled = true;
  try {
    await api('/api/jobs/finish', { id: CURRENT_JOB.id });
    FINISHING_ID = CURRENT_JOB.id;
    btn.textContent = 'Finishing…';
    toast('Finishing: saving the best epoch so far.');
  } catch (e) {
    btn.disabled = false;
    toast(e.message, true);
  }
}

// Live's Stop acts on the job shown; the header's on the running job.
async function stopJob(job = CURRENT_JOB) {
  if (!job) return;
  try {
    await api('/api/jobs/stop', { id: job.id });
  } catch (e) { toast(e.message, true); }
}
