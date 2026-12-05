// --- Analytics Dashboard & Markdown Reports ---
let ANALYTICS = null;
let A_METRIC = 'f1';   // 'f1' | 'move' | 'aim' | 'train_loss' | 'valid_loss'
let A_AXIS = 'epoch';  // 'epoch' | 'steps'
let A_VISIBLE = new Set();
let A_LEGEND_ALL = false;
let A_HOVER = null;    // x under the pointer on the convergence chart
let A_SORT_COL = 'id';
let A_SORT_DIR = -1;
let L_SORT_COL = 'test_f1';
let L_SORT_DIR = -1;
let ACTIVE_REPORT = null;
let REPORT_LIST = [];

// Keyed to job id so a job keeps its color as new jobs arrive. Mint is left out:
// it means Key F1 on the Live tab.
const JOB_COLORS = ['#6aa8ff', '#ffad63', '#b38cff', '#ff6b7a', '#f2d45c', '#f78fd0', '#a3d977', '#d9a066', '#9fb3d9'];
const jobColor = id => JOB_COLORS[((id % JOB_COLORS.length) + JOB_COLORS.length) % JOB_COLORS.length];
const LEGEND_FOLD = 12;

function setMainView(view) {
  MAIN_VIEW = view;
  for (const v of MAIN_VIEWS) {
    document.getElementById('viewBtn' + v[0].toUpperCase() + v.slice(1)).classList.toggle('active', view === v);
  }
  const rev = document.getElementById('reviewer');
  const empty = document.getElementById('emptyState');
  document.getElementById('liveView').style.display = view === 'live' ? 'flex' : 'none';
  document.getElementById('playView').style.display = view === 'play' ? 'grid' : 'none';
  document.getElementById('analyticsView').style.display = view === 'analytics' ? 'flex' : 'none';
  document.getElementById('trainView').style.display = view === 'train' ? 'flex' : 'none';
  // The sidebar is the Reviewer's run picker; every other view gets the full width.
  document.querySelector('.layout').classList.toggle('no-aside', view !== 'reviewer');
  if (view !== 'reviewer') stopPlayTimer();
  const showRun = view === 'reviewer' && ACTIVE_RUN && RUN_DATA;
  rev.style.display = showRun ? 'flex' : 'none';
  empty.style.display = view === 'reviewer' && !showRun ? 'block' : 'none';
  if (view === 'analytics') loadAnalytics();
  if (view === 'live') renderLive();
  renderJobStrip();
  syncUrl();
}

let A_LOADING = null;
async function loadAnalytics() {
  // Views and job events both ask for it; one request at a time is enough.
  if (A_LOADING) return A_LOADING;
  const status = document.getElementById('aStatus');
  if (!ANALYTICS) status.innerHTML = '<div class="ia-status">Loading training history…</div>';
  A_LOADING = (async () => {
    try {
      const data = await api('/api/analytics');
      ANALYTICS = data;
      status.innerHTML = '';
      const jobs = data.jobs || [];
      if (!A_VISIBLE.size && jobs.length) {
        jobs.slice(0, 5).forEach(j => A_VISIBLE.add(j.id));
      }
      renderAnalytics();
      applyReportsList(data.reports || []);
      adoptSelectedJob();
      scheduleLiveRender();
    } catch (e) {
      status.innerHTML = `<div class="ia-status err" role="alert">
        <span>Couldn't load analytics: ${escHtml(e.message)}${ANALYTICS ? ' · showing the last data loaded' : ''}</span>
        <button onclick="loadAnalytics()">Retry</button></div>`;
    } finally {
      A_LOADING = null;
    }
  })();
  return A_LOADING;
}

// The epoch a job saved (or its starred best while running), else its latest.
function savedPoint(j) {
  const pts = (j.points || []).filter(p => p.epoch > 0);
  return pts.find(p => p.epoch === j.saved_epoch) || [...pts].reverse().find(p => p.best) || pts[pts.length - 1] || null;
}

function renderAnalytics() {
  if (!ANALYTICS) return;
  const jobs = ANALYTICS.jobs || [];
  renderLeaderboard();
  renderLegend(jobs);
  renderAnalyticsChart(jobs);
  renderTagBreakdown(jobs);
  renderAnalyticsTable(jobs);
}

// --- Models leaderboard: one row per saved model, from its latest training record ---

function leaderRows() {
  const jobs = ANALYTICS.jobs || [];
  const rows = (ANALYTICS.models || []).map(m => {
    const h = (m.training_history || []).slice(-1)[0] || {};
    const test = parseScores(h.test_report);
    const job = jobs.find(j => j.out === m.path && j.exit_code === 0 && !j.stopping);
    // Valid minus training loss at the saved epoch: from the model's record, else its job's log.
    const jp = job ? savedPoint(job) : null;
    const fromJob = jp && jp.epoch === h.saved_epoch && jp.train_loss != null;
    const trainLoss = h.train_loss ?? (fromJob ? jp.train_loss : null);
    const validLoss = h.train_loss != null ? h.validation_loss : (fromJob ? jp.valid_loss : null);
    return {
      path: m.path,
      name: modelShortName(m.path),
      schema: m.action_schema,
      test_f1: test?.f1?.v ?? h.test_key_f1 ?? null,
      test_lo: test?.f1?.lo ?? null,
      test_hi: test?.f1?.hi ?? null,
      test_frames: test?.frames ?? h.test_frames ?? null,
      test_runs: (h.test_runs || []).slice().sort().join('|'),
      valid_f1: h.key_f1 ?? null,
      move_f1: test?.move?.v ?? null,
      aim: test?.aim?.v ?? h.test_aim_error_pct ?? null,
      saved_epoch: h.saved_epoch ?? null,
      epochs: h.epochs_run ?? h.epochs ?? null,
      gap: trainLoss != null && Number.isFinite(validLoss) ? validLoss - trainLoss : null,
      train_loss: trainLoss,
      valid_loss: validLoss ?? null,
      parent: h.parent ?? m.parent ?? null,
      runs: (h.sessions || m.sessions || []).length || null,
      duration: h.duration_seconds ?? null,
      date: h.started_at ? Date.parse(h.started_at) : (m.mtime ? m.mtime * 1000 : null),
      job: job?.id ?? null,
    };
  });
  const byPath = Object.fromEntries(rows.map(r => [r.path, r]));
  for (const r of rows) {
    const p = r.parent && byPath[r.parent];
    const comparable = p && p !== r && sameSchema(p.schema, r.schema) && r.test_f1 != null && p.test_f1 != null;
    r.delta = comparable && p.test_runs === r.test_runs
      ? r.test_f1 - p.test_f1 : null;
    r.deltaNote = comparable && p.test_runs !== r.test_runs
      ? 'different test runs' : '';
  }
  return rows;
}

function renderLeaderboard() {
  const rows = leaderRows();
  const body = document.getElementById('aLeadBody');
  document.getElementById('aLeadSub').textContent = rows.length
    ? `${rows.length} saved model${rows.length === 1 ? '' : 's'} · compare models on the same integration and test runs · 90% ranges in brackets`
    : '';
  if (!rows.length) {
    body.innerHTML = '<tr><td colspan="12" style="color:var(--muted)">No saved models yet.</td></tr>';
    return;
  }
  // The gap column only shows once some model logged its losses.
  document.getElementById('aLeadTable').classList.toggle('ia-no-gap', !rows.some(r => r.gap != null));
  const best = {};
  const singleSchema = rows.every(r => sameSchema(r.schema, rows[0].schema));
  for (const [col, dir] of [['test_f1', 1], ['valid_f1', 1], ['move_f1', 1], ['aim', -1], ['delta', 1]]) {
    const vals = rows.map(r => r[col]).filter(v => v != null);
    if (singleSchema && vals.length > 1) best[col] = dir > 0 ? Math.max(...vals) : Math.min(...vals);
  }
  rows.sort((a, b) => {
    const va = a[L_SORT_COL], vb = b[L_SORT_COL];
    if (va == null || vb == null) return (va == null) - (vb == null);  // blanks last either way
    if (typeof va === 'number') return (va - vb) * L_SORT_DIR;
    return String(va).localeCompare(String(vb)) * L_SORT_DIR;
  });
  // One shared scale for the range bars, so widths compare across rows.
  const ends = rows.flatMap(r => [r.test_lo ?? r.test_f1, r.test_hi ?? r.test_f1]).filter(v => v != null);
  const lo = Math.min(...ends) - 0.01, hi = Math.max(...ends) + 0.01;
  const bx = v => ((v - lo) / Math.max(1e-9, hi - lo)) * 100;
  const cls = (col, v) => (v != null && best[col] != null && Math.abs(v - best[col]) < 1e-9 ? ' ia-best' : '');
  const dash = '<span class="ia-dim">—</span>';
  const f2 = v => (v == null ? dash : v.toFixed(2));
  body.innerHTML = rows.map(r => {
    const bar = r.test_lo != null && Number.isFinite(lo) ? `<svg class="ia-range" viewBox="0 0 100 10" preserveAspectRatio="none" aria-hidden="true">
        <rect x="0" y="4.5" width="100" height="1" fill="var(--border)"/>
        <rect x="${bx(r.test_lo)}" y="2" width="${Math.max(1.5, bx(r.test_hi) - bx(r.test_lo))}" height="6" rx="1.5" fill="var(--mint)" fill-opacity="0.35"/>
        <rect x="${bx(r.test_f1) - 0.8}" y="0.5" width="1.6" height="9" fill="var(--mint)"/></svg>` : '';
    const delta = r.delta != null
      ? `<span class="lv-delta ${Math.abs(r.delta) < 0.005 ? 'flat' : r.delta > 0 ? 'good' : 'bad'}">${r.delta >= 0 ? '+' : ''}${r.delta.toFixed(2)}</span>`
      : r.deltaNote ? `<span class="ia-dim" title="Tested on other runs than its parent, so the scores don't compare">≠ test</span>` : dash;
    return `<tr class="${r.job ? 'ia-click' : ''}" ${r.job ? `data-job="${r.job}" title="Open job #${r.job} in Live"` : ''}>
      <td class="a-mono" style="font-weight:600">${escHtml(r.name)}${r.schema ? ` <span class="ia-dim">${escHtml(r.schema.id)}</span>` : ''}</td>
      <td class="a-num${cls('test_f1', r.test_f1)}"><div class="ia-f1cell"><span>${f2(r.test_f1)}${r.test_lo != null ? ` <span class="ia-dim">[${r.test_lo.toFixed(2)}–${r.test_hi.toFixed(2)}]</span>` : ''}</span>${bar}</div></td>
      <td class="a-num${cls('delta', r.delta)}">${delta}</td>
      <td class="a-num${cls('valid_f1', r.valid_f1)}">${f2(r.valid_f1)}</td>
      <td class="a-num${cls('move_f1', r.move_f1)}">${f2(r.move_f1)}</td>
      <td class="a-num${cls('aim', r.aim)}">${r.aim == null ? dash : r.aim.toFixed(1) + '%'}</td>
      <td class="a-num">${r.saved_epoch != null ? `${r.saved_epoch}<span class="ia-dim">/${r.epochs ?? '?'}</span>` : dash}</td>
      <td class="a-num ia-gap" title="${r.gap != null ? `valid ${r.valid_loss.toFixed(3)} − train ${r.train_loss.toFixed(3)} at epoch ${r.saved_epoch}` : 'Not logged for this model'}">${r.gap == null ? dash : `${r.gap >= 0 ? '+' : ''}${r.gap.toFixed(3)}`}</td>
      <td class="a-mono ia-parent" title="${escHtml(r.parent || 'Trained from a fresh network')}">${r.parent ? escHtml(modelShortName(r.parent)) : '<span class="ia-dim">fresh</span>'}</td>
      <td class="a-num ia-opt">${r.runs ?? dash}</td>
      <td class="a-num ia-opt">${r.duration != null ? fmtDur(r.duration) : dash}</td>
      <td class="a-num ia-opt">${r.date ? fmtShortDate(new Date(r.date)) : dash}</td>
    </tr>`;
  }).join('');
  body.querySelectorAll('tr[data-job]').forEach(tr => { tr.onclick = () => openJobInLive(Number(tr.dataset.job)); });
  document.querySelectorAll('#aLeadTable th[data-col]').forEach(th => {
    th.classList.toggle('ia-sorted', th.dataset.col === L_SORT_COL);
    th.dataset.dir = th.dataset.col === L_SORT_COL ? (L_SORT_DIR > 0 ? '▲' : '▼') : '';
  });
}

// --- Convergence chart ---

function renderLegend(jobs) {
  const legEl = document.getElementById('aLegend');
  const shown = A_LEGEND_ALL ? jobs : jobs.slice(0, LEGEND_FOLD);
  legEl.innerHTML = shown.map(j => {
    const on = A_VISIBLE.has(j.id);
    return `<button class="a-leg-pill ${on ? '' : 'off'}" data-jid="${j.id}" aria-pressed="${on}">
      <span class="a-swatch" style="background:${jobColor(j.id)}"></span>
      <span>#${j.id} ${escHtml(j.label.replace(/\.pt$/, ''))}</span>
    </button>`;
  }).join('') + (jobs.length > LEGEND_FOLD
    ? `<button class="a-leg-pill ia-leg-more" id="aLegMore">${A_LEGEND_ALL ? 'Fewer' : `+${jobs.length - LEGEND_FOLD} more`}</button>` : '');
  legEl.querySelectorAll('.a-leg-pill[data-jid]').forEach(btn => {
    btn.onclick = () => {
      const id = Number(btn.dataset.jid);
      if (A_VISIBLE.has(id) && A_VISIBLE.size === 1) return;
      if (A_VISIBLE.has(id)) A_VISIBLE.delete(id); else A_VISIBLE.add(id);
      renderLegend(jobs);
      renderAnalyticsChart(jobs);
    };
  });
  const more = document.getElementById('aLegMore');
  if (more) more.onclick = () => { A_LEGEND_ALL = !A_LEGEND_ALL; renderLegend(jobs); };
}

function renderAnalyticsChart(jobs) {
  const svg = document.getElementById('aMainSvg');
  const tooltip = document.getElementById('aTooltip');
  const note = document.getElementById('aChartNote');
  const steps = A_AXIS === 'steps';
  // Epoch 0 is scored before training; it's left out like on the Live tab.
  const vis = jobs.filter(j => A_VISIBLE.has(j.id) && (!steps || j.steps_per_epoch));
  const skipped = jobs.filter(j => A_VISIBLE.has(j.id) && steps && !j.steps_per_epoch);
  const isLoss = A_METRIC.endsWith('_loss');
  const noLoss = isLoss ? vis.filter(j => !j.points.some(p => p.epoch > 0 && p[A_METRIC] != null)) : [];
  note.textContent = (skipped.length ? ` · no step count logged for ${skipped.map(j => '#' + j.id).join(', ')}` : '') +
    (noLoss.length ? ` · loss not logged for ${noLoss.map(j => '#' + j.id).join(', ')}` : '');
  const xVal = (p, j) => (steps ? p.epoch * j.steps_per_epoch : p.epoch);
  const yVal = p => (isLoss ? p[A_METRIC] : A_METRIC === 'aim' ? p.aim : A_METRIC === 'move' ? p.move : p.f1);
  const series = vis.map(j => ({
    job: j,
    pts: j.points.filter(p => p.epoch > 0).map(p => [xVal(p, j), yVal(p) ?? null]),
    color: jobColor(j.id), dots: true, width: 2,
  })).filter(se => se.pts.some(p => p[1] != null));
  if (!series.length) {
    svg.style.height = '240px';
    svg.removeAttribute('viewBox');
    svg.innerHTML = `<text x="50%" y="50%" text-anchor="middle" fill="var(--muted)" font-size="12">${
      !jobs.length ? 'No training curves yet. Run a training job to populate.'
        : isLoss ? 'Loss not logged for the selected jobs: they ran before the trainer logged it.'
        : 'Nothing to plot for the selected jobs.'}</text>`;
    svg.onmousemove = svg.onmouseleave = null;
    tooltip.style.display = 'none';
    return;
  }
  const xs = series.flatMap(se => se.pts.map(p => p[0]));
  const ys = series.flatMap(se => se.pts.map(p => p[1])).filter(Number.isFinite);
  const X = [steps ? 0 : 1, Math.max(steps ? 1 : 2, ...xs)];
  let range;
  if (A_METRIC === 'aim') {
    const top = Math.max(5, Math.ceil((Math.max(...ys) * 1.15) / 5) * 5);
    const step = top <= 10 ? 2 : top <= 30 ? 5 : 10;
    const ticks = [];
    for (let t = 0; t <= top; t += step) ticks.push(t);
    range = { y: [0, top], ticks, fmt: t => t + '%' };
  } else if (isLoss) range = LOSS_RANGE(ys);
  else range = f1Range(ys);
  const stars = series.flatMap(se => {
    const p = se.job.points.find(q => q.epoch === se.job.saved_epoch);
    return p && yVal(p) != null ? [[xVal(p, se.job), yVal(p)]] : [];
  });
  lineChart(svg, {
    height: 240, x: X, y: range.y, yTicks: range.ticks, yFmt: range.fmt, series, stars,
    hover: A_HOVER, nearest: true,
    xFmt: steps ? (x => (x >= 1000 ? `${+(x / 1000).toFixed(1)}k` : x)) : null,
    onHover: (x, ev) => {
      if (x === A_HOVER && ev) return positionTooltip(ev);
      A_HOVER = x;
      renderAnalyticsChart(jobs);
      if (x == null) { tooltip.style.display = 'none'; return; }
      const slack = (X[1] - X[0]) * 0.03;
      const rows = series.map(se => ({ se, p: nearestPt(se.pts, x, slack) })).filter(r => r.p && r.p[1] != null)
        .sort((a, b) => (b.p[1] - a.p[1]) * (A_METRIC === 'aim' || isLoss ? -1 : 1));
      if (!rows.length) { tooltip.style.display = 'none'; return; }
      tooltip.innerHTML = `<div class="a-tt-head">${steps ? `~${Math.round(x).toLocaleString()} steps` : `Epoch ${x}`}</div>` +
        rows.map(({ se, p }) => {
          const ep = steps ? Math.round(p[0] / se.job.steps_per_epoch) : p[0];
          const v = A_METRIC === 'aim' ? `${p[1].toFixed(1)}%` : p[1].toFixed(isLoss ? 3 : 2);
          return `<div class="a-tt-row"><span style="display:inline-flex;align-items:center;gap:5px;color:var(--muted)"><span class="a-swatch" style="background:${se.color}"></span>#${se.job.id} ${escHtml(se.job.label.replace(/\.pt$/, ''))}</span><span class="a-mono"><strong>${v}</strong> <span style="color:var(--muted)">(e${ep}${ep === se.job.saved_epoch ? ' ★' : ''})</span></span></div>`;
        }).join('');
      tooltip.style.display = 'block';
      positionTooltip(ev);
    },
  });
}

function positionTooltip(ev) {
  const tooltip = document.getElementById('aTooltip');
  if (!ev || tooltip.style.display === 'none') return;
  const wRect = document.getElementById('aChartWrap').getBoundingClientRect();
  const mx = ev.clientX - wRect.left;
  const ttW = tooltip.offsetWidth || 180;
  tooltip.style.left = ((mx + 14 + ttW > wRect.width) ? Math.max(4, mx - ttW - 14) : mx + 14) + 'px';
  tooltip.style.top = '10px';
}

// --- Bookmark tags from the newest job that logged them ---

function renderTagBreakdown(jobs) {
  const taggedJob = jobs.find(j => j.tags && j.tags.length);
  const tagsCard = document.getElementById('aTagsCard');
  if (!taggedJob) { tagsCard.style.display = 'none'; return; }
  tagsCard.style.display = 'block';
  document.getElementById('aTagsSub').textContent =
    `Job #${taggedJob.id} (${taggedJob.label.replace(/\.pt$/, '')}) on its valid runs, at ${taggedJob.saved_epoch ? `saved epoch ${taggedJob.saved_epoch}` : 'its latest epoch'} · dimmed rows have under ${LOW_SAMPLE} frames`;
  document.getElementById('aTagsBody').innerHTML = taggedJob.tags.map(t => `
    <tr${lowSampleAttrs(t.frames)}>
      <td class="a-mono">${escHtml(t.tag)}</td>
      <td class="a-num">${t.move == null ? '—' : t.move.toFixed(1) + '%'}</td>
      <td class="a-num">${t.aim.toFixed(1)}%</td>
      <td class="a-num">${t.frames ?? '—'}</td>
      <td>${keyEventsHtml(t.keys)}</td>
    </tr>
  `).join('');
}

// --- Job registry: every training job, scored at the epoch it saved ---

function renderAnalyticsTable(jobs) {
  const rows = jobs.map(j => {
    const pt = savedPoint(j);
    const last = (j.points || [])[j.points.length - 1];
    return {
      id: j.id,
      label: j.label.replace(/\.pt$/, ''),
      arch: j.arch,
      integration: j.action_schema.id,
      epochs: pt?.epoch ?? 0,
      ran: last?.epoch ?? 0,
      target: j.target_epochs,
      spe: j.steps_per_epoch,
      f1: pt?.f1 ?? null,
      move: pt?.move ?? null,
      aim: pt?.aim ?? null,
      status: jobStatus(j),
    };
  });
  rows.sort((a, b) => {
    const va = a[A_SORT_COL] ?? -1, vb = b[A_SORT_COL] ?? -1;
    if (typeof va === 'number') return (va - vb) * A_SORT_DIR;
    return String(va).localeCompare(String(vb)) * A_SORT_DIR;
  });
  const pill = { running: 'mint', stopping: 'orange', stopped: 'orange', done: 'blue', failed: 'red' };
  const dash = '<span class="ia-dim">—</span>';
  document.getElementById('aRunTbody').innerHTML = rows.map(r => `
    <tr class="ia-click" data-job="${r.id}" title="Open job #${r.id} in Live">
      <td class="a-mono"><span class="a-swatch" style="background:${jobColor(r.id)};display:inline-block;margin-right:5px"></span>#${r.id}</td>
      <td class="a-mono" style="font-weight:600">${escHtml(r.label)} <span class="ia-dim">${escHtml(r.integration)}</span></td>
      <td>${escHtml(r.arch)}</td>
      <td class="a-num">${r.epochs}<span class="ia-dim"> · ran ${r.ran}/${r.target}</span></td>
      <td class="a-num">${r.spe ?? dash}</td>
      <td class="a-num" style="font-weight:700">${r.f1 == null ? dash : r.f1.toFixed(2)}</td>
      <td class="a-num">${r.move == null ? dash : r.move.toFixed(2)}</td>
      <td class="a-num">${r.aim == null ? dash : r.aim.toFixed(1) + '%'}</td>
      <td><span class="pill ${pill[r.status] || ''}">${r.status}</span></td>
    </tr>
  `).join('');
  document.querySelectorAll('#aRunTbody tr[data-job]').forEach(tr => {
    tr.onclick = () => openJobInLive(Number(tr.dataset.job));
  });
}

document.querySelectorAll('#aMetricTabs button').forEach(b => {
  b.onclick = () => {
    document.querySelectorAll('#aMetricTabs button').forEach(x => x.classList.remove('active'));
    b.classList.add('active');
    A_METRIC = b.dataset.metric;
    document.getElementById('aScaleBtn').hidden = A_METRIC === 'aim' || A_METRIC.endsWith('_loss');
    if (ANALYTICS) renderAnalyticsChart(ANALYTICS.jobs || []);
  };
});
document.querySelectorAll('#aAxisTabs button').forEach(b => {
  b.onclick = () => {
    document.querySelectorAll('#aAxisTabs button').forEach(x => x.classList.remove('active'));
    b.classList.add('active');
    A_AXIS = b.dataset.axis;
    A_HOVER = null;
    if (ANALYTICS) renderAnalyticsChart(ANALYTICS.jobs || []);
  };
});
document.querySelectorAll('#aRunTable th[data-col]').forEach(th => {
  th.onclick = () => {
    const col = th.dataset.col;
    if (A_SORT_COL === col) A_SORT_DIR *= -1;
    else { A_SORT_COL = col; A_SORT_DIR = -1; }
    if (ANALYTICS) renderAnalyticsTable(ANALYTICS.jobs || []);
  };
});
document.querySelectorAll('#aLeadTable th[data-col]').forEach(th => {
  th.onclick = () => {
    const col = th.dataset.col;
    if (L_SORT_COL === col) L_SORT_DIR *= -1;
    else { L_SORT_COL = col; L_SORT_DIR = col === 'aim' || col === 'gap' || col === 'name' || col === 'parent' ? 1 : -1; }
    if (ANALYTICS) renderLeaderboard();
  };
});
document.querySelectorAll('.ia-scale').forEach(b => b.setAttribute('aria-pressed', String(F1_FULL)));

// Reports fold away by default; the open state is remembered per browser.
(() => {
  const card = document.getElementById('aReportsCard');
  try { card.open = localStorage.getItem('player_bot_reports_open') === '1'; } catch (e) {}
  card.addEventListener('toggle', () => {
    try { localStorage.setItem('player_bot_reports_open', card.open ? '1' : '0'); } catch (e) {}
    if (MAIN_VIEW === 'analytics') syncUrl();
  });
})();

new ResizeObserver(() => {
  if (MAIN_VIEW === 'analytics' && ANALYTICS) renderAnalyticsChart(ANALYTICS.jobs || []);
}).observe(document.getElementById('aChartWrap'));
