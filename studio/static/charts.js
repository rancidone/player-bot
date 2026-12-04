// Live training tiles, SVG charts, epoch table, tags, setup, and final results.
const C = { mint: '#78fcd7', blue: '#6aa8ff', orange: '#ffad63', purple: '#b38cff', star: '#ffd166', muted: '#8b95b5', border: '#2a3046' };

function sparkSvg(vals, color, leaderIdx = -1) {
  const pts = vals.map((v, i) => [i, v]).filter(([, v]) => v != null);
  if (pts.length < 2) return '<svg class="lv-spark"></svg>';
  const W = 160, H = 26, P = 3;
  const ys = pts.map(p => p[1]);
  let lo = Math.min(...ys), hi = Math.max(...ys);
  if (hi - lo < 1e-9) { lo -= 1; hi += 1; }
  const n = Math.max(1, vals.length - 1);
  const sx = i => P + (i / n) * (W - 2 * P);
  const sy = v => H - P - ((v - lo) / (hi - lo)) * (H - 2 * P);
  const d = pts.map(([i, v], k) => `${k ? 'L' : 'M'}${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(' ');
  const lastPt = pts[pts.length - 1];
  const lead = leaderIdx >= 0 && vals[leaderIdx] != null
    ? `<circle cx="${sx(leaderIdx)}" cy="${sy(vals[leaderIdx])}" r="2.5" fill="none" stroke="${C.mint}" stroke-width="1.5"/>` : '';
  return `<svg class="lv-spark" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">
    <path d="${d}" fill="none" stroke="${color}" stroke-width="1.6" vector-effect="non-scaling-stroke" stroke-linejoin="round"/>
    ${lead}<circle cx="${sx(lastPt[0])}" cy="${sy(lastPt[1])}" r="2.5" fill="${color}"/></svg>`;
}

// F1 axes fit the data by default (runs sit in a narrow band); "0–1" shows the full scale.
let F1_FULL = false;
try { F1_FULL = localStorage.getItem('player_bot_f1_full') === '1'; } catch (e) {}

function toggleF1Scale() {
  F1_FULL = !F1_FULL;
  try { localStorage.setItem('player_bot_f1_full', F1_FULL ? '1' : '0'); } catch (e) {}
  document.querySelectorAll('.ia-scale').forEach(b => b.setAttribute('aria-pressed', String(F1_FULL)));
  scheduleLiveRender();
  if (typeof ANALYTICS !== 'undefined' && ANALYTICS) renderAnalyticsChart(ANALYTICS.jobs || []);
}

function tickStep(span, n) {
  const raw = span / Math.max(1, n);
  const mag = 10 ** Math.floor(Math.log10(raw));
  for (const m of [1, 2, 2.5, 5, 10]) if (m * mag >= raw - 1e-12) return m * mag;
  return 10 * mag;
}

// A y range snapped to round ticks around the values, kept inside [min, max].
function fitRange(vals, min, max, minSpan = 0.06) {
  if (!vals.length) vals = [min, max];
  let lo = Math.min(...vals), hi = Math.max(...vals);
  const pad = Math.max((hi - lo) * 0.15, (minSpan - (hi - lo)) / 2, 0);
  lo = Math.max(min, lo - pad);
  hi = Math.min(max, hi + pad);
  const step = tickStep(hi - lo, 5);
  lo = Math.max(min, Math.floor(lo / step + 1e-9) * step);
  hi = Math.min(max, Math.ceil(hi / step - 1e-9) * step);
  const ticks = [];
  for (let t = lo; t <= hi + step / 1000; t += step) ticks.push(+t.toFixed(4));
  return { y: [lo, hi], ticks, fmt: t => t.toFixed(step < 0.01 ? 3 : 2) };
}

function f1Range(vals) {
  return F1_FULL ? { y: [0, 1], ticks: [0, 0.25, 0.5, 0.75, 1], fmt: t => t.toFixed(2) } : fitRange(vals, 0, 1);
}

// Epoch 0 is scored before any training: an untrained network, or on a
// fine-tune the parent model it starts from.
function baseWords(cmd) {
  const from = flag(cmd, 'from-model');
  return from ? { long: `parent (${modelShortName(from)})`, short: 'parent' } : { long: 'before learning', short: 'before' };
}

const LOW_SAMPLE = 50;  // tag scores on fewer frames than this are mostly noise

const METRICS = [
  { key: 'f1', label: 'Key F1', color: C.mint, better: 1, eps: 0.005, fmt: v => v.toFixed(2) },
  { key: 'move', label: 'Move F1', color: C.blue, better: 1, eps: 0.005, fmt: v => v.toFixed(2) },
  { key: 'aim', label: 'Aim error', color: C.orange, better: -1, eps: 0.05, fmt: v => v.toFixed(1) + '%' },
  { key: 'pick', label: 'Pick score', color: C.purple, better: 1, eps: 0.0005, fmt: v => v.toFixed(3) },
];

function renderTiles(S) {
  const { eps, last } = S;
  const base = LIVE.base;
  const B = baseWords(S.cmd);
  // A finished run leads with what it saved; a running one with its latest epoch.
  const savedView = !S.running && S.leader && LIVE.savedEpoch != null;
  const cur = savedView ? S.leader : (last || base);
  const leaderIdx = S.leader ? eps.indexOf(S.leader) : -1;
  const pickBest = (list, m) => list.reduce((b, e) => (!b || (e[m.key] - b[m.key]) * m.better > 0 ? e : b), null);
  const tiles = [];
  for (const m of METRICS) {
    if (cur?.[m.key] == null) continue;
    const v = cur[m.key];
    // Saved: change from epoch 0. Running: against the best earlier epoch, so a
    // dip after a peak reads as a dip rather than as noise around the last epoch.
    let ref = null, refTitle = '';
    if (savedView || cur === base) { ref = cur === base ? null : base; refTitle = `Change from ${B.long}`; }
    else {
      ref = pickBest(eps.filter(e => e.epoch < cur.epoch && e[m.key] != null), m);
      refTitle = ref ? `Against the best earlier epoch (${ref.epoch})` : `Change from ${B.long}`;
      ref ||= base;
    }
    let delta = '';
    if (ref?.[m.key] != null) {
      const dv = v - ref[m.key];
      const cls = Math.abs(dv) < m.eps ? 'flat' : (dv * m.better > 0 ? 'good' : 'bad');
      const txt = m.key === 'aim' ? `${dv >= 0 ? '+' : ''}${dv.toFixed(1)}` : `${dv >= 0 ? '+' : ''}${dv.toFixed(m.key === 'pick' ? 3 : 2)}`;
      delta = `<span class="lv-delta ${cls}" title="${escHtml(refTitle)}">${cls === 'flat' ? '±0' : txt}</span>`;
    }
    const best = pickBest(eps.filter(e => e[m.key] != null), m);
    const subs = [];
    if (savedView) subs.push(`saved ep ${cur.epoch}`);
    if (base?.[m.key] != null && cur !== base) subs.push(`${B.short} ${m.fmt(base[m.key])}`);
    if (best && best !== cur) subs.push(`best ${m.fmt(best[m.key])} @${best.epoch}`);
    tiles.push(`<div class="lv-tile">
      <div class="lv-tile-lbl"><span>${m.label}</span>${delta}</div>
      <div class="lv-tile-val" style="color:${m.color}">${m.fmt(v)}</div>
      ${sparkSvg(eps.map(e => e[m.key]), m.color, leaderIdx)}
      <div class="lv-tile-sub">${subs.join(' · ')}</div>
    </div>`);
  }
  if (S.leader) {
    const L = S.leader;
    const saved = !S.running && LIVE.savedEpoch != null;
    const stale = S.done - L.epoch;
    const staleTxt = saved ? 'kept for the saved model'
      : stale === 0 ? 'just improved' : `no new best for ${stale} epoch${stale === 1 ? '' : 's'}`;
    tiles.push(`<div class="lv-tile lead">
      <div class="lv-tile-lbl"><span>${saved ? 'Saved epoch' : 'Leading epoch'}</span><span class="star" style="color:${C.star}">★</span></div>
      <div class="lv-tile-val" style="color:${C.mint}">${L.epoch}<span style="font-size:14px;color:var(--muted)"> / ${S.target || S.done}</span></div>
      <div class="lv-tile-sub" style="margin-top:6px">F1 ${L.f1.toFixed(2)}${L.move != null ? ` · move ${L.move.toFixed(2)}` : ''} · aim ${L.aim.toFixed(1)}%</div>
      <div class="lv-tile-sub" style="color:${!saved && stale >= 8 ? 'var(--orange)' : 'var(--muted)'}">${staleTxt}</div>
    </div>`);
  }
  document.getElementById('lvTiles').innerHTML = tiles.join('');
}

function niceStep(span, maxTicks) {
  for (const s of [1, 2, 5, 10, 20, 25, 50, 100, 200, 500, 1000, 2000, 2500, 5000, 10000, 20000, 50000]) if (span / s <= maxTicks) return s;
  return 100000;
}

// One reusable SVG line chart, sized to its element so text stays crisp.
function lineChart(svg, o) {
  const W = Math.max(280, Math.round(svg.clientWidth || 600));
  const H = o.height || 220;
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.style.height = H + 'px';
  const P = { t: 10, r: 14, b: 22, l: 44 };
  const PW = W - P.l - P.r, PH = H - P.t - P.b;
  const [x0, x1] = o.x, [y0, y1] = o.y;
  const sx = x => P.l + ((x - x0) / Math.max(1e-9, x1 - x0)) * PW;
  const sy = y => P.t + PH - ((Math.min(y1, Math.max(y0, y)) - y0) / Math.max(1e-9, y1 - y0)) * PH;
  let s = '';
  for (const t of o.yTicks) {
    s += `<line x1="${P.l}" x2="${W - P.r}" y1="${sy(t)}" y2="${sy(t)}" stroke="${C.border}" ${t === y0 ? '' : 'stroke-dasharray="3 3"'}/>`;
    s += `<text x="${P.l - 6}" y="${sy(t) + 3.5}" text-anchor="end" fill="${C.muted}" font-size="10" font-family="ui-monospace,monospace">${o.yFmt(t)}</text>`;
  }
  const step = niceStep(x1 - x0, Math.max(3, Math.floor(PW / 46)));
  for (let x = Math.ceil(x0 / step) * step; x <= x1; x += step) {
    s += `<text x="${sx(x)}" y="${H - 6}" text-anchor="middle" fill="${C.muted}" font-size="10" font-family="ui-monospace,monospace">${o.xFmt ? o.xFmt(x) : x}</text>`;
  }
  for (const r of o.refs || []) {
    if (r.y < y0 || r.y > y1) continue;
    s += `<line x1="${P.l}" x2="${W - P.r}" y1="${sy(r.y)}" y2="${sy(r.y)}" stroke="${r.color || C.muted}" stroke-dasharray="2 4" stroke-opacity="0.8"/>`;
    if (r.label) s += `<text x="${W - P.r - 2}" y="${sy(r.y) - 4}" text-anchor="end" fill="${r.color || C.muted}" font-size="9.5">${escHtml(r.label)}</text>`;
  }
  for (const v of o.vlines || []) {
    s += `<line x1="${sx(v.x)}" x2="${sx(v.x)}" y1="${P.t}" y2="${P.t + PH}" stroke="${v.color}" stroke-opacity="0.55" stroke-dasharray="3 3"/>`;
    if (v.label) {
      const right = sx(v.x) > P.l + PW - 80;
      s += `<text x="${sx(v.x) + (right ? -4 : 4)}" y="${P.t + 9}" text-anchor="${right ? 'end' : 'start'}" fill="${v.color}" font-size="9.5" font-weight="600">${escHtml(v.label)}</text>`;
    }
  }
  for (const se of o.series) {
    let d = '', pen = false;
    for (const [x, y] of se.pts) {
      if (y == null) { pen = false; continue; }
      d += `${pen ? 'L' : 'M'}${sx(x).toFixed(1)},${sy(y).toFixed(1)}`;
      pen = true;
    }
    if (!d) continue;
    s += `<path d="${d}" fill="none" stroke="${se.color}" stroke-width="${se.width || 2}" stroke-opacity="${se.opacity ?? 1}" ${se.dash ? `stroke-dasharray="${se.dash}"` : ''} stroke-linejoin="round" stroke-linecap="round"/>`;
    if (se.dots) {
      const real = se.pts.filter(p => p[1] != null);
      const lastP = real[real.length - 1];
      if (real.length <= 60) for (const [x, y] of real) s += `<circle cx="${sx(x)}" cy="${sy(y)}" r="1.8" fill="${se.color}"/>`;
      if (lastP) s += `<circle cx="${sx(lastP[0])}" cy="${sy(lastP[1])}" r="4" fill="${se.color}" stroke="var(--panel)" stroke-width="1.5"/>`;
    }
  }
  for (const [x, y] of o.stars || []) {
    s += `<text x="${sx(x)}" y="${sy(y) - 6}" text-anchor="middle" fill="${C.star}" font-size="10">★</text>`;
  }
  if (o.hover != null && o.hover >= x0 && o.hover <= x1) {
    s += `<line x1="${sx(o.hover)}" x2="${sx(o.hover)}" y1="${P.t}" y2="${P.t + PH}" stroke="${C.muted}" stroke-width="1"/>`;
    for (const se of o.series) {
      const pt = o.nearest ? nearestPt(se.pts, o.hover, (x1 - x0) * 0.03) : se.pts.find(p => p[0] === o.hover && p[1] != null);
      if (pt) s += `<circle cx="${sx(pt[0])}" cy="${sy(pt[1])}" r="4" fill="var(--panel)" stroke="${se.color}" stroke-width="2" stroke-opacity="${se.opacity ?? 1}"/>`;
    }
  }
  svg.innerHTML = s;
  // Live charts share one hovered epoch; other callers pass their own handler.
  const onHover = o.onHover || setHover;
  svg.onmousemove = ev => {
    const rect = svg.getBoundingClientRect();
    const px = ((ev.clientX - rect.left) / rect.width) * W;
    const ep = Math.round(x0 + ((px - P.l) / PW) * (x1 - x0));
    onHover(Math.max(x0, Math.min(x1, ep)), ev);
  };
  svg.onmouseleave = () => onHover(null);
}

// The series point closest to x, if x lies within (or within slack of) its span.
function nearestPt(pts, x, slack = 0) {
  const real = pts.filter(p => p[1] != null);
  if (!real.length || x < real[0][0] - slack || x > real[real.length - 1][0] + slack) return null;
  return real.reduce((b, p) => (Math.abs(p[0] - x) < Math.abs(b[0] - x) ? p : b));
}

function setHover(ep) {
  if (ep === HOVER_EP) return;
  HOVER_EP = ep;
  const S = liveSummary();
  renderLiveCharts(S, compareJob(S));
  document.querySelectorAll('#lvEpochBody tr').forEach(tr => tr.classList.toggle('hover', Number(tr.dataset.ep) === ep));
}

function renderLiveCharts(S, ghost) {
  const eps = S.eps;
  const base = LIVE.base;
  const gp = (ghost?.points || []).filter(p => p.epoch > 0);
  const xMax = Math.max(2, S.target, S.done, gp.length ? gp[gp.length - 1].epoch : 0);
  const X = [1, xMax];
  const vlines = S.leader ? [{ x: S.leader.epoch, color: C.mint,
    label: `${!S.running && LIVE.savedEpoch != null ? 'saved' : 'leading'} · ep ${S.leader.epoch}` }] : [];
  // Past the last finished epoch there's nothing to read yet, so show the latest one.
  const at = HOVER_EP != null && HOVER_EP <= S.done ? HOVER_EP : S.done;
  const e = eps.find(p => p.epoch === at);
  const g = gp.find(p => p.epoch === at);
  const gName = ghost ? `#${ghost.id} ${ghost.label}` : '';
  const key = (color, dash) => `<span class="lv-key${dash ? ' dash' : ''}" style="border-color:${color}"></span>`;

  // Key accuracy
  const f1Series = [];
  if (ghost) {
    f1Series.push({ pts: gp.map(p => [p.epoch, p.f1]), color: C.mint, opacity: 0.35, dash: '5 4', width: 1.6 });
    if (gp.some(p => p.move != null)) f1Series.push({ pts: gp.map(p => [p.epoch, p.move]), color: C.blue, opacity: 0.35, dash: '5 4', width: 1.6 });
  }
  if (eps.some(p => p.move != null)) f1Series.push({ pts: eps.map(p => [p.epoch, p.move]), color: C.blue, dots: true });
  f1Series.push({ pts: eps.map(p => [p.epoch, p.f1]), color: C.mint, dots: true, width: 2.4 });
  const B = baseWords(S.cmd);
  const f1Vals = f1Series.flatMap(se => se.pts.map(p => p[1])).filter(Number.isFinite);
  // Keep epoch 0 in view when it's near the curves (a fine-tune's parent); an
  // untrained network's score would flatten them, so it's named off chart instead.
  if (base && f1Vals.length && base.f1 >= Math.min(...f1Vals) - 0.08) f1Vals.push(base.f1);
  const fr = f1Range(f1Vals);
  lineChart(document.getElementById('lvF1Svg'), {
    x: X, y: fr.y, yTicks: fr.ticks, yFmt: fr.fmt, series: f1Series, vlines,
    refs: base ? [{ y: base.f1, label: `${B.long} ${base.f1.toFixed(2)}` }] : [], hover: HOVER_EP,
  });
  const f1Off = base && (base.f1 < fr.y[0] || base.f1 > fr.y[1]) ? ` · ${B.short} ${base.f1.toFixed(2)} (off chart)` : '';
  document.getElementById('lvF1Leg').innerHTML =
    `<span>${key(C.mint)}Key F1</span><span>${key(C.blue)}Move F1</span>${ghost ? `<span>${key(C.muted, true)}${escHtml(gName)}</span>` : ''}`;
  document.getElementById('lvF1Read').textContent = e
    ? `Epoch ${at} · key ${e.f1.toFixed(2)}${e.move != null ? ` · move ${e.move.toFixed(2)}` : ''}` +
      (g ? `  |  ${gName}: key ${g.f1.toFixed(2)}${g.move != null ? ` · move ${g.move.toFixed(2)}` : ''}` : '') + f1Off
    : (base ? `${B.long} · key ${base.f1.toFixed(2)}${base.move != null ? ` · move ${base.move.toFixed(2)}` : ''}` : '');

  // Aim error
  const aimVals = [...eps.map(p => p.aim), ...gp.map(p => p.aim)].filter(Number.isFinite);
  const aimTop = Math.max(5, Math.ceil((Math.max(...aimVals, 0) * 1.15) / 5) * 5);
  const aimStep = aimTop <= 10 ? 2 : aimTop <= 30 ? 5 : 10;
  const aimTicks = [];
  for (let t = 0; t <= aimTop; t += aimStep) aimTicks.push(t);
  const aimSeries = [];
  if (ghost) aimSeries.push({ pts: gp.map(p => [p.epoch, p.aim]), color: C.orange, opacity: 0.35, dash: '5 4', width: 1.6 });
  aimSeries.push({ pts: eps.map(p => [p.epoch, p.aim]), color: C.orange, dots: true, width: 2.4 });
  lineChart(document.getElementById('lvAimSvg'), {
    x: X, y: [0, aimTop], yTicks: aimTicks, yFmt: t => t + '%', series: aimSeries, vlines,
    refs: base && base.aim <= aimTop ? [{ y: base.aim, label: `${B.long} ${base.aim.toFixed(1)}%` }] : [], hover: HOVER_EP,
  });
  document.getElementById('lvAimLeg').innerHTML =
    `<span>${key(C.orange)}Mean aim error (lower is better)</span>${ghost ? `<span>${key(C.muted, true)}${escHtml(gName)}</span>` : ''}`;
  const offChart = base && base.aim > aimTop ? ` · ${B.short} ${base.aim.toFixed(1)}% (off chart)` : '';
  document.getElementById('lvAimRead').textContent = e
    ? `Epoch ${at} · ${e.aim.toFixed(1)}%${g ? `  |  ${gName}: ${g.aim.toFixed(1)}%` : ''}${offChart}`
    : (base ? `${B.long} · ${base.aim.toFixed(1)}%` : '');

  // Pick score
  const picks = eps.filter(p => p.pick != null);
  document.getElementById('lvPickCard').style.display = picks.length ? 'block' : 'none';
  if (picks.length) {
    let lo = Math.min(...picks.map(p => p.pick)), hi = Math.max(...picks.map(p => p.pick));
    const pad = Math.max(0.02, (hi - lo) * 0.12);
    lo -= pad; hi += pad;
    const stepP = niceStep((hi - lo) * 1000, 4) / 1000;
    const ticks = [];
    for (let t = Math.ceil(lo / stepP) * stepP; t <= hi + 1e-9; t += stepP) ticks.push(+t.toFixed(4));
    lineChart(document.getElementById('lvPickSvg'), {
      height: 150, x: X, y: [lo, hi], yTicks: ticks, yFmt: t => t.toFixed(stepP < 0.01 ? 3 : 2),
      series: [{ pts: eps.map(p => [p.epoch, p.pick]), color: C.purple, dots: true }],
      stars: picks.filter(p => p.best).map(p => [p.epoch, p.pick]), vlines,
      refs: lo < 0 && hi > 0 ? [{ y: 0, label: '0' }] : [], hover: HOVER_EP,
    });
    document.getElementById('lvPickRead').textContent = e?.pick != null
      ? `Epoch ${at} · pick ${e.pick.toFixed(3)}${e.best ? ' ★ new best' : ''}`
      : 'This picks the saved epoch. Higher is better. ★ marks a new best.';
  }
  renderLiveLoss(S, { ghost, gp, gName, X, vlines, at, e, g, key });
}

// --- Loss: training vs valid, to spot overfitting ---

const LOSS_COLORS = { train: C.blue, valid: '#f78fd0' };
const LOSS_RANGE = vals => fitRange(vals, 0, Infinity, 0.02);
const fmtLoss = v => (v == null ? '—' : v.toFixed(3));

// Overfitting: valid loss rising while training loss falls, epoch after epoch,
// up to the latest epoch. Returns { since, epochs } when it held for at least
// `min` epochs in a row (`since` is the epoch with the lowest valid loss before
// the climb), else null. `pts` are [{ epoch, train, valid }] in epoch order.
function overfitSince(pts, min = 2) {
  const real = pts.filter(p => p.train != null && p.valid != null);
  let n = 0;
  for (let i = real.length - 1; i > 0; i--) {
    const cur = real[i], prev = real[i - 1];
    if (cur.epoch !== prev.epoch + 1 || !(cur.valid > prev.valid && cur.train < prev.train)) break;
    n++;
  }
  return n >= min ? { since: real[real.length - 1 - n].epoch, epochs: n } : null;
}

function lossPartsText(parts) {
  const names = Object.keys(parts || {});
  return names.length > 1 ? ` (${names.map(k => `${k} ${parts[k].toFixed(3)}`).join(', ')})` : '';
}

function renderLiveLoss(S, { ghost, gp, gName, X, vlines, at, e, g, key }) {
  const card = document.getElementById('lvLossCard');
  if (!card) return;
  const eps = S.eps;
  const base = LIVE.base;
  const svg = document.getElementById('lvLossSvg');
  const read = document.getElementById('lvLossRead');
  const note = document.getElementById('lvLossNote');
  const leg = document.getElementById('lvLossLeg');
  const logged = eps.some(p => p.trainLoss != null || p.validLoss != null);
  if (!logged) {
    // Old jobs ran before the trainer logged losses; say so once there are epochs to compare.
    card.style.display = eps.length ? 'block' : 'none';
    svg.style.display = 'none';
    leg.innerHTML = '';
    note.hidden = true;
    read.textContent = 'Not logged for this job: it ran before the trainer logged training and valid loss.';
    return;
  }
  card.style.display = 'block';
  svg.style.display = '';
  const ghostPts = gp.filter(p => p.valid_loss != null);
  const series = [];
  if (ghost && ghostPts.length) {
    series.push({ pts: gp.map(p => [p.epoch, p.valid_loss ?? null]), color: LOSS_COLORS.valid, opacity: 0.35, dash: '5 4', width: 1.6 });
  }
  series.push({ pts: eps.map(p => [p.epoch, p.trainLoss]), color: LOSS_COLORS.train, dots: true, width: 2 });
  series.push({ pts: eps.map(p => [p.epoch, p.validLoss]), color: LOSS_COLORS.valid, dots: true, width: 2.4 });
  const vals = series.flatMap(se => se.pts.map(p => p[1])).filter(Number.isFinite);
  if (base?.validLoss != null && vals.length && base.validLoss <= Math.max(...vals) * 1.25) vals.push(base.validLoss);
  const r = LOSS_RANGE(vals);
  const B = baseWords(S.cmd);
  const saved = S.leader && S.leader.validLoss != null ? [[S.leader.epoch, S.leader.validLoss]] : [];
  lineChart(svg, {
    height: 180, x: X, y: r.y, yTicks: r.ticks, yFmt: r.fmt, series, vlines, stars: saved,
    refs: base?.validLoss != null ? [{ y: base.validLoss, label: `${B.long} ${base.validLoss.toFixed(3)}` }] : [],
    hover: HOVER_EP,
  });
  leg.innerHTML = `<span>${key(LOSS_COLORS.train)}Train (mean over the epoch)</span><span>${key(LOSS_COLORS.valid)}Valid</span>` +
    (ghost && ghostPts.length ? `<span>${key(C.muted, true)}${escHtml(gName)} valid</span>` : '');
  const off = base?.validLoss != null && (base.validLoss < r.y[0] || base.validLoss > r.y[1])
    ? ` · ${B.short} ${base.validLoss.toFixed(3)} (off chart)` : '';
  if (e && (e.trainLoss != null || e.validLoss != null)) {
    const gap = e.trainLoss != null && e.validLoss != null ? e.validLoss - e.trainLoss : null;
    read.textContent = `Epoch ${at} · train ${fmtLoss(e.trainLoss)}${lossPartsText(e.trainParts)} · valid ${fmtLoss(e.validLoss)}` +
      `${lossPartsText(e.validParts)}${gap != null ? ` · gap ${gap >= 0 ? '+' : ''}${gap.toFixed(3)}` : ''}` +
      (g?.valid_loss != null ? `  |  ${gName}: valid ${g.valid_loss.toFixed(3)}` : '') + off;
  } else read.textContent = 'Lower is better. Valid loss climbing while train loss keeps falling means the model is memorizing its training runs.' + off;
  const over = overfitSince(eps.map(p => ({ epoch: p.epoch, train: p.trainLoss, valid: p.validLoss })));
  note.hidden = !over;
  if (over) {
    note.textContent = `Valid loss rising while train loss falls since epoch ${over.since} (${over.epochs} epochs in a row) → overfitting. ` +
      'More epochs are unlikely to help; the saved epoch is picked by the pick score, not the loss.';
  }
}

function renderEpochTable(S) {
  const leaderEp = S.leader?.epoch;
  const leadWord = !S.running && LIVE.savedEpoch != null ? 'saved' : 'leading';
  const fmt = (v, f) => (v == null ? '<span style="color:var(--muted)">—</span>' : f(v));
  const row = (e, isBase) => `<tr data-ep="${isBase ? '' : e.epoch}" class="${isBase ? 'base' : ''}${e.epoch === leaderEp && !isBase ? ' leader' : ''}${!isBase && e.epoch === HOVER_EP ? ' hover' : ''}">
      <td class="a-mono">${isBase ? (flag(S.cmd, 'from-model') ? 'Parent' : 'Before') : e.epoch}${!isBase && e.epoch === leaderEp ? `<span class="lv-tag-lead">${leadWord}</span>` : ''}</td>
      <td class="a-num" style="color:${C.mint}">${e.f1.toFixed(2)}</td>
      <td class="a-num">${fmt(e.move, v => v.toFixed(2))}</td>
      <td class="a-num" style="color:${C.orange}">${e.aim.toFixed(1)}%</td>
      <td class="a-num">${fmt(e.pick, v => v.toFixed(3))}${e.best ? ' <span class="star">★</span>' : ''}</td>
      <td class="a-num" style="color:var(--muted)">${e.secs != null ? e.secs.toFixed(1) + 's' : ''}</td>
    </tr>`;
  const body = document.getElementById('lvEpochBody');
  body.innerHTML = [...S.eps].reverse().map(e => row(e, false)).join('') + (LIVE.base ? row(LIVE.base, true) : '');
  body.querySelectorAll('tr').forEach(tr => {
    tr.onmouseenter = () => setHover(tr.dataset.ep ? Number(tr.dataset.ep) : null);
  });
  body.onmouseleave = () => setHover(null);
}

function renderLiveTags(S) {
  const card = document.getElementById('lvTagsCard');
  const latest = (S.last || LIVE.base)?.tags || [];
  if (!latest.length) { card.style.display = 'none'; return; }
  card.style.display = 'block';
  const baseTags = Object.fromEntries((LIVE.base?.tags || []).map(t => [t.tag, t]));
  const B = baseWords(S.cmd);
  document.getElementById('lvTagsBody').innerHTML = latest.map(t => {
    const hist = S.eps.map(e => e.tags.find(x => x.tag === t.tag));
    const b = baseTags[t.tag];
    const dMove = b?.move != null && t.move != null ? t.move - b.move : null;
    return `<tr${lowSampleAttrs(t.frames)}>
      <td class="a-mono">${escHtml(t.tag)}</td>
      <td class="a-num">${t.frames}</td>
      <td class="a-num">${t.move != null ? t.move.toFixed(0) + '%' : '—'}${dMove != null ? ` <span class="lv-delta ${dMove > 0 ? 'good' : dMove < 0 ? 'bad' : 'flat'}">${dMove >= 0 ? '+' : ''}${dMove.toFixed(0)} vs ${B.short}</span>` : ''}</td>
      <td style="width:22%">${sparkSvg(hist.map(h => h?.move ?? null), C.blue)}</td>
      <td class="a-num">${t.aim != null ? t.aim.toFixed(1) + '%' : '—'}</td>
      <td style="width:22%">${sparkSvg(hist.map(h => h?.aim ?? null), C.orange)}</td>
      <td>${keyEventsHtml(t.keys)}</td>
    </tr>`;
  }).join('');
}

function lowSampleAttrs(frames) {
  return frames < LOW_SAMPLE
    ? ` class="ia-low" title="Only ${frames} frame${frames === 1 ? '' : 's'} scored: too few for a reliable number"` : '';
}

// "Select 6/8 · elsewhere 2.1% (you 0.3%)": did the model press the tag's
// signature key in each tagged moment, and how often does it press it elsewhere.
function keyEventsHtml(keys) {
  if (!keys?.length) return '<span style="color:var(--muted)">—</span>';
  return keys.map(k => {
    const share = k.of ? k.hit / k.of : 0;
    const cls = share >= 0.8 ? 'good' : share >= 0.5 ? 'flat' : 'bad';
    return `<div style="white-space:nowrap"><span class="a-mono">${escHtml(actionLabel(k.key))}</span>
      <span class="lv-delta ${cls}">${k.hit}/${k.of}</span>
      <span style="color:var(--muted)">· elsewhere ${k.outside.toFixed(1)}% (you ${k.yours.toFixed(1)}%)</span></div>`;
  }).join('');
}

function renderSetup(S) {
  const { cmd } = S;
  const rows = [];
  const add = (k, v) => { if (v != null && v !== '') rows.push(`<dt>${escHtml(k)}</dt><dd>${escHtml(v)}</dd>`); };
  add('Train runs', (S.lesson ? [S.lesson + '-train'] : cmd.positional).map(shortRun).join('\n'));
  add('Valid (picks the epoch)', (S.lesson ? [S.lesson + '-validation'] : cmd.flags.valid || []).map(shortRun).join('\n') || 'none');
  add('Test (scored once)', (S.lesson ? [S.lesson] : cmd.flags.test || []).map(shortRun).join('\n') || 'none');
  add('Starts from', flag(cmd, 'from-model') || 'a fresh network');
  add('Saves to', S.out);
  if (LIVE.header) {
    const parts = LIVE.header.split(' | ');
    add('Device', parts[0].replace(/^Training on\s+/, ''));
    add('Network', parts.slice(1).filter(p => !/^lr=|steps per epoch/.test(p)).join('\n'));
    add('Learning rate', parts.find(p => p.startsWith('lr='))?.slice(3));
    add('Steps', parts.find(p => /steps per epoch/.test(p)));
  }
  const known = new Set(['valid', 'test', 'from-model', 'out', 'overwrite']);
  const other = Object.entries(cmd.flags).filter(([k]) => !known.has(k))
    .map(([k, v]) => `--${k}${v.length ? ' ' + v.join(' ') : ''}`);
  add('Options', other.join('\n'));
  document.getElementById('lvSetup').innerHTML = rows.join('');
}

function ciRow(label, sc, max, fmt, color) {
  if (!sc) return '';
  const W = 200;
  const x = v => (Math.min(max, Math.max(0, v)) / max) * W;
  const range = sc.lo != null
    ? `<rect x="${x(sc.lo)}" y="5" width="${Math.max(3, x(sc.hi) - x(sc.lo))}" height="6" rx="2" fill="${color}" fill-opacity="0.35"/>` : '';
  return `<div class="lv-res-row">
    <span style="color:var(--muted)">${label}</span>
    <svg viewBox="0 0 ${W} 16" preserveAspectRatio="none" style="width:100%;height:16px">
      <rect x="0" y="7" width="${W}" height="2" rx="1" fill="${C.border}"/>${range}
      <circle cx="${x(sc.v)}" cy="8" r="4" fill="${color}"/></svg>
    <span class="a-mono"><strong>${fmt(sc.v)}</strong>${sc.lo != null ? ` <span style="color:var(--muted)">[${fmt(sc.lo)}–${fmt(sc.hi)}]</span>` : ''}</span>
  </div>`;
}

function renderResults(S) {
  const card = document.getElementById('lvResults');
  if (!LIVE.saved) { card.style.display = 'none'; return; }
  card.style.display = 'block';
  const aimMax = Math.max(5, ...[LIVE.saved, LIVE.test].flatMap(s => s?.aim ? [s.aim.hi ?? s.aim.v] : []).map(v => v * 1.3));
  const block = (title, note, sc) => `<div class="lv-res-block">
    <div style="font-weight:700">${title}</div><div class="a-sub">${note}</div>
    ${ciRow('Key F1', sc.f1, 1, v => v.toFixed(2), C.mint)}
    ${ciRow('Move F1', sc.move, 1, v => v.toFixed(2), C.blue)}
    ${ciRow('Aim error', sc.aim, aimMax, v => v.toFixed(1) + '%', C.orange)}
  </div>`;
  card.innerHTML = `
    <div class="a-head">
      <div><div class="a-title">Saved epoch ${LIVE.savedEpoch ?? '?'}${S.out ? ` → ${escHtml(S.out)}` : ''}</div>
      <div class="a-sub">${escHtml((LIVE.savedLine || '').match(/\(([^)]*)\)/)?.[1] || '')}</div></div>
    </div>
    <div class="lv-results">
      ${block('Valid', 'Picked the epoch, so it runs high', LIVE.saved)}
      ${LIVE.test ? block('Test', `Never used to pick the epoch${LIVE.test.frames ? ` · ${LIVE.test.frames} frames` : ''}`, LIVE.test)
        : '<div class="lv-res-block" style="color:var(--muted)">No test run. Mark a run <strong>Test</strong> to get a score that didn\'t pick the epoch.</div>'}
    </div>`;
}
