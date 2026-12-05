// URL routes, so a refresh or Back/Forward keeps your place:
//   /live[?job=<id>]
//   /play, /train
//   /analytics[?report=<name>]
//   /reviewer[/<run>][?frame=<number>]   (1-based, as shown on screen)
// The views update the URL through syncUrl(); the router applies a URL to the views.
const MAIN_VIEWS = ['live', 'play', 'train', 'analytics', 'reviewer'];
let applyingRoute = false;
let urlTimer = null;
// A page opened at a route (not bare /) shouldn't jump to the live view on load.
const LOADED_AT_ROUTE = parseRoute().view !== null;

function parseRoute(loc = window.location) {
  let parts;
  try { parts = loc.pathname.split('/').filter(Boolean).map(decodeURIComponent); }
  catch (e) { parts = []; }
  const query = new URLSearchParams(loc.search);
  const view = MAIN_VIEWS.includes(parts[0]) ? parts[0] : null;
  const frame = Number.parseInt(query.get('frame'), 10);
  return {
    view,
    run: view === 'reviewer' ? parts[1] || null : null,
    frame: Number.isFinite(frame) && frame >= 1 ? frame - 1 : 0,
    report: view === 'analytics' ? query.get('report') : null,
    job: view === 'live' ? Number.parseInt(query.get('job'), 10) || null : null,
  };
}

function currentUrl() {
  if (MAIN_VIEW === 'reviewer' && ACTIVE_RUN) {
    const frame = RUN_DATA ? `?frame=${IDX + 1}` : '';
    return `/reviewer/${encodeURIComponent(ACTIVE_RUN)}${frame}`;
  }
  if (MAIN_VIEW === 'live') {
    const job = document.getElementById('jobSelect').value;
    return job ? `/live?job=${encodeURIComponent(job)}` : '/live';
  }
  if (MAIN_VIEW === 'analytics' && ACTIVE_REPORT && document.getElementById('aReportsCard').open) {
    return `/analytics?report=${encodeURIComponent(ACTIVE_REPORT)}`;
  }
  return '/' + MAIN_VIEW;
}

// Moving to another page adds a history entry; changes within a page (the
// frame while scrubbing, the open report) replace it, batched so playback
// doesn't hit the browser's history rate limit.
function syncUrl() {
  const url = currentUrl();
  const path = url.split('?')[0];
  if (!applyingRoute && path !== window.location.pathname) {
    clearTimeout(urlTimer);
    urlTimer = null;
    history.pushState(null, '', url);
    return;
  }
  if (urlTimer) return;
  urlTimer = setTimeout(() => {
    urlTimer = null;
    const latest = currentUrl();
    if (latest !== window.location.pathname + window.location.search) {
      history.replaceState(null, '', latest);
    }
  }, 250);
}

async function applyRoute(loc = window.location) {
  const route = parseRoute(loc);
  const view = route.view || 'analytics';
  if (route.report && route.report !== ACTIVE_REPORT) {
    ACTIVE_REPORT = route.report;
    if (REPORT_LIST.length) applyReportsList(REPORT_LIST);
  }
  // A linked report should be visible, not folded away.
  if (route.report) document.getElementById('aReportsCard').open = true;
  if (view === 'live' && String(route.job || '') !== document.getElementById('jobSelect').value) {
    selectLiveJob(route.job);
    // Before the first connection the startup code below connects with it.
    if (JOB_EVENTS) connectEvents();
  }
  applyingRoute = true;
  try {
    if (view === 'reviewer' && route.run && route.run === ACTIVE_RUN && RUN_DATA) {
      setMainView('reviewer');
      goTo(route.frame);
      return;
    }
    if (!(view === 'reviewer' && route.run)) {
      setMainView(view);
      return;
    }
  } finally {
    applyingRoute = false;
  }
  if (!STATE) {
    try { await refreshState(); } catch (e) { toast(e.message, true); }
  }
  await openRun(route.run, route.frame);
  if (ACTIVE_RUN !== route.run) {
    // The run is gone or unreadable; land on the empty Reviewer instead.
    applyingRoute = true;
    try { setMainView('reviewer'); } finally { applyingRoute = false; }
    history.replaceState(null, '', currentUrl());
  }
}

window.addEventListener('popstate', () => applyRoute());

(() => {
  const route = parseRoute();
  if (!route.view) history.replaceState(null, '', '/analytics');
  // setMainView('analytics') loads analytics; the other views still want it.
  if (route.view && route.view !== 'analytics') loadAnalytics();
  applyRoute();
  connectEvents();
})();
