/* The canvas and tooltip read their view from the reviewer. Edits and seeking stay there. */
const ReviewerTimeline = (() => {
  const LANES = { bm: [0, 6], ctl: [7, 23], flag: [24, 29], ev: [30, 36] };
  const POLICY_LANES = { ...LANES, ctl: [7, 19], dis: [20, 23] };

  function controlColor(row) {
    if (row.teacher === true || row.edited) return '#78fcd7';
    if (row.teacher === false) return row.keys.length ? '#ffad63' : '#573d29';
    return row.keys.length ? '#4978b8' : '#26344d';
  }

  function drawBase(base, run, width, height, dpr, modelMark, disagreementColor) {
    const ctx = base.getContext('2d');
    const rows = run.rows;
    const marks = rows.map(modelMark);
    const lanes = marks.some(mark => mark !== null) ? POLICY_LANES : LANES;
    const x = frame => frame / rows.length * width;
    const lane = (name, start, end) => {
      const [top, bottom] = lanes[name];
      ctx.fillRect(start, top, Math.max(1 / dpr, end - start), bottom - top);
    };
    // Adjacent frames with the same color share a rectangle.
    const drawRuns = (items, color, name) => {
      let start = 0, previous = color(items[0]);
      for (let i = 1; i <= items.length; i++) {
        const next = i < items.length ? color(items[i]) : null;
        if (next === previous) continue;
        if (previous) {
          ctx.fillStyle = previous;
          lane(name, x(start), x(i));
        }
        start = i;
        previous = next;
      }
    };
    // Stretch the original 36px lane layout to the canvas height.
    ctx.scale(dpr, dpr * height / 36);
    ctx.fillStyle = '#12151f';
    ctx.fillRect(0, 0, width, 36);
    drawRuns(rows, controlColor, 'ctl');
    drawRuns(rows, row => row.bad ? '#ff6b7a' : row.skip ? '#6b7290' : null, 'flag');
    if (lanes.dis) {
      drawRuns(marks, mark => mark === null ? null : mark ? disagreementColor : 'rgba(255,209,102,0.16)', 'dis');
    }
    ctx.fillStyle = 'rgba(179,140,255,0.4)';
    for (const bookmark of run.auto_bookmarks) lane('bm', x(bookmark.start), x(bookmark.end + 1));
    ctx.fillStyle = '#b38cff';
    for (const bookmark of run.bookmarks) lane('bm', x(bookmark.start), x(bookmark.end + 1));
    const [eventTop, eventBottom] = lanes.ev;
    rows.forEach((row, index) => {
      if (!row.events?.length) return;
      ctx.fillStyle = 'rgba(230,235,255,0.75)';
      ctx.fillRect(Math.round((x(index) + x(index + 1)) / 2) - 0.5, eventTop, 1.5, eventBottom - eventTop);
    });
  }

  // Bars, playhead, hover, and click share the same frame boundaries.
  function frameAt(clientX, bounds, frameCount) {
    if (!bounds.width || !frameCount) return null;
    const fraction = Math.max(0, Math.min(1, (clientX - bounds.left) / bounds.width));
    return Math.min(frameCount - 1, Math.floor(fraction * frameCount));
  }

  function attach({ canvas, tooltip, readRun, readOverlay, modelMark, disagreementColor, describeFrame, seek }) {
    const document = canvas.ownerDocument;
    const browser = document.defaultView;
    let base = null;

    function invalidate() {
      base = null;
    }

    function draw() {
      const run = readRun();
      const width = canvas.clientWidth, height = canvas.clientHeight;
      if (!run?.rows.length || !width || !height) return;
      const dpr = browser.devicePixelRatio || 1;
      const pixelWidth = Math.round(width * dpr), pixelHeight = Math.round(height * dpr);
      if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
        canvas.width = pixelWidth;
        canvas.height = pixelHeight;
        invalidate();
      }
      if (!base) {
        base = document.createElement('canvas');
        base.width = pixelWidth;
        base.height = pixelHeight;
        drawBase(base, run, width, height, dpr, modelMark, disagreementColor);
      }
      const ctx = canvas.getContext('2d');
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.drawImage(base, 0, 0);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const { index, selection } = readOverlay();
      const x = frame => frame / run.rows.length * width;
      if (selection) {
        const left = x(selection.start);
        const right = Math.max(left + 2, x(selection.end + 1));
        ctx.fillStyle = selection.bookmark ? 'rgba(179,140,255,0.28)' : 'rgba(106,168,255,0.3)';
        ctx.fillRect(left, 0, right - left, height);
        ctx.fillStyle = selection.bookmark ? '#d9c4ff' : '#a9ceff';
        ctx.fillRect(left, 0, 2, height);
        ctx.fillRect(right - 2, 0, 2, height);
        ctx.fillRect(left, 0, 6, 3);
        ctx.fillRect(right - 6, height - 3, 6, 3);
      }
      const playhead = x(index + 0.5);
      ctx.fillStyle = 'rgba(0,0,0,0.6)';
      ctx.fillRect(playhead - 2, 0, 4, height);
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(playhead - 1, 0, 2, height);
    }

    const eventFrame = (event, run) => frameAt(event.clientX, canvas.getBoundingClientRect(), run?.rows.length || 0);
    canvas.addEventListener('click', event => {
      const index = eventFrame(event, readRun());
      if (index !== null) seek(index);
    });
    canvas.addEventListener('mousemove', event => {
      const run = readRun();
      const index = eventFrame(event, run);
      if (index === null) return;
      tooltip.replaceChildren(...describeFrame(run, index).map(part => {
        const line = document.createElement('div');
        line.textContent = part;
        return line;
      }));
      tooltip.hidden = false;
      const stack = canvas.parentElement.getBoundingClientRect();
      const half = tooltip.offsetWidth / 2;
      const left = Math.max(0, Math.min(stack.width - tooltip.offsetWidth, event.clientX - stack.left - half));
      tooltip.style.left = `${left}px`;
    });
    canvas.addEventListener('mouseleave', () => { tooltip.hidden = true; });
    new browser.ResizeObserver(draw).observe(canvas);
    return { draw, invalidate };
  }

  return { attach };
})();
