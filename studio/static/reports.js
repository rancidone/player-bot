// --- Custom Markdown Reports (reports/*.md) ---
function mdInline(text) {
  let s = escHtml(text);
  s = s.replace(/`([^`]+)`/g, '<code>$1</code>');
  s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/\*([^*]+)\*/g, '<em>$1</em>');
  s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
  return s;
}

function renderMarkdown(md) {
  const lines = String(md || '').replace(/\r\n/g, '\n').split('\n');
  let html = '';
  let i = 0;
  const splitRow = l => l.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map(c => c.trim());
  const isSep = l => /^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$/.test(l);

  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }
    // Fenced code
    if (line.trim().startsWith('```')) {
      const buf = [];
      i++;
      while (i < lines.length && !lines[i].trim().startsWith('```')) { buf.push(lines[i]); i++; }
      i++;
      html += `<pre><code>${escHtml(buf.join('\n'))}</code></pre>`;
      continue;
    }
    // GFM Table
    if (line.includes('|') && i + 1 < lines.length && isSep(lines[i + 1])) {
      const headers = splitRow(line);
      i += 2;
      const bodyRows = [];
      while (i < lines.length && lines[i].includes('|') && lines[i].trim()) {
        bodyRows.push(splitRow(lines[i]));
        i++;
      }
      html += '<div class="a-tbl-wrap"><table class="md-sortable"><thead><tr>' +
        headers.map(h => `<th>${mdInline(h)}</th>`).join('') +
        '</tr></thead><tbody>' +
        bodyRows.map(r => '<tr>' + headers.map((_, ci) => `<td>${mdInline(r[ci] ?? '')}</td>`).join('') + '</tr>').join('') +
        '</tbody></table></div>';
      continue;
    }
    // Headings
    const hm = line.match(/^(#{1,4})\s+(.*)$/);
    if (hm) {
      const lvl = hm[1].length;
      html += `<h${lvl}>${mdInline(hm[2])}</h${lvl}>`;
      i++;
      continue;
    }
    // Horizontal rule
    if (/^\s*([-*_])\1{2,}\s*$/.test(line)) { html += '<hr style="border:none;border-top:1px solid var(--border);margin:10px 0"/>'; i++; continue; }
    // Blockquote
    if (line.trim().startsWith('>')) {
      const buf = [];
      while (i < lines.length && lines[i].trim().startsWith('>')) {
        buf.push(lines[i].trim().replace(/^>\s?/, ''));
        i++;
      }
      html += `<blockquote>${buf.map(mdInline).join('<br/>')}</blockquote>`;
      continue;
    }
    // Unordered list
    if (/^\s*[-*+]\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*[-*+]\s+/, ''));
        i++;
      }
      html += '<ul>' + items.map(it => `<li>${mdInline(it)}</li>`).join('') + '</ul>';
      continue;
    }
    // Ordered list
    if (/^\s*\d+\.\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*\d+\.\s+/, ''));
        i++;
      }
      html += '<ol>' + items.map(it => `<li>${mdInline(it)}</li>`).join('') + '</ol>';
      continue;
    }
    // Paragraph
    const pbuf = [];
    while (i < lines.length && lines[i].trim() && !lines[i].trim().startsWith('#') && !lines[i].trim().startsWith('```') && !lines[i].trim().startsWith('>') && !/^\s*[-*+]\s+/.test(lines[i]) && !(lines[i].includes('|') && i + 1 < lines.length && isSep(lines[i + 1]))) {
      pbuf.push(lines[i]);
      i++;
    }
    html += `<p>${mdInline(pbuf.join(' '))}</p>`;
  }
  return html;
}

function makeMdTablesSortable(container) {
  container.querySelectorAll('table.md-sortable').forEach(tbl => {
    const ths = tbl.querySelectorAll('thead th');
    ths.forEach((th, colIdx) => {
      let dir = -1;
      th.onclick = () => {
        dir *= -1;
        const tbody = tbl.querySelector('tbody');
        const trs = [...tbody.querySelectorAll('tr')];
        trs.sort((a, b) => {
          const ta = (a.children[colIdx]?.textContent || '').trim();
          const tb = (b.children[colIdx]?.textContent || '').trim();
          const na = parseFloat(ta.replace(/[^0-9.-]/g, ''));
          const nb = parseFloat(tb.replace(/[^0-9.-]/g, ''));
          if (!Number.isNaN(na) && !Number.isNaN(nb) && /^[+-]?[\d.,%x×s]+$/i.test(ta.replace(/\s+/g, ''))) {
            return (na - nb) * dir;
          }
          return ta.localeCompare(tb) * dir;
        });
        tbody.replaceChildren(...trs);
      };
    });
  });
}

function applyReportsList(reports) {
  REPORT_LIST = reports || [];
  document.getElementById('aReportMeta').textContent = `${REPORT_LIST.length} report${REPORT_LIST.length === 1 ? '' : 's'}`;
  const pills = document.getElementById('aReportPills');
  if (!REPORT_LIST.length) {
    ACTIVE_REPORT = null;
    pills.innerHTML = '';
    document.getElementById('aReportBody').innerHTML =
      `<span style="color:var(--muted)">No reports yet. Drop any <span class="a-mono">.md</span> file into <span class="a-mono">reports/</span> (see <span class="a-mono">reports/README.md</span>).</span>`;
    return;
  }
  if (!ACTIVE_REPORT || !REPORT_LIST.some(r => r.name === ACTIVE_REPORT)) {
    ACTIVE_REPORT = REPORT_LIST[0].name;
  }
  pills.innerHTML = REPORT_LIST.map(r => `
    <button class="rep-pill ${r.name === ACTIVE_REPORT ? 'active' : ''}" data-rname="${escHtml(r.name)}">${escHtml(r.title)}</button>
  `).join('');
  pills.querySelectorAll('.rep-pill').forEach(btn => {
    btn.onclick = () => {
      ACTIVE_REPORT = btn.dataset.rname;
      applyReportsList(REPORT_LIST);
      syncUrl();
    };
  });
  openReport(ACTIVE_REPORT);
}

async function openReport(name) {
  if (!name) return;
  try {
    const rep = await api(`/api/reports/${encodeURIComponent(name)}`);
    if (ACTIVE_REPORT !== name) return;
    const body = document.getElementById('aReportBody');
    body.style.color = 'var(--text)';
    body.innerHTML = renderMarkdown(rep.content);
    makeMdTablesSortable(body);
  } catch (e) {
    document.getElementById('aReportBody').textContent = `Could not load ${name}: ${e.message}`;
  }
}
