"""Markdown report discovery and reading under reports/."""

from project_settings import REPORTS_DIR
from studio.catalog import safe_name


def _report_title(path, text=None):
    if text is None:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")[:1024]
        except OSError:
            return path.stem
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("#"):
            title = s.lstrip("#").strip()
            if title:
                return title
    return path.stem


def _iter_report_files():
    if not REPORTS_DIR.is_dir():
        return
    for child in REPORTS_DIR.glob("*.md"):
        if child.name.lower() != "readme.md":
            yield child


def reports_sig():
    items = []
    for child in _iter_report_files():
        try:
            st = child.stat()
            items.append((child.name, st.st_mtime_ns, st.st_size))
        except OSError:
            continue
    items.sort()
    return tuple(items)


def list_reports():
    out = []
    for child in _iter_report_files():
        try:
            st = child.stat()
            head = child.read_text(encoding="utf-8", errors="replace")[:1024]
            out.append({
                "name": child.name,
                "title": _report_title(child, head),
                "mtime": st.st_mtime,
                "bytes": st.st_size,
            })
        except OSError:
            continue
    out.sort(key=lambda r: r["mtime"], reverse=True)
    return out


def read_report(name):
    clean = safe_name(name)
    if not clean.endswith(".md"):
        raise ValueError("Only .md report files are supported.")
    path = REPORTS_DIR / clean
    if not path.is_file():
        raise ValueError(f"Report not found: {clean}")
    content = path.read_text(encoding="utf-8", errors="replace")
    st = path.stat()
    return {
        "name": clean,
        "title": _report_title(path, content),
        "mtime": st.st_mtime,
        "bytes": st.st_size,
        "content": content,
    }
