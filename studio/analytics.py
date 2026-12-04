"""Training logs, saved epochs, and evaluation metrics for Studio."""

import math
from pathlib import Path
import re
import shlex

from action_schema import DEFAULT_SCHEMA
from studio.catalog import ROOT, list_models
from studio.reports import list_reports
from training_events import decode_training_event

EPOCH_RE = re.compile(
    r"^(Before learning|Epoch\s+(\d+))\s*\|\s*key F1\s+([0-9.]+)(?:\s*\(move\s+([0-9.]+)\))?(?:\s*\([^)]*\))?\s*\|\s*mean aim error\s+([0-9.]+)%(.*)$"
)
CI_F1_RE = re.compile(r"key F1\s+([0-9.]+)\s*\[([0-9.]+)-([0-9.]+)\]")
CI_AIM_RE = re.compile(r"mean aim error\s+([0-9.]+)%\s*\[([0-9.]+)-([0-9.]+)\]")
# Per-tag parts of an epoch line (see policy.eval.Score.summary).
TAG_PART_RE = re.compile(r"^\[(.+)\]\s+(\d+) frames,(?: movement match\s+([0-9.]+)%,)? aim error\s+([0-9.]+)%")
TAG_KEY_RE = re.compile(r"^\[(.+)\]\s+(\S+) in (\d+)/(\d+) events, outside ([0-9.]+)% \(you ([0-9.]+)%\)")
SAVED_EPOCH_RE = re.compile(r"^Saved epoch (\d+)")
# The loss part of an epoch line (see policy.eval.loss_text), when the trainer logged it:
# "loss train 1.2345 (keys 0.5 move 0.3 aim 0.4345) valid 1.4 (keys 0.6 move 0.4 aim 0.4)".
LOSS_SIDE_RE = re.compile(r"\b(train|valid)\s+(-?[0-9.]+(?:e[-+]?\d+)?)(?:\s*\(([^)]*)\))?")
LOSS_TERM_RE = re.compile(r"([A-Za-z_]+)\s+(-?[0-9.]+(?:e[-+]?\d+)?)")


def epoch_losses(line):
    """{"train": (total, {term: value}), "valid": (...)} from an epoch line; {} for lines from before losses were logged."""
    for part in line.split(" | ")[1:]:
        part = part.strip()
        if part.startswith("loss "):
            return {
                side: (float(total), {name: float(v) for name, v in LOSS_TERM_RE.findall(terms or "")})
                for side, total, terms in LOSS_SIDE_RE.findall(part[5:])
            }
    return {}


def epoch_tags(line):
    """The bookmark-tag scores on one epoch line."""
    tags = {}
    for part in line.split(" | ")[1:]:
        part = part.strip()
        if match := TAG_PART_RE.match(part):
            tags[match.group(1)] = {
                "tag": match.group(1), "frames": int(match.group(2)),
                "move": float(match.group(3)) if match.group(3) is not None else None, "aim": float(match.group(4)), "keys": [],
            }
        elif (match := TAG_KEY_RE.match(part)) and match.group(1) in tags:
            tags[match.group(1)]["keys"].append({
                "key": match.group(2), "hit": int(match.group(3)), "of": int(match.group(4)),
                "outside": float(match.group(5)), "yours": float(match.group(6)),
            })
    return list(tags.values())


def training_metrics(lines):
    metrics = []
    for line in lines:
        event = decode_training_event(line)
        if event:
            if event["kind"] == "epoch" and isinstance(event.get("metrics"), dict):
                metrics.append(event["metrics"])
            continue
        match = EPOCH_RE.match(line)
        if match:
            losses = epoch_losses(line)
            train, valid = losses.get("train"), losses.get("valid")
            metrics.append({
                "epoch": int(match.group(2) or 0),
                "f1": float(match.group(3)),
                "move": float(match.group(4)) if match.group(4) is not None else None,
                "aim": float(match.group(5)),
                "best": "★" in match.group(6),
                # None for jobs logged before the trainer printed losses.
                "train_loss": train[0] if train else None,
                "valid_loss": valid[0] if valid else None,
                "train_loss_parts": train[1] if train else None,
                "valid_loss_parts": valid[1] if valid else None,
            })
    return metrics


def cmd_arg(cmd, flag):
    try:
        tokens = shlex.split(cmd)
    except ValueError:
        return None
    for i, tok in enumerate(tokens):
        if tok == flag and i + 1 < len(tokens):
            return tokens[i + 1]
        if tok.startswith(flag + "="):
            return tok.split("=", 1)[1]
    return None


def _parse_ci(text):
    if not text:
        return None
    m_f1 = CI_F1_RE.search(text)
    m_aim = CI_AIM_RE.search(text)
    if not m_f1 and not m_aim:
        return None
    out = {}
    if m_f1:
        out["f1"] = [float(m_f1.group(1)), float(m_f1.group(2)), float(m_f1.group(3))]
    if m_aim:
        out["aim"] = [float(m_aim.group(1)), float(m_aim.group(2)), float(m_aim.group(3))]
    return out


def _result_ci(event, line):
    if event is None:
        return _parse_ci(line)
    scores = event.get("scores") or {}
    return {
        name: [value["v"], value["lo"], value["hi"]]
        for name in ("f1", "aim")
        if (value := scores.get(name)) and value.get("lo") is not None and value.get("hi") is not None
    } or None


def _collect_train_jobs(store, model_by_path):
    train_jobs = []
    with store.connect() as db:
        rows = db.execute(
            """SELECT id, kind, command, exit_code, stopping, created_at
               FROM jobs WHERE kind IN ('train', 'lesson')
               ORDER BY id DESC LIMIT 30"""
        ).fetchall()
        for row in rows:
            jid = row["id"]
            lines = [
                r[0] for r in db.execute(
                    "SELECT line FROM output WHERE job_id = ? ORDER BY line_number", (jid,)
                )
            ]
            pts = training_metrics(lines)
            if not pts:
                continue
            plan, saved_event, test_event = None, None, None
            for line in lines:
                if (event := decode_training_event(line)) is None:
                    continue
                if event["kind"] == "plan":
                    plan = event
                elif event["kind"] == "saved":
                    saved_event = event
                elif event["kind"] == "test":
                    test_event = event
            header = plan["text"] if plan else next((l for l in lines if l.startswith("Training on ")), "")
            saved_line = saved_event["text"] if saved_event else next((l for l in reversed(lines) if l.startswith("Saved epoch ")), None)
            test_line = test_event["text"] if test_event else next((l for l in reversed(lines) if l.startswith("Test (")), None)
            out_path = cmd_arg(row["command"], "--out")
            label = Path(out_path).name if out_path else f"Job #{jid}"
            if row["kind"] == "lesson":
                destination = Path(out_path or "runs/first-lesson")
                label = destination.name
                out_path = str(destination / "practice.pt")
            target_ep = cmd_arg(row["command"], "--epochs")
            m_steps = re.search(r"(\d+) steps per epoch, (\d+) in all", header)
            if not target_ep and m_steps and int(m_steps.group(1)):
                target_ep = str(round(int(m_steps.group(2)) / int(m_steps.group(1))))
            # The job's own header is the truth; the model file at --out may since
            # have been overwritten by another run (or deleted).
            steps_per_epoch = plan.get("steps_per_epoch") if plan else (int(m_steps.group(1)) if m_steps and int(m_steps.group(1)) else None)
            if steps_per_epoch is None:
                model = None
                if out_path:
                    resolved = (store.directory(jid) / out_path).resolve()
                    if resolved.is_relative_to(ROOT):
                        model = model_by_path.get(resolved.relative_to(ROOT).as_posix())
                last_hist = (model["training_history"][-1] if model and model.get("training_history") else None)
                if last_hist and last_hist.get("examples_per_epoch") and last_hist.get("batch_size"):
                    steps_per_epoch = max(1, math.ceil(last_hist["examples_per_epoch"] / last_hist["batch_size"]))
            # Tag scores from the saved epoch, or the latest epoch while running.
            saved = SAVED_EPOCH_RE.match(saved_line or "") if saved_event is None else None
            saved_epoch = saved_event.get("epoch") if saved_event else (int(saved.group(1)) if saved else None)
            selected_point = next((point for point in pts if point["epoch"] == saved_epoch), pts[-1])
            tags = selected_point.get("tags")
            if tags is None:
                epoch_lines = [(line, match) for line in lines if (match := EPOCH_RE.match(line))]
                tag_line = next(
                    (line for line, match in epoch_lines if int(match.group(2) or 0) == saved_epoch),
                    epoch_lines[-1][0] if epoch_lines else "",
                )
                tags = epoch_tags(tag_line)
            else:
                # Analytics shows scored tags; Live also shows zero-eligible-frame entries.
                tags = [tag for tag in tags if tag["frames"] > 0]
            if plan:
                arch = f"GRU({plan['gru_dim']})" if plan.get("gru_dim") else "No-GRU"
                target_epochs = plan.get("epochs") or pts[-1]["epoch"]
            else:
                m_gru = re.search(r"GRU\((\d+)\)", header)
                arch = f"GRU({m_gru.group(1)})" if m_gru else ("No-GRU" if "no-GRU" in header else "Policy")
                target_epochs = int(target_ep) if target_ep and target_ep.isdigit() else pts[-1]["epoch"]
            train_jobs.append({
                "id": jid,
                "kind": row["kind"],
                "exit_code": row["exit_code"],
                "running": row["exit_code"] is None,
                "created_at": row["created_at"],
                "stopping": bool(row["stopping"]),
                "command": row["command"],
                "out": out_path,
                "label": label,
                "arch": arch,
                "action_schema": (plan or {}).get("action_schema", DEFAULT_SCHEMA.to_dict()),
                "header": header,
                "target_epochs": target_epochs,
                "steps_per_epoch": steps_per_epoch,
                "points": pts,
                "saved_line": saved_line,
                "saved_epoch": saved_epoch,
                "test_line": test_line,
                "valid_ci": _result_ci(saved_event, saved_line),
                "test_ci": _result_ci(test_event, test_line),
                "tags": tags,
            })
    return train_jobs


def analytics_payload(store):
    models = list_models()
    model_by_path = {m["path"]: m for m in models}
    return {
        "jobs": _collect_train_jobs(store, model_by_path),
        "models": models,
        "reports": list_reports(),
    }
