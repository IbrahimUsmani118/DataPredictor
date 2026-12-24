"""Markdown and self-contained HTML reports for training results."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any


def _meta(result_or_meta: Any) -> dict[str, Any]:
    meta = getattr(result_or_meta, "metadata", result_or_meta)
    if not isinstance(meta, dict):
        raise ValueError("Expected a TrainResult or a metadata dict.")
    return meta


def _num(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def _comparison_rows(meta: dict[str, Any]) -> list[tuple[str, str, dict[str, Any], dict[str, Any]]]:
    rows = []
    for name, info in meta.get("comparison", {}).items():
        rows.append((name, info.get("role", ""), info.get("val", {}), info.get("test", {})))
    return rows


def render_markdown_report(result_or_meta: Any) -> str:
    """Render a training result (or its metadata dict) as Markdown."""
    m = _meta(result_or_meta)
    split = m.get("split", {})
    lines = [
        "# DataPredictor report",
        "",
        "## Summary",
        "",
        f"- Selected model: {m.get('selected_model')} (backend: {m.get('backend')})",
        f"- Target: {m.get('target_col')}",
        f"- Features: {', '.join(m.get('feature_cols', []))}",
    ]
    dropped = m.get("dropped_cols") or {}
    if dropped:
        lines.append("- Dropped columns: " + ", ".join(f"{c} ({r})" for c, r in dropped.items()))
    lines += ["", f"Verdict: {m.get('verdict', '')}", ""]

    lines += ["## Model and baseline comparison", "",
              "| model | role | val MAE | val RMSE | val R^2 | test MAE | test RMSE | test R^2 |",
              "|---|---|---|---|---|---|---|---|"]
    for name, role, val, test in _comparison_rows(m):
        label = f"{name} (selected)" if name == m.get("selected_model") else name
        lines.append(
            f"| {label} | {role} | {_num(val.get('mae'))} | {_num(val.get('rmse'))} | {_num(val.get('r2'))} "
            f"| {_num(test.get('mae'))} | {_num(test.get('rmse'))} | {_num(test.get('r2'))} |"
        )
    lines.append("")

    imp = m.get("feature_importance") or {}
    lines += ["## Top feature importances", ""]
    if imp.get("scores"):
        lines += ["| feature | importance | std |", "|---|---|---|"]
        for s in imp["scores"][:15]:
            lines.append(f"| {s['feature']} | {_num(s['importance'])} | {_num(s['std'])} |")
        lines += ["", imp.get("note", "")]
    else:
        lines.append(imp.get("note", "Not available."))
    lines.append("")

    lines += ["## Data profile and warnings", ""]
    profile = m.get("profile") or {}
    if profile:
        lines.append(
            f"Rows: {profile.get('n_rows')}, columns: {profile.get('n_cols')}, "
            f"duplicate rows: {profile.get('duplicate_rows')}"
        )
        lines.append("")
    warns = m.get("warnings") or []
    if warns:
        lines += [f"- [{w['level']}] {w['code']}: {w['message']}" for w in warns]
    else:
        lines.append("No warnings.")
    lines.append("")

    lines += ["## Reproducibility", "",
              f"- Seed: {m.get('seed')}",
              f"- Split sizes: train={split.get('train')}, validation={split.get('val')}, test={split.get('test')}",
              f"- Created: {m.get('created_at')}"]
    for k, v in (m.get("versions") or {}).items():
        lines.append(f"- {k}: {v}")
    lines.append("")
    return "\n".join(lines)


_CSS = """
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;color:#1f2328;line-height:1.5}
h1{border-bottom:2px solid #d0d7de;padding-bottom:.3rem}h2{margin-top:2rem;border-bottom:1px solid #d0d7de}
table{border-collapse:collapse;width:100%;margin:.5rem 0}th,td{border:1px solid #d0d7de;padding:.35rem .6rem;text-align:left}
th{background:#f6f8fa}tr.selected{background:#dafbe1;font-weight:600}.verdict{background:#f6f8fa;border-left:4px solid #0969da;padding:.6rem 1rem}
.bar-row{display:flex;align-items:center;margin:.2rem 0}.bar-label{width:30%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;padding-right:.5rem}
.bar-track{flex:1;background:#eaeef2;height:14px;border-radius:3px}.bar{background:#0969da;height:14px;border-radius:3px}
.bar-neg{background:#cf222e}.bar-val{width:6rem;text-align:right;padding-left:.5rem;font-variant-numeric:tabular-nums}
.warning{color:#9a6700}.error{color:#cf222e}.info{color:#57606a}code{background:#f6f8fa;padding:0 .25rem}
"""


def _e(value: Any) -> str:
    return html.escape(str(value), quote=True)


def render_html_report(result_or_meta: Any) -> str:
    """Render a training result (or metadata dict) as a self-contained HTML page."""
    m = _meta(result_or_meta)
    split = m.get("split", {})
    parts = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8">',
        "<title>DataPredictor report</title>",
        f"<style>{_CSS}</style></head><body>",
        "<h1>DataPredictor report</h1>",
        "<h2>Summary</h2><ul>",
        f"<li>Selected model: <code>{_e(m.get('selected_model'))}</code> (backend: {_e(m.get('backend'))})</li>",
        f"<li>Target: <code>{_e(m.get('target_col'))}</code></li>",
        f"<li>Features: {_e(', '.join(m.get('feature_cols', [])))}</li>",
    ]
    dropped = m.get("dropped_cols") or {}
    if dropped:
        parts.append("<li>Dropped columns: " + _e(", ".join(f"{c} ({r})" for c, r in dropped.items())) + "</li>")
    parts += ["</ul>", f'<p class="verdict">{_e(m.get("verdict", ""))}</p>']

    parts += ["<h2>Model and baseline comparison</h2>",
              "<table><tr><th>model</th><th>role</th><th>val MAE</th><th>val RMSE</th><th>val R^2</th>"
              "<th>test MAE</th><th>test RMSE</th><th>test R^2</th></tr>"]
    for name, role, val, test in _comparison_rows(m):
        sel = name == m.get("selected_model")
        label = _e(name) + (" (selected)" if sel else "")
        parts.append(
            f'<tr class="{"selected" if sel else ""}"><td>{label}</td><td>{_e(role)}</td>'
            f"<td>{_e(_num(val.get('mae')))}</td><td>{_e(_num(val.get('rmse')))}</td><td>{_e(_num(val.get('r2')))}</td>"
            f"<td>{_e(_num(test.get('mae')))}</td><td>{_e(_num(test.get('rmse')))}</td><td>{_e(_num(test.get('r2')))}</td></tr>"
        )
    parts.append("</table>")

    imp = m.get("feature_importance") or {}
    parts.append("<h2>Top feature importances</h2>")
    scores = imp.get("scores") or []
    if scores:
        top = scores[:15]
        max_abs = max((abs(s["importance"]) for s in top), default=0.0) or 1.0
        for s in top:
            width = 100.0 * abs(s["importance"]) / max_abs
            cls = "bar bar-neg" if s["importance"] < 0 else "bar"
            parts.append(
                f'<div class="bar-row"><div class="bar-label" title="{_e(s["feature"])}">{_e(s["feature"])}</div>'
                f'<div class="bar-track"><div class="{cls}" style="width:{width:.1f}%"></div></div>'
                f'<div class="bar-val">{_e(_num(s["importance"]))}</div></div>'
            )
        parts.append(f"<p>{_e(imp.get('note', ''))}</p>")
    else:
        parts.append(f"<p>{_e(imp.get('note', 'Not available.'))}</p>")

    parts.append("<h2>Data profile and warnings</h2>")
    profile = m.get("profile") or {}
    if profile:
        parts.append(
            f"<p>Rows: {_e(profile.get('n_rows'))}, columns: {_e(profile.get('n_cols'))}, "
            f"duplicate rows: {_e(profile.get('duplicate_rows'))}</p>"
        )
        parts.append("<table><tr><th>column</th><th>kind</th><th>missing</th><th>unique</th><th>summary</th></tr>")
        for col in profile.get("columns", []):
            if col.get("kind") == "numeric":
                detail = f"min={_num(col.get('min'))} median={_num(col.get('median'))} max={_num(col.get('max'))}"
            elif col.get("kind") == "categorical":
                detail = ", ".join(f"{t['value']} ({t['count']})" for t in col.get("top_values", []))
            else:
                detail = str(col.get("dtype", ""))
            parts.append(
                f"<tr><td>{_e(col.get('name'))}</td><td>{_e(col.get('kind'))}</td>"
                f"<td>{_e(col.get('missing'))} ({_e(col.get('missing_pct'))}%)</td>"
                f"<td>{_e(col.get('unique'))}</td><td>{_e(detail)}</td></tr>"
            )
        parts.append("</table>")
    warns = m.get("warnings") or []
    if warns:
        parts.append("<ul>")
        parts += [
            f'<li class="{_e(w["level"])}">[{_e(w["level"])}] {_e(w["code"])}: {_e(w["message"])}</li>'
            for w in warns
        ]
        parts.append("</ul>")
    else:
        parts.append("<p>No warnings.</p>")

    parts += ["<h2>Reproducibility</h2><ul>",
              f"<li>Seed: {_e(m.get('seed'))}</li>",
              f"<li>Split sizes: train={_e(split.get('train'))}, validation={_e(split.get('val'))}, "
              f"test={_e(split.get('test'))}</li>",
              f"<li>Created: {_e(m.get('created_at'))}</li>"]
    parts += [f"<li>{_e(k)}: {_e(v)}</li>" for k, v in (m.get("versions") or {}).items()]
    parts += ["</ul>", "</body></html>", ""]
    return "\n".join(parts)


def write_report(result_or_meta: Any, path: str | Path) -> Path:
    """Write an HTML report if path ends with .html/.htm, otherwise Markdown."""
    path = Path(path)
    text = render_html_report(result_or_meta) if path.suffix.lower() in {".html", ".htm"} else render_markdown_report(result_or_meta)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path
