"""Standalone self-contained HTML viewer CLI for `successor` `circuit.json` artefacts.

Usage:
    python -m experiments.successor.render_circuit circuit_a.json [circuit_b.json] --out report.html

Embeds one or two `circuit.json` payloads into a single static HTML document with
inline CSS, JavaScript, and SVG (zero external network or npm dependencies).
"""

import argparse
import html
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def _safe_embed_json(payload: Any) -> str:
    """Serialise `payload` for safe embedding inside an HTML `<script>` block."""
    return json.dumps(payload, separators=(",", ":"), allow_nan=False).replace(
        "</", "<\\/"
    )


def build_circuit_html(
    circuit_a: dict[str, Any],
    circuit_b: dict[str, Any] | None = None,
) -> str:
    """Render one or two `circuit.json` dictionaries into a self-contained HTML report."""
    run_a = str(circuit_a.get("run_name", "run-a"))
    title = (
        f"Circuit: {run_a} vs {circuit_b.get('run_name', 'run-b')}"
        if circuit_b is not None
        else f"Circuit: {run_a}"
    )
    embedded = _safe_embed_json({"a": circuit_a, "b": circuit_b})
    return _HTML_TEMPLATE.replace("__TITLE__", html.escape(title)).replace(
        "__PAYLOAD_JSON__", embedded
    )


def render_circuit_files(
    path_a: Path,
    *,
    out_path: Path,
    path_b: Path | None = None,
) -> Path:
    """Load `circuit.json` file(s) from disk and write the self-contained HTML report to `out_path`."""
    circuit_a = json.loads(path_a.read_text(encoding="utf-8"))
    circuit_b = (
        json.loads(path_b.read_text(encoding="utf-8")) if path_b is not None else None
    )
    rendered = build_circuit_html(circuit_a, circuit_b)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(rendered, encoding="utf-8")
    return out_path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.successor.render_circuit",
        description="Render one or two successor circuit.json files into a standalone HTML viewer.",
    )
    parser.add_argument(
        "circuits",
        nargs="+",
        type=Path,
        help="Path to circuit_a.json (and optionally circuit_b.json for side-by-side diff)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output HTML file path (keep temporary HTML reports outside results/)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> Path:
    """CLI entry point for rendering a standalone circuit HTML report."""
    args = _build_parser().parse_args(argv)
    if len(args.circuits) > 2:
        raise ValueError(
            f"expected 1 or 2 circuit.json paths, got {len(args.circuits)}"
        )
    path_a = args.circuits[0]
    path_b = args.circuits[1] if len(args.circuits) == 2 else None
    out_path = render_circuit_files(path_a, path_b=path_b, out_path=args.out)
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Wrote {out_path} ({size_kb:.1f} KB)")
    return out_path


_HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>__TITLE__</title>
<style>
  :root {
    --bg: #f8f7f4;
    --surface: #ffffff;
    --surface-2: #f1efe9;
    --border: #dfdcd3;
    --text: #1c1b18;
    --muted: #65625a;
    --accent: #2563eb;
    --pos: #15803d;
    --neg: #b91c1c;
    --sub-symbol: #2563eb;
    --sub-token_type: #d97706;
    --sub-position: #059669;
    --sub-scratch: #7c3aed;
    --sec-special: #64748b;
    --sec-alphabet: #0284c7;
    --sec-offset: #d97706;
    --sec-input: #059669;
    --sec-output: #7c3aed;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    font-size: 14px;
    line-height: 1.45;
  }
  header {
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    padding: 16px 24px;
    position: sticky;
    top: 0;
    z-index: 20;
  }
  .header-top {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }
  h1 {
    margin: 0;
    font-size: 18px;
    font-weight: 650;
    font-family: var(--mono);
  }
  h2 {
    margin: 0 0 10px 0;
    font-size: 15px;
    font-weight: 650;
    letter-spacing: -0.01em;
  }
  h3 {
    margin: 0 0 8px 0;
    font-size: 13px;
    font-weight: 650;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }
  .badges {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    align-items: center;
  }
  .badge {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 12px;
    font-family: var(--mono);
    background: var(--surface-2);
    border: 1px solid var(--border);
  }
  .badge.ok { background: #dcfce7; border-color: #86efac; color: #166534; }
  .badge.warn { background: #fef3c7; border-color: #fcd34d; color: #92400e; }
  .badge.fail { background: #fee2e2; border-color: #fca5a5; color: #991b1b; }
  .subspace-bar-wrap {
    margin-top: 10px;
    display: flex;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
  }
  .subspace-bar {
    display: flex;
    height: 18px;
    min-width: 260px;
    flex: 1;
    max-width: 540px;
    border-radius: 4px;
    overflow: hidden;
    border: 1px solid var(--border);
  }
  .subspace-seg {
    display: flex;
    align-items: center;
    justify-content: center;
    color: #fff;
    font-size: 11px;
    font-family: var(--mono);
    white-space: nowrap;
    overflow: hidden;
    padding: 0 4px;
  }
  .stats-row {
    margin-top: 10px;
    display: flex;
    flex-wrap: wrap;
    gap: 16px;
    font-size: 12.5px;
    color: var(--muted);
  }
  .stats-row strong { color: var(--text); font-family: var(--mono); }
  main {
    max-width: 1440px;
    margin: 0 auto;
    padding: 20px 24px 64px;
    display: flex;
    flex-direction: column;
    gap: 20px;
  }
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 18px;
  }
  .controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    margin-bottom: 14px;
  }
  .btn-group {
    display: inline-flex;
    border: 1px solid var(--border);
    border-radius: 7px;
    overflow: hidden;
    background: var(--surface-2);
  }
  .btn-group button {
    border: none;
    background: transparent;
    padding: 5px 10px;
    font-size: 12.5px;
    color: var(--muted);
    cursor: pointer;
    font-family: var(--sans);
  }
  .btn-group button.active {
    background: var(--surface);
    color: var(--text);
    font-weight: 600;
    box-shadow: inset 0 0 0 1px var(--border);
  }
  select {
    padding: 5px 8px;
    border: 1px solid var(--border);
    border-radius: 6px;
    background: var(--surface);
    color: var(--text);
    font-size: 12.5px;
    font-family: var(--mono);
  }
  .grid-layout {
    display: grid;
    grid-template-columns: minmax(520px, 1.35fr) minmax(320px, 1fr);
    gap: 18px;
    align-items: start;
  }
  @media (max-width: 1020px) {
    .grid-layout { grid-template-columns: 1fr; }
  }
  table.head-grid {
    width: 100%;
    border-collapse: separate;
    border-spacing: 3px;
    font-family: var(--mono);
    font-size: 12px;
  }
  table.head-grid th {
    font-weight: 600;
    color: var(--muted);
    padding: 4px 2px;
    text-align: center;
  }
  table.head-grid td.cell {
    height: 44px;
    min-width: 52px;
    text-align: center;
    border-radius: 5px;
    cursor: pointer;
    position: relative;
    border: 1px solid rgba(0, 0, 0, 0.08);
    transition: transform 0.08s ease, box-shadow 0.08s ease;
    padding: 2px;
  }
  table.head-grid td.cell:hover {
    transform: scale(1.04);
    z-index: 2;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.14);
  }
  table.head-grid td.cell.selected {
    outline: 2.5px solid #111827;
    outline-offset: 1px;
    z-index: 3;
  }
  table.head-grid td.cell.ffn-cell {
    cursor: default;
    border-left: 2px solid var(--border);
  }
  .cell-val { font-weight: 650; font-size: 11.5px; display: block; }
  .cell-tag {
    font-size: 9.5px;
    opacity: 0.85;
    display: block;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .grid-footer {
    margin-top: 8px;
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    align-items: center;
    font-size: 12px;
    color: var(--muted);
    font-family: var(--mono);
  }
  .profile-panel {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 14px;
  }
  .bar-row {
    display: grid;
    grid-template-columns: 96px 1fr 48px;
    align-items: center;
    gap: 8px;
    margin: 4px 0;
    font-size: 11.5px;
    font-family: var(--mono);
  }
  .bar-track {
    height: 11px;
    background: #e5e2da;
    border-radius: 3px;
    overflow: hidden;
  }
  .bar-fill { height: 100%; background: var(--accent); border-radius: 3px; }
  .kv-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 6px 12px;
    margin: 8px 0 12px;
    font-size: 12px;
    font-family: var(--mono);
  }
  .kv-item {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 8px;
    display: flex;
    justify-content: space-between;
  }
  .ribbon-wrap {
    overflow-x: auto;
    padding-bottom: 6px;
  }
  .ribbon {
    display: inline-flex;
    gap: 3px;
    align-items: flex-end;
    padding: 4px 2px;
  }
  .tok-chip {
    display: flex;
    flex-direction: column;
    align-items: center;
    min-width: 40px;
    padding: 4px 4px 3px;
    border-radius: 6px;
    border: 1.5px solid var(--border);
    background: var(--surface);
    font-family: var(--mono);
    font-size: 11px;
    position: relative;
  }
  .tok-chip .tok-pos { font-size: 9px; color: var(--muted); }
  .tok-chip .tok-lbl { font-weight: 650; font-size: 11.5px; }
  .tok-chip .tok-attn-bar {
    width: 100%;
    height: 4px;
    background: #e5e7eb;
    border-radius: 2px;
    margin-top: 3px;
    overflow: hidden;
  }
  .tok-chip .tok-attn-fill { height: 100%; background: #2563eb; }
  .tok-chip .tok-attn-num { font-size: 9px; color: var(--muted); margin-top: 1px; }
  .tok-chip.sec-special { border-top: 3px solid var(--sec-special); }
  .tok-chip.sec-alphabet { border-top: 3px solid var(--sec-alphabet); }
  .tok-chip.sec-offset { border-top: 3px solid var(--sec-offset); }
  .tok-chip.sec-input { border-top: 3px solid var(--sec-input); }
  .tok-chip.sec-output { border-top: 3px solid var(--sec-output); }
  .tok-chip.hl-query { background: #ede9fe; border-color: #7c3aed; }
  .tok-chip.hl-x { background: #dcfce7; border-color: #16a34a; }
  .tok-chip.hl-match { background: #e0f2fe; border-color: #0284c7; }
  .tok-chip.hl-target { background: #fef3c7; border-color: #d97706; }
  .step-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    margin: 10px 0;
  }
  .step-pill {
    padding: 4px 8px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: var(--surface-2);
    font-family: var(--mono);
    font-size: 11.5px;
    cursor: pointer;
  }
  .step-pill.active { background: #1e293b; color: #fff; border-color: #1e293b; }
  .step-pill.wrap { border-bottom: 2.5px solid #d97706; }
  .step-pill.err { border-color: #dc2626; color: #b91c1c; background: #fee2e2; }
  .step-pill.err.active { background: #b91c1c; color: #fff; }
  .attn-matrix-wrap {
    overflow-x: auto;
    margin-top: 10px;
  }
  .tooltip {
    position: fixed;
    pointer-events: none;
    background: rgba(17, 24, 39, 0.95);
    color: #f9fafb;
    padding: 8px 10px;
    border-radius: 7px;
    font-family: var(--mono);
    font-size: 11.5px;
    line-height: 1.4;
    z-index: 999;
    max-width: 320px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
    display: none;
    white-space: pre-line;
  }
  table.lens-table {
    width: 100%;
    border-collapse: separate;
    border-spacing: 2px;
    font-family: var(--mono);
    font-size: 11.5px;
  }
  table.lens-table th {
    padding: 4px 6px;
    text-align: center;
    font-weight: 600;
    color: var(--muted);
    background: var(--surface-2);
    border-radius: 4px;
  }
  table.lens-table td.stage-lbl {
    text-align: right;
    padding: 3px 8px 3px 4px;
    color: var(--muted);
    font-weight: 600;
    white-space: nowrap;
  }
  table.lens-table td.lens-cell {
    text-align: center;
    padding: 4px 5px;
    border-radius: 4px;
    cursor: pointer;
    border: 1px solid rgba(0, 0, 0, 0.06);
  }
  .legend {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    font-size: 12px;
    color: var(--muted);
    align-items: center;
  }
  .swatch {
    display: inline-block;
    width: 11px;
    height: 11px;
    border-radius: 3px;
    margin-right: 4px;
    vertical-align: -1px;
  }
  .subspace-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
    gap: 14px;
  }
  .subspace-layer-card {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
  }
  .stacked-row {
    display: grid;
    grid-template-columns: 44px 1fr 56px;
    align-items: center;
    gap: 8px;
    margin: 3px 0;
    font-family: var(--mono);
    font-size: 11px;
  }
  .stacked-bar {
    display: flex;
    height: 13px;
    border-radius: 3px;
    overflow: hidden;
    background: #e5e2da;
  }
  .muted { color: var(--muted); font-size: 12.5px; }
  .causal-top {
    display: grid;
    grid-template-columns: minmax(320px, 1fr) minmax(340px, 1.1fr);
    gap: 16px;
    margin-bottom: 16px;
    align-items: start;
  }
  @media (max-width: 960px) {
    .causal-top { grid-template-columns: 1fr; }
  }
  .causal-box {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 14px;
  }
  table.int-table {
    width: 100%;
    border-collapse: collapse;
    font-family: var(--mono);
    font-size: 11.5px;
  }
  table.int-table th, table.int-table td {
    padding: 5px 6px;
    text-align: right;
    border-bottom: 1px solid var(--border);
  }
  table.int-table th:first-child, table.int-table td:first-child { text-align: left; }
  .dag-wrap {
    overflow-x: auto;
    border: 1px solid var(--border);
    border-radius: 8px;
    background: #fcfbf9;
    padding: 8px;
  }
  .dag-node { cursor: pointer; }
  .dag-node:hover rect { stroke-width: 2.5; }
  .slider-wrap {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-family: var(--mono);
    font-size: 12px;
    color: var(--muted);
  }
</style>
</head>
<body>
<header id="app-header"></header>
<main>
  <section class="card" id="sec-overview"></section>
  <section class="card" id="sec-causal"></section>
  <section class="card" id="sec-attn"></section>
  <section class="card" id="sec-lens"></section>
  <section class="card" id="sec-subspace"></section>
</main>
<div class="tooltip" id="tooltip"></div>

<script>
const PAYLOAD = __PAYLOAD_JSON__;

const SUBSPACE_COLOURS = {
  symbol: "#2563eb",
  token_type: "#d97706",
  position: "#059669",
  scratch: "#7c3aed",
};

const SECTION_COLOURS = {
  special: "#64748b",
  alphabet: "#0284c7",
  offset: "#d97706",
  input: "#059669",
  output: "#7c3aed",
};

const CHANNEL_COLOURS = {
  Q: "#dc2626",
  K: "#2563eb",
  V: "#059669",
  direct: "#7c3aed",
};

const ROLE_COLOURS = {
  x_curr: "#059669",
  x_prev: "#10b981",
  x_other: "#6ee7b7",
  alpha_match: "#0284c7",
  alpha_target: "#d97706",
  alpha_other: "#7dd3fc",
  sep_alpha: "#64748b",
  sep_offset: "#94a3b8",
  sep_input: "#475569",
  offset: "#f59e0b",
  out_prev: "#7c3aed",
  out_other: "#a78bfa",
  bos: "#334155",
  mixed: "#94a3b8",
};

const STATE = {
  runView: "a", // "a" | "b" | "diff"
  gridMode: "dla", // "dla" | "role" | "subspace" | "causal"
  dlaMetric: "symbol_margin",
  dlaSlice: "all_symbol_steps",
  roleName: "x_curr",
  roleSlice: "all_symbol_steps",
  subspaceName: "symbol",
  causalMetric: "swap_xk", // "swap_xk" | "swap_target" | "interior_vs_wrap" | "corrupt_out_prev" | "loo_margin_drop"
  selectedLayer: 0,
  selectedHead: 0,
  exampleIdx: 0,
  stepIdx: 0,
  lensMode: "p_target", // "p_target" | "p_x_curr" | "p_halt"
  wiringMode: "activations", // "activations" | "q_read" | "k_read" | "v_read" | "o_write"
  dagMinStrength: 0.05,
  dagChannels: { Q: true, K: true, V: true, direct: true },
};

function activeCircuit() {
  if (STATE.runView === "b" && PAYLOAD.b) return PAYLOAD.b;
  return PAYLOAD.a;
}

function fmtPct(v) {
  if (v === null || v === undefined) return "—";
  return (v * 100).toFixed(1) + "%";
}

function fmtNum(v, digits = 2) {
  if (v === null || v === undefined) return "—";
  return Number(v).toFixed(digits);
}

function divergingColour(val, maxAbs) {
  if (!maxAbs || maxAbs < 1e-9) return { bg: "#ffffff", fg: "#1c1b18" };
  const t = Math.max(-1, Math.min(1, val / maxAbs));
  const a = Math.abs(t);
  let r, g, b;
  if (t >= 0) {
    // white -> emerald/blue-green
    r = Math.round(255 - a * (255 - 22));
    g = Math.round(255 - a * (255 - 128));
    b = Math.round(255 - a * (255 - 61));
  } else {
    // white -> crimson
    r = Math.round(255 - a * (255 - 185));
    g = Math.round(255 - a * (255 - 28));
    b = Math.round(255 - a * (255 - 28));
  }
  return { bg: `rgb(${r},${g},${b})`, fg: a > 0.58 ? "#ffffff" : "#1c1b18" };
}

function sequentialColour(val, maxVal = 1.0, hue = "blue") {
  const t = Math.max(0, Math.min(1, maxVal > 0 ? val / maxVal : 0));
  const palettes = {
    blue: [37, 99, 235],
    purple: [124, 58, 237],
    amber: [217, 119, 6],
    green: [5, 150, 105],
  };
  const [tr, tg, tb] = palettes[hue] || palettes.blue;
  const r = Math.round(255 - t * (255 - tr));
  const g = Math.round(255 - t * (255 - tg));
  const b = Math.round(255 - t * (255 - tb));
  return { bg: `rgb(${r},${g},${b})`, fg: t > 0.58 ? "#ffffff" : "#1c1b18" };
}

const tooltipEl = document.getElementById("tooltip");
function showTooltip(evt, text) {
  tooltipEl.textContent = text;
  tooltipEl.style.display = "block";
  const pad = 12;
  const x = Math.min(window.innerWidth - tooltipEl.offsetWidth - pad, evt.clientX + pad);
  const y = Math.min(window.innerHeight - tooltipEl.offsetHeight - pad, evt.clientY + pad);
  tooltipEl.style.left = Math.max(pad, x) + "px";
  tooltipEl.style.top = Math.max(pad, y) + "px";
}
function hideTooltip() {
  tooltipEl.style.display = "none";
}

function dominantRoleTag(circuit, l, h) {
  const roles = circuit.head_roles.roles;
  const slice = circuit.head_roles.slices.all_symbol_steps;
  if (!slice) return "";
  const vec = slice.mean[l][h];
  let bestIdx = 0;
  for (let i = 1; i < vec.length; i++) {
    if (vec[i] > vec[bestIdx]) bestIdx = i;
  }
  if (vec[bestIdx] >= 0.30) {
    const shortMap = {
      bos: "BOS",
      alpha_match: "α=x",
      alpha_target: "α=o",
      alpha_other: "α*",
      sep_alpha: "sep1",
      offset: "off",
      sep_offset: "sepO",
      x_curr: "x_k",
      x_prev: "x-1",
      x_other: "x*",
      sep_input: "sep2",
      out_prev: "o-1",
      out_other: "o*",
    };
    return shortMap[roles[bestIdx]] || roles[bestIdx];
  }
  return "";
}

function renderHeader() {
  const c = activeCircuit();
  const hasB = Boolean(PAYLOAD.b);
  const m = c.model;
  const a = c.analysis;
  const emClass = a.teacher_forced_exact_match >= 0.95 ? "ok" : (a.teacher_forced_exact_match >= 0.5 ? "warn" : "fail");

  let compareButtons = "";
  if (hasB) {
    compareButtons = `
      <div class="btn-group" id="run-view-toggle">
        <button data-rv="a" class="${STATE.runView === "a" ? "active" : ""}">A: ${PAYLOAD.a.run_name}</button>
        <button data-rv="b" class="${STATE.runView === "b" ? "active" : ""}">B: ${PAYLOAD.b.run_name}</button>
        <button data-rv="diff" class="${STATE.runView === "diff" ? "active" : ""}">Diff (A − B)</button>
      </div>
    `;
  }

  const totalD = m.d_model;
  const subSegs = Object.entries(m.subspaces).map(([name, [s0, s1]]) => {
    const width = s1 - s0;
    const pct = (width / totalD) * 100;
    const col = SUBSPACE_COLOURS[name] || "#475569";
    return `<div class="subspace-seg" style="width:${pct}%;background:${col}" title="${name}: [${s0}, ${s1}) (${width}d)">${name} ${width}d</div>`;
  }).join("");

  document.getElementById("app-header").innerHTML = `
    <div class="header-top">
      <div>
        <h1>${c.run_name}</h1>
        <div class="badges" style="margin-top:6px">
          <span class="badge">${c.variant}</span>
          <span class="badge">${m.head_type}</span>
          <span class="badge">${m.embedding_mode}</span>
          <span class="badge">${m.n_layers}L × ${m.n_heads}H · d=${m.d_model} · ff=${m.d_ff}</span>
          <span class="badge ${emClass}">TF EM ${fmtPct(a.teacher_forced_exact_match)}</span>
          <span class="badge">TF step ${fmtPct(a.teacher_forced_step_accuracy)}</span>
          <span class="badge">wrap ${fmtPct(a.teacher_forced_wrap_accuracy)}</span>
          <span class="badge">halt ${fmtPct(a.teacher_forced_halt_accuracy)}</span>
        </div>
      </div>
      ${compareButtons}
    </div>
    <div class="subspace-bar-wrap">
      <div class="subspace-bar">${subSegs}</div>
      <div class="stats-row" style="margin-top:0">
        <span>problems: <strong>${a.num_problems}</strong></span>
        <span>seed: <strong>${a.seed}</strong></span>
        <span>include_offset: <strong>${m.include_offset}</strong></span>
      </div>
    </div>
  `;

  if (hasB) {
    document.querySelectorAll("#run-view-toggle button").forEach((btn) => {
      btn.addEventListener("click", () => {
        STATE.runView = btn.dataset.rv;
        const cc = activeCircuit();
        if (STATE.exampleIdx >= cc.examples.length) STATE.exampleIdx = 0;
        if (STATE.stepIdx >= cc.examples[STATE.exampleIdx].steps.length) STATE.stepIdx = 0;
        if (!cc.subspace_flow.subspaces.includes(STATE.subspaceName)) {
          STATE.subspaceName = cc.subspace_flow.subspaces[0];
        }
        renderAll();
      });
    });
  }
}

function getGridValues(circuit) {
  const L = circuit.model.n_layers;
  const H = circuit.model.n_heads;
  const heads = Array.from({ length: L }, () => Array(H).fill(0));
  const ffns = Array(L).fill(null);
  let emb = null;
  let total = null;
  let count = null;
  let modeKind = "diverging";

  if (STATE.gridMode === "dla") {
    const metricObj = circuit.dla.metrics[STATE.dlaMetric] || {};
    const available = Object.keys(metricObj);
    if (!available.includes(STATE.dlaSlice)) STATE.dlaSlice = available[0];
    const slice = metricObj[STATE.dlaSlice];
    if (slice) {
      emb = slice.emb;
      total = slice.total;
      count = slice.count;
      for (let l = 0; l < L; l++) {
        ffns[l] = slice.ffns[l];
        for (let h = 0; h < H; h++) heads[l][h] = slice.heads[l][h];
      }
    }
    modeKind = "diverging";
  } else if (STATE.gridMode === "role") {
    const roles = circuit.head_roles.roles;
    if (!roles.includes(STATE.roleName)) STATE.roleName = roles[0];
    const rIdx = roles.indexOf(STATE.roleName);
    const slice = circuit.head_roles.slices[STATE.roleSlice];
    if (slice) {
      count = slice.count;
      for (let l = 0; l < L; l++) {
        for (let h = 0; h < H; h++) heads[l][h] = slice.mean[l][h][rIdx];
      }
    }
    modeKind = "sequential";
  } else if (STATE.gridMode === "subspace") {
    const subs = circuit.subspace_flow.subspaces;
    if (!subs.includes(STATE.subspaceName)) STATE.subspaceName = subs[0];
    const act = circuit.subspace_flow.activations;
    count = act.query_steps;
    for (let l = 0; l < L; l++) {
      ffns[l] = act.ffn_write[l][STATE.subspaceName] ?? 0;
      for (let h = 0; h < H; h++) {
        heads[l][h] = act.head_write[l][h][STATE.subspaceName] ?? 0;
      }
    }
    modeKind = "sequential";
  } else {
    // Causal patching or leave-one-out margin drop
    const causal = circuit.causal;
    if (causal) {
      if (STATE.causalMetric === "loo_margin_drop") {
        count = circuit.analysis.num_problems;
        for (let l = 0; l < L; l++) {
          for (let h = 0; h < H; h++) {
            heads[l][h] = causal.ablation.leave_one_out_margin_drop[l][h];
          }
        }
      } else {
        const res = causal.interventions[STATE.causalMetric];
        if (res) {
          count = res.num_pairs;
          const useRaw = res.invariant && res.heads_raw_delta;
          const hMat = useRaw ? res.heads_raw_delta : res.heads;
          const fVec = useRaw ? res.ffns_raw_delta : res.ffns;
          for (let l = 0; l < L; l++) {
            ffns[l] = fVec[l];
            for (let h = 0; h < H; h++) heads[l][h] = hMat[l][h];
          }
        }
      }
    }
    modeKind = "diverging";
  }
  return { heads, ffns, emb, total, count, modeKind };
}

function renderOverview() {
  const c = activeCircuit();
  const isDiff = STATE.runView === "diff" && PAYLOAD.b;
  const L = c.model.n_layers;
  const H = c.model.n_heads;

  let g = getGridValues(c);
  if (isDiff) {
    const gA = getGridValues(PAYLOAD.a);
    const gB = getGridValues(PAYLOAD.b);
    if (PAYLOAD.a.model.n_layers === PAYLOAD.b.model.n_layers && PAYLOAD.a.model.n_heads === PAYLOAD.b.model.n_heads) {
      g = {
        heads: gA.heads.map((row, l) => row.map((v, h) => v - gB.heads[l][h])),
        ffns: gA.ffns.map((v, l) => (v !== null && gB.ffns[l] !== null) ? v - gB.ffns[l] : null),
        emb: (gA.emb !== null && gB.emb !== null) ? gA.emb - gB.emb : null,
        total: (gA.total !== null && gB.total !== null) ? gA.total - gB.total : null,
        count: `${gA.count ?? 0} vs ${gB.count ?? 0}`,
        modeKind: "diverging",
      };
    }
  }

  let maxAbs = 0;
  for (let l = 0; l < L; l++) {
    for (let h = 0; h < H; h++) maxAbs = Math.max(maxAbs, Math.abs(g.heads[l][h]));
    if (g.ffns[l] !== null) maxAbs = Math.max(maxAbs, Math.abs(g.ffns[l]));
  }

  // Secondary selectors
  let subControls = "";
  if (STATE.gridMode === "dla") {
    const metrics = Object.keys(c.dla.metrics);
    const slices = Object.keys(c.dla.metrics[STATE.dlaMetric] || {});
    subControls = `
      <select id="sel-dla-metric">${metrics.map((m) => `<option value="${m}" ${m === STATE.dlaMetric ? "selected" : ""}>${m}</option>`).join("")}</select>
      <select id="sel-dla-slice">${slices.map((s) => `<option value="${s}" ${s === STATE.dlaSlice ? "selected" : ""}>${s}</option>`).join("")}</select>
    `;
  } else if (STATE.gridMode === "role") {
    const roles = c.head_roles.roles;
    const slices = Object.keys(c.head_roles.slices);
    subControls = `
      <select id="sel-role-name">${roles.map((r) => `<option value="${r}" ${r === STATE.roleName ? "selected" : ""}>role: ${r}</option>`).join("")}</select>
      <select id="sel-role-slice">${slices.map((s) => `<option value="${s}" ${s === STATE.roleSlice ? "selected" : ""}>slice: ${s}</option>`).join("")}</select>
    `;
  } else if (STATE.gridMode === "subspace") {
    const subs = c.subspace_flow.subspaces;
    subControls = `
      <select id="sel-sub-name">${subs.map((s) => `<option value="${s}" ${s === STATE.subspaceName ? "selected" : ""}>subspace: ${s}</option>`).join("")}</select>
    `;
  } else {
    const causalOpts = [
      ["swap_xk", "patch: swap_xk (norm recovery)"],
      ["swap_target", "patch: swap_target (norm recovery)"],
      ["interior_vs_wrap", "patch: interior_vs_wrap (norm recovery)"],
      ["corrupt_out_prev", "patch: corrupt_out_prev (delta/recovery)"],
      ["loo_margin_drop", "ablation: LOO margin drop"],
    ];
    subControls = `
      <select id="sel-causal-metric">${causalOpts.map(([k, lbl]) => `<option value="${k}" ${k === STATE.causalMetric ? "selected" : ""}>${lbl}</option>`).join("")}</select>
    `;
  }

  // Build table HTML
  let rowsHtml = "";
  for (let l = 0; l < L; l++) {
    let tds = `<th>L${l}</th>`;
    for (let h = 0; h < H; h++) {
      const v = g.heads[l][h];
      const col = g.modeKind === "diverging"
        ? divergingColour(v, maxAbs)
        : sequentialColour(v, 1.0, STATE.gridMode === "subspace" ? "purple" : "blue");
      const sel = (l === STATE.selectedLayer && h === STATE.selectedHead) ? "selected" : "";
      const tag = dominantRoleTag(c, l, h);
      const valStr = STATE.gridMode === "subspace" && !isDiff ? Math.round(v * 100) + "%" : fmtNum(v, 2);
      tds += `<td class="cell ${sel}" data-l="${l}" data-h="${h}" style="background:${col.bg};color:${col.fg}">
        <span class="cell-val">${valStr}</span>
        <span class="cell-tag">${tag}</span>
      </td>`;
    }
    if (g.ffns[l] !== null) {
      const fv = g.ffns[l];
      const fcol = g.modeKind === "diverging"
        ? divergingColour(fv, maxAbs)
        : sequentialColour(fv, 1.0, "purple");
      const fStr = STATE.gridMode === "subspace" && !isDiff ? Math.round(fv * 100) + "%" : fmtNum(fv, 2);
      tds += `<td class="cell ffn-cell" style="background:${fcol.bg};color:${fcol.fg}"><span class="cell-val">${fStr}</span><span class="cell-tag">FFN</span></td>`;
    } else {
      tds += `<td class="cell ffn-cell" style="background:#f1efe9;color:#9ca3af"><span class="cell-val">—</span></td>`;
    }
    rowsHtml += `<tr>${tds}</tr>`;
  }

  // Head profile panel
  const sl = STATE.selectedLayer;
  const sh = STATE.selectedHead;
  const roleVec = c.head_roles.slices.all_symbol_steps ? c.head_roles.slices.all_symbol_steps.mean[sl][sh] : [];
  const roleBars = c.head_roles.roles.map((r, i) => {
    const val = roleVec[i] ?? 0;
    return `<div class="bar-row"><span>${r}</span><div class="bar-track"><div class="bar-fill" style="width:${(val * 100).toFixed(1)}%"></div></div><span>${fmtNum(val, 3)}</span></div>`;
  }).join("");

  const dlaInt = c.dla.metrics.symbol_margin.interior?.heads[sl][sh];
  const dlaWrap = c.dla.metrics.symbol_margin.wrap_around?.heads[sl][sh];
  const dlaHalt = c.dla.metrics.halt_margin.halt?.heads[sl][sh];
  const rms = c.subspace_flow.activations.head_rms[sl][sh];
  const writeSplit = Object.entries(c.subspace_flow.activations.head_write[sl][sh])
    .map(([k, v]) => `${k}:${Math.round(v * 100)}%`).join(" · ");

  const hasCausal = Boolean(c.causal);
  document.getElementById("sec-overview").innerHTML = `
    <h2>1. Layer × Head Overview ${isDiff ? "(Diff: A − B)" : ""}</h2>
    <div class="controls">
      <div class="btn-group" id="grid-mode-toggle">
        <button data-gm="dla" class="${STATE.gridMode === "dla" ? "active" : ""}">Direct Logit Attribution</button>
        <button data-gm="role" class="${STATE.gridMode === "role" ? "active" : ""}">Attention to Role</button>
        <button data-gm="subspace" class="${STATE.gridMode === "subspace" ? "active" : ""}">Subspace Write %</button>
        ${hasCausal ? `<button data-gm="causal" class="${STATE.gridMode === "causal" ? "active" : ""}">Causal Patching</button>` : ""}
      </div>
      ${subControls}
    </div>
    <div class="grid-layout">
      <div>
        <table class="head-grid">
          <thead><tr><th></th>${Array.from({ length: H }, (_, h) => `<th>H${h}</th>`).join("")}<th>FFN</th></tr></thead>
          <tbody>${rowsHtml}</tbody>
        </table>
        <div class="grid-footer">
          ${g.emb !== null ? `<span>emb DLA: <strong>${fmtNum(g.emb, 3)}</strong></span>` : ""}
          ${g.total !== null ? `<span>exact total margin: <strong>${fmtNum(g.total, 3)}</strong></span>` : ""}
          <span>steps averaged: <strong>${g.count ?? 0}</strong></span>
          <span>click any cell to inspect head</span>
        </div>
      </div>
      <div class="profile-panel">
        <h3>Selected Head: L${sl}H${sh} (${c.run_name})</h3>
        <div class="kv-grid">
          <div class="kv-item"><span>DLA interior</span><strong>${fmtNum(dlaInt, 3)}</strong></div>
          <div class="kv-item"><span>DLA wrap</span><strong>${fmtNum(dlaWrap, 3)}</strong></div>
          <div class="kv-item"><span>DLA halt</span><strong>${fmtNum(dlaHalt, 3)}</strong></div>
          <div class="kv-item"><span>write RMS</span><strong>${fmtNum(rms, 3)}</strong></div>
        </div>
        <div class="muted" style="font-family:var(--mono);font-size:11.5px;margin-bottom:10px">Act write: ${writeSplit}</div>
        <h3>Mean Attention by Semantic Role (all symbol steps)</h3>
        ${roleBars}
      </div>
    </div>
  `;

  document.querySelectorAll("#grid-mode-toggle button").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.gridMode = btn.dataset.gm;
      renderOverview();
    });
  });
  const selDlaMetric = document.getElementById("sel-dla-metric");
  if (selDlaMetric) selDlaMetric.addEventListener("change", (e) => { STATE.dlaMetric = e.target.value; renderOverview(); });
  const selDlaSlice = document.getElementById("sel-dla-slice");
  if (selDlaSlice) selDlaSlice.addEventListener("change", (e) => { STATE.dlaSlice = e.target.value; renderOverview(); });
  const selRoleName = document.getElementById("sel-role-name");
  if (selRoleName) selRoleName.addEventListener("change", (e) => { STATE.roleName = e.target.value; renderOverview(); });
  const selRoleSlice = document.getElementById("sel-role-slice");
  if (selRoleSlice) selRoleSlice.addEventListener("change", (e) => { STATE.roleSlice = e.target.value; renderOverview(); });
  const selSubName = document.getElementById("sel-sub-name");
  if (selSubName) selSubName.addEventListener("change", (e) => { STATE.subspaceName = e.target.value; renderOverview(); });
  const selCausalMetric = document.getElementById("sel-causal-metric");
  if (selCausalMetric) selCausalMetric.addEventListener("change", (e) => { STATE.causalMetric = e.target.value; renderOverview(); });

  document.querySelectorAll("table.head-grid td.cell[data-l]").forEach((td) => {
    td.addEventListener("click", () => {
      STATE.selectedLayer = Number(td.dataset.l);
      STATE.selectedHead = Number(td.dataset.h);
      renderOverview();
      renderCausal();
      renderAttention();
    });
  });
}

function renderCausal() {
  const el = document.getElementById("sec-causal");
  const c = activeCircuit();
  if (!c.causal) {
    el.innerHTML = `<h2>2. Causal Circuit Discovery &amp; Directed DAG</h2><p class="muted">No causal analysis recorded in this circuit.json (re-run without <code>--no-causal</code>).</p>`;
    return;
  }

  const causal = c.causal;
  const ab = causal.ablation;
  const mc = ab.minimal_circuit;
  const base = ab.baseline;
  const graph = causal.graph;
  const selectedId = `L${STATE.selectedLayer}H${STATE.selectedHead}`;

  // 1. Intervention summary table
  const intRows = Object.entries(causal.interventions).map(([name, res]) => {
    if (!res) return `<tr><td>${name}</td><td colspan="4" class="muted">not applicable</td></tr>`;
    const badge = res.invariant
      ? `<span class="badge">invariant</span>`
      : `<span class="badge ok">causal</span>`;
    return `<tr>
      <td>${name}</td>
      <td>${fmtNum(res.clean_metric, 2)}</td>
      <td>${fmtNum(res.corrupt_metric, 2)}</td>
      <td><strong>${fmtNum(res.effect_delta, 2)}</strong></td>
      <td>${badge}</td>
    </tr>`;
  }).join("");

  // 2. Inline SVG Faithfulness Curve (# kept heads vs step_acc & EM)
  const curve = ab.faithfulness_curve || [];
  const cw = 420, ch = 160, cpL = 42, cpR = 16, cpT = 14, cpB = 28;
  const plotW = cw - cpL - cpR;
  const plotH = ch - cpT - cpB;
  const maxK = mc.total_heads || 48;
  const cx = (k) => cpL + (k / maxK) * plotW;
  const cy = (v) => cpT + (1 - Math.max(0, Math.min(1, v ?? 0))) * plotH;
  const stepPts = curve.map((pt) => `${cx(pt.num_kept_heads).toFixed(1)},${cy(pt.ablated_step_accuracy).toFixed(1)}`).join(" ");
  const emPts = curve.map((pt) => `${cx(pt.num_kept_heads).toFixed(1)},${cy(pt.ablated_exact_match).toFixed(1)}`).join(" ");
  const gridY = [0, 0.25, 0.5, 0.75, 1.0].map((v) =>
    `<line x1="${cpL}" y1="${cy(v)}" x2="${cw - cpR}" y2="${cy(v)}" stroke="#dfdcd3" stroke-width="1" />
     <text x="${cpL - 6}" y="${cy(v) + 3.5}" font-size="9.5" font-family="monospace" text-anchor="end" fill="#65625a">${Math.round(v * 100)}%</text>`
  ).join("");
  const gridX = [0, 8, 16, 24, 32, maxK].filter((v, i, arr) => v <= maxK && arr.indexOf(v) === i).map((k) =>
    `<text x="${cx(k)}" y="${ch - 8}" font-size="9.5" font-family="monospace" text-anchor="middle" fill="#65625a">${k}</text>`
  ).join("");
  const dots = curve.map((pt) => {
    const isMin = pt.num_kept_heads === mc.num_kept_heads;
    const tip = `${pt.num_kept_heads}/${pt.total_heads} heads kept\nstep acc: ${fmtPct(pt.ablated_step_accuracy)}\nwrap acc: ${fmtPct(pt.ablated_wrap_accuracy)}\nhalt acc: ${fmtPct(pt.ablated_halt_accuracy)}\nexact match: ${fmtPct(pt.ablated_exact_match)}`;
    return `<circle class="curve-dot" data-tip="${htmlEscape(tip)}" cx="${cx(pt.num_kept_heads)}" cy="${cy(pt.ablated_step_accuracy)}" r="${isMin ? 5 : 3}" fill="${isMin ? "#15803d" : "#2563eb"}" stroke="#fff" stroke-width="1" />
            <circle class="curve-dot" data-tip="${htmlEscape(tip)}" cx="${cx(pt.num_kept_heads)}" cy="${cy(pt.ablated_exact_match)}" r="${isMin ? 5 : 3}" fill="${isMin ? "#15803d" : "#7c3aed"}" stroke="#fff" stroke-width="1" />`;
  }).join("");
  const curveSvg = `<svg width="${cw}" height="${ch}" style="max-width:100%;height:auto">
    ${gridY}
    ${gridX}
    <line x1="${cx(mc.num_kept_heads)}" y1="${cpT}" x2="${cx(mc.num_kept_heads)}" y2="${ch - cpB}" stroke="#15803d" stroke-dasharray="3,3" stroke-width="1.2" />
    <polyline fill="none" stroke="#2563eb" stroke-width="2" points="${stepPts}" />
    <polyline fill="none" stroke="#7c3aed" stroke-width="2" points="${emPts}" />
    ${dots}
    <text x="${cpL + plotW / 2}" y="${ch - 0.5}" font-size="9" font-family="monospace" text-anchor="middle" fill="#65625a">kept heads (out of ${maxK})</text>
  </svg>`;

  // 3. Layered SVG Circuit DAG
  const nLayers = c.model.n_layers;
  const nodes = graph.nodes || [];
  const allEdges = graph.edges || [];
  const filteredEdges = allEdges.filter((e) =>
    STATE.dagChannels[e.channel] && Math.abs(e.strength) >= STATE.dagMinStrength
  );

  // Group nodes by layer; add a rightmost "logits" sink node
  const byLayer = Array.from({ length: nLayers }, () => []);
  for (const n of nodes) {
    if (n.layer >= 0 && n.layer < nLayers) byLayer[n.layer].push(n);
  }
  const maxPerCol = Math.max(2, ...byLayer.map((arr) => arr.length));
  const colStep = 148;
  const nodeW = 86;
  const nodeH = 38;
  const rowStep = 58;
  const padX = 30;
  const padY = 42;
  const dagW = padX * 2 + nLayers * colStep + nodeW + 40;
  const dagH = Math.max(240, padY * 2 + (maxPerCol - 1) * rowStep + nodeH + 16);

  const posMap = {};
  for (let l = 0; l < nLayers; l++) {
    const colNodes = byLayer[l];
    const colH = (colNodes.length - 1) * rowStep;
    const startY = (dagH - colH - nodeH) / 2;
    colNodes.forEach((n, idx) => {
      posMap[n.id] = {
        x: padX + l * colStep,
        y: startY + idx * rowStep,
        node: n,
      };
    });
  }
  const logitsX = padX + nLayers * colStep;
  const logitsY = (dagH - nodeH) / 2;
  posMap["logits"] = { x: logitsX, y: logitsY, node: { id: "logits", kind: "logits" } };

  let dagParts = [];
  // Column headers
  for (let l = 0; l < nLayers; l++) {
    const cxCol = padX + l * colStep + nodeW / 2;
    dagParts.push(`<line x1="${cxCol}" y1="22" x2="${cxCol}" y2="${dagH - 12}" stroke="#ece9e1" stroke-width="1" />`);
    dagParts.push(`<text x="${cxCol}" y="16" font-size="11" font-family="monospace" font-weight="600" text-anchor="middle" fill="#65625a">Layer ${l}</text>`);
  }
  dagParts.push(`<text x="${logitsX + nodeW / 2}" y="16" font-size="11" font-family="monospace" font-weight="600" text-anchor="middle" fill="#7c3aed">Logits</text>`);

  // Arrowhead markers per channel
  const markers = Object.entries(CHANNEL_COLOURS).map(([ch, col]) =>
    `<marker id="arrow-${ch}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="${col}" /></marker>`
  ).join("");

  // Draw edges
  const maxEdge = Math.max(0.1, ...filteredEdges.map((e) => Math.abs(e.strength)));
  const selectedInDag = Boolean(posMap[selectedId]);
  for (const e of filteredEdges) {
    const src = posMap[e.source];
    const dst = posMap[e.target];
    if (!src || !dst) continue;
    const x1 = src.x + nodeW;
    const y1 = src.y + nodeH / 2;
    const x2 = dst.x - 2;
    const y2 = dst.y + nodeH / 2;
    const dx = Math.max(36, (x2 - x1) * 0.45);
    const chOffset = e.channel === "Q" ? -8 : (e.channel === "V" ? 8 : 0);
    const dPath = `M ${x1} ${y1} C ${x1 + dx} ${y1 + chOffset}, ${x2 - dx} ${y2 + chOffset}, ${x2} ${y2}`;
    const col = CHANNEL_COLOURS[e.channel] || "#64748b";
    const norm = Math.abs(e.strength) / maxEdge;
    const sw = (1.2 + norm * 3.8).toFixed(2);
    const touchesSelected = e.source === selectedId || e.target === selectedId;
    const opacity = selectedInDag ? (touchesSelected ? 0.95 : 0.22) : (0.35 + norm * 0.6);
    const dash = e.strength < 0 ? `stroke-dasharray="4,3"` : "";
    const tip = `${e.source} → ${e.target} (${e.channel})\npath-patch strength: ${fmtNum(e.strength, 4)}`;
    dagParts.push(`<path class="dag-edge" data-tip="${htmlEscape(tip)}" d="${dPath}" fill="none" stroke="${col}" stroke-width="${sw}" stroke-opacity="${opacity.toFixed(2)}" ${dash} marker-end="url(#arrow-${e.channel})" />`);
  }

  // Draw head nodes
  for (const n of nodes) {
    const p = posMap[n.id];
    const fillCol = ROLE_COLOURS[n.dominant_role] || "#64748b";
    const isSel = n.id === selectedId;
    const strokeCol = isSel ? "#111827" : (n.in_minimal_circuit ? "#1f2937" : "#cbd5e1");
    const strokeW = isSel ? 3 : (n.in_minimal_circuit ? 1.8 : 1);
    const tip = `${n.id} (${n.in_minimal_circuit ? "in minimal circuit" : "active neighbour"})\ndominant role: ${n.dominant_role} (${fmtNum(n.dominant_role_weight, 2)})\npatch swap_xk: ${fmtNum(n.patch_swap_xk, 3)}\npatch swap_target: ${fmtNum(n.patch_swap_target, 3)}\npatch interior_vs_wrap: ${fmtNum(n.patch_interior_vs_wrap, 3)}\nDLA int / wrap / halt: ${fmtNum(n.dla_interior, 2)} / ${fmtNum(n.dla_wrap, 2)} / ${fmtNum(n.dla_halt, 2)}\nLOO margin drop: ${fmtNum(n.loo_margin_drop, 2)}`;
    dagParts.push(`
      <g class="dag-node" data-l="${n.layer}" data-h="${n.head}" data-tip="${htmlEscape(tip)}">
        <rect x="${p.x}" y="${p.y}" width="${nodeW}" height="${nodeH}" rx="7" fill="#ffffff" stroke="${strokeCol}" stroke-width="${strokeW}" />
        <rect x="${p.x}" y="${p.y}" width="6" height="${nodeH}" rx="2" fill="${fillCol}" />
        <text x="${p.x + 14}" y="${p.y + 16}" font-size="11.5" font-family="monospace" font-weight="700" fill="#1c1b18">${n.id}</text>
        <text x="${p.x + 14}" y="${p.y + 30}" font-size="9.5" font-family="monospace" fill="#65625a">${n.dominant_role}</text>
      </g>
    `);
  }

  // Draw logits sink node
  dagParts.push(`
    <g>
      <rect x="${logitsX}" y="${logitsY}" width="${nodeW}" height="${nodeH}" rx="7" fill="#f3e8ff" stroke="#7c3aed" stroke-width="2" />
      <text x="${logitsX + nodeW / 2}" y="${logitsY + 23}" font-size="12" font-family="monospace" font-weight="700" text-anchor="middle" fill="#5b21b6">Logits</text>
    </g>
  `);

  const chToggles = ["Q", "K", "V", "direct"].map((ch) =>
    `<button data-ch="${ch}" class="${STATE.dagChannels[ch] ? "active" : ""}" style="border-bottom:2.5px solid ${CHANNEL_COLOURS[ch]}">${ch}</button>`
  ).join("");

  el.innerHTML = `
    <h2>2. Causal Circuit Discovery &amp; Directed Circuit DAG</h2>
    <div class="causal-top">
      <div class="causal-box">
        <h3>Minimal Circuit Faithfulness (mean ablation)</h3>
        <div class="badges" style="margin-bottom:8px">
          <span class="badge ok">${mc.num_kept_heads} / ${mc.total_heads} heads kept</span>
          <span class="badge">step ${fmtPct(mc.ablated_step_accuracy)} (base ${fmtPct(base.step_accuracy)})</span>
          <span class="badge">EM ${fmtPct(mc.ablated_exact_match)} (base ${fmtPct(base.exact_match)})</span>
        </div>
        <div class="legend" style="margin-bottom:6px">
          <span><i class="swatch" style="background:#2563eb"></i>step acc</span>
          <span><i class="swatch" style="background:#7c3aed"></i>exact match</span>
          <span><i class="swatch" style="background:#15803d"></i>selected minimal (${mc.num_kept_heads})</span>
        </div>
        ${curveSvg}
      </div>
      <div class="causal-box">
        <h3>Counterfactual Interventions (${causal.num_pairs} pairs max)</h3>
        <table class="int-table">
          <thead><tr><th>intervention</th><th>clean</th><th>corrupt</th><th>Δ</th><th>status</th></tr></thead>
          <tbody>${intRows}</tbody>
        </table>
        <div class="muted" style="margin-top:10px;font-family:var(--mono);font-size:11px">
          Minimal heads: ${mc.kept_heads.join(", ")}
        </div>
      </div>
    </div>
    <div class="controls">
      <div class="btn-group" id="dag-ch-toggle">${chToggles}</div>
      <label class="slider-wrap">
        min |strength|:
        <input id="dag-thresh" type="range" min="0.01" max="0.40" step="0.01" value="${STATE.dagMinStrength}" />
        <strong>${fmtNum(STATE.dagMinStrength, 2)}</strong>
      </label>
      <span class="muted">Source: <strong>${graph.source_intervention}</strong> · showing ${filteredEdges.length} / ${allEdges.length} edges across ${nodes.length} active heads · click a node to highlight &amp; inspect</span>
    </div>
    <div class="dag-wrap">
      <svg width="${dagW}" height="${dagH}">
        <defs>${markers}</defs>
        ${dagParts.join("")}
      </svg>
    </div>
  `;

  document.querySelectorAll("#dag-ch-toggle button").forEach((btn) => {
    btn.addEventListener("click", () => {
      const ch = btn.dataset.ch;
      STATE.dagChannels[ch] = !STATE.dagChannels[ch];
      renderCausal();
    });
  });
  const slider = document.getElementById("dag-thresh");
  if (slider) {
    slider.addEventListener("input", (e) => {
      STATE.dagMinStrength = Number(e.target.value);
      renderCausal();
    });
  }
  document.querySelectorAll("#sec-causal .dag-node").forEach((gEl) => {
    gEl.addEventListener("click", () => {
      STATE.selectedLayer = Number(gEl.dataset.l);
      STATE.selectedHead = Number(gEl.dataset.h);
      renderOverview();
      renderCausal();
      renderAttention();
    });
    gEl.addEventListener("mousemove", (evt) => showTooltip(evt, gEl.dataset.tip));
    gEl.addEventListener("mouseleave", hideTooltip);
  });
  document.querySelectorAll("#sec-causal .dag-edge, #sec-causal .curve-dot").forEach((eEl) => {
    eEl.addEventListener("mousemove", (evt) => showTooltip(evt, eEl.dataset.tip));
    eEl.addEventListener("mouseleave", hideTooltip);
  });
}

function renderAttention() {
  const c = activeCircuit();
  if (!c.examples || c.examples.length === 0) {
    document.getElementById("sec-attn").innerHTML = "<h2>2. Attention Inspector</h2><p class='muted'>No showcase examples recorded.</p>";
    return;
  }
  const ex = c.examples[STATE.exampleIdx] || c.examples[0];
  const step = ex.steps[STATE.stepIdx] || ex.steps[0];
  const sl = STATE.selectedLayer;
  const sh = STATE.selectedHead;
  const mat = ex.attn[sl][sh]; // T x T
  const T = ex.tokens.length;
  const qPos = step.query_pos;
  const attnRow = mat[qPos];

  const exButtons = c.examples.map((e, i) => {
    const wraps = e.steps.filter((s) => s.kind === "wrap_around").length;
    const lbl = `#${e.problem_index} (${e.outcome.toUpperCase()}, ${wraps}w)`;
    return `<button data-ex="${i}" class="${i === STATE.exampleIdx ? "active" : ""}">${lbl}</button>`;
  }).join("");

  const stepPills = ex.steps.map((s, i) => {
    const cls = ["step-pill"];
    if (i === STATE.stepIdx) cls.push("active");
    if (s.kind === "wrap_around") cls.push("wrap");
    if (!s.correct || s.flag_correct === false) cls.push("err");
    const txt = s.kind === "halt"
      ? `halt → ${s.pred_label}`
      : `k=${s.k}: ${s.x_label}→${s.target_label}${s.correct ? "" : ` (pred ${s.pred_label})`}`;
    return `<button class="${cls.join(" ")}" data-step="${i}">${txt}</button>`;
  }).join("");

  // Sequence ribbon with spotlighted roles and 1D attention weights for qPos
  const ribbonHtml = ex.tokens.map((tok, j) => {
    const cls = ["tok-chip", `sec-${tok.section}`];
    if (j === qPos) cls.push("hl-query");
    else if (j === step.x_pos) cls.push("hl-x");
    else if (j === step.alpha_match_pos) cls.push("hl-match");
    else if (j === step.alpha_target_pos) cls.push("hl-target");
    const w = j <= qPos ? (attnRow[j] || 0) : 0;
    const role = j <= qPos ? step.key_roles[j] : "future";
    const tip = `pos ${j} (${tok.section}) · ${tok.label} (${tok.hex})${tok.alphabet_rank !== null ? ` · rank s_${tok.alphabet_rank}` : ""}\nrole at step k=${step.k}: ${role}\nL${sl}H${sh} attn: ${fmtNum(w, 4)}`;
    return `<div class="${cls.join(" ")}" data-tip="${htmlEscape(tip)}">
      <span class="tok-pos">${j}</span>
      <span class="tok-lbl">${tok.label}</span>
      <div class="tok-attn-bar"><div class="tok-attn-fill" style="width:${(w * 100).toFixed(1)}%"></div></div>
      <span class="tok-attn-num">${j <= qPos ? (w >= 0.005 ? fmtNum(w, 2) : "·") : ""}</span>
    </div>`;
  }).join("");

  // SVG causal matrix (T x T)
  const cellPx = 19;
  const padL = 62;
  const padT = 62;
  const band = 5;
  const svgW = padL + T * cellPx + 12;
  const svgH = padT + T * cellPx + 12;
  let svgParts = [];

  // Section bands + axis labels
  for (let i = 0; i < T; i++) {
    const tok = ex.tokens[i];
    const col = SECTION_COLOURS[tok.section] || "#94a3b8";
    const x = padL + i * cellPx;
    const y = padT + i * cellPx;
    svgParts.push(`<rect x="${x}" y="${padT - band - 2}" width="${cellPx - 1}" height="${band}" fill="${col}" />`);
    svgParts.push(`<rect x="${padL - band - 2}" y="${y}" width="${band}" height="${cellPx - 1}" fill="${col}" />`);
    svgParts.push(`<text x="${x + cellPx / 2}" y="${padT - band - 6}" font-size="9.5" font-family="monospace" text-anchor="start" transform="rotate(-55 ${x + cellPx / 2} ${padT - band - 6})" fill="#374151">${tok.label}</text>`);
    svgParts.push(`<text x="${padL - band - 6}" y="${y + cellPx * 0.72}" font-size="9.5" font-family="monospace" text-anchor="end" fill="${i === qPos ? "#7c3aed" : "#374151"}" font-weight="${i === qPos ? "700" : "400"}">${tok.label}</text>`);
  }

  // Matrix cells (causal lower triangle only)
  for (let qi = 0; qi < T; qi++) {
    const y = padT + qi * cellPx;
    if (qi === qPos) {
      svgParts.push(`<rect x="${padL - 1}" y="${y - 1}" width="${(qi + 1) * cellPx + 1}" height="${cellPx + 1}" fill="none" stroke="#7c3aed" stroke-width="1.5" />`);
    }
    for (let ki = 0; ki <= qi; ki++) {
      const w = mat[qi][ki] || 0;
      const x = padL + ki * cellPx;
      const cFill = sequentialColour(w, 1.0, "blue").bg;
      svgParts.push(`<rect class="attn-cell" data-q="${qi}" data-k="${ki}" x="${x}" y="${y}" width="${cellPx - 1}" height="${cellPx - 1}" fill="${cFill}" stroke="#e5e7eb" stroke-width="0.4" />`);
    }
  }

  const headOptions = [];
  for (let l = 0; l < c.model.n_layers; l++) {
    for (let h = 0; h < c.model.n_heads; h++) {
      const tag = dominantRoleTag(c, l, h);
      headOptions.push(`<option value="${l}:${h}" ${l === sl && h === sh ? "selected" : ""}>L${l}H${h}${tag ? ` (${tag})` : ""}</option>`);
    }
  }

  document.getElementById("sec-attn").innerHTML = `
    <h2>3. Token-to-Token Attention Inspector — L${sl}H${sh}</h2>
    <div class="controls">
      <div class="btn-group" id="ex-toggle">${exButtons}</div>
      <select id="sel-head-direct">${headOptions.join("")}</select>
      <span class="legend">
        <span><i class="swatch" style="background:#7c3aed"></i>query</span>
        <span><i class="swatch" style="background:#16a34a"></i>x_k</span>
        <span><i class="swatch" style="background:#0284c7"></i>α_match</span>
        <span><i class="swatch" style="background:#d97706"></i>α_target</span>
      </span>
    </div>
    <div class="step-pills" id="step-pills">${stepPills}</div>
    <div class="ribbon-wrap"><div class="ribbon">${ribbonHtml}</div></div>
    <div class="attn-matrix-wrap">
      <svg width="${svgW}" height="${svgH}" id="attn-svg">${svgParts.join("")}</svg>
    </div>
  `;

  document.querySelectorAll("#ex-toggle button").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.exampleIdx = Number(btn.dataset.ex);
      STATE.stepIdx = 0;
      renderAttention();
      renderLogitLens();
    });
  });
  document.getElementById("sel-head-direct").addEventListener("change", (e) => {
    const [l, h] = e.target.value.split(":").map(Number);
    STATE.selectedLayer = l;
    STATE.selectedHead = h;
    renderOverview();
    renderCausal();
    renderAttention();
  });
  document.querySelectorAll("#step-pills button").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.stepIdx = Number(btn.dataset.step);
      renderAttention();
    });
  });
  document.querySelectorAll("#sec-attn .tok-chip").forEach((el) => {
    el.addEventListener("mousemove", (evt) => showTooltip(evt, el.dataset.tip));
    el.addEventListener("mouseleave", hideTooltip);
  });
  document.querySelectorAll("#attn-svg rect.attn-cell").forEach((rect) => {
    rect.addEventListener("mousemove", (evt) => {
      const qi = Number(rect.dataset.q);
      const ki = Number(rect.dataset.k);
      const qt = ex.tokens[qi];
      const kt = ex.tokens[ki];
      const w = mat[qi][ki] || 0;
      const roleStr = qi === qPos ? `\nrole: ${step.key_roles[ki]}` : "";
      showTooltip(
        evt,
        `L${sl}H${sh} · weight = ${fmtNum(w, 4)}\nquery [${qi}] ${qt.label} (${qt.section})\nkey   [${ki}] ${kt.label} (${kt.section})${roleStr}`
      );
    });
    rect.addEventListener("mouseleave", hideTooltip);
  });
}

function renderLogitLens() {
  const c = activeCircuit();
  if (!c.examples || c.examples.length === 0) {
    document.getElementById("sec-lens").innerHTML = "<h2>3. Logit Lens Depth Strip</h2><p class='muted'>No showcase examples recorded.</p>";
    return;
  }
  const ex = c.examples[STATE.exampleIdx] || c.examples[0];
  const headerCells = ex.steps.map((s) => {
    const badge = s.kind === "wrap_around" ? " ↻" : (s.kind === "halt" ? " ⏹" : "");
    const status = (s.correct && s.flag_correct !== false) ? "" : " ✗";
    const sub = s.kind === "halt" ? `→ ${s.target_label}` : `${s.x_label} → ${s.target_label}`;
    return `<th>k=${s.k}${badge}${status}<div style="font-weight:400;font-size:10.5px">${sub}</div></th>`;
  }).join("");

  const hueMap = { p_target: "green", p_x_curr: "amber", p_halt: "purple" };
  const hue = hueMap[STATE.lensMode] || "green";

  const rows = ex.logit_lens.map((stageObj) => {
    const tds = stageObj.steps.map((ls, idx) => {
      const stepInfo = ex.steps[idx];
      const val = ls[STATE.lensMode];
      const top1 = ls.top5[0];
      const col = val === null ? { bg: "#f3f4f6", fg: "#9ca3af" } : sequentialColour(val, 1.0, hue);
      const top5Lines = ls.top5.map(([id, lbl, p]) => `  ${lbl.padEnd(7)} ${(p * 100).toFixed(1)}%`).join("\n");
      const tip = `${stageObj.stage} · step k=${stepInfo.k} (target ${stepInfo.target_label})\nP(target)=${fmtPct(ls.p_target)}  P(x_k)=${fmtPct(ls.p_x_curr)}  P(halt)=${fmtPct(ls.p_halt)}\nTop-5:\n${top5Lines}`;
      const dispProb = val === null ? "—" : Math.round(val * 100) + "%";
      return `<td class="lens-cell" data-tip="${htmlEscape(tip)}" style="background:${col.bg};color:${col.fg}">
        <div style="font-weight:650">${top1[1]}</div>
        <div style="font-size:10px;opacity:0.88">${dispProb}</div>
      </td>`;
    }).join("");
    return `<tr><td class="stage-lbl">${stageObj.stage}</td>${tds}</tr>`;
  }).join("");

  document.getElementById("sec-lens").innerHTML = `
    <h2>4. Logit Lens Depth Strip — Example #${ex.problem_index} (${ex.outcome.toUpperCase()})</h2>
    <div class="controls">
      <div class="btn-group" id="lens-mode-toggle">
        <button data-lm="p_target" class="${STATE.lensMode === "p_target" ? "active" : ""}">Colour by P(target)</button>
        <button data-lm="p_x_curr" class="${STATE.lensMode === "p_x_curr" ? "active" : ""}">Colour by P(x_k copy)</button>
        <button data-lm="p_halt" class="${STATE.lensMode === "p_halt" ? "active" : ""}">Colour by P(halt)</button>
      </div>
      <span class="muted">Cell text shows top-1 predicted token and selected probability; hover for full top-5.</span>
    </div>
    <div style="overflow-x:auto">
      <table class="lens-table">
        <thead><tr><th>stage</th>${headerCells}</tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
  `;

  document.querySelectorAll("#lens-mode-toggle button").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.lensMode = btn.dataset.lm;
      renderLogitLens();
    });
  });
  document.querySelectorAll("#sec-lens td.lens-cell").forEach((td) => {
    td.addEventListener("mousemove", (evt) => showTooltip(evt, td.dataset.tip));
    td.addEventListener("mouseleave", hideTooltip);
  });
}

function htmlEscape(s) {
  return String(s).replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function renderStackedRow(label, fracMap, subspaces, rightText) {
  const segs = subspaces.map((name) => {
    const pct = (fracMap[name] || 0) * 100;
    const col = SUBSPACE_COLOURS[name] || "#475569";
    return `<div style="width:${pct.toFixed(2)}%;background:${col}" title="${name}: ${pct.toFixed(1)}%"></div>`;
  }).join("");
  return `<div class="stacked-row"><span>${label}</span><div class="stacked-bar">${segs}</div><span style="text-align:right;color:var(--muted)">${rightText}</span></div>`;
}

function renderSubspaceWiring() {
  const c = activeCircuit();
  const sf = c.subspace_flow;
  const subs = sf.subspaces;
  const L = c.model.n_layers;
  const H = c.model.n_heads;

  const legend = subs.map((s) => `<span><i class="swatch" style="background:${SUBSPACE_COLOURS[s] || "#475569"}"></i>${s}</span>`).join("");

  let layerCards = "";
  for (let l = 0; l < L; l++) {
    let rows = "";
    for (let h = 0; h < H; h++) {
      let fracMap, rightTxt;
      if (STATE.wiringMode === "activations") {
        fracMap = sf.activations.head_write[l][h];
        rightTxt = "rms " + fmtNum(sf.activations.head_rms[l][h], 2);
      } else {
        fracMap = sf.weights[STATE.wiringMode][l][h];
        rightTxt = Math.round((fracMap[subs[0]] || 0) * 100) + "%";
      }
      rows += renderStackedRow(`H${h}`, fracMap, subs, rightTxt);
    }
    if (STATE.wiringMode === "activations") {
      rows += renderStackedRow("FFN", sf.activations.ffn_write[l], subs, "rms " + fmtNum(sf.activations.ffn_rms[l], 2));
    } else if (STATE.wiringMode === "o_write") {
      rows += renderStackedRow("FFN↓", sf.weights.ffn_down_write[l], subs, Math.round((sf.weights.ffn_down_write[l][subs[0]] || 0) * 100) + "%");
    } else {
      rows += renderStackedRow("FFN↑", sf.weights.ffn_up_read[l], subs, Math.round((sf.weights.ffn_up_read[l][subs[0]] || 0) * 100) + "%");
    }
    layerCards += `<div class="subspace-layer-card"><h3>Layer ${l}</h3>${rows}</div>`;
  }

  // Output head read wiring summary
  const headReadRows = Object.entries(sf.weights.head_read).map(([name, fracMap]) =>
    renderStackedRow(name, fracMap, subs, Math.round((fracMap[subs[0]] || 0) * 100) + "%")
  ).join("");

  document.getElementById("sec-subspace").innerHTML = `
    <h2>5. Orthogonal Subspace Wiring</h2>
    <div class="controls">
      <div class="btn-group" id="wiring-mode-toggle">
        <button data-wm="activations" class="${STATE.wiringMode === "activations" ? "active" : ""}">Activation Write Energy</button>
        <button data-wm="q_read" class="${STATE.wiringMode === "q_read" ? "active" : ""}">W_Q Read</button>
        <button data-wm="k_read" class="${STATE.wiringMode === "k_read" ? "active" : ""}">W_K Read</button>
        <button data-wm="v_read" class="${STATE.wiringMode === "v_read" ? "active" : ""}">W_V Read</button>
        <button data-wm="o_write" class="${STATE.wiringMode === "o_write" ? "active" : ""}">W_O Write</button>
      </div>
      <div class="legend">${legend}</div>
    </div>
    <div class="subspace-grid">
      ${layerCards}
      <div class="subspace-layer-card"><h3>Output Head Read</h3>${headReadRows}</div>
    </div>
  `;

  document.querySelectorAll("#wiring-mode-toggle button").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.wiringMode = btn.dataset.wm;
      renderSubspaceWiring();
    });
  });
}

function renderAll() {
  renderHeader();
  renderOverview();
  renderCausal();
  renderAttention();
  renderLogitLens();
  renderSubspaceWiring();
}

renderAll();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
