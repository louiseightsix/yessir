import { useState } from "react";
import {
  CHANNEL_COLOURS,
  type CircuitData,
  type DagChannel,
  filterDagEdges,
  fmtNum,
  fmtPct,
  ROLE_COLOURS,
} from "../../lib/circuit";

interface Props {
  circuit: CircuitData;
  selectedLayer: number;
  selectedHead: number;
  onSelectHead: (layer: number, head: number) => void;
  onTooltip: (x: number, y: number, text: string) => void;
  onHideTooltip: () => void;
}

const ALL_CHANNELS: DagChannel[] = ["Q", "K", "V", "direct"];

export function CircuitDag({
  circuit,
  selectedLayer,
  selectedHead,
  onSelectHead,
  onTooltip,
  onHideTooltip,
}: Props) {
  const [minStrength, setMinStrength] = useState(0.05);
  const [channels, setChannels] = useState<Record<DagChannel, boolean>>({
    Q: true,
    K: true,
    V: true,
    direct: true,
  });

  if (!circuit.causal) {
    return (
      <section className="panel circuit-panel" aria-label="Causal circuit discovery">
        <h2 className="section-heading">Causal Circuit Discovery &amp; Directed DAG</h2>
        <p className="muted small-text">
          No causal analysis in this <code>circuit.json</code> (schema v{circuit.schema_version}).
          Re-run <code>python -m experiments.successor.circuit</code> to generate Piece 3 causal
          data.
        </p>
      </section>
    );
  }

  const { causal } = circuit;
  const ab = causal.ablation;
  const mc = ab.minimal_circuit;
  const base = ab.baseline;
  const graph = causal.graph;
  const selectedId = `L${selectedLayer}H${selectedHead}`;

  // Faithfulness curve SVG geometry
  const curve = ab.faithfulness_curve;
  const cw = 420;
  const ch = 160;
  const cpL = 42;
  const cpR = 16;
  const cpT = 14;
  const cpB = 28;
  const plotW = cw - cpL - cpR;
  const plotH = ch - cpT - cpB;
  const maxK = mc.total_heads || 48;
  const cx = (k: number) => cpL + (k / maxK) * plotW;
  const cy = (v: number | null) => cpT + (1 - Math.max(0, Math.min(1, v ?? 0))) * plotH;
  const stepPts = curve
    .map((pt) => `${cx(pt.num_kept_heads).toFixed(1)},${cy(pt.ablated_step_accuracy).toFixed(1)}`)
    .join(" ");
  const emPts = curve
    .map((pt) => `${cx(pt.num_kept_heads).toFixed(1)},${cy(pt.ablated_exact_match).toFixed(1)}`)
    .join(" ");
  const xTicks = [0, 8, 16, 24, 32, maxK].filter((v, i, arr) => v <= maxK && arr.indexOf(v) === i);

  // Layered DAG geometry
  const nLayers = circuit.model.n_layers;
  const nodes = graph.nodes;
  const filteredEdges = filterDagEdges(graph, minStrength, channels);

  const byLayer: typeof nodes[] = Array.from({ length: nLayers }, () => []);
  for (const n of nodes) {
    if (n.layer >= 0 && n.layer < nLayers) byLayer[n.layer].push(n);
  }
  const maxPerCol = Math.max(2, ...byLayer.map((arr) => arr.length));
  const colStep = 148;
  const nodeW = 88;
  const nodeH = 38;
  const rowStep = 58;
  const padX = 24;
  const padY = 40;
  const dagW = padX * 2 + nLayers * colStep + nodeW + 24;
  const dagH = Math.max(230, padY * 2 + (maxPerCol - 1) * rowStep + nodeH + 12);

  const posMap: Record<string, { x: number; y: number }> = {};
  for (let l = 0; l < nLayers; l++) {
    const colNodes = byLayer[l];
    const colH = (colNodes.length - 1) * rowStep;
    const startY = (dagH - colH - nodeH) / 2;
    colNodes.forEach((n, idx) => {
      posMap[n.id] = { x: padX + l * colStep, y: startY + idx * rowStep };
    });
  }
  const logitsX = padX + nLayers * colStep;
  const logitsY = (dagH - nodeH) / 2;
  posMap.logits = { x: logitsX, y: logitsY };

  const maxEdge = Math.max(0.1, ...filteredEdges.map((e) => Math.abs(e.strength)));
  const selectedInDag = Boolean(posMap[selectedId]);

  function toggleChannel(chName: DagChannel) {
    setChannels((prev) => ({ ...prev, [chName]: !prev[chName] }));
  }

  return (
    <section className="panel circuit-panel" aria-label="Causal circuit discovery">
      <h2 className="section-heading">Causal Circuit Discovery &amp; Directed Circuit DAG</h2>

      <div className="causal-top">
        <div className="causal-box">
          <div className="eyebrow">Minimal Circuit Faithfulness (mean ablation)</div>
          <div className="circuit-badges">
            <span className="circuit-badge is-ok">
              {mc.num_kept_heads} / {mc.total_heads} heads kept
            </span>
            <span className="circuit-badge">
              step {fmtPct(mc.ablated_step_accuracy)} (base {fmtPct(base.step_accuracy)})
            </span>
            <span className="circuit-badge">
              EM {fmtPct(mc.ablated_exact_match)} (base {fmtPct(base.exact_match)})
            </span>
          </div>
          <div className="circuit-legend">
            <span>
              <i className="circuit-swatch" style={{ background: "#2F5BD3" }} />
              step acc
            </span>
            <span>
              <i className="circuit-swatch" style={{ background: "#6250D6" }} />
              exact match
            </span>
            <span>
              <i className="circuit-swatch" style={{ background: "#15803D" }} />
              minimal ({mc.num_kept_heads})
            </span>
          </div>
          <svg width={cw} height={ch} style={{ maxWidth: "100%", height: "auto" }}>
            {[0, 0.25, 0.5, 0.75, 1.0].map((v) => (
              <g key={v}>
                <line
                  x1={cpL}
                  y1={cy(v)}
                  x2={cw - cpR}
                  y2={cy(v)}
                  stroke="#E4E4E0"
                  strokeWidth={1}
                />
                <text
                  x={cpL - 6}
                  y={cy(v) + 3.5}
                  fontSize="9.5"
                  fontFamily="var(--font-mono)"
                  textAnchor="end"
                  fill="#5E6370"
                >
                  {Math.round(v * 100)}%
                </text>
              </g>
            ))}
            {xTicks.map((k) => (
              <text
                key={k}
                x={cx(k)}
                y={ch - 8}
                fontSize="9.5"
                fontFamily="var(--font-mono)"
                textAnchor="middle"
                fill="#5E6370"
              >
                {k}
              </text>
            ))}
            <line
              x1={cx(mc.num_kept_heads)}
              y1={cpT}
              x2={cx(mc.num_kept_heads)}
              y2={ch - cpB}
              stroke="#15803D"
              strokeDasharray="3,3"
              strokeWidth={1.2}
            />
            <polyline fill="none" stroke="#2F5BD3" strokeWidth={2} points={stepPts} />
            <polyline fill="none" stroke="#6250D6" strokeWidth={2} points={emPts} />
            {curve.map((pt) => {
              const isMin = pt.num_kept_heads === mc.num_kept_heads;
              const tip = `${pt.num_kept_heads}/${pt.total_heads} heads kept\nstep acc: ${fmtPct(pt.ablated_step_accuracy)}\nwrap acc: ${fmtPct(pt.ablated_wrap_accuracy)}\nhalt acc: ${fmtPct(pt.ablated_halt_accuracy)}\nexact match: ${fmtPct(pt.ablated_exact_match)}`;
              return (
                <g key={pt.num_kept_heads}>
                  <circle
                    cx={cx(pt.num_kept_heads)}
                    cy={cy(pt.ablated_step_accuracy)}
                    r={isMin ? 5 : 3}
                    fill={isMin ? "#15803D" : "#2F5BD3"}
                    stroke="#fff"
                    strokeWidth={1}
                    onMouseMove={(e) => onTooltip(e.clientX, e.clientY, tip)}
                    onMouseLeave={onHideTooltip}
                  />
                  <circle
                    cx={cx(pt.num_kept_heads)}
                    cy={cy(pt.ablated_exact_match)}
                    r={isMin ? 5 : 3}
                    fill={isMin ? "#15803D" : "#6250D6"}
                    stroke="#fff"
                    strokeWidth={1}
                    onMouseMove={(e) => onTooltip(e.clientX, e.clientY, tip)}
                    onMouseLeave={onHideTooltip}
                  />
                </g>
              );
            })}
            <text
              x={cpL + plotW / 2}
              y={ch - 0.5}
              fontSize="9"
              fontFamily="var(--font-mono)"
              textAnchor="middle"
              fill="#5E6370"
            >
              kept heads (out of {maxK})
            </text>
          </svg>
        </div>

        <div className="causal-box">
          <div className="eyebrow">Counterfactual Interventions ({causal.num_pairs} pairs max)</div>
          <table className="int-table">
            <thead>
              <tr>
                <th>intervention</th>
                <th>clean</th>
                <th>corrupt</th>
                <th>Δ</th>
                <th>status</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(causal.interventions).map(([name, res]) => (
                <tr key={name}>
                  <td>{name}</td>
                  {res ? (
                    <>
                      <td>{fmtNum(res.clean_metric, 2)}</td>
                      <td>{fmtNum(res.corrupt_metric, 2)}</td>
                      <td>
                        <strong>{fmtNum(res.effect_delta, 2)}</strong>
                      </td>
                      <td>
                        <span className={`circuit-badge${res.invariant ? "" : " is-ok"}`}>
                          {res.invariant ? "invariant" : "causal"}
                        </span>
                      </td>
                    </>
                  ) : (
                    <td colSpan={4} className="muted">
                      not applicable
                    </td>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
          <div className="mono small-text muted">Minimal heads: {mc.kept_heads.join(", ")}</div>
        </div>
      </div>

      <div className="circuit-controls">
        <div role="group" aria-label="Filter DAG channels" className="segmented segmented-small">
          {ALL_CHANNELS.map((chName) => (
            <button
              key={chName}
              type="button"
              aria-pressed={channels[chName]}
              style={{ borderBottom: `2.5px solid ${CHANNEL_COLOURS[chName]}` }}
              onClick={() => toggleChannel(chName)}
            >
              {chName}
            </button>
          ))}
        </div>

        <label className="dag-slider">
          min |strength|:
          <input
            type="range"
            min={0.01}
            max={0.4}
            step={0.01}
            value={minStrength}
            onChange={(e) => setMinStrength(Number(e.target.value))}
          />
          <strong>{fmtNum(minStrength, 2)}</strong>
        </label>

        <span className="muted small-text">
          Source: <code>{graph.source_intervention}</code> · showing {filteredEdges.length} /{" "}
          {graph.edges.length} edges across {nodes.length} active heads · click a node to inspect
        </span>
      </div>

      <div className="dag-wrap">
        <svg width={dagW} height={dagH}>
          <defs>
            {ALL_CHANNELS.map((chName) => (
              <marker
                key={chName}
                id={`web-arrow-${chName}`}
                viewBox="0 0 10 10"
                refX="9"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto-start-reverse"
              >
                <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill={CHANNEL_COLOURS[chName]} />
              </marker>
            ))}
          </defs>

          {Array.from({ length: nLayers }, (_, l) => {
            const cxCol = padX + l * colStep + nodeW / 2;
            return (
              <g key={l}>
                <line x1={cxCol} y1={22} x2={cxCol} y2={dagH - 10} stroke="#EEEEEA" strokeWidth={1} />
                <text
                  x={cxCol}
                  y={16}
                  fontSize="11"
                  fontFamily="var(--font-mono)"
                  fontWeight={600}
                  textAnchor="middle"
                  fill="#5E6370"
                >
                  Layer {l}
                </text>
              </g>
            );
          })}

          <text
            x={logitsX + nodeW / 2}
            y={16}
            fontSize="11"
            fontFamily="var(--font-mono)"
            fontWeight={600}
            textAnchor="middle"
            fill="#6250D6"
          >
            Logits
          </text>

          {filteredEdges.map((e, idx) => {
            const src = posMap[e.source];
            const dst = posMap[e.target];
            if (!src || !dst) return null;
            const x1 = src.x + nodeW;
            const y1 = src.y + nodeH / 2;
            const x2 = dst.x - 2;
            const y2 = dst.y + nodeH / 2;
            const dx = Math.max(36, (x2 - x1) * 0.45);
            const chOffset = e.channel === "Q" ? -8 : e.channel === "V" ? 8 : 0;
            const dPath = `M ${x1} ${y1} C ${x1 + dx} ${y1 + chOffset}, ${x2 - dx} ${y2 + chOffset}, ${x2} ${y2}`;
            const norm = Math.abs(e.strength) / maxEdge;
            const sw = 1.2 + norm * 3.8;
            const touchesSelected = e.source === selectedId || e.target === selectedId;
            const opacity = selectedInDag ? (touchesSelected ? 0.95 : 0.22) : 0.35 + norm * 0.6;
            const tip = `${e.source} → ${e.target} (${e.channel})\npath-patch strength: ${fmtNum(e.strength, 4)}`;
            return (
              <path
                key={`${e.source}-${e.target}-${e.channel}-${idx}`}
                d={dPath}
                fill="none"
                stroke={CHANNEL_COLOURS[e.channel]}
                strokeWidth={sw}
                strokeOpacity={opacity}
                strokeDasharray={e.strength < 0 ? "4,3" : undefined}
                markerEnd={`url(#web-arrow-${e.channel})`}
                onMouseMove={(ev) => onTooltip(ev.clientX, ev.clientY, tip)}
                onMouseLeave={onHideTooltip}
              />
            );
          })}

          {nodes.map((n) => {
            const p = posMap[n.id];
            if (!p) return null;
            const fillCol = ROLE_COLOURS[n.dominant_role] ?? "#5A6577";
            const isSel = n.id === selectedId;
            const strokeCol = isSel ? "#18181B" : n.in_minimal_circuit ? "#27272A" : "#D4D4CF";
            const strokeW = isSel ? 3 : n.in_minimal_circuit ? 1.8 : 1;
            const tip = `${n.id} (${n.in_minimal_circuit ? "in minimal circuit" : "active neighbour"})\ndominant role: ${n.dominant_role} (${fmtNum(n.dominant_role_weight, 2)})\npatch swap_xk: ${fmtNum(n.patch_swap_xk, 3)}\npatch swap_target: ${fmtNum(n.patch_swap_target, 3)}\npatch interior_vs_wrap: ${fmtNum(n.patch_interior_vs_wrap, 3)}\nDLA int / wrap / halt: ${fmtNum(n.dla_interior, 2)} / ${fmtNum(n.dla_wrap, 2)} / ${fmtNum(n.dla_halt, 2)}\nLOO margin drop: ${fmtNum(n.loo_margin_drop, 2)}`;
            return (
              <g
                key={n.id}
                className="dag-node"
                onClick={() => onSelectHead(n.layer, n.head)}
                onMouseMove={(ev) => onTooltip(ev.clientX, ev.clientY, tip)}
                onMouseLeave={onHideTooltip}
              >
                <rect
                  x={p.x}
                  y={p.y}
                  width={nodeW}
                  height={nodeH}
                  rx={7}
                  fill="#ffffff"
                  stroke={strokeCol}
                  strokeWidth={strokeW}
                />
                <rect x={p.x} y={p.y} width={6} height={nodeH} rx={2} fill={fillCol} />
                <text
                  x={p.x + 14}
                  y={p.y + 16}
                  fontSize="11.5"
                  fontFamily="var(--font-mono)"
                  fontWeight={700}
                  fill="#18181B"
                >
                  {n.id}
                </text>
                <text
                  x={p.x + 14}
                  y={p.y + 30}
                  fontSize="9.5"
                  fontFamily="var(--font-mono)"
                  fill="#5E6370"
                >
                  {n.dominant_role}
                </text>
              </g>
            );
          })}

          <g>
            <rect
              x={logitsX}
              y={logitsY}
              width={nodeW}
              height={nodeH}
              rx={7}
              fill="#F3E8FF"
              stroke="#6250D6"
              strokeWidth={2}
            />
            <text
              x={logitsX + nodeW / 2}
              y={logitsY + 23}
              fontSize="12"
              fontFamily="var(--font-mono)"
              fontWeight={700}
              textAnchor="middle"
              fill="#4C1D95"
            >
              Logits
            </text>
          </g>
        </svg>
      </div>
    </section>
  );
}
