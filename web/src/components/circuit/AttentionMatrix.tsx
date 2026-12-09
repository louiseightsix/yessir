import {
  type CircuitData,
  dominantRoleTag,
  fmtNum,
  SECTION_COLOURS,
  sequentialColour,
} from "../../lib/circuit";
import { SegmentedControl } from "../controls";

interface Props {
  circuit: CircuitData;
  selectedLayer: number;
  selectedHead: number;
  exampleIdx: number;
  stepIdx: number;
  onSelectHead: (layer: number, head: number) => void;
  onSelectExample: (idx: number) => void;
  onSelectStep: (idx: number) => void;
  onTooltip: (x: number, y: number, text: string) => void;
  onHideTooltip: () => void;
}

export function AttentionMatrix({
  circuit,
  selectedLayer,
  selectedHead,
  exampleIdx,
  stepIdx,
  onSelectHead,
  onSelectExample,
  onSelectStep,
  onTooltip,
  onHideTooltip,
}: Props) {
  if (!circuit.examples || circuit.examples.length === 0) {
    return (
      <section className="panel circuit-panel" aria-label="Attention inspector">
        <h2 className="section-heading">Token-to-Token Attention Inspector</h2>
        <p className="muted small-text">No showcase examples recorded.</p>
      </section>
    );
  }

  const ex = circuit.examples[exampleIdx] ?? circuit.examples[0];
  const step = ex.steps[stepIdx] ?? ex.steps[0];
  const mat = ex.attn[selectedLayer]?.[selectedHead] ?? [];
  const T = ex.tokens.length;
  const qPos = step.query_pos;
  const attnRow = mat[qPos] ?? [];

  const exOptions = circuit.examples.map((e, i) => {
    const wraps = e.steps.filter((s) => s.kind === "wrap_around").length;
    return {
      value: String(i),
      label: `#${e.problem_index} (${e.outcome.toUpperCase()}, ${wraps}w)`,
    };
  });

  const headOptions: Array<{ value: string; label: string }> = [];
  for (let l = 0; l < circuit.model.n_layers; l++) {
    for (let h = 0; h < circuit.model.n_heads; h++) {
      const tag = dominantRoleTag(circuit, l, h);
      headOptions.push({
        value: `${l}:${h}`,
        label: `L${l}H${h}${tag ? ` (${tag})` : ""}`,
      });
    }
  }

  const cellPx = 19;
  const padL = 62;
  const padT = 62;
  const band = 5;
  const svgW = padL + T * cellPx + 12;
  const svgH = padT + T * cellPx + 12;

  return (
    <section className="panel circuit-panel" aria-label="Attention inspector">
      <h2 className="section-heading">
        Token-to-Token Attention Inspector — L{selectedLayer}H{selectedHead}
      </h2>

      <div className="circuit-controls">
        <SegmentedControl
          label="Showcase example"
          size="small"
          options={exOptions}
          selected={String(exampleIdx)}
          onSelect={(v) => onSelectExample(Number(v))}
        />

        <select
          aria-label="Select head"
          value={`${selectedLayer}:${selectedHead}`}
          onChange={(e) => {
            const [l, h] = e.target.value.split(":").map(Number);
            onSelectHead(l, h);
          }}
        >
          {headOptions.map((o) => (
            <option key={o.value} value={o.value}>
              {o.label}
            </option>
          ))}
        </select>

        <span className="circuit-legend">
          <span>
            <i className="circuit-swatch" style={{ background: "#6250D6" }} />
            query
          </span>
          <span>
            <i className="circuit-swatch" style={{ background: "#059669" }} />
            x_k
          </span>
          <span>
            <i className="circuit-swatch" style={{ background: "#2A78D6" }} />
            α_match
          </span>
          <span>
            <i className="circuit-swatch" style={{ background: "#D97706" }} />
            α_target
          </span>
        </span>
      </div>

      <div className="step-pills">
        {ex.steps.map((s, i) => {
          const isErr = !s.correct || s.flag_correct === false;
          const cls = [
            "step-pill",
            i === stepIdx ? "is-active" : "",
            s.kind === "wrap_around" ? "is-wrap" : "",
            isErr ? "is-err" : "",
          ]
            .filter(Boolean)
            .join(" ");
          const txt =
            s.kind === "halt"
              ? `halt → ${s.pred_label}`
              : `k=${s.k}: ${s.x_label}→${s.target_label}${s.correct ? "" : ` (pred ${s.pred_label})`}`;
          return (
            <button key={s.k} type="button" className={cls} onClick={() => onSelectStep(i)}>
              {txt}
            </button>
          );
        })}
      </div>

      <div className="ribbon-scroll">
        <div className="ribbon">
          {ex.tokens.map((tok, j) => {
            let hl = "";
            if (j === qPos) hl = "hl-query";
            else if (j === step.x_pos) hl = "hl-x";
            else if (j === step.alpha_match_pos) hl = "hl-match";
            else if (j === step.alpha_target_pos) hl = "hl-target";
            const w = j <= qPos ? (attnRow[j] ?? 0) : 0;
            const role = j <= qPos ? step.key_roles[j] : "future";
            const secCol = SECTION_COLOURS[tok.section] ?? "#5A6577";
            const tip = `pos ${j} (${tok.section}) · ${tok.label} (${tok.hex})${tok.alphabet_rank !== null ? ` · rank s_${tok.alphabet_rank}` : ""}\nrole at step k=${step.k}: ${role}\nL${selectedLayer}H${selectedHead} attn: ${fmtNum(w, 4)}`;
            return (
              <div
                key={j}
                className={`tok-chip ${hl}`}
                style={{ borderTop: `3px solid ${secCol}` }}
                onMouseMove={(e) => onTooltip(e.clientX, e.clientY, tip)}
                onMouseLeave={onHideTooltip}
              >
                <span className="tok-chip-pos">{j}</span>
                <span className="tok-chip-lbl">{tok.label}</span>
                <div className="tok-attn-bar">
                  <div className="tok-attn-fill" style={{ width: `${(w * 100).toFixed(1)}%` }} />
                </div>
                <span className="tok-attn-num">
                  {j <= qPos ? (w >= 0.005 ? fmtNum(w, 2) : "·") : ""}
                </span>
              </div>
            );
          })}
        </div>
      </div>

      <div className="attn-matrix-scroll">
        <svg width={svgW} height={svgH}>
          {ex.tokens.map((tok, i) => {
            const col = SECTION_COLOURS[tok.section] ?? "#8A8F99";
            const x = padL + i * cellPx;
            const y = padT + i * cellPx;
            return (
              <g key={`axis-${i}`}>
                <rect x={x} y={padT - band - 2} width={cellPx - 1} height={band} fill={col} />
                <rect x={padL - band - 2} y={y} width={band} height={cellPx - 1} fill={col} />
                <text
                  x={x + cellPx / 2}
                  y={padT - band - 6}
                  fontSize="9.5"
                  fontFamily="var(--font-mono)"
                  textAnchor="start"
                  transform={`rotate(-55 ${x + cellPx / 2} ${padT - band - 6})`}
                  fill="#3F3F46"
                >
                  {tok.label}
                </text>
                <text
                  x={padL - band - 6}
                  y={y + cellPx * 0.72}
                  fontSize="9.5"
                  fontFamily="var(--font-mono)"
                  textAnchor="end"
                  fill={i === qPos ? "#6250D6" : "#3F3F46"}
                  fontWeight={i === qPos ? 700 : 400}
                >
                  {tok.label}
                </text>
              </g>
            );
          })}

          {ex.tokens.map((qt, qi) => {
            const y = padT + qi * cellPx;
            return (
              <g key={`row-${qi}`}>
                {Array.from({ length: qi + 1 }, (_, ki) => {
                  const kt = ex.tokens[ki];
                  const w = mat[qi]?.[ki] ?? 0;
                  const x = padL + ki * cellPx;
                  const fill = sequentialColour(w, 1.0, "blue").bg;
                  const roleLine = qi === qPos ? `\nrole: ${step.key_roles[ki]}` : "";
                  const tip = `L${selectedLayer}H${selectedHead} · weight = ${fmtNum(w, 4)}\nquery [${qi}] ${qt.label} (${qt.section})\nkey   [${ki}] ${kt.label} (${kt.section})${roleLine}`;
                  return (
                    <rect
                      key={ki}
                      x={x}
                      y={y}
                      width={cellPx - 1}
                      height={cellPx - 1}
                      fill={fill}
                      stroke="#E4E4E0"
                      strokeWidth={0.4}
                      onMouseMove={(e) => onTooltip(e.clientX, e.clientY, tip)}
                      onMouseLeave={onHideTooltip}
                    />
                  );
                })}
                {qi === qPos && (
                  <rect
                    x={padL - 1}
                    y={y - 1}
                    width={(qi + 1) * cellPx + 1}
                    height={cellPx + 1}
                    fill="none"
                    stroke="#6250D6"
                    strokeWidth={1.6}
                    pointerEvents="none"
                  />
                )}
              </g>
            );
          })}
        </svg>
      </div>
    </section>
  );
}
