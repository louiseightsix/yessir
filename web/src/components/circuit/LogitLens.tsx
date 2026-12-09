import { useState } from "react";
import { type CircuitData, fmtPct, sequentialColour } from "../../lib/circuit";
import { SegmentedControl } from "../controls";

type LensMode = "p_target" | "p_x_curr" | "p_halt";

interface Props {
  circuit: CircuitData;
  exampleIdx: number;
  onTooltip: (x: number, y: number, text: string) => void;
  onHideTooltip: () => void;
}

export function LogitLens({ circuit, exampleIdx, onTooltip, onHideTooltip }: Props) {
  const [lensMode, setLensMode] = useState<LensMode>("p_target");

  if (!circuit.examples || circuit.examples.length === 0) {
    return (
      <section className="panel circuit-panel" aria-label="Logit lens">
        <h2 className="section-heading">Logit Lens Depth Strip</h2>
        <p className="muted small-text">No showcase examples recorded.</p>
      </section>
    );
  }

  const ex = circuit.examples[exampleIdx] ?? circuit.examples[0];
  const hue = lensMode === "p_target" ? "green" : lensMode === "p_x_curr" ? "amber" : "purple";

  return (
    <section className="panel circuit-panel" aria-label="Logit lens">
      <h2 className="section-heading">
        Logit Lens Depth Strip — Example #{ex.problem_index} ({ex.outcome.toUpperCase()})
      </h2>

      <div className="circuit-controls">
        <SegmentedControl
          label="Logit lens probability mode"
          size="small"
          options={[
            { value: "p_target" as const, label: "Colour by P(target)" },
            { value: "p_x_curr" as const, label: "Colour by P(x_k copy)" },
            { value: "p_halt" as const, label: "Colour by P(halt)" },
          ]}
          selected={lensMode}
          onSelect={setLensMode}
        />
        <span className="muted small-text">
          Cell shows top-1 token and selected probability; hover for top-5 breakdown.
        </span>
      </div>

      <div style={{ overflowX: "auto" }}>
        <table className="lens-table">
          <thead>
            <tr>
              <th>stage</th>
              {ex.steps.map((s) => {
                const badge = s.kind === "wrap_around" ? " ↻" : s.kind === "halt" ? " ⏹" : "";
                const status = s.correct && s.flag_correct !== false ? "" : " ✗";
                const sub =
                  s.kind === "halt" ? `→ ${s.target_label}` : `${s.x_label} → ${s.target_label}`;
                return (
                  <th key={s.k}>
                    k={s.k}
                    {badge}
                    {status}
                    <div style={{ fontWeight: 400, fontSize: 10.5 }}>{sub}</div>
                  </th>
                );
              })}
            </tr>
          </thead>
          <tbody>
            {ex.logit_lens.map((stageObj) => (
              <tr key={stageObj.stage}>
                <td className="stage-lbl">{stageObj.stage}</td>
                {stageObj.steps.map((ls, idx) => {
                  const stepInfo = ex.steps[idx];
                  const val = ls[lensMode];
                  const top1 = ls.top5[0];
                  const col =
                    val === null
                      ? { bg: "var(--c-field)", fg: "var(--c-disabled)" }
                      : sequentialColour(val, 1.0, hue);
                  const top5Lines = ls.top5
                    .map(([, lbl, p]) => `  ${lbl.padEnd(7)} ${(p * 100).toFixed(1)}%`)
                    .join("\n");
                  const tip = `${stageObj.stage} · step k=${stepInfo.k} (target ${stepInfo.target_label})\nP(target)=${fmtPct(ls.p_target)}  P(x_k)=${fmtPct(ls.p_x_curr)}  P(halt)=${fmtPct(ls.p_halt)}\nTop-5:\n${top5Lines}`;
                  const dispProb = val === null ? "—" : `${Math.round(val * 100)}%`;
                  return (
                    <td
                      key={ls.k}
                      className="lens-cell"
                      style={{ background: col.bg, color: col.fg }}
                      onMouseMove={(e) => onTooltip(e.clientX, e.clientY, tip)}
                      onMouseLeave={onHideTooltip}
                    >
                      <div style={{ fontWeight: 650 }}>{top1?.[1] ?? "—"}</div>
                      <div style={{ fontSize: 10, opacity: 0.88 }}>{dispProb}</div>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
