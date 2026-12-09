import { useState } from "react";
import { type CircuitData, fmtNum, SUBSPACE_COLOURS } from "../../lib/circuit";
import { SegmentedControl } from "../controls";

type WiringMode = "activations" | "q_read" | "k_read" | "v_read" | "o_write";

interface Props {
  circuit: CircuitData;
}

function StackedRow({
  label,
  fracMap,
  subspaces,
  rightText,
}: {
  label: string;
  fracMap: Record<string, number>;
  subspaces: string[];
  rightText: string;
}) {
  return (
    <div className="stacked-row">
      <span>{label}</span>
      <div className="stacked-bar">
        {subspaces.map((name) => {
          const pct = (fracMap[name] ?? 0) * 100;
          return (
            <div
              key={name}
              style={{
                width: `${pct.toFixed(2)}%`,
                background: SUBSPACE_COLOURS[name] ?? "#5A6577",
              }}
              title={`${name}: ${pct.toFixed(1)}%`}
            />
          );
        })}
      </div>
      <span style={{ textAlign: "right", color: "var(--c-muted)" }}>{rightText}</span>
    </div>
  );
}

export function SubspaceFlow({ circuit }: Props) {
  const [mode, setMode] = useState<WiringMode>("activations");
  const sf = circuit.subspace_flow;
  const subs = sf.subspaces;
  const L = circuit.model.n_layers;
  const H = circuit.model.n_heads;

  return (
    <section className="panel circuit-panel" aria-label="Orthogonal subspace wiring">
      <h2 className="section-heading">Orthogonal Subspace Wiring</h2>

      <div className="circuit-controls">
        <SegmentedControl
          label="Subspace wiring view"
          size="small"
          options={[
            { value: "activations" as const, label: "Activation Write Energy" },
            { value: "q_read" as const, label: "W_Q Read" },
            { value: "k_read" as const, label: "W_K Read" },
            { value: "v_read" as const, label: "W_V Read" },
            { value: "o_write" as const, label: "W_O Write" },
          ]}
          selected={mode}
          onSelect={setMode}
        />
        <div className="circuit-legend">
          {subs.map((s) => (
            <span key={s}>
              <i
                className="circuit-swatch"
                style={{ background: SUBSPACE_COLOURS[s] ?? "#5A6577" }}
              />
              {s}
            </span>
          ))}
        </div>
      </div>

      <div className="subspace-grid">
        {Array.from({ length: L }, (_, l) => (
          <div key={l} className="subspace-layer-card">
            <div className="eyebrow" style={{ marginBottom: 6 }}>
              Layer {l}
            </div>
            {Array.from({ length: H }, (_, h) => {
              const fracMap =
                mode === "activations"
                  ? sf.activations.head_write[l][h]
                  : sf.weights[mode][l][h];
              const rightText =
                mode === "activations"
                  ? `rms ${fmtNum(sf.activations.head_rms[l][h], 2)}`
                  : `${Math.round((fracMap[subs[0]] ?? 0) * 100)}%`;
              return (
                <StackedRow
                  key={h}
                  label={`H${h}`}
                  fracMap={fracMap}
                  subspaces={subs}
                  rightText={rightText}
                />
              );
            })}
            {mode === "activations" ? (
              <StackedRow
                label="FFN"
                fracMap={sf.activations.ffn_write[l]}
                subspaces={subs}
                rightText={`rms ${fmtNum(sf.activations.ffn_rms[l], 2)}`}
              />
            ) : mode === "o_write" ? (
              <StackedRow
                label="FFN↓"
                fracMap={sf.weights.ffn_down_write[l]}
                subspaces={subs}
                rightText={`${Math.round((sf.weights.ffn_down_write[l][subs[0]] ?? 0) * 100)}%`}
              />
            ) : (
              <StackedRow
                label="FFN↑"
                fracMap={sf.weights.ffn_up_read[l]}
                subspaces={subs}
                rightText={`${Math.round((sf.weights.ffn_up_read[l][subs[0]] ?? 0) * 100)}%`}
              />
            )}
          </div>
        ))}

        <div className="subspace-layer-card">
          <div className="eyebrow" style={{ marginBottom: 6 }}>
            Output Head Read
          </div>
          {Object.entries(sf.weights.head_read).map(([name, fracMap]) => (
            <StackedRow
              key={name}
              label={name}
              fracMap={fracMap}
              subspaces={subs}
              rightText={`${Math.round((fracMap[subs[0]] ?? 0) * 100)}%`}
            />
          ))}
        </div>
      </div>
    </section>
  );
}
