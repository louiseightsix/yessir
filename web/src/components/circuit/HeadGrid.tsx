import { useState } from "react";
import {
  type CircuitData,
  computeGridMatrix,
  diffGridMatrices,
  divergingColour,
  dominantRoleTag,
  fmtNum,
  type GridMode,
  sequentialColour,
} from "../../lib/circuit";
import { SegmentedControl } from "../controls";

interface Props {
  circuit: CircuitData;
  compareCircuit: CircuitData | null;
  isDiff: boolean;
  selectedLayer: number;
  selectedHead: number;
  onSelectHead: (layer: number, head: number) => void;
}

export function HeadGrid({
  circuit,
  compareCircuit,
  isDiff,
  selectedLayer,
  selectedHead,
  onSelectHead,
}: Props) {
  const [mode, setMode] = useState<GridMode>("dla");
  const [dlaMetric, setDlaMetric] = useState("symbol_margin");
  const [dlaSlice, setDlaSlice] = useState("all_symbol_steps");
  const [roleName, setRoleName] = useState("x_curr");
  const [roleSlice, setRoleSlice] = useState("all_symbol_steps");
  const [subspaceName, setSubspaceName] = useState(
    circuit.subspace_flow.subspaces[0] ?? "symbol",
  );
  const [causalMetric, setCausalMetric] = useState("swap_xk");

  const L = circuit.model.n_layers;
  const H = circuit.model.n_heads;
  const hasCausal = Boolean(circuit.causal);
  const effectiveMode: GridMode = mode === "causal" && !hasCausal ? "dla" : mode;

  const dlaMetrics = Object.keys(circuit.dla.metrics);
  const resolvedDlaMetric = dlaMetrics.includes(dlaMetric) ? dlaMetric : (dlaMetrics[0] ?? "symbol_margin");
  const dlaSlices = Object.entries(circuit.dla.metrics[resolvedDlaMetric] ?? {})
    .filter(([, slice]) => slice !== null)
    .map(([key]) => key);
  const resolvedDlaSlice = dlaSlices.includes(dlaSlice) ? dlaSlice : (dlaSlices[0] ?? "all_symbol_steps");

  const roles = circuit.head_roles.roles;
  const resolvedRole = roles.includes(roleName) ? roleName : (roles[0] ?? "bos");
  const roleSlices = Object.entries(circuit.head_roles.slices)
    .filter(([, slice]) => slice !== null)
    .map(([key]) => key);
  const resolvedRoleSlice = roleSlices.includes(roleSlice) ? roleSlice : (roleSlices[0] ?? "all_symbol_steps");

  const subspaces = circuit.subspace_flow.subspaces;
  const resolvedSubspace = subspaces.includes(subspaceName) ? subspaceName : (subspaces[0] ?? "symbol");

  const causalOptions: Array<{ value: string; label: string }> = [
    { value: "swap_xk", label: "patch: swap_xk (norm recovery)" },
    { value: "swap_target", label: "patch: swap_target (norm recovery)" },
    { value: "interior_vs_wrap", label: "patch: interior_vs_wrap (norm recovery)" },
    { value: "corrupt_out_prev", label: "patch: corrupt_out_prev (delta/recovery)" },
    { value: "loo_margin_drop", label: "ablation: LOO margin drop" },
  ].filter(
    (opt) =>
      opt.value === "loo_margin_drop" ||
      Boolean(circuit.causal?.interventions[opt.value]),
  );
  const resolvedCausalMetric = causalOptions.some((o) => o.value === causalMetric)
    ? causalMetric
    : (causalOptions[0]?.value ?? "loo_margin_drop");

  const opts = {
    mode: effectiveMode,
    dlaMetric: resolvedDlaMetric,
    dlaSlice: resolvedDlaSlice,
    roleName: resolvedRole,
    roleSlice: resolvedRoleSlice,
    subspaceName: resolvedSubspace,
    causalMetric: resolvedCausalMetric,
  };

  let grid = computeGridMatrix(circuit, opts);
  const showingDiff = Boolean(isDiff && compareCircuit);
  if (showingDiff && compareCircuit) {
    const gridB = computeGridMatrix(compareCircuit, opts);
    grid = diffGridMatrices(grid, gridB);
  }

  let maxAbs = 0;
  for (let l = 0; l < L; l++) {
    for (let h = 0; h < H; h++) maxAbs = Math.max(maxAbs, Math.abs(grid.heads[l][h]));
    if (grid.ffns[l] !== null) maxAbs = Math.max(maxAbs, Math.abs(grid.ffns[l]!));
  }

  const modeOptions: Array<{ value: GridMode; label: string }> = [
    { value: "dla", label: "Direct Logit Attribution" },
    { value: "role", label: "Attention to Role" },
    { value: "subspace", label: "Subspace Write %" },
    ...(hasCausal ? [{ value: "causal" as const, label: "Causal Patching" }] : []),
  ];

  // Selected head profile
  const roleVec =
    circuit.head_roles.slices.all_symbol_steps?.mean[selectedLayer]?.[selectedHead] ?? [];
  const dlaInt = circuit.dla.metrics.symbol_margin?.interior?.heads[selectedLayer]?.[selectedHead];
  const dlaWrap = circuit.dla.metrics.symbol_margin?.wrap_around?.heads[selectedLayer]?.[selectedHead];
  const dlaHalt = circuit.dla.metrics.halt_margin?.halt?.heads[selectedLayer]?.[selectedHead];
  const rms = circuit.subspace_flow.activations.head_rms[selectedLayer]?.[selectedHead];
  const writeSplit = Object.entries(
    circuit.subspace_flow.activations.head_write[selectedLayer]?.[selectedHead] ?? {},
  )
    .map(([k, v]) => `${k}:${Math.round(v * 100)}%`)
    .join(" · ");

  return (
    <section className="panel circuit-panel" aria-label="Layer by head overview">
      <h2 className="section-heading">
        Layer × Head Overview {showingDiff ? "(Diff: A − B)" : ""}
      </h2>

      <div className="circuit-controls">
        <SegmentedControl
          label="Overview colouring mode"
          size="small"
          options={modeOptions}
          selected={effectiveMode}
          onSelect={setMode}
        />

        {effectiveMode === "dla" && (
          <>
            <select
              aria-label="DLA metric"
              value={resolvedDlaMetric}
              onChange={(e) => setDlaMetric(e.target.value)}
            >
              {dlaMetrics.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
            <select
              aria-label="DLA slice"
              value={resolvedDlaSlice}
              onChange={(e) => setDlaSlice(e.target.value)}
            >
              {dlaSlices.map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>
          </>
        )}

        {effectiveMode === "role" && (
          <>
            <select
              aria-label="Semantic role"
              value={resolvedRole}
              onChange={(e) => setRoleName(e.target.value)}
            >
              {roles.map((r) => (
                <option key={r} value={r}>
                  role: {r}
                </option>
              ))}
            </select>
            <select
              aria-label="Role slice"
              value={resolvedRoleSlice}
              onChange={(e) => setRoleSlice(e.target.value)}
            >
              {roleSlices.map((s) => (
                <option key={s} value={s}>
                  slice: {s}
                </option>
              ))}
            </select>
          </>
        )}

        {effectiveMode === "subspace" && (
          <select
            aria-label="Subspace"
            value={resolvedSubspace}
            onChange={(e) => setSubspaceName(e.target.value)}
          >
            {subspaces.map((s) => (
              <option key={s} value={s}>
                subspace: {s}
              </option>
            ))}
          </select>
        )}

        {effectiveMode === "causal" && (
          <select
            aria-label="Causal metric"
            value={resolvedCausalMetric}
            onChange={(e) => setCausalMetric(e.target.value)}
          >
            {causalOptions.map((opt) => (
              <option key={opt.value} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>
        )}
      </div>

      <div className="head-grid-layout">
        <div>
          {grid.unavailableReason ? (
            <div className="circuit-notice" role="status">
              <strong>Unavailable in this view.</strong> {grid.unavailableReason}
            </div>
          ) : (
            <>
              <div className="head-grid-scroll">
                <table className="head-grid">
                  <thead>
                    <tr>
                      <th />
                      {Array.from({ length: H }, (_, h) => (
                        <th key={h}>H{h}</th>
                      ))}
                      <th>FFN</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Array.from({ length: L }, (_, l) => {
                      const fv = grid.ffns[l];
                      const fcol =
                        fv !== null
                          ? grid.scale === "diverging"
                            ? divergingColour(fv, maxAbs)
                            : sequentialColour(fv, 1.0, "purple")
                          : null;
                      return (
                        <tr key={l}>
                          <th>L{l}</th>
                          {Array.from({ length: H }, (_, h) => {
                            const v = grid.heads[l][h];
                            const col =
                              grid.scale === "diverging"
                                ? divergingColour(v, maxAbs)
                                : sequentialColour(
                                    v,
                                    1.0,
                                    effectiveMode === "subspace" ? "purple" : "blue",
                                  );
                            const isSel = l === selectedLayer && h === selectedHead;
                            const tag = dominantRoleTag(circuit, l, h);
                            const valStr =
                              effectiveMode === "subspace" && !showingDiff
                                ? `${Math.round(v * 100)}%`
                                : fmtNum(v, 2);
                            return (
                              <td
                                key={h}
                                className={`head-cell${isSel ? " is-selected" : ""}`}
                                style={{ background: col.bg, color: col.fg }}
                                onClick={() => onSelectHead(l, h)}
                              >
                                <span className="head-cell-val">{valStr}</span>
                                <span className="head-cell-tag">{tag || "\u00a0"}</span>
                              </td>
                            );
                          })}
                          {fv !== null && fcol ? (
                            <td
                              className="head-cell is-ffn"
                              style={{ background: fcol.bg, color: fcol.fg }}
                            >
                              <span className="head-cell-val">
                                {effectiveMode === "subspace" && !showingDiff
                                  ? `${Math.round(fv * 100)}%`
                                  : fmtNum(fv, 2)}
                              </span>
                              <span className="head-cell-tag">FFN</span>
                            </td>
                          ) : (
                            <td
                              className="head-cell is-ffn"
                              style={{ background: "var(--c-field)", color: "var(--c-disabled)" }}
                            >
                              <span className="head-cell-val">—</span>
                            </td>
                          )}
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              <div className="head-grid-footer">
                {grid.emb !== null && (
                  <span>
                    emb DLA: <strong>{fmtNum(grid.emb, 3)}</strong>
                  </span>
                )}
                {grid.total !== null && (
                  <span>
                    exact total margin: <strong>{fmtNum(grid.total, 3)}</strong>
                  </span>
                )}
                <span>
                  samples: <strong>{grid.count ?? 0}</strong>
                </span>
                <span>click any head cell to inspect</span>
              </div>
            </>
          )}
        </div>

        <div className="head-profile">
          <div className="eyebrow">
            Selected Head: L{selectedLayer}H{selectedHead}
          </div>
          <div className="head-profile-kv">
            <div>
              <span className="muted">DLA int</span>
              <strong>{fmtNum(dlaInt, 3)}</strong>
            </div>
            <div>
              <span className="muted">DLA wrap</span>
              <strong>{fmtNum(dlaWrap, 3)}</strong>
            </div>
            <div>
              <span className="muted">DLA halt</span>
              <strong>{fmtNum(dlaHalt, 3)}</strong>
            </div>
            <div>
              <span className="muted">write RMS</span>
              <strong>{fmtNum(rms, 3)}</strong>
            </div>
          </div>
          <div className="mono small-text muted">Act write: {writeSplit}</div>
          <div>
            <div className="eyebrow" style={{ marginBottom: 6 }}>
              Mean Attention by Role (symbol steps)
            </div>
            {roles.map((r, i) => {
              const val = roleVec[i] ?? 0;
              return (
                <div key={r} className="role-bar-row">
                  <span>{r}</span>
                  <div className="role-bar-track">
                    <div
                      className="role-bar-fill"
                      style={{ width: `${(val * 100).toFixed(1)}%` }}
                    />
                  </div>
                  <span>{fmtNum(val, 3)}</span>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </section>
  );
}
