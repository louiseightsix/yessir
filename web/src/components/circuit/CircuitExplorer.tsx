import { useCallback, useEffect, useState } from "react";
import {
  type CircuitData,
  type ComparableRunOption,
  fmtPct,
  SUBSPACE_COLOURS,
} from "../../lib/circuit";
import { SegmentedControl } from "../controls";
import { AttentionMatrix } from "./AttentionMatrix";
import { CircuitDag } from "./CircuitDag";
import { HeadGrid } from "./HeadGrid";
import { LogitLens } from "./LogitLens";
import { SubspaceFlow } from "./SubspaceFlow";

type ExplorerTab = "all" | "overview" | "dag" | "attention" | "lens" | "subspace";
type RunView = "a" | "b" | "diff";

interface Props {
  runName: string;
  circuitUrl: string;
  comparableRuns: ComparableRunOption[];
}

export default function CircuitExplorer({ runName, circuitUrl, comparableRuns }: Props) {
  const [circuit, setCircuit] = useState<CircuitData | null>(null);
  const [primaryError, setPrimaryError] = useState<string | null>(null);

  const [tab, setTab] = useState<ExplorerTab>("all");
  const [selectedLayer, setSelectedLayer] = useState(0);
  const [selectedHead, setSelectedHead] = useState(0);
  const [exampleIdx, setExampleIdx] = useState(0);
  const [stepIdx, setStepIdx] = useState(0);

  // Side-by-side comparison state (fetched on demand from /<exp>/runs/<run>/circuit.json)
  const [compareName, setCompareName] = useState<string>("");
  const [compareCache, setCompareCache] = useState<Record<string, CircuitData>>({});
  const [compareLoading, setCompareLoading] = useState(false);
  const [compareError, setCompareError] = useState<string | null>(null);
  const [runView, setRunView] = useState<RunView>("a");

  const [tooltip, setTooltip] = useState<{ x: number; y: number; text: string } | null>(null);

  const showTooltip = useCallback((clientX: number, clientY: number, text: string) => {
    const pad = 12;
    const maxW = typeof window !== "undefined" ? window.innerWidth : 1200;
    const maxH = typeof window !== "undefined" ? window.innerHeight : 800;
    const x = Math.max(pad, Math.min(maxW - 350, clientX + pad));
    const y = Math.max(pad, Math.min(maxH - 180, clientY + pad));
    setTooltip({ x, y, text });
  }, []);

  const hideTooltip = useCallback(() => setTooltip(null), []);

  // Load Run A on demand from its static JSON endpoint so HTML pages stay small.
  useEffect(() => {
    let cancelled = false;
    setCircuit(null);
    setPrimaryError(null);
    fetch(circuitUrl)
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json() as Promise<CircuitData>;
      })
      .then((data) => {
        if (cancelled) return;
        setCircuit(data);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setPrimaryError(err instanceof Error ? err.message : "Failed to load circuit.json");
      });
    return () => {
      cancelled = true;
    };
  }, [circuitUrl]);

  // Support `?compare=<runName>` deep-linking on initial mount.
  useEffect(() => {
    if (typeof window === "undefined") return;
    const param = new URLSearchParams(window.location.search).get("compare");
    if (param && comparableRuns.some((r) => r.name === param)) {
      setCompareName(param);
    }
  }, [comparableRuns]);

  useEffect(() => {
    if (!compareName) {
      setRunView("a");
      setCompareLoading(false);
      setCompareError(null);
      return;
    }
    if (compareCache[compareName]) {
      setCompareLoading(false);
      setCompareError(null);
      return;
    }
    const option = comparableRuns.find((r) => r.name === compareName);
    if (!option) {
      setCompareLoading(false);
      return;
    }

    let cancelled = false;
    setCompareLoading(true);
    setCompareError(null);
    fetch(option.jsonUrl)
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json() as Promise<CircuitData>;
      })
      .then((data) => {
        if (cancelled) return;
        setCompareCache((prev) => ({ ...prev, [compareName]: data }));
        setCompareLoading(false);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setCompareError(err instanceof Error ? err.message : "Failed to load comparison circuit");
        setCompareLoading(false);
      });
    return () => {
      cancelled = true;
      setCompareLoading(false);
    };
  }, [compareName, compareCache, comparableRuns]);

  if (primaryError) {
    return (
      <section className="panel circuit-panel" aria-label="Circuit loading error">
        <div className="circuit-notice" role="alert">
          <strong>Failed to load circuit data for {runName}.</strong> {primaryError}
        </div>
      </section>
    );
  }

  if (!circuit) {
    return (
      <section className="panel circuit-panel" aria-label="Loading circuit data">
        <p className="muted small-text mono">Loading circuit data from {circuitUrl}…</p>
      </section>
    );
  }

  const compareCircuit = compareName ? (compareCache[compareName] ?? null) : null;
  const activeCircuit = runView === "b" && compareCircuit ? compareCircuit : circuit;

  const m = activeCircuit.model;
  const a = activeCircuit.analysis;
  const safeLayer = Math.max(0, Math.min(selectedLayer, m.n_layers - 1));
  const safeHead = Math.max(0, Math.min(selectedHead, m.n_heads - 1));
  const emTone =
    a.teacher_forced_exact_match >= 0.95
      ? "is-ok"
      : a.teacher_forced_exact_match >= 0.5
        ? "is-warn"
        : "is-fail";

  function handleSelectHead(layer: number, head: number) {
    setSelectedLayer(layer);
    setSelectedHead(head);
  }

  function handleSelectExample(idx: number) {
    setExampleIdx(idx);
    setStepIdx(0);
  }

  const safeExampleIdx =
    exampleIdx < activeCircuit.examples.length ? exampleIdx : 0;
  const safeStepIdx =
    activeCircuit.examples[safeExampleIdx] &&
    stepIdx < activeCircuit.examples[safeExampleIdx].steps.length
      ? stepIdx
      : 0;

  return (
    <div className="circuit-explorer">
      <section className="panel circuit-panel" aria-label="Circuit summary">
        <div className="circuit-summary-top">
          <div className="circuit-badges">
            <span className="circuit-badge">{activeCircuit.variant}</span>
            <span className="circuit-badge">{m.head_type}</span>
            <span className="circuit-badge">{m.embedding_mode}</span>
            {m.use_rope && <span className="circuit-badge">rope</span>}
            <span className="circuit-badge">
              {m.n_layers}L × {m.n_heads}H · d={m.d_model} · ff={m.d_ff}
            </span>
            <span className={`circuit-badge ${emTone}`}>
              TF EM {fmtPct(a.teacher_forced_exact_match)}
            </span>
            <span className="circuit-badge">
              TF step {fmtPct(a.teacher_forced_step_accuracy)}
            </span>
            <span className="circuit-badge">
              wrap {fmtPct(a.teacher_forced_wrap_accuracy)}
            </span>
            <span className="circuit-badge">
              halt {fmtPct(a.teacher_forced_halt_accuracy)}
            </span>
          </div>

          {comparableRuns.length > 0 && (
            <div className="circuit-compare-bar">
              <label htmlFor="circuit-compare-select">Compare with</label>
              <select
                id="circuit-compare-select"
                value={compareName}
                onChange={(e) => {
                  const next = e.target.value;
                  setCompareName(next);
                  if (!next) setRunView("a");
                }}
              >
                <option value="">None</option>
                {comparableRuns.map((r) => (
                  <option key={r.name} value={r.name}>
                    {r.short}
                    {r.variant ? ` (${r.variant})` : ""}
                  </option>
                ))}
              </select>

              {compareLoading && <span className="muted small-text">loading…</span>}
              {compareError && (
                <span className="flawed-reason small-text">{compareError}</span>
              )}
              {compareCircuit && (
                <SegmentedControl
                  label="Comparison view"
                  size="small"
                  options={[
                    { value: "a" as const, label: "Run A" },
                    { value: "b" as const, label: "Run B" },
                    { value: "diff" as const, label: "Diff (A − B)" },
                  ]}
                  selected={runView}
                  onSelect={(next) => {
                    setRunView(next);
                    setExampleIdx(0);
                    setStepIdx(0);
                  }}
                />
              )}
            </div>
          )}
        </div>

        <div className="subspace-bar-wrap">
          <div className="subspace-bar">
            {Object.entries(m.subspaces).map(([name, [s0, s1]]) => {
              const width = s1 - s0;
              const pct = (width / m.d_model) * 100;
              return (
                <div
                  key={name}
                  className="subspace-seg"
                  style={{
                    width: `${pct}%`,
                    background: SUBSPACE_COLOURS[name] ?? "#5A6577",
                  }}
                  title={`${name}: [${s0}, ${s1}) (${width}d)`}
                >
                  {name} {width}d
                </div>
              );
            })}
          </div>
          <span className="muted small-text mono">
            {a.num_problems} ID problems · seed {a.seed} · schema v{activeCircuit.schema_version}
          </span>
        </div>

        <div className="circuit-tabs">
          <SegmentedControl
            label="Circuit sections"
            size="small"
            options={[
              { value: "all" as const, label: "All views" },
              { value: "overview" as const, label: "Overview Grid" },
              { value: "dag" as const, label: "Causal DAG" },
              { value: "attention" as const, label: "Attention" },
              { value: "lens" as const, label: "Logit Lens" },
              { value: "subspace" as const, label: "Subspace Flow" },
            ]}
            selected={tab}
            onSelect={setTab}
          />
          {runView === "b" && compareCircuit && (
            <span className="muted small-text mono">
              Viewing Run B: <strong>{compareCircuit.run_name}</strong>
            </span>
          )}
        </div>
      </section>

      {(tab === "all" || tab === "overview") && (
        <HeadGrid
          circuit={activeCircuit}
          compareCircuit={compareCircuit}
          isDiff={runView === "diff"}
          selectedLayer={safeLayer}
          selectedHead={safeHead}
          onSelectHead={handleSelectHead}
        />
      )}

      {(tab === "all" || tab === "dag") && (
        <CircuitDag
          circuit={activeCircuit}
          selectedLayer={safeLayer}
          selectedHead={safeHead}
          onSelectHead={handleSelectHead}
          onTooltip={showTooltip}
          onHideTooltip={hideTooltip}
        />
      )}

      {(tab === "all" || tab === "attention") && (
        <AttentionMatrix
          circuit={activeCircuit}
          selectedLayer={safeLayer}
          selectedHead={safeHead}
          exampleIdx={safeExampleIdx}
          stepIdx={safeStepIdx}
          onSelectHead={handleSelectHead}
          onSelectExample={handleSelectExample}
          onSelectStep={setStepIdx}
          onTooltip={showTooltip}
          onHideTooltip={hideTooltip}
        />
      )}

      {(tab === "all" || tab === "lens") && (
        <LogitLens
          circuit={activeCircuit}
          exampleIdx={safeExampleIdx}
          onTooltip={showTooltip}
          onHideTooltip={hideTooltip}
        />
      )}

      {(tab === "all" || tab === "subspace") && (
        <SubspaceFlow circuit={activeCircuit} />
      )}

      {tooltip && (
        <div
          className="circuit-tooltip"
          style={{ left: tooltip.x, top: tooltip.y }}
          role="tooltip"
        >
          {tooltip.text}
        </div>
      )}
    </div>
  );
}
