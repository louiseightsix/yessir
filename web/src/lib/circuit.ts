// Types and pure visualisation helpers for `results/<experiment>/<run>/circuit.json` (schema v1 & v2).

export interface CircuitModelInfo {
  n_layers: number;
  n_heads: number;
  d_model: number;
  d_ff: number;
  head_type: string;
  embedding_mode: string;
  use_rope?: boolean;
  include_offset: boolean;
  subspaces: Record<string, [number, number]>;
}

export interface CircuitAnalysisSummary {
  num_problems: number;
  seed: number | string;
  teacher_forced_exact_match: number;
  teacher_forced_step_accuracy: number;
  teacher_forced_wrap_accuracy: number | null;
  teacher_forced_halt_accuracy: number;
}

export interface CircuitRoleSlice {
  count: number;
  /** `(n_layers, n_heads, n_roles)` mean attention weights. */
  mean: number[][][];
}

export interface CircuitHeadRoles {
  roles: string[];
  slices: Record<string, CircuitRoleSlice | null>;
}

export interface CircuitDlaSlice {
  count: number;
  emb: number;
  heads: number[][];
  ffns: number[];
  total: number;
}

export interface CircuitDla {
  metrics: Record<string, Record<string, CircuitDlaSlice | null>>;
}

export interface CircuitSubspaceFlow {
  subspaces: string[];
  weights: {
    q_read: Array<Array<Record<string, number>>>;
    k_read: Array<Array<Record<string, number>>>;
    v_read: Array<Array<Record<string, number>>>;
    o_write: Array<Array<Record<string, number>>>;
    ffn_gate_read: Array<Record<string, number>>;
    ffn_up_read: Array<Record<string, number>>;
    ffn_down_write: Array<Record<string, number>>;
    head_read: Record<string, Record<string, number>>;
  };
  activations: {
    query_steps: number;
    head_write: Array<Array<Record<string, number>>>;
    head_rms: number[][];
    ffn_write: Array<Record<string, number>>;
    ffn_rms: number[];
  };
}

export interface CircuitTokenMeta {
  pos: number;
  id: number;
  hex: string;
  label: string;
  section: string;
  position_id: number;
  token_type: string;
  alphabet_rank: number | null;
}

export interface CircuitStepMeta {
  k: number;
  query_pos: number;
  kind: "interior" | "wrap_around" | "halt";
  x_pos: number | null;
  x_id: number | null;
  x_label: string | null;
  alpha_match_pos: number | null;
  alpha_target_pos: number | null;
  target_id: number;
  target_label: string;
  pred_id: number;
  pred_label: string;
  correct: boolean;
  key_roles: string[];
  target_flag_id?: number;
  target_flag_label?: string;
  pred_flag_id?: number;
  pred_flag_label?: string;
  flag_correct?: boolean;
}

export interface CircuitLogitLensStep {
  k: number;
  top5: Array<[number, string, number]>;
  p_target: number;
  p_x_curr: number | null;
  p_halt: number;
}

export interface CircuitLogitLensStage {
  stage: string;
  steps: CircuitLogitLensStep[];
}

export interface CircuitExample {
  problem_index: number;
  outcome: "pass" | "fail";
  alphabet: number[];
  x: number[];
  offset: number;
  tokens: CircuitTokenMeta[];
  steps: CircuitStepMeta[];
  logit_lens: CircuitLogitLensStage[];
  /** `(n_layers, n_heads, T, T)` causal attention weights. */
  attn: number[][][][];
}

export interface CircuitInterventionResult {
  num_pairs: number;
  clean_metric: number;
  corrupt_metric: number;
  effect_delta: number;
  invariant: boolean;
  heads: number[][];
  ffns: number[];
  heads_raw_delta?: number[][];
  ffns_raw_delta?: number[];
}

export interface CircuitFaithfulnessPoint {
  num_kept_heads: number;
  total_heads: number;
  ablated_step_accuracy: number;
  ablated_wrap_accuracy: number | null;
  ablated_halt_accuracy: number;
  ablated_exact_match: number;
}

export interface CircuitAblation {
  leave_one_out_margin_drop: number[][];
  leave_one_out_step_acc: number[][];
  leave_one_out_halt_acc?: number[][];
  ranked_heads: string[];
  baseline: {
    step_accuracy: number;
    wrap_accuracy: number | null;
    halt_accuracy: number;
    exact_match: number;
  };
  faithfulness_curve: CircuitFaithfulnessPoint[];
  minimal_circuit: {
    kept_heads: string[];
    num_kept_heads: number;
    total_heads: number;
    ablated_step_accuracy: number;
    ablated_wrap_accuracy: number | null;
    ablated_halt_accuracy: number;
    ablated_exact_match: number;
  };
}

export type DagChannel = "Q" | "K" | "V" | "direct";

export interface CircuitDagNode {
  id: string;
  layer: number;
  head: number;
  kind: string;
  dominant_role: string;
  dominant_role_weight: number;
  patch_swap_xk: number | null;
  patch_swap_target: number | null;
  patch_interior_vs_wrap: number | null;
  dla_interior: number | null;
  dla_wrap: number | null;
  dla_halt: number | null;
  loo_margin_drop: number;
  in_minimal_circuit: boolean;
}

export interface CircuitDagEdge {
  source: string;
  target: string;
  channel: DagChannel;
  strength: number;
}

export interface CircuitCausalGraph {
  source_intervention: string;
  edge_threshold: number;
  nodes: CircuitDagNode[];
  edges: CircuitDagEdge[];
}

export interface CircuitCausal {
  num_pairs: number;
  interventions: Record<string, CircuitInterventionResult | null>;
  ablation: CircuitAblation;
  graph: CircuitCausalGraph;
}

export interface CircuitData {
  schema_version: number;
  experiment: string;
  variant: string;
  run_name: string;
  model: CircuitModelInfo;
  analysis: CircuitAnalysisSummary;
  head_roles: CircuitHeadRoles;
  dla: CircuitDla;
  subspace_flow: CircuitSubspaceFlow;
  examples: CircuitExample[];
  causal?: CircuitCausal;
}

export interface ComparableRunOption {
  name: string;
  short: string;
  variant: string | null;
  jsonUrl: string;
}

// ---------------------------------------------------------------------------
// Palette & colour scales (aligned with web/src/styles/tokens.css)
// ---------------------------------------------------------------------------

export const SUBSPACE_COLOURS: Record<string, string> = {
  symbol: "#2F5BD3",
  token_type: "#D97706",
  position: "#059669",
  scratch: "#6250D6",
};

export const SECTION_COLOURS: Record<string, string> = {
  special: "#5A6577",
  alphabet: "#2A78D6",
  offset: "#D97706",
  input: "#059669",
  output: "#6250D6",
};

export const CHANNEL_COLOURS: Record<DagChannel, string> = {
  Q: "#E34948",
  K: "#2F5BD3",
  V: "#1BAF7A",
  direct: "#6250D6",
};

export const ROLE_COLOURS: Record<string, string> = {
  x_curr: "#059669",
  x_prev: "#1BAF7A",
  x_other: "#6EE7B7",
  alpha_match: "#2A78D6",
  alpha_target: "#D97706",
  alpha_other: "#7DD3FC",
  sep_alpha: "#5A6577",
  sep_offset: "#8A8F99",
  sep_input: "#3F3F46",
  offset: "#EDA100",
  out_prev: "#6250D6",
  out_other: "#A78BFA",
  bos: "#27272A",
  mixed: "#8A8F99",
};

const ROLE_SHORT_TAGS: Record<string, string> = {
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

export interface CellColour {
  bg: string;
  fg: string;
}

export function divergingColour(val: number, maxAbs: number): CellColour {
  if (!maxAbs || maxAbs < 1e-9) return { bg: "#ffffff", fg: "#18181b" };
  const t = Math.max(-1, Math.min(1, val / maxAbs));
  const a = Math.abs(t);
  let r: number;
  let g: number;
  let b: number;
  if (t >= 0) {
    r = Math.round(255 - a * (255 - 21));
    g = Math.round(255 - a * (255 - 128));
    b = Math.round(255 - a * (255 - 61));
  } else {
    r = Math.round(255 - a * (255 - 180));
    g = Math.round(255 - a * (255 - 35));
    b = Math.round(255 - a * (255 - 24));
  }
  return { bg: `rgb(${r},${g},${b})`, fg: a > 0.56 ? "#ffffff" : "#18181b" };
}

export function sequentialColour(
  val: number,
  maxVal = 1.0,
  hue: "blue" | "purple" | "amber" | "green" = "blue",
): CellColour {
  const t = Math.max(0, Math.min(1, maxVal > 0 ? val / maxVal : 0));
  const palettes: Record<string, [number, number, number]> = {
    blue: [47, 91, 211],
    purple: [98, 80, 214],
    amber: [217, 119, 6],
    green: [5, 150, 105],
  };
  const [tr, tg, tb] = palettes[hue] ?? palettes.blue;
  const r = Math.round(255 - t * (255 - tr));
  const g = Math.round(255 - t * (255 - tg));
  const b = Math.round(255 - t * (255 - tb));
  return { bg: `rgb(${r},${g},${b})`, fg: t > 0.56 ? "#ffffff" : "#18181b" };
}

export function fmtPct(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return `${(v * 100).toFixed(1)}%`;
}

export function fmtNum(v: number | null | undefined, digits = 2): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return Number(v).toFixed(digits);
}

/** Dominant semantic role short tag for a head when attention weight >= 0.30. */
export function dominantRoleTag(circuit: CircuitData, layer: number, head: number): string {
  const slice = circuit.head_roles.slices.all_symbol_steps;
  if (!slice) return "";
  const vec = slice.mean[layer]?.[head];
  if (!vec || vec.length === 0) return "";
  let bestIdx = 0;
  for (let i = 1; i < vec.length; i++) {
    if (vec[i] > vec[bestIdx]) bestIdx = i;
  }
  if (vec[bestIdx] >= 0.3) {
    const role = circuit.head_roles.roles[bestIdx];
    return ROLE_SHORT_TAGS[role] ?? role;
  }
  return "";
}

// ---------------------------------------------------------------------------
// Overview Grid value extraction & diffing
// ---------------------------------------------------------------------------

export type GridMode = "dla" | "role" | "subspace" | "causal";

export interface GridQueryOptions {
  mode: GridMode;
  dlaMetric: string;
  dlaSlice: string;
  roleName: string;
  roleSlice: string;
  subspaceName: string;
  causalMetric: string;
}

export interface GridMatrix {
  heads: number[][];
  ffns: Array<number | null>;
  emb: number | null;
  total: number | null;
  count: number | string | null;
  scale: "diverging" | "sequential";
  /** Non-null when the requested metric, slice, role, subspace, or diff cannot be computed. */
  unavailableReason: string | null;
}

export function computeGridMatrix(circuit: CircuitData, opts: GridQueryOptions): GridMatrix {
  const L = circuit.model.n_layers;
  const H = circuit.model.n_heads;
  const heads: number[][] = Array.from({ length: L }, () => Array<number>(H).fill(0));
  const ffns: Array<number | null> = Array<number | null>(L).fill(null);
  let emb: number | null = null;
  let total: number | null = null;
  let count: number | null = null;
  let scale: "diverging" | "sequential" = "diverging";
  let unavailableReason: string | null = null;

  if (opts.mode === "dla") {
    const metricObj = circuit.dla.metrics[opts.dlaMetric];
    const slice = metricObj?.[opts.dlaSlice] ?? null;
    if (!slice) {
      unavailableReason = `Run "${circuit.run_name}" has no DLA data for "${opts.dlaMetric} / ${opts.dlaSlice}".`;
    } else {
      emb = slice.emb;
      total = slice.total;
      count = slice.count;
      for (let l = 0; l < L; l++) {
        ffns[l] = slice.ffns[l];
        for (let h = 0; h < H; h++) heads[l][h] = slice.heads[l][h];
      }
    }
    scale = "diverging";
  } else if (opts.mode === "role") {
    const rIdx = circuit.head_roles.roles.indexOf(opts.roleName);
    const slice = circuit.head_roles.slices[opts.roleSlice] ?? null;
    if (rIdx < 0) {
      unavailableReason = `Run "${circuit.run_name}" does not have attention role "${opts.roleName}".`;
    } else if (!slice) {
      unavailableReason = `Run "${circuit.run_name}" has no role slice "${opts.roleSlice}".`;
    } else {
      count = slice.count;
      for (let l = 0; l < L; l++) {
        for (let h = 0; h < H; h++) heads[l][h] = slice.mean[l][h][rIdx] ?? 0;
      }
    }
    scale = "sequential";
  } else if (opts.mode === "subspace") {
    if (!circuit.subspace_flow.subspaces.includes(opts.subspaceName)) {
      unavailableReason = `Run "${circuit.run_name}" does not have subspace "${opts.subspaceName}".`;
    } else {
      const act = circuit.subspace_flow.activations;
      count = act.query_steps;
      for (let l = 0; l < L; l++) {
        ffns[l] = act.ffn_write[l][opts.subspaceName] ?? 0;
        for (let h = 0; h < H; h++) {
          heads[l][h] = act.head_write[l][h][opts.subspaceName] ?? 0;
        }
      }
    }
    scale = "sequential";
  } else {
    const causal = circuit.causal;
    if (!causal) {
      unavailableReason = `Run "${circuit.run_name}" does not include causal analysis data.`;
    } else if (opts.causalMetric === "loo_margin_drop") {
      count = circuit.analysis.num_problems;
      for (let l = 0; l < L; l++) {
        for (let h = 0; h < H; h++) {
          heads[l][h] = causal.ablation.leave_one_out_margin_drop[l][h];
        }
      }
    } else {
      const res = causal.interventions[opts.causalMetric] ?? null;
      if (!res) {
        unavailableReason = `Run "${circuit.run_name}" has no causal intervention data for "${opts.causalMetric}".`;
      } else {
        count = res.num_pairs;
        const hMat = res.invariant && res.heads_raw_delta ? res.heads_raw_delta : res.heads;
        const fVec = res.invariant && res.ffns_raw_delta ? res.ffns_raw_delta : res.ffns;
        for (let l = 0; l < L; l++) {
          ffns[l] = fVec[l];
          for (let h = 0; h < H; h++) heads[l][h] = hMat[l][h];
        }
      }
    }
    scale = "diverging";
  }

  return { heads, ffns, emb, total, count, scale, unavailableReason };
}

/** Elementwise difference `A - B` when both matrices are available and share `(n_layers, n_heads)`. */
export function diffGridMatrices(a: GridMatrix, b: GridMatrix): GridMatrix {
  if (a.unavailableReason) {
    return { ...a, scale: "diverging", unavailableReason: `Cannot diff: ${a.unavailableReason}` };
  }
  if (b.unavailableReason) {
    return { ...a, scale: "diverging", unavailableReason: `Cannot diff: ${b.unavailableReason}` };
  }
  const layersA = a.heads.length;
  const headsA = a.heads[0]?.length ?? 0;
  const layersB = b.heads.length;
  const headsB = b.heads[0]?.length ?? 0;
  if (layersA !== layersB || headsA !== headsB) {
    return {
      ...a,
      scale: "diverging",
      unavailableReason: `Cannot diff runs with different architectures (${layersA}L × ${headsA}H vs ${layersB}L × ${headsB}H).`,
    };
  }
  return {
    heads: a.heads.map((row, l) => row.map((v, h) => v - b.heads[l][h])),
    ffns: a.ffns.map((v, l) => (v !== null && b.ffns[l] !== null ? v - b.ffns[l]! : null)),
    emb: a.emb !== null && b.emb !== null ? a.emb - b.emb : null,
    total: a.total !== null && b.total !== null ? a.total - b.total : null,
    count: `${a.count ?? 0} vs ${b.count ?? 0}`,
    scale: "diverging",
    unavailableReason: null,
  };
}

export function filterDagEdges(
  graph: CircuitCausalGraph,
  minStrength: number,
  channels: Record<DagChannel, boolean>,
): CircuitDagEdge[] {
  return graph.edges.filter(
    (e) => Boolean(channels[e.channel]) && Math.abs(e.strength) >= minStrength,
  );
}
