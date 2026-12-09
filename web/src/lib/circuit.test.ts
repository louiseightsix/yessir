import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, it } from "node:test";
import {
  type CircuitData,
  computeGridMatrix,
  diffGridMatrices,
  divergingColour,
  dominantRoleTag,
  filterDagEdges,
  sequentialColour,
} from "./circuit.ts";

function makeStubCircuit(runName: string, head00Dla: number): CircuitData {
  return {
    schema_version: 2,
    experiment: "successor",
    variant: "ar",
    run_name: runName,
    model: {
      n_layers: 2,
      n_heads: 2,
      d_model: 512,
      d_ff: 1376,
      head_type: "subspace_lm",
      embedding_mode: "nope",
      include_offset: false,
      subspaces: { symbol: [0, 256], scratch: [256, 512] },
    },
    analysis: {
      num_problems: 16,
      seed: 999,
      teacher_forced_exact_match: 1.0,
      teacher_forced_step_accuracy: 1.0,
      teacher_forced_wrap_accuracy: 1.0,
      teacher_forced_halt_accuracy: 1.0,
    },
    head_roles: {
      roles: ["bos", "x_curr", "alpha_target"],
      slices: {
        all_symbol_steps: {
          count: 32,
          mean: [
            [
              [0.1, 0.85, 0.05],
              [0.2, 0.25, 0.25],
            ],
            [
              [0.05, 0.05, 0.9],
              [0.3, 0.2, 0.2],
            ],
          ],
        },
      },
    },
    dla: {
      metrics: {
        symbol_margin: {
          all_symbol_steps: {
            count: 32,
            emb: 0.1,
            heads: [
              [head00Dla, 0.2],
              [1.5, -0.3],
            ],
            ffns: [0.4, 2.0],
            total: 0.1 + head00Dla + 0.2 + 1.5 - 0.3 + 0.4 + 2.0,
          },
        },
      },
    },
    subspace_flow: {
      subspaces: ["symbol", "scratch"],
      weights: {
        q_read: [[{ symbol: 0.5, scratch: 0.5 }, { symbol: 0.5, scratch: 0.5 }], [{ symbol: 0.5, scratch: 0.5 }, { symbol: 0.5, scratch: 0.5 }]],
        k_read: [[{ symbol: 0.5, scratch: 0.5 }, { symbol: 0.5, scratch: 0.5 }], [{ symbol: 0.5, scratch: 0.5 }, { symbol: 0.5, scratch: 0.5 }]],
        v_read: [[{ symbol: 0.5, scratch: 0.5 }, { symbol: 0.5, scratch: 0.5 }], [{ symbol: 0.5, scratch: 0.5 }, { symbol: 0.5, scratch: 0.5 }]],
        o_write: [[{ symbol: 0.5, scratch: 0.5 }, { symbol: 0.5, scratch: 0.5 }], [{ symbol: 0.5, scratch: 0.5 }, { symbol: 0.5, scratch: 0.5 }]],
        ffn_gate_read: [{ symbol: 0.5, scratch: 0.5 }, { symbol: 0.5, scratch: 0.5 }],
        ffn_up_read: [{ symbol: 0.5, scratch: 0.5 }, { symbol: 0.5, scratch: 0.5 }],
        ffn_down_write: [{ symbol: 0.5, scratch: 0.5 }, { symbol: 0.5, scratch: 0.5 }],
        head_read: { lm: { symbol: 1.0, scratch: 0.0 } },
      },
      activations: {
        query_steps: 32,
        head_write: [
          [{ symbol: 0.7, scratch: 0.3 }, { symbol: 0.4, scratch: 0.6 }],
          [{ symbol: 0.8, scratch: 0.2 }, { symbol: 0.5, scratch: 0.5 }],
        ],
        head_rms: [[1.0, 0.5], [2.0, 0.3]],
        ffn_write: [{ symbol: 0.55, scratch: 0.45 }, { symbol: 0.4, scratch: 0.6 }],
        ffn_rms: [3.0, 4.0],
      },
    },
    examples: [],
    causal: {
      num_pairs: 8,
      interventions: {
        swap_xk: {
          num_pairs: 8,
          clean_metric: 12.0,
          corrupt_metric: -12.0,
          effect_delta: 24.0,
          invariant: false,
          heads: [[0.4, 0.05], [0.6, 0.0]],
          ffns: [0.1, 0.3],
        },
        corrupt_out_prev: {
          num_pairs: 8,
          clean_metric: 10.0,
          corrupt_metric: 9.95,
          effect_delta: 0.05,
          invariant: true,
          heads: [[0, 0], [0, 0]],
          ffns: [0, 0],
          heads_raw_delta: [[0.02, -0.01], [0.03, 0.0]],
          ffns_raw_delta: [0.01, 0.0],
        },
      },
      ablation: {
        leave_one_out_margin_drop: [[2.5, 0.1], [3.0, 0.0]],
        leave_one_out_step_acc: [[0.6, 1.0], [0.4, 1.0]],
        ranked_heads: ["L1H0", "L0H0", "L0H1", "L1H1"],
        baseline: { step_accuracy: 1.0, wrap_accuracy: 1.0, halt_accuracy: 1.0, exact_match: 1.0 },
        faithfulness_curve: [
          { num_kept_heads: 2, total_heads: 4, ablated_step_accuracy: 1.0, ablated_wrap_accuracy: 1.0, ablated_halt_accuracy: 1.0, ablated_exact_match: 1.0 },
          { num_kept_heads: 4, total_heads: 4, ablated_step_accuracy: 1.0, ablated_wrap_accuracy: 1.0, ablated_halt_accuracy: 1.0, ablated_exact_match: 1.0 },
        ],
        minimal_circuit: {
          kept_heads: ["L1H0", "L0H0"],
          num_kept_heads: 2,
          total_heads: 4,
          ablated_step_accuracy: 1.0,
          ablated_wrap_accuracy: 1.0,
          ablated_halt_accuracy: 1.0,
          ablated_exact_match: 1.0,
        },
      },
      graph: {
        source_intervention: "swap_xk",
        edge_threshold: 0.03,
        nodes: [],
        edges: [
          { source: "L0H0", target: "L1H0", channel: "V", strength: 0.25 },
          { source: "L0H0", target: "L1H0", channel: "Q", strength: 0.04 },
          { source: "L1H0", target: "logits", channel: "direct", strength: 0.35 },
        ],
      },
    },
  };
}

describe("circuit helpers", () => {
  it("identifies dominant role tags at >= 0.30 threshold", () => {
    const c = makeStubCircuit("a", 0.5);
    assert.equal(dominantRoleTag(c, 0, 0), "x_k");
    assert.equal(dominantRoleTag(c, 0, 1), "");
    assert.equal(dominantRoleTag(c, 1, 0), "α=o");
  });

  it("computes grid matrices across dla, role, subspace, and causal modes and diffs them", () => {
    const a = makeStubCircuit("a", 1.2);
    const b = makeStubCircuit("b", 0.2);

    const dlaA = computeGridMatrix(a, {
      mode: "dla",
      dlaMetric: "symbol_margin",
      dlaSlice: "all_symbol_steps",
      roleName: "x_curr",
      roleSlice: "all_symbol_steps",
      subspaceName: "symbol",
      causalMetric: "swap_xk",
    });
    const dlaB = computeGridMatrix(b, {
      mode: "dla",
      dlaMetric: "symbol_margin",
      dlaSlice: "all_symbol_steps",
      roleName: "x_curr",
      roleSlice: "all_symbol_steps",
      subspaceName: "symbol",
      causalMetric: "swap_xk",
    });
    assert.equal(dlaA.heads[0][0], 1.2);
    const diff = diffGridMatrices(dlaA, dlaB);
    assert.ok(Math.abs(diff.heads[0][0] - 1.0) < 1e-9);
    assert.equal(diff.scale, "diverging");

    // Invariant causal intervention falls back to raw delta
    const inv = computeGridMatrix(a, {
      mode: "causal",
      dlaMetric: "symbol_margin",
      dlaSlice: "all_symbol_steps",
      roleName: "x_curr",
      roleSlice: "all_symbol_steps",
      subspaceName: "symbol",
      causalMetric: "corrupt_out_prev",
    });
    assert.equal(inv.heads[0][0], 0.02);

    const sub = computeGridMatrix(a, {
      mode: "subspace",
      dlaMetric: "symbol_margin",
      dlaSlice: "all_symbol_steps",
      roleName: "x_curr",
      roleSlice: "all_symbol_steps",
      subspaceName: "scratch",
      causalMetric: "swap_xk",
    });
    assert.equal(sub.heads[0][0], 0.3);
    assert.equal(sub.scale, "sequential");
    assert.equal(sub.unavailableReason, null);
  });

  it("refuses silent fallbacks on missing slices, roles, subspaces, causal data, or size mismatches", () => {
    const a = makeStubCircuit("run-a", 1.2);
    const b = makeStubCircuit("run-b", 0.2);

    // Missing (null) DLA slice does not fall back to all_symbol_steps
    a.dla.metrics.symbol_margin.wrap_around = null;
    const missingDla = computeGridMatrix(a, {
      mode: "dla",
      dlaMetric: "symbol_margin",
      dlaSlice: "wrap_around",
      roleName: "x_curr",
      roleSlice: "all_symbol_steps",
      subspaceName: "symbol",
      causalMetric: "swap_xk",
    });
    assert.ok(missingDla.unavailableReason?.includes("wrap_around"));

    // Missing attention role does not fall back to index 0 ("bos")
    const missingRole = computeGridMatrix(b, {
      mode: "role",
      dlaMetric: "symbol_margin",
      dlaSlice: "all_symbol_steps",
      roleName: "offset",
      roleSlice: "all_symbol_steps",
      subspaceName: "symbol",
      causalMetric: "swap_xk",
    });
    assert.ok(missingRole.unavailableReason?.includes("offset"));

    // Missing subspace in B makes Diff (A - B) explicitly unavailable instead of subtracting symbol
    a.subspace_flow.subspaces = ["symbol", "token_type", "scratch"];
    const subA = computeGridMatrix(a, {
      mode: "subspace",
      dlaMetric: "symbol_margin",
      dlaSlice: "all_symbol_steps",
      roleName: "x_curr",
      roleSlice: "all_symbol_steps",
      subspaceName: "token_type",
      causalMetric: "swap_xk",
    });
    const subB = computeGridMatrix(b, {
      mode: "subspace",
      dlaMetric: "symbol_margin",
      dlaSlice: "all_symbol_steps",
      roleName: "x_curr",
      roleSlice: "all_symbol_steps",
      subspaceName: "token_type",
      causalMetric: "swap_xk",
    });
    assert.equal(subA.unavailableReason, null);
    assert.ok(subB.unavailableReason?.includes("token_type"));
    const subDiff = diffGridMatrices(subA, subB);
    assert.ok(subDiff.unavailableReason?.includes("Cannot diff"));

    // Missing causal block in B refuses diff instead of treating B as zeros
    delete b.causal;
    const cA = computeGridMatrix(a, {
      mode: "causal",
      dlaMetric: "symbol_margin",
      dlaSlice: "all_symbol_steps",
      roleName: "x_curr",
      roleSlice: "all_symbol_steps",
      subspaceName: "symbol",
      causalMetric: "swap_xk",
    });
    const cB = computeGridMatrix(b, {
      mode: "causal",
      dlaMetric: "symbol_margin",
      dlaSlice: "all_symbol_steps",
      roleName: "x_curr",
      roleSlice: "all_symbol_steps",
      subspaceName: "symbol",
      causalMetric: "swap_xk",
    });
    assert.ok(diffGridMatrices(cA, cB).unavailableReason?.includes("causal"));

    // Mismatched (n_layers, n_heads) refuses diff instead of returning A unchanged
    const small = makeStubCircuit("small", 0.5);
    small.model.n_layers = 1;
    small.dla.metrics.symbol_margin.all_symbol_steps!.heads = [[0.5, 0.2]];
    small.dla.metrics.symbol_margin.all_symbol_steps!.ffns = [0.4];
    const dlaA = computeGridMatrix(a, {
      mode: "dla",
      dlaMetric: "symbol_margin",
      dlaSlice: "all_symbol_steps",
      roleName: "x_curr",
      roleSlice: "all_symbol_steps",
      subspaceName: "symbol",
      causalMetric: "swap_xk",
    });
    const dlaSmall = computeGridMatrix(small, {
      mode: "dla",
      dlaMetric: "symbol_margin",
      dlaSlice: "all_symbol_steps",
      roleName: "x_curr",
      roleSlice: "all_symbol_steps",
      subspaceName: "symbol",
      causalMetric: "swap_xk",
    });
    assert.ok(diffGridMatrices(dlaA, dlaSmall).unavailableReason?.includes("different architectures"));
  });

  it("filters DAG edges by channel and strength threshold", () => {
    const c = makeStubCircuit("a", 0.5);
    const filtered = filterDagEdges(c.causal!.graph, 0.1, {
      Q: true,
      K: true,
      V: true,
      direct: false,
    });
    assert.equal(filtered.length, 1);
    assert.equal(filtered[0].channel, "V");
  });

  it("produces readable contrast on extreme colour values", () => {
    assert.equal(divergingColour(10, 10).fg, "#ffffff");
    assert.equal(divergingColour(0, 10).fg, "#18181b");
    assert.equal(sequentialColour(0.95, 1.0, "blue").fg, "#ffffff");
    assert.equal(sequentialColour(0.05, 1.0, "blue").fg, "#18181b");
  });

  it("parses real generated v2 circuit.json when present on disk", () => {
    const samplePath = resolve(
      import.meta.dirname,
      "../../../results/successor/2026-12-01-72c6a28-vocal-yeti/circuit.json",
    );
    if (!existsSync(samplePath)) return;
    const parsed = JSON.parse(readFileSync(samplePath, "utf8")) as CircuitData;
    assert.equal(parsed.schema_version, 2);
    assert.equal(parsed.model.n_layers, 6);
    assert.equal(parsed.model.n_heads, 8);
    assert.ok(parsed.causal);
    assert.ok(parsed.causal.graph.edges.length > 0);
  });
});
