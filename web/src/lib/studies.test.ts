import assert from "node:assert/strict";
import { describe, it } from "node:test";
import type { EvalPoint } from "./data.ts";
import {
  compareSweepValues,
  peakMetric,
  type RunBar,
  selectStudyBars,
  sortSweepPoints,
  sweptSetting,
} from "./studies.ts";

describe("sweptSetting", () => {
  it("returns the sole varying hyperparameter", () => {
    const runs = [
      { config: { lr: 1e-4, n_layers: 4, seed: 42, eval_seed: 999 } },
      { config: { lr: 3e-4, n_layers: 4, seed: 42, eval_seed: 999 } },
      { config: { lr: 1e-3, n_layers: 4, seed: 42, eval_seed: 999 } },
    ];
    assert.equal(sweptSetting(runs), "lr");
  });

  it("ignores seed and eval_seed when another hyperparameter varies", () => {
    const runs = [
      { config: { symbol_pool_size: 8, seed: 1, eval_seed: 100 } },
      { config: { symbol_pool_size: 16, seed: 2, eval_seed: 101 } },
      { config: { symbol_pool_size: null, seed: 3, eval_seed: 102 } },
    ];
    assert.equal(sweptSetting(runs), "symbol_pool_size");
  });

  it("falls back to 'seed' when only seed varies across runs", () => {
    const runs = [
      { config: { lr: 3e-4, n_layers: 6, seed: 0, eval_seed: 999 } },
      { config: { lr: 3e-4, n_layers: 6, seed: 1, eval_seed: 999 } },
      { config: { lr: 3e-4, n_layers: 6, seed: 2, eval_seed: 999 } },
    ];
    assert.equal(sweptSetting(runs), "seed");
  });

  it("returns null when multiple hyperparameters vary, configs are identical, or fewer than two runs exist", () => {
    assert.equal(
      sweptSetting([
        { config: { embedding_mode: "nope", n_layers: 2, seed: 0 } },
        { config: { embedding_mode: "token_type_pe", n_layers: 4, seed: 0 } },
      ]),
      null,
    );
    assert.equal(
      sweptSetting([
        { config: { lr: 3e-4, seed: 42 } },
        { config: { lr: 3e-4, seed: 42 } },
      ]),
      null,
    );
    assert.equal(sweptSetting([{ config: { lr: 3e-4, seed: 42 } }]), null);
  });
});

describe("compareSweepValues and sortSweepPoints", () => {
  it("sorts mixed numeric and null values numerically with null at the end", () => {
    const raw = [128, 16, null, 4, 64, 8];
    assert.deepEqual([...raw].sort(compareSweepValues), [4, 8, 16, 64, 128, null]);
  });

  it("sorts SweepPoints using raw values and falls back cleanly to formatted string x labels", () => {
    const withRaw = [
      { raw: 128, x: "128", value: 0.9 },
      { raw: 16, x: "16", value: 0.5 },
      { raw: null, x: "null", value: 0.95 },
      { raw: 4, x: "4", value: 0.1 },
      { raw: 64, x: "64", value: 0.8 },
      { raw: 8, x: "8", value: 0.3 },
    ];
    assert.deepEqual(
      sortSweepPoints(withRaw).map((p) => p.raw),
      [4, 8, 16, 64, 128, null],
    );

    const stringOnly = withRaw.map(({ x, value }) => ({ x, value }));
    assert.deepEqual(
      sortSweepPoints(stringOnly).map((p) => p.x),
      ["4", "8", "16", "64", "128", "null"],
    );
  });

  it("orders non-numeric string labels lexicographically ahead of null", () => {
    const labels = [null, "sum_first", "carry_first"];
    assert.deepEqual([...labels].sort(compareSweepValues), ["carry_first", "sum_first", null]);
  });
});

describe("peakMetric", () => {
  it("returns the final step for a monotonically improving trajectory", () => {
    const evalPoints: EvalPoint[] = [
      { step: 1000, elapsed_sec: 10, splits: { id: { exact_match: 0.25 } } },
      { step: 2000, elapsed_sec: 20, splits: { id: { exact_match: 0.75 } } },
      { step: 3000, elapsed_sec: 30, splits: { id: { exact_match: 1.0 } } },
    ];
    assert.deepEqual(peakMetric({ evalPoints }, "exact_match"), { value: 1.0, step: 3000 });
  });

  it("detects a mid-training peak with overtraining decay and keeps the earliest step on ties", () => {
    const evalPoints: EvalPoint[] = [
      {
        step: 25000,
        elapsed_sec: 100,
        splits: { id: { exact_match: 0.95 }, ood_base3: { exact_match: 0.3 } },
      },
      {
        step: 50000,
        elapsed_sec: 200,
        splits: { id: { exact_match: 1.0 }, ood_base3: { exact_match: 0.47 } },
      },
      {
        step: 75000,
        elapsed_sec: 300,
        splits: { id: { exact_match: 1.0 }, ood_base3: { exact_match: 0.47 } },
      },
      {
        step: 100000,
        elapsed_sec: 400,
        splits: { id: { exact_match: 1.0 }, ood_base3: { exact_match: 0.17 } },
      },
    ];
    assert.deepEqual(peakMetric({ evalPoints }, "ood_base3_exact_match"), {
      value: 0.47,
      step: 50000,
    });
    assert.deepEqual(peakMetric({ evalPoints }, "exact_match"), { value: 1.0, step: 50000 });
  });

  it("reads top-level headline keys from eval.jsonl rows as well as nested splits", () => {
    const rowWithTopLevel = {
      step: 10000,
      elapsed_sec: 50,
      extrap_len_exact_match: 0.35,
      splits: { id: { exact_match: 1.0 }, extrap_len: { exact_match: 0.35 } },
    } as EvalPoint;
    const laterRow = {
      step: 20000,
      elapsed_sec: 100,
      extrap_len_exact_match: 0.12,
      splits: { id: { exact_match: 1.0 }, extrap_len: { exact_match: 0.12 } },
    } as EvalPoint;
    assert.deepEqual(
      peakMetric({ evalPoints: [rowWithTopLevel, laterRow] }, "extrap_len_exact_match"),
      { value: 0.35, step: 10000 },
    );
  });

  it("skips null checkpoint values and returns null when absent or empty", () => {
    const evalPoints: EvalPoint[] = [
      { step: 100, elapsed_sec: 1, splits: { id: { wrap_around_accuracy: null } } },
      { step: 200, elapsed_sec: 2, splits: { id: { wrap_around_accuracy: 0.6 } } },
      { step: 300, elapsed_sec: 3, splits: { id: { wrap_around_accuracy: null } } },
    ];
    assert.deepEqual(peakMetric({ evalPoints }, "wrap_around_accuracy"), { value: 0.6, step: 200 });
    assert.equal(peakMetric({ evalPoints }, "missing_metric"), null);
    assert.equal(peakMetric({ evalPoints: [] }, "exact_match"), null);
    assert.equal(peakMetric(null, "exact_match"), null);
  });
});

describe("selectStudyBars", () => {
  const evalBar = (title: string, value: number | null): RunBar => ({
    title,
    value,
    state: "evaluated",
  });

  it("keeps bars unchanged in study order when at or below the limit", () => {
    const bars: RunBar[] = [
      evalBar("a", 0.2),
      evalBar("b", 0.9),
      { title: "c", value: null, state: "in_progress" },
      evalBar("d", 0.5),
    ];
    const result = selectStudyBars(bars, 8);
    assert.deepEqual(
      result.visible.map((b) => b.title),
      ["a", "b", "c", "d"],
    );
    assert.equal(result.hiddenCount, 0);
  });

  it("picks the top-scoring evaluated runs descending and preserves study order on ties", () => {
    const bars: RunBar[] = [
      evalBar("r1", 0.1),
      evalBar("r2", 0.98),
      evalBar("r3", 0.5),
      evalBar("r4", 1.0),
      evalBar("r5", 0.98),
      evalBar("r6", 0.0),
      evalBar("r7", 0.75),
      evalBar("r8", 0.8),
      evalBar("r9", 0.95),
      evalBar("r10", 1.0),
    ];
    const result = selectStudyBars(bars, 8);
    assert.deepEqual(
      result.visible.map((b) => b.title),
      ["r4", "r10", "r2", "r5", "r9", "r8", "r7", "r3"],
    );
    assert.equal(result.hiddenCount, 2);
  });

  it("fills remaining slots with in_progress, unscored evaluated, flawed, then missing", () => {
    const bars: RunBar[] = [
      { title: "miss1", value: null, state: "missing" },
      { title: "flaw1", value: null, state: "flawed" },
      evalBar("null1", null),
      { title: "run1", value: null, state: "in_progress" },
      evalBar("ok1", 0.4),
      evalBar("ok2", 0.9),
      { title: "run2", value: null, state: "in_progress" },
      { title: "flaw2", value: null, state: "flawed" },
      { title: "miss2", value: null, state: "missing" },
    ];
    const result = selectStudyBars(bars, 6);
    assert.deepEqual(
      result.visible.map((b) => b.title),
      ["ok2", "ok1", "run1", "run2", "null1", "flaw1"],
    );
    assert.equal(result.hiddenCount, 3);
  });
});
