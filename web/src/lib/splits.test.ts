import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { sliceNoun, slicesOf, topLevelSplits } from "./splits.ts";

describe("topLevelSplits", () => {
  it("folds addition _base{b} slices under their parent while preserving orphan ood_base3, interp_len, and carry_chain", () => {
    const names = [
      "id",
      "id_base2",
      "id_base4",
      "id_base8",
      "id_base10",
      "ood_base3",
      "ood_base12",
      "interp_len",
      "interp_len_base2",
      "interp_len_base10",
      "carry_chain",
      "carry_chain_base4",
      "extrap_len",
      "extrap_len_base2",
      "permuted",
      "permuted_base10",
    ];
    assert.deepEqual(topLevelSplits(names), [
      "id",
      "ood_base3",
      "ood_base12",
      "interp_len",
      "carry_chain",
      "extrap_len",
      "permuted",
    ]);
  });

  it("folds successor ood_alphabet_size_b{B} and ood_offset_n{n} slices under their parents", () => {
    const names = [
      "id",
      "ood_alphabet_size",
      "ood_alphabet_size_b128",
      "ood_alphabet_size_b4",
      "ood_alphabet_size_b16",
      "ood_alphabet_size_b8",
      "ood_offset",
      "ood_offset_n10",
      "ood_offset_n1",
      "ood_offset_n2",
    ];
    assert.deepEqual(topLevelSplits(names), ["id", "ood_alphabet_size", "ood_offset"]);
  });

  it("keeps slice-shaped names top-level when their parent is absent", () => {
    assert.deepEqual(topLevelSplits(["ood_base3", "ood_alphabet_size_b4", "ood_offset_n2"]), [
      "ood_base3",
      "ood_alphabet_size_b4",
      "ood_offset_n2",
    ]);
  });
});

describe("slicesOf", () => {
  it("returns addition per-base slices sorted numerically", () => {
    const names = [
      "id",
      "id_base10",
      "id_base2",
      "id_base8",
      "id_base4",
      "ood_base3",
      "interp_len",
      "interp_len_base10",
      "interp_len_base2",
      "carry_chain",
      "carry_chain_base10",
      "carry_chain_base4",
    ];
    assert.deepEqual(slicesOf("id", names), ["id_base2", "id_base4", "id_base8", "id_base10"]);
    assert.deepEqual(slicesOf("interp_len", names), ["interp_len_base2", "interp_len_base10"]);
    assert.deepEqual(slicesOf("carry_chain", names), ["carry_chain_base4", "carry_chain_base10"]);
    assert.deepEqual(slicesOf("ood_base3", names), []);
    assert.deepEqual(slicesOf("ood", names), []);
  });

  it("returns successor alphabet-size and offset slices sorted numerically", () => {
    const names = [
      "ood_alphabet_size",
      "ood_alphabet_size_b128",
      "ood_alphabet_size_b16",
      "ood_alphabet_size_b4",
      "ood_alphabet_size_b8",
      "ood_offset",
      "ood_offset_n10",
      "ood_offset_n2",
      "ood_offset_n1",
    ];
    assert.deepEqual(slicesOf("ood_alphabet_size", names), [
      "ood_alphabet_size_b4",
      "ood_alphabet_size_b8",
      "ood_alphabet_size_b16",
      "ood_alphabet_size_b128",
    ]);
    assert.deepEqual(slicesOf("ood_offset", names), [
      "ood_offset_n1",
      "ood_offset_n2",
      "ood_offset_n10",
    ]);
  });

  it("returns an empty array when the parent split is missing", () => {
    assert.deepEqual(slicesOf("ood_offset", ["ood_offset_n1", "ood_offset_n2"]), []);
  });
});

describe("sliceNoun", () => {
  it("uses singular and plural nouns per slice kind", () => {
    assert.equal(sliceNoun(["id_base2"]), "base");
    assert.equal(sliceNoun(["id_base2", "id_base10"]), "bases");
    assert.equal(sliceNoun(["ood_alphabet_size_b4"]), "size");
    assert.equal(sliceNoun(["ood_alphabet_size_b4", "ood_alphabet_size_b128"]), "sizes");
    assert.equal(sliceNoun(["ood_offset_n1"]), "offset");
    assert.equal(sliceNoun(["ood_offset_n1", "ood_offset_n2", "ood_offset_n10"]), "offsets");
  });

  it("falls back to slice/slices for mixed or unrecognised names", () => {
    assert.equal(sliceNoun(["custom"]), "slice");
    assert.equal(sliceNoun(["id_base2", "ood_offset_n1"]), "slices");
    assert.equal(sliceNoun([]), "slices");
  });
});
