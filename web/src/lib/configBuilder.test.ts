import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { resolve } from "node:path";
import { describe, it } from "node:test";
import {
  buildCliCommand,
  configsEqual,
  formatCliFlag,
  parseNumericInputValue,
  parseTextInputValue,
  shellQuote,
  switchVariantValues,
  validateConfig,
  valuesFromRun,
  type ExperimentSchema,
  type FieldSchema,
  type VariantSchema,
} from "./configBuilder.ts";

// Load the live schemas directly from `experiments.web_export` so tests verify
// parity with the actual exported fields and defaults for every variant.
const repoRoot = resolve(import.meta.dirname, "../../..");
const schemas = JSON.parse(
  execFileSync("python3", ["-m", "experiments.web_export"], {
    cwd: repoRoot,
    encoding: "utf-8",
  }),
) as Record<string, ExperimentSchema>;

function getVariant(expName: string, variantName: string): VariantSchema {
  const variant = schemas[expName]?.variants.find((v) => v.name === variantName);
  assert.ok(variant, `missing variant ${expName}/${variantName}`);
  return variant;
}

function getField(variant: VariantSchema, name: string): FieldSchema {
  const field = variant.fields.find((f) => f.name === name);
  assert.ok(field, `missing field ${name} on ${variant.name}`);
  return field;
}

function validate(
  expName: string,
  variantName: string,
  overrides: Record<string, unknown> = {},
  drafts: Record<string, string> = {},
) {
  const variant = getVariant(expName, variantName);
  return validateConfig(
    expName,
    variant.fields,
    { ...variant.default_config, ...overrides },
    drafts,
  );
}

describe("default configs across all variants", () => {
  it("validates every successor variant default without NaN", () => {
    for (const variant of schemas.successor.variants) {
      const res = validateConfig("successor", variant.fields, { ...variant.default_config });
      assert.equal(res.valid, true, `successor/${variant.name} should be valid: ${JSON.stringify(res.checks)}`);
      assert.equal(res.summary, "d_model=512 · pool=240");
      assert.ok(!res.checks.some((c) => c.text.includes("NaN")), `unexpected NaN in ${variant.name}`);
    }
  });

  it("validates successor/ar without d_position or embedding_mode fields", () => {
    const ar = getVariant("successor", "ar");
    assert.equal(ar.fields.some((f) => f.name === "d_position"), false);
    assert.equal(ar.fields.some((f) => f.name === "embedding_mode"), false);

    const res = validate("successor", "ar");
    assert.equal(res.valid, true);
    assert.equal(res.summary, "d_model=512 · pool=240");
    assert.equal(res.checks.some((c) => c.text.includes("d_position")), false);

    // Changing d_scratch updates d_model = 256 + d_scratch cleanly
    const badDModel = validate("successor", "ar", { d_scratch: 250 });
    assert.equal(badDModel.valid, false);
    assert.equal(badDModel.summary, "d_model=506 · pool=240");

    const goodDModel = validate("successor", "ar", { d_scratch: 264 });
    assert.equal(goodDModel.valid, true);
    assert.equal(goodDModel.summary, "d_model=520 · pool=240");
  });

  it("validates every addition variant default without NaN", () => {
    for (const variant of schemas.addition.variants) {
      const res = validateConfig("addition", variant.fields, { ...variant.default_config });
      assert.equal(res.valid, true, `addition/${variant.name} should be valid: ${JSON.stringify(res.checks)}`);
      assert.equal(res.summary, "d_model=512 · pool=240");
      assert.ok(!res.checks.some((c) => c.text.includes("NaN")), `unexpected NaN in ${variant.name}`);
    }
  });
});

describe("switchVariantValues (selectVariant)", () => {
  it("does not clobber ar d_scratch when switching successor cls -> ar from defaults", () => {
    const cls = getVariant("successor", "cls");
    const ar = getVariant("successor", "ar");
    const current = { ...cls.default_config, max_steps: 5000 };
    const next = switchVariantValues(cls, ar, current);

    assert.equal(next.d_scratch, 256);
    assert.equal(next.max_steps, 5000);
    assert.equal("d_position" in next, false);
    assert.equal("embedding_mode" in next, false);
    assert.equal(validateConfig("successor", ar.fields, next).valid, true);
  });

  it("preserves user-edited d_scratch when switching successor cls -> ar", () => {
    const cls = getVariant("successor", "cls");
    const ar = getVariant("successor", "ar");
    const current = { ...cls.default_config, d_scratch: 128 };
    const next = switchVariantValues(cls, ar, current);

    assert.equal(next.d_scratch, 128);
  });

  it("does not clobber embedding_mode when switching addition cls -> addressed_step_ar", () => {
    const cls = getVariant("addition", "cls");
    const addressed = getVariant("addition", "addressed_step_ar");
    const current = { ...cls.default_config, seed: 7 };
    const next = switchVariantValues(cls, addressed, current);

    assert.equal(next.embedding_mode, "nope");
    assert.equal(next.d_scratch, 208);
    assert.equal(next.seed, 7);
    assert.equal(validateConfig("addition", addressed.fields, next).valid, true);
  });

  it("preserves explicitly edited embedding_mode across addition cls -> addressed_step_ar", () => {
    const cls = getVariant("addition", "cls");
    const addressed = getVariant("addition", "addressed_step_ar");
    const current = { ...cls.default_config, embedding_mode: "token_type_nope" };
    const next = switchVariantValues(cls, addressed, current);

    assert.equal(next.embedding_mode, "token_type_nope");
  });

  it("does not clobber ar d_scratch when switching addition cls -> ar", () => {
    const cls = getVariant("addition", "cls");
    const ar = getVariant("addition", "ar");
    const next = switchVariantValues(cls, ar, { ...cls.default_config, bases: "2,4,8" });

    assert.equal(next.d_scratch, 256);
    assert.equal(next.bases, "2,4,8");
  });
});

describe("optional text & numeric inputs and CLI formatting", () => {
  it("maps empty optional text inputs to null and preserves non-optional text", () => {
    const cls = getVariant("successor", "cls");
    const alphaSizes = getField(cls, "alphabet_sizes");
    const offsets = getField(cls, "offsets");

    assert.equal(parseTextInputValue(alphaSizes, ""), null);
    assert.equal(parseTextInputValue(alphaSizes, "   "), null);
    assert.equal(parseTextInputValue(alphaSizes, "5, 6, 8"), "5, 6, 8");
    assert.equal(parseTextInputValue(offsets, ""), "");
  });

  it("handles optional and required numeric inputs including drafts", () => {
    const cls = getVariant("successor", "cls");
    const poolSize = getField(cls, "symbol_pool_size");
    const maxSteps = getField(cls, "max_steps");

    assert.deepEqual(parseNumericInputValue(poolSize, ""), { kind: "value", value: null });
    assert.deepEqual(parseNumericInputValue(poolSize, "16"), { kind: "value", value: 16 });
    assert.deepEqual(parseNumericInputValue(maxSteps, ""), { kind: "draft", raw: "" });
    assert.deepEqual(parseNumericInputValue(maxSteps, "1.5"), { kind: "draft", raw: "1.5" });
    assert.deepEqual(parseNumericInputValue(maxSteps, "Infinity"), { kind: "draft", raw: "Infinity" });
  });

  it("quotes unsafe shell tokens cleanly in shellQuote and formatCliFlag", () => {
    const cls = getVariant("successor", "cls");
    const alphaSizes = getField(cls, "alphabet_sizes");
    const includeOffset = getField(cls, "include_offset");

    assert.equal(shellQuote("5,6,8"), "5,6,8");
    assert.equal(shellQuote("5, 6, 8"), "'5, 6, 8'");
    assert.equal(shellQuote(""), "''");
    assert.equal(shellQuote("a'b"), "'a'\\''b'");
    assert.equal(shellQuote("1;echo hi"), "'1;echo hi'");
    assert.equal(shellQuote("$HOME"), "'$HOME'");

    assert.equal(formatCliFlag(alphaSizes, null), "--alphabet-sizes none");
    assert.equal(formatCliFlag(alphaSizes, "5,6,8"), "--alphabet-sizes 5,6,8");
    assert.equal(formatCliFlag(alphaSizes, "5, 6, 8"), "--alphabet-sizes '5, 6, 8'");
    assert.equal(formatCliFlag(includeOffset, true), "--include-offset");
    assert.equal(formatCliFlag(includeOffset, false), "--no-include-offset");
  });

  it("omits cleared optional fields that default to null and emits none when default is non-null", () => {
    const succCls = getVariant("successor", "cls");
    const clearedAlpha = { ...succCls.default_config, alphabet_sizes: parseTextInputValue(getField(succCls, "alphabet_sizes"), "") };
    assert.deepEqual(buildCliCommand("successor", succCls, clearedAlpha).flags, []);

    const addCls = getVariant("addition", "cls");
    const clearedOod = { ...addCls.default_config, eval_ood_bases: parseTextInputValue(getField(addCls, "eval_ood_bases"), "") };
    assert.deepEqual(buildCliCommand("addition", addCls, clearedOod).flags, ["--eval-ood-bases none"]);
  });
});

describe("configsEqual and valuesFromRun", () => {
  it("overlays missing keys from defaults while still rejecting mismatched unknown keys", () => {
    const cls = getVariant("successor", "cls");
    const partialOldRun = { alphabet_size: 4, max_steps: 1000 };
    assert.equal(
      configsEqual(cls.fields, cls.default_config, cls.default_config, partialOldRun),
      true,
    );
    assert.equal(
      configsEqual(cls.fields, cls.default_config, cls.default_config, { ...partialOldRun, max_steps: 2000 }),
      false,
    );
    assert.equal(
      configsEqual(cls.fields, cls.default_config, cls.default_config, { ...partialOldRun, legacy_flag: 1 }),
      false,
    );
    assert.equal(
      configsEqual(
        cls.fields,
        cls.default_config,
        { ...cls.default_config, legacy_flag: 1 },
        { ...partialOldRun, legacy_flag: 1 },
      ),
      true,
    );
  });

  it("overlays past run values onto variant defaults in valuesFromRun", () => {
    const ar = getVariant("successor", "ar");
    const vals = valuesFromRun(ar, { name: "r1", variant: "ar", config: { max_steps: 500, unknown: 1 } });
    assert.equal(vals.max_steps, 500);
    assert.equal(vals.d_scratch, 256);
    assert.equal("unknown" in vals, false);
  });
});

describe("successor cross-field validation", () => {
  it("allows alphabet_sizes='2,3' with symbol_pool_size=3 (no false invalidation from default alphabet_size=4)", () => {
    const res = validate("successor", "cls", {
      alphabet_sizes: "2,3",
      symbol_pool_size: 3,
    });
    assert.equal(res.valid, true, JSON.stringify(res.checks));
    assert.equal(res.summary, "d_model=512 · pool=3");
  });

  it("rejects alphabet_sizes when alphabet_size differs from 4 or entries exceed pool / invalid", () => {
    assert.equal(validate("successor", "cls", { alphabet_sizes: "2,3", alphabet_size: 3 }).valid, false);
    assert.equal(validate("successor", "cls", { alphabet_sizes: "2,4", symbol_pool_size: 3 }).valid, false);
    assert.equal(validate("successor", "cls", { alphabet_sizes: "1,3" }).valid, false);
    assert.equal(validate("successor", "cls", { alphabet_sizes: "3,3" }).valid, false);
    assert.equal(validate("successor", "cls", { alphabet_sizes: "3,foo" }).valid, false);
  });

  it("validates symbol_pool_size and resample_alphabet", () => {
    assert.equal(validate("successor", "cls", { symbol_pool_size: 1 }).valid, false);
    assert.equal(validate("successor", "cls", { symbol_set: "decimal", symbol_pool_size: 11 }).valid, false);
    assert.equal(validate("successor", "cls", { resample_alphabet: false, symbol_pool_size: 10 }).valid, false);
    assert.equal(validate("successor", "cls", { resample_alphabet: false, symbol_pool_size: null }).valid, true);
  });

  it("validates offsets and include_offset", () => {
    assert.equal(validate("successor", "cls", { offsets: "0", include_offset: false }).valid, true);
    assert.equal(validate("successor", "cls", { offsets: "all", include_offset: false }).valid, false);
    assert.equal(validate("successor", "cls", { offsets: "all", include_offset: true }).valid, true);
    assert.equal(validate("successor", "cls", { offsets: "nonzero", include_offset: false }).valid, false);
    assert.equal(validate("successor", "cls", { offsets: "nonzero", include_offset: true }).valid, true);
    assert.equal(validate("successor", "cls", { offsets: "1,2", include_offset: false }).valid, false);
    assert.equal(validate("successor", "cls", { offsets: "1,2", include_offset: true }).valid, true);
    assert.equal(validate("successor", "cls", { offsets: "4", include_offset: false }).valid, false);
    assert.equal(validate("successor", "cls", { alphabet_sizes: "3,5", offsets: "3", include_offset: false }).valid, false);
    assert.equal(validate("successor", "cls", { offsets: "1,1", include_offset: true }).valid, false);
    assert.equal(validate("successor", "cls", { offsets: "-1", include_offset: false }).valid, false);
    assert.equal(validate("successor", "cls", { offsets: "" }).valid, false);
  });

  it("validates eval_ood_alphabet_sizes and eval_ood_offsets", () => {
    assert.equal(validate("successor", "cls", { eval_ood_alphabet_sizes: "6,8" }).valid, true);
    assert.equal(validate("successor", "cls", { eval_ood_alphabet_sizes: "4,6" }).valid, false);
    assert.equal(validate("successor", "cls", { symbol_pool_size: 8, eval_ood_alphabet_sizes: "10" }).valid, false);
    assert.equal(
      validate("successor", "cls", { alphabet_size: 6, offsets: "3", eval_ood_alphabet_sizes: "3" }).valid,
      false,
    );
    assert.equal(
      validate("successor", "cls", { alphabet_size: 6, offsets: "all", include_offset: true, eval_ood_alphabet_sizes: "3" }).valid,
      true,
    );

    assert.equal(
      validate("successor", "cls", { alphabet_size: 8, offsets: "1,2", include_offset: true, eval_ood_offsets: "3,4" }).valid,
      true,
    );
    assert.equal(
      validate("successor", "cls", { alphabet_size: 8, offsets: "1", include_offset: false, eval_ood_offsets: "2" }).valid,
      false,
    );
    assert.equal(
      validate("successor", "cls", { alphabet_size: 8, offsets: "all", include_offset: true, eval_ood_offsets: "2" }).valid,
      false,
    );
    assert.equal(
      validate("successor", "cls", { alphabet_size: 8, offsets: "1,2", include_offset: true, eval_ood_offsets: "2,3" }).valid,
      false,
    );
    assert.equal(
      validate("successor", "cls", { alphabet_size: 4, offsets: "1", include_offset: true, eval_ood_offsets: "4" }).valid,
      false,
    );
  });

  it("validates output corruption training and evaluation flags", () => {
    assert.equal(validate("successor", "cls", { output_corruption_rate: -0.1 }).valid, false);
    assert.equal(validate("successor", "cls", { output_corruption_rate: 1.1 }).valid, false);
    assert.equal(
      validate("successor", "cls", { output_corruption_rate: 0, output_corruption_type: "sep" }).valid,
      false,
    );
    assert.equal(
      validate("successor", "cls", { output_corruption_rate: 0.2, x_length: 1 }).valid,
      false,
    );
    assert.equal(
      validate("successor", "cls", {
        output_corruption_rate: 0.2,
        output_corruption_type: "out_of_alphabet",
        symbol_pool_size: 4,
        alphabet_size: 4,
      }).valid,
      false,
    );
    assert.equal(
      validate("successor", "cls", {
        output_corruption_rate: 0.2,
        output_corruption_type: "out_of_alphabet",
        symbol_pool_size: 5,
        alphabet_size: 4,
      }).valid,
      true,
    );

    // Inline eval corruption probes
    assert.equal(validate("successor", "cls", { eval_output_corruption_positions: "0" }).valid, false);
    assert.equal(validate("successor", "cls", { eval_output_corruption_count: 1 }).valid, false);
    assert.equal(
      validate("successor", "cls", {
        eval_output_corruption_types: "wrong_in_alphabet,sep",
        eval_output_corruption_positions: "0,1",
        x_length: 3,
      }).valid,
      true,
    );
    assert.equal(
      validate("successor", "cls", {
        eval_output_corruption_types: "sep",
        eval_output_corruption_positions: "2",
        x_length: 3,
      }).valid,
      false,
    );
    assert.equal(
      validate("successor", "cls", {
        eval_output_corruption_types: "sep",
        eval_output_corruption_count: 2,
        x_length: 3,
      }).valid,
      true,
    );
    assert.equal(
      validate("successor", "cls", {
        eval_output_corruption_types: "sep",
        eval_output_corruption_count: 3,
        x_length: 3,
      }).valid,
      false,
    );
    assert.equal(
      validate("successor", "cls", {
        eval_output_corruption_types: "sep",
        eval_output_corruption_positions: "0",
        eval_output_corruption_count: 1,
        x_length: 3,
      }).valid,
      false,
    );
    assert.equal(
      validate("successor", "cls", {
        eval_output_corruption_types: "out_of_alphabet",
        symbol_pool_size: 4,
        alphabet_size: 4,
      }).valid,
      false,
    );
    assert.equal(
      validate("successor", "cls", { eval_output_corruption_types: "bogus" }).valid,
      false,
    );
    assert.equal(
      validate("successor", "cls", { eval_output_corruption_types: "sep", x_length: 1 }).valid,
      false,
    );
  });

  it("validates cls d_position rules, fixed_d_model, grad_accum_steps, seeds, and optimiser bounds", () => {
    assert.equal(validate("successor", "cls", { d_position: 2 }).valid, false);
    assert.equal(validate("successor", "cls", { d_position: 5 }).valid, false);
    assert.equal(validate("successor", "cls", { d_position: 8, d_scratch: 232 }).valid, true);
    assert.equal(validate("successor", "cls", { embedding_mode: "nope", d_position: 16 }).valid, false);
    assert.equal(validate("successor", "cls", { embedding_mode: "nope", d_position: 32 }).valid, true);
    assert.equal(
      validate("successor", "cls", { embedding_mode: "token_type_nope", d_position: 32, fixed_d_model: false }).summary,
      "d_model=480 · pool=240",
    );
    assert.equal(validate("successor", "cls", { batch_size: 64, grad_accum_steps: 3 }).valid, false);
    assert.equal(validate("successor", "cls", { batch_size: 64, grad_accum_steps: 4 }).valid, true);
    assert.equal(validate("successor", "cls", { seed: 42, eval_seed: 42 }).valid, false);
    assert.equal(validate("successor", "cls", { lr: 0 }).valid, false);
    assert.equal(validate("successor", "cls", { weight_decay: -0.01 }).valid, false);
    assert.equal(validate("successor", "cls", { warmup_steps: -1 }).valid, false);
    assert.equal(validate("successor", "cls", { min_lr_ratio: 1.5 }).valid, false);
    assert.equal(validate("successor", "cls", { max_grad_norm: 0 }).valid, false);
    assert.equal(validate("successor", "cls", { max_grad_norm: null }).valid, true);
    assert.equal(validate("successor", "cls", { eval_every: -1 }).valid, false);
    assert.equal(validate("successor", "cls", { eval_every: 0 }).valid, true);
    assert.equal(validate("successor", "cls", { log_every: 0 }).valid, false);

    // use_rope rules: forbidden with token_type_pe, allowed with nope / token_type_nope, requires even d_head
    assert.equal(
      validate("successor", "cls", { embedding_mode: "token_type_pe", use_rope: true }).valid,
      false,
    );
    assert.equal(
      validate("successor", "cls", { embedding_mode: "nope", use_rope: true }).valid,
      true,
    );
    assert.equal(
      validate("successor", "cls", { embedding_mode: "token_type_nope", use_rope: true }).valid,
      true,
    );
    assert.equal(validate("successor", "ar", { use_rope: true }).valid, true);
    assert.equal(
      validate("successor", "ar", { d_scratch: 4, n_heads: 4, use_rope: false }).valid,
      true,
    );
    assert.equal(
      validate("successor", "ar", { d_scratch: 4, n_heads: 4, use_rope: true }).valid,
      false,
    );
  });
});

describe("addition cross-field validation", () => {
  it("validates bases, symbol_pool_size, p_prior, eval_ood_bases, and eval_permuted_canonical", () => {
    assert.equal(validate("addition", "cls", { bases: "" }).valid, false);
    assert.equal(validate("addition", "cls", { bases: "1,4" }).valid, false);
    assert.equal(validate("addition", "cls", { bases: "4,4" }).valid, false);
    assert.equal(validate("addition", "cls", { bases: "2,12", symbol_pool_size: 10 }).valid, false);

    // bases > 16 forbidden with p_prior > 0 or eval_permuted_canonical = true
    assert.equal(validate("addition", "cls", { bases: "2,20", eval_permuted_canonical: true }).valid, false);
    assert.equal(validate("addition", "cls", { bases: "2,20", eval_permuted_canonical: false, p_prior: 0.5 }).valid, false);
    assert.equal(validate("addition", "cls", { bases: "2,20", eval_permuted_canonical: false, p_prior: 0.0 }).valid, true);

    // p_prior = 1.0 with no effective OOD bases forbids custom symbol_set / symbol_pool_size
    assert.equal(
      validate("addition", "cls", { p_prior: 1.0, eval_ood_bases: null, symbol_set: "hex" }).valid,
      false,
    );
    assert.equal(
      validate("addition", "cls", { p_prior: 1.0, eval_ood_bases: "2,4", symbol_pool_size: 20 }).valid,
      false,
    );
    assert.equal(
      validate("addition", "cls", { p_prior: 1.0, eval_ood_bases: "12", symbol_set: "hex" }).valid,
      true,
    );

    // eval_ood_bases bounds & duplicates
    assert.equal(validate("addition", "cls", { eval_ood_bases: "3,3" }).valid, false);
    assert.equal(validate("addition", "cls", { symbol_pool_size: 10, eval_ood_bases: "12" }).valid, false);
    assert.equal(validate("addition", "cls", { symbol_pool_size: 10, eval_ood_bases: "3,5" }).valid, true);
  });

  it("validates min_length, max_length, exclude_min/max_length, eval_extrap_max_length, and eval_carry_chain", () => {
    assert.equal(validate("addition", "cls", { min_length: 0 }).valid, false);
    assert.equal(validate("addition", "cls", { min_length: 10, max_length: 5, eval_extrap_max_length: null }).valid, false);
    assert.equal(validate("addition", "cls", { exclude_min_length: 5, exclude_max_length: null }).valid, false);
    assert.equal(validate("addition", "cls", { exclude_min_length: null, exclude_max_length: 10 }).valid, false);
    assert.equal(validate("addition", "cls", { exclude_min_length: 10, exclude_max_length: 5 }).valid, false);
    assert.equal(validate("addition", "cls", { min_length: 1, max_length: 20, exclude_min_length: 1, exclude_max_length: 5 }).valid, false);
    assert.equal(validate("addition", "cls", { min_length: 1, max_length: 20, exclude_min_length: 5, exclude_max_length: 20 }).valid, false);
    assert.equal(validate("addition", "cls", { min_length: 1, max_length: 20, exclude_min_length: 8, exclude_max_length: 12 }).valid, true);

    assert.equal(validate("addition", "cls", { max_length: 20, eval_extrap_max_length: 20 }).valid, false);
    assert.equal(validate("addition", "cls", { max_length: 20, eval_extrap_max_length: null }).valid, true);

    assert.equal(validate("addition", "cls", { max_length: 3, eval_extrap_max_length: 6, eval_carry_chain: true }).valid, false);
    assert.equal(validate("addition", "cls", { max_length: 4, eval_extrap_max_length: 8, eval_carry_chain: true }).valid, true);
  });

  it("validates include_alphabet=False zero-preamble constraints on addressed variants", () => {
    for (const variantName of ["addressed_step_ar", "addressed_ar"] as const) {
      // Valid default with include_alphabet = false (max_length=20 >= max(bases)=10 and >= ood 12)
      assert.equal(validate("addition", variantName, { include_alphabet: false }).valid, true);
      // max_length < max(bases)
      assert.equal(
        validate("addition", variantName, {
          include_alphabet: false,
          bases: "2,10",
          max_length: 8,
          eval_ood_bases: null,
        }).valid,
        false,
      );
      // max_length < eval_ood_bases entry
      assert.equal(
        validate("addition", variantName, {
          include_alphabet: false,
          bases: "2,8",
          max_length: 10,
          eval_ood_bases: "12",
        }).valid,
        false,
      );
      // exclude_max_length < max(bases)
      assert.equal(
        validate("addition", variantName, {
          include_alphabet: false,
          bases: "2,10",
          min_length: 1,
          max_length: 20,
          exclude_min_length: 4,
          exclude_max_length: 8,
          eval_ood_bases: null,
        }).valid,
        false,
      );
      // Valid interior gap when exclude_max_length >= max(bases) and training lengths remain
      assert.equal(
        validate("addition", variantName, {
          include_alphabet: false,
          bases: "2,10",
          min_length: 1,
          max_length: 20,
          exclude_min_length: 8,
          exclude_max_length: 12,
          eval_ood_bases: null,
        }).valid,
        true,
      );
    }
  });

  it("validates permute_operands and max_address_width on addressed_ar", () => {
    assert.equal(validate("addition", "addressed_ar", { permute_operands: true }).valid, true);
    assert.equal(
      validate("addition", "addressed_ar", { permute_operands: true, include_alphabet: false }).valid,
      false,
    );

    assert.equal(validate("addition", "addressed_ar", { max_address_width: 1 }).valid, false);
    assert.equal(
      validate("addition", "addressed_ar", { max_address_width: 6, include_alphabet: false }).valid,
      false,
    );
    // Default bases="2,4,8,10", max_length=20, eval_extrap_max_length=40:
    // base 2 needs 2^W > 40 => W >= 6 (W = 5 gives 32 <= 40, valid only when eval_extrap_max_length is null).
    assert.equal(validate("addition", "addressed_ar", { max_address_width: 5 }).valid, false);
    assert.equal(validate("addition", "addressed_ar", { max_address_width: 6 }).valid, true);
    assert.equal(
      validate("addition", "addressed_ar", { max_address_width: 5, eval_extrap_max_length: null }).valid,
      true,
    );
    assert.equal(
      validate("addition", "addressed_ar", { max_address_width: 4, eval_extrap_max_length: null }).valid,
      false,
    );
    // OOD base smaller than training bases also governs minBase.
    assert.equal(
      validate("addition", "addressed_ar", {
        bases: "4,8,10",
        eval_ood_bases: "2",
        max_address_width: 5,
      }).valid,
      false,
    );
  });

  it("validates probabilities, d_position, grad_accum_steps, seeds, and drafts on addition", () => {
    assert.equal(validate("addition", "cls", { p_prior: -0.1 }).valid, false);
    assert.equal(validate("addition", "cls", { p_chain: 1.1 }).valid, false);
    assert.equal(validate("addition", "cls", { eval_p_chain: -0.5 }).valid, false);
    assert.equal(validate("addition", "cls", { p_terminal: 1.2 }).valid, false);

    assert.equal(validate("addition", "cls", { d_position: 2 }).valid, false);
    assert.equal(validate("addition", "addressed_step_ar", { d_position: 16 }).valid, false);
    assert.equal(validate("addition", "addressed_step_ar", { embedding_mode: "token_type_pe", d_position: 16, d_scratch: 224 }).valid, true);
    assert.equal(validate("addition", "ar", { d_scratch: 250 }).valid, false);
    assert.equal(validate("addition", "ar", { batch_size: 256, grad_accum_steps: 3 }).valid, false);
    assert.equal(validate("addition", "ar", { seed: 999, eval_seed: 999 }).valid, false);

    // use_rope rules: forbidden with token_type_pe, allowed with nope / token_type_nope and pure-LM variants, requires even d_head
    for (const stepVariant of ["cls", "step_fork", "step_ar", "addressed_step_ar"] as const) {
      assert.equal(
        validate("addition", stepVariant, { embedding_mode: "token_type_pe", use_rope: true }).valid,
        false,
      );
      assert.equal(
        validate("addition", stepVariant, { embedding_mode: "nope", use_rope: true }).valid,
        true,
      );
      assert.equal(
        validate("addition", stepVariant, { embedding_mode: "token_type_nope", use_rope: true }).valid,
        true,
      );
    }
    assert.equal(validate("addition", "ar", { use_rope: true }).valid, true);
    assert.equal(validate("addition", "addressed_ar", { use_rope: true, use_ssmax: true }).valid, true);
    assert.equal(
      validate("addition", "ar", { d_scratch: 4, n_heads: 4, use_rope: false }).valid,
      true,
    );
    assert.equal(
      validate("addition", "ar", { d_scratch: 4, n_heads: 4, use_rope: true }).valid,
      false,
    );

    // Draft blocks cross-field validation
    const draftRes = validate("addition", "ar", {}, { max_steps: "" });
    assert.equal(draftRes.valid, false);
    assert.equal(draftRes.checks[0].text, "max_steps: enter a valid int");
  });
});
