// Pure validation, variant-switching, and CLI-formatting helpers for `ConfigBuilder.tsx`.
// Kept free of React/DOM imports so every rule can be unit-tested directly under Node.

export interface FieldSchema {
  name: string;
  type: "int" | "float" | "bool" | "enum" | "str";
  is_optional: boolean;
  default: unknown;
  domain: string;
  step: number;
  choices: unknown[] | null;
}

export interface VariantSchema {
  name: string;
  description: string;
  default_config: Record<string, unknown>;
  fields: FieldSchema[];
}

export interface ExperimentSchema {
  description: string;
  variants: VariantSchema[];
}

export interface ExistingRunConfig {
  name: string;
  variant?: string;
  config: Record<string, unknown>;
}

export interface Check {
  ok: boolean;
  text: string;
}

export interface ValidationResult {
  valid: boolean;
  /** Shown in the validity card: every failing check, plus core cross-field rules even when they pass. */
  checks: Check[];
  /** Derived values, e.g. "d_model=512 · pool=240". */
  summary?: string;
}

const VOCAB_SIZE = 256;
const MAX_TOKEN_TYPES = 16;
const HEX_SYMBOL_SET_LENGTH = 16;

const SYMBOL_SET_LENGTHS: Record<string, number> = {
  all: 240,
  decimal: 10,
  hex: HEX_SYMBOL_SET_LENGTH,
};

const VALID_OUTPUT_CORRUPTION_TYPES = new Set([
  "wrong_in_alphabet",
  "out_of_alphabet",
  "sep",
]);

const VALID_EMBEDDING_MODES = new Set([
  "nope",
  "token_type_nope",
  "token_type_pe",
]);

const INTEGER_RE = /^[+-]?\d+$/;
const SHELL_SAFE_RE = /^[A-Za-z0-9_.,:/+-]+$/;

// ---------------------------------------------------------------------------
// Input parsing helpers
// ---------------------------------------------------------------------------

/** Convert a `<input type="text">` string to a field value (empty optional text becomes `null`). */
export function parseTextInputValue(field: FieldSchema, raw: string): string | null {
  if (field.is_optional && raw.trim() === "") {
    return null;
  }
  return raw;
}

/** Parse a `<input type="number">` string into either a committed value or an in-progress draft. */
export function parseNumericInputValue(
  field: FieldSchema,
  raw: string,
): { kind: "value"; value: number | null } | { kind: "draft"; raw: string } {
  if (raw.trim() === "" && field.is_optional) {
    return { kind: "value", value: null };
  }
  const parsed = Number(raw);
  if (
    raw.trim() === "" ||
    Number.isNaN(parsed) ||
    !Number.isFinite(parsed) ||
    (field.type === "int" && !Number.isInteger(parsed))
  ) {
    return { kind: "draft", raw };
  }
  return { kind: "value", value: parsed };
}

function normalizeOptionalStr(value: unknown): string | null {
  if (value === null || value === undefined) return null;
  const s = String(value);
  return s.trim() === "" ? null : s;
}

// ---------------------------------------------------------------------------
// CSV parsers (mirroring `experiments/successor/inputs.py` & `experiments/addition/config.py`)
// ---------------------------------------------------------------------------

type ParseResult<T> = { ok: true; value: T } | { ok: false; error: string };

function parseDistinctIntCsv(
  raw: string,
  fieldName: string,
  minValue: number,
  itemNoun: string,
): ParseResult<number[]> {
  const parts = raw
    .split(",")
    .map((p) => p.trim())
    .filter((p) => p.length > 0);
  if (parts.length === 0) {
    return { ok: false, error: `${fieldName} must contain at least 1 ${itemNoun}` };
  }
  const values: number[] = [];
  for (const part of parts) {
    if (!INTEGER_RE.test(part)) {
      return { ok: false, error: `invalid integer '${part}' in ${fieldName}='${raw}'` };
    }
    const n = Number(part);
    if (!Number.isSafeInteger(n)) {
      return { ok: false, error: `invalid integer '${part}' in ${fieldName}='${raw}'` };
    }
    if (n < minValue) {
      return {
        ok: false,
        error: `each ${itemNoun} in ${fieldName} must be >= ${minValue}, got ${n} in '${raw}'`,
      };
    }
    values.push(n);
  }
  if (new Set(values).size !== values.length) {
    return { ok: false, error: `${fieldName} must not contain duplicates, got '${raw}'` };
  }
  return { ok: true, value: values };
}

type OffsetSpec = "all" | "nonzero" | number[];

function parseOffsetsSpec(raw: string, fieldName = "offsets"): ParseResult<OffsetSpec> {
  const stripped = raw.trim();
  if (stripped === "all") return { ok: true, value: "all" };
  if (stripped === "nonzero") return { ok: true, value: "nonzero" };
  return parseDistinctIntCsv(raw, fieldName, 0, "offset");
}

function parseCorruptionTypesCsv(raw: string, fieldName: string): ParseResult<string[]> {
  const parts = raw
    .split(",")
    .map((p) => p.trim())
    .filter((p) => p.length > 0);
  if (parts.length === 0) {
    return { ok: false, error: `${fieldName} must contain at least 1 corruption type` };
  }
  const values: string[] = [];
  for (const part of parts) {
    if (!VALID_OUTPUT_CORRUPTION_TYPES.has(part)) {
      const valid = Array.from(VALID_OUTPUT_CORRUPTION_TYPES).join(", ");
      return {
        ok: false,
        error: `invalid corruption type '${part}' in ${fieldName}='${raw}'; expected one of {${valid}}`,
      };
    }
    values.push(part);
  }
  if (new Set(values).size !== values.length) {
    return { ok: false, error: `${fieldName} must not contain duplicates, got '${raw}'` };
  }
  return { ok: true, value: values };
}

/** True iff at least one integer length in `[lo, hi]` lies outside `[exMin, exMax]`. */
function hasValidLengthOutsideGap(lo: number, hi: number, exMin: number, exMax: number): boolean {
  return lo <= hi && (lo < exMin || hi > exMax);
}

// ---------------------------------------------------------------------------
// Shared model & optimiser checks
// ---------------------------------------------------------------------------

/** Compute `d_model` and validate `d_position` / `embedding_mode` when the variant uses a step harness. */
function checkEmbeddingAndDModel(
  fieldNames: Set<string>,
  values: Record<string, unknown>,
  always: Check[],
  onlyIfFailing: Check[],
): number {
  const dScratch = Number(values.d_scratch);
  const nHeads = Number(values.n_heads);
  const hasHarness = fieldNames.has("d_position") || fieldNames.has("embedding_mode");
  const useRope = fieldNames.has("use_rope") && Boolean(values.use_rope);

  let dModel: number;
  if (hasHarness) {
    const embeddingMode = String(values.embedding_mode);
    if (!VALID_EMBEDDING_MODES.has(embeddingMode)) {
      onlyIfFailing.push({
        ok: false,
        text: `embedding_mode must be one of {nope, token_type_nope, token_type_pe}, got '${embeddingMode}'`,
      });
    }
    const dPosition = Number(values.d_position);
    const usesPe = embeddingMode === "token_type_pe";
    const isEvenNonNeg = Number.isInteger(dPosition) && dPosition >= 0 && dPosition % 2 === 0;

    if (usesPe && useRope) {
      onlyIfFailing.push({
        ok: false,
        text: "use_rope=True cannot be combined with embedding_mode='token_type_pe' (section-resetting sinusoidal PE conflicts with global 1D RoPE); use embedding_mode='nope' or 'token_type_nope'",
      });
    }

    if (!isEvenNonNeg) {
      always.push({
        ok: false,
        text: `d_position must be a non-negative even int, got ${dPosition}`,
      });
    } else if (usesPe) {
      always.push({
        ok: dPosition >= 4,
        text:
          dPosition >= 4
            ? `d_position ${dPosition} is even and >= 4 ('${embeddingMode}')`
            : `d_position must be >= 4 when embedding_mode is 'token_type_pe', got ${dPosition}`,
      });
    } else {
      always.push({
        ok: dPosition === 32,
        text:
          dPosition === 32
            ? `d_position 32 (unused under '${embeddingMode}')`
            : `d_position is unused when embedding_mode='${embeddingMode}'; leave d_position=32 (got ${dPosition})`,
      });
    }

    const fixedDModel = Boolean(values.fixed_d_model ?? true);
    const useTokenType = embeddingMode !== "nope";
    const dTokenType = useTokenType ? MAX_TOKEN_TYPES : 0;
    const effectiveDPosition = usesPe ? dPosition : 0;
    const effectiveDScratch = fixedDModel
      ? dScratch + (useTokenType ? 0 : MAX_TOKEN_TYPES) + (usesPe ? 0 : dPosition)
      : dScratch;
    dModel = VOCAB_SIZE + dTokenType + effectiveDPosition + effectiveDScratch;
  } else {
    dModel = VOCAB_SIZE + dScratch;
  }

  const dividesDModel = nHeads > 0 && Number.isInteger(dModel) && dModel % nHeads === 0;
  always.push({
    ok: dividesDModel,
    text: `n_heads ${nHeads} divides d_model ${dModel}`,
  });
  if (useRope && dividesDModel) {
    const dHead = dModel / nHeads;
    if (dHead % 2 !== 0) {
      onlyIfFailing.push({
        ok: false,
        text: `use_rope requires an even d_head (d_model // n_heads), got d_head=${dHead} (d_model=${dModel}, n_heads=${nHeads})`,
      });
    }
  }

  return dModel;
}

/** Validate shared architecture, optimiser, logging, and evaluation bounds. */
function checkCommonTrainingAndModelBounds(
  values: Record<string, unknown>,
  always: Check[],
  onlyIfFailing: Check[],
): void {
  const atLeast = (name: string, min: number) => {
    const v = Number(values[name]);
    if (!(v >= min)) {
      onlyIfFailing.push({ ok: false, text: `${name} must be >= ${min}, got ${v}` });
    }
  };

  atLeast("d_scratch", 0);
  atLeast("n_layers", 1);
  atLeast("n_heads", 1);
  atLeast("d_ff", 1);
  atLeast("max_steps", 1);
  atLeast("batch_size", 1);
  atLeast("grad_accum_steps", 1);
  atLeast("warmup_steps", 0);
  atLeast("log_every", 1);
  atLeast("num_eval_problems", 1);
  atLeast("eval_batch_size", 1);

  const batchSize = Number(values.batch_size);
  const gradAccumSteps = Number(values.grad_accum_steps);
  always.push({
    ok: batchSize >= 1 && gradAccumSteps >= 1 && batchSize % gradAccumSteps === 0,
    text: `batch_size ${batchSize} divisible by grad_accum_steps ${gradAccumSteps}`,
  });

  const lr = Number(values.lr);
  if (!Number.isFinite(lr) || !(lr > 0)) {
    onlyIfFailing.push({ ok: false, text: `lr must be > 0 and finite, got ${lr}` });
  }
  const weightDecay = Number(values.weight_decay);
  if (!Number.isFinite(weightDecay) || !(weightDecay >= 0)) {
    onlyIfFailing.push({
      ok: false,
      text: `weight_decay must be >= 0 and finite, got ${weightDecay}`,
    });
  }
  const minLrRatio = Number(values.min_lr_ratio);
  if (!Number.isFinite(minLrRatio) || !(minLrRatio >= 0 && minLrRatio <= 1)) {
    onlyIfFailing.push({
      ok: false,
      text: `min_lr_ratio must be in 0.0..1.0 and finite, got ${minLrRatio}`,
    });
  }
  const maxGradNorm = values.max_grad_norm as number | null;
  if (maxGradNorm !== null && (!Number.isFinite(maxGradNorm) || !(maxGradNorm > 0))) {
    onlyIfFailing.push({
      ok: false,
      text: `max_grad_norm must be > 0 and finite (or None), got ${maxGradNorm}`,
    });
  }
  const evalEvery = values.eval_every as number | null;
  if (evalEvery !== null && (!Number.isInteger(evalEvery) || evalEvery < 0)) {
    onlyIfFailing.push({
      ok: false,
      text: `eval_every must be an int >= 0 or None, got ${String(evalEvery)}`,
    });
  }

  const seed = Number(values.seed);
  const evalSeed = Number(values.eval_seed);
  always.push({ ok: seed !== evalSeed, text: `seed ${seed} ≠ eval_seed ${evalSeed}` });
}

// ---------------------------------------------------------------------------
// Per-field & per-experiment validation
// ---------------------------------------------------------------------------

/** Per-field problems: half-typed numbers, None where not allowed, non-integers, invalid choices. */
function fieldChecks(
  fields: FieldSchema[],
  values: Record<string, unknown>,
  drafts: Record<string, string>,
): Check[] {
  const failures: Check[] = [];
  for (const field of fields) {
    if (field.name in drafts) {
      failures.push({ ok: false, text: `${field.name}: enter a valid ${field.type}` });
      continue;
    }
    const v = values[field.name];
    if ((v === null || v === undefined) && !field.is_optional) {
      failures.push({ ok: false, text: `${field.name} cannot be None` });
    } else if (
      field.type === "int" &&
      v !== null &&
      v !== undefined &&
      (typeof v !== "number" || !Number.isInteger(v))
    ) {
      failures.push({ ok: false, text: `${field.name} must be an integer, got ${String(v)}` });
    } else if (
      field.type === "float" &&
      v !== null &&
      v !== undefined &&
      (typeof v !== "number" || !Number.isFinite(v))
    ) {
      failures.push({ ok: false, text: `${field.name} must be a finite number, got ${String(v)}` });
    } else if (
      field.choices !== null &&
      v !== null &&
      v !== undefined &&
      !field.choices.includes(v)
    ) {
      failures.push({
        ok: false,
        text: `${field.name} must be one of {${field.choices.join(", ")}}, got ${String(v)}`,
      });
    }
  }
  return failures;
}

/**
 * Validation rules for `successor`, mirroring `experiments/successor/config.py`.
 */
function successorChecks(
  fields: FieldSchema[],
  values: Record<string, unknown>,
): { checks: Check[]; summary: string } {
  const fieldNames = new Set(fields.map((f) => f.name));
  const always: Check[] = [];
  const onlyIfFailing: Check[] = [];

  // 1. Symbol set, symbol_pool_size, resample_alphabet
  const symbolSet = String(values.symbol_set ?? "all");
  const fullPoolLen = SYMBOL_SET_LENGTHS[symbolSet];
  if (fullPoolLen === undefined) {
    onlyIfFailing.push({ ok: false, text: `unknown symbol_set '${symbolSet}'` });
  }
  const resolvedFullPool = fullPoolLen ?? 240;
  const symbolPoolSize = (values.symbol_pool_size ?? null) as number | null;
  const resampleAlphabet = Boolean(values.resample_alphabet ?? true);

  const poolSizeInRange =
    symbolPoolSize === null || (symbolPoolSize >= 2 && symbolPoolSize <= resolvedFullPool);
  always.push({
    ok: poolSizeInRange,
    text:
      symbolPoolSize === null
        ? `symbol_pool_size None uses all of '${symbolSet}' (${resolvedFullPool})`
        : `symbol_pool_size ${symbolPoolSize} within 2..len('${symbolSet}') ${resolvedFullPool}`,
  });
  if (!resampleAlphabet && symbolPoolSize !== null) {
    onlyIfFailing.push({
      ok: false,
      text: `symbol_pool_size is unused when resample_alphabet=False; leave symbol_pool_size=None, got ${symbolPoolSize}`,
    });
  }
  const poolLen = symbolPoolSize !== null ? symbolPoolSize : resolvedFullPool;

  // 2. alphabet_sizes vs alphabet_size
  const alphabetSize = Number(values.alphabet_size);
  const alphabetSizesRaw = normalizeOptionalStr(values.alphabet_sizes);
  let trainSizes: number[] | null = null;

  if (alphabetSizesRaw !== null) {
    if (alphabetSize !== 4) {
      onlyIfFailing.push({
        ok: false,
        text: `alphabet_size must remain at its default 4 when alphabet_sizes is set, got ${alphabetSize}`,
      });
    }
    const parsedSizes = parseDistinctIntCsv(alphabetSizesRaw, "alphabet_sizes", 2, "alphabet size");
    if (!parsedSizes.ok) {
      onlyIfFailing.push({ ok: false, text: parsedSizes.error });
    } else {
      trainSizes = parsedSizes.value;
      const exceeding = trainSizes.filter((s) => s > poolLen);
      always.push({
        ok: exceeding.length === 0,
        text:
          exceeding.length === 0
            ? `alphabet_sizes (${trainSizes.join(",")}) within 2..${poolLen} (symbol pool)`
            : `alphabet_sizes entry ${exceeding[0]} exceeds symbol_pool size (${poolLen})`,
      });
    }
  } else {
    always.push({
      ok: alphabetSize >= 2 && alphabetSize <= poolLen,
      text: `alphabet_size ${alphabetSize} within 2..${poolLen} (symbol pool)`,
    });
    trainSizes = [alphabetSize];
  }

  const minTrainSize = trainSizes !== null ? Math.min(...trainSizes) : null;
  const maxTrainSize = trainSizes !== null ? Math.max(...trainSizes) : null;

  // 3. offsets & include_offset
  const offsetsRaw = String(values.offsets ?? "1");
  const includeOffset = Boolean(values.include_offset ?? false);
  const parsedOffsetsResult = parseOffsetsSpec(offsetsRaw, "offsets");
  let parsedOffsets: OffsetSpec | null = null;

  if (!parsedOffsetsResult.ok) {
    onlyIfFailing.push({ ok: false, text: parsedOffsetsResult.error });
  } else {
    parsedOffsets = parsedOffsetsResult.value;
    if (typeof parsedOffsets === "string") {
      if (!includeOffset) {
        onlyIfFailing.push({
          ok: false,
          text: `include_offset must be True when offsets='${parsedOffsets}'`,
        });
      }
    } else {
      if (minTrainSize !== null) {
        for (const offset of parsedOffsets) {
          if (offset >= minTrainSize) {
            onlyIfFailing.push({
              ok: false,
              text: `offsets entry ${offset} must be < min(training alphabet sizes) (${minTrainSize})`,
            });
          }
        }
      }
      if (!includeOffset && parsedOffsets.length !== 1) {
        onlyIfFailing.push({
          ok: false,
          text: "include_offset must be True when offsets specifies more than one offset",
        });
      }
    }
  }

  // 4. eval_ood_alphabet_sizes
  const evalOodSizesRaw = normalizeOptionalStr(values.eval_ood_alphabet_sizes);
  if (evalOodSizesRaw !== null) {
    const parsedOodSizes = parseDistinctIntCsv(
      evalOodSizesRaw,
      "eval_ood_alphabet_sizes",
      2,
      "alphabet size",
    );
    if (!parsedOodSizes.ok) {
      onlyIfFailing.push({ ok: false, text: parsedOodSizes.error });
    } else {
      const oodSizes = parsedOodSizes.value;
      if (trainSizes !== null) {
        const trainSet = new Set(trainSizes);
        const overlap = oodSizes.filter((s) => trainSet.has(s)).sort((a, b) => a - b);
        if (overlap.length > 0) {
          onlyIfFailing.push({
            ok: false,
            text: `eval_ood_alphabet_sizes must be disjoint from training alphabet sizes (${trainSizes.join(",")}), overlap: ${overlap.join(",")}`,
          });
        }
      }
      const maxExplicitOffset =
        Array.isArray(parsedOffsets) && parsedOffsets.length > 0
          ? Math.max(...parsedOffsets)
          : null;
      for (const size of oodSizes) {
        if (size > poolLen) {
          onlyIfFailing.push({
            ok: false,
            text: `eval_ood_alphabet_sizes entry ${size} exceeds symbol_pool size (${poolLen})`,
          });
        }
        if (maxExplicitOffset !== null && size <= maxExplicitOffset) {
          onlyIfFailing.push({
            ok: false,
            text: `eval_ood_alphabet_sizes entry ${size} must be > max(offsets) (${maxExplicitOffset})`,
          });
        }
      }
    }
  }

  // 5. eval_ood_offsets
  const evalOodOffsetsRaw = normalizeOptionalStr(values.eval_ood_offsets);
  if (evalOodOffsetsRaw !== null) {
    const parsedOodOffsets = parseDistinctIntCsv(
      evalOodOffsetsRaw,
      "eval_ood_offsets",
      0,
      "offset",
    );
    if (!parsedOodOffsets.ok) {
      onlyIfFailing.push({ ok: false, text: parsedOodOffsets.error });
    } else {
      const oodOffsets = parsedOodOffsets.value;
      if (!includeOffset) {
        onlyIfFailing.push({
          ok: false,
          text: "include_offset must be True when eval_ood_offsets is set",
        });
      }
      if (typeof parsedOffsets === "string") {
        onlyIfFailing.push({
          ok: false,
          text: `eval_ood_offsets requires explicit training offsets, got offsets='${parsedOffsets}'`,
        });
      } else if (Array.isArray(parsedOffsets)) {
        const trainOffsetSet = new Set(parsedOffsets);
        const overlap = oodOffsets.filter((n) => trainOffsetSet.has(n)).sort((a, b) => a - b);
        if (overlap.length > 0) {
          onlyIfFailing.push({
            ok: false,
            text: `eval_ood_offsets must be disjoint from training offsets (${parsedOffsets.join(",")}), overlap: ${overlap.join(",")}`,
          });
        }
      }
      if (minTrainSize !== null) {
        for (const offset of oodOffsets) {
          if (offset >= minTrainSize) {
            onlyIfFailing.push({
              ok: false,
              text: `eval_ood_offsets entry ${offset} must be < min(training alphabet sizes) (${minTrainSize})`,
            });
          }
        }
      }
    }
  }

  // 6. x_length
  const xLength = Number(values.x_length);
  if (!(xLength >= 1)) {
    onlyIfFailing.push({ ok: false, text: `x_length must be >= 1, got ${xLength}` });
  }

  // 7. output_corruption_rate & output_corruption_type
  const corruptionRate = Number(values.output_corruption_rate ?? 0);
  const corruptionType = String(values.output_corruption_type ?? "wrong_in_alphabet");
  if (!VALID_OUTPUT_CORRUPTION_TYPES.has(corruptionType)) {
    onlyIfFailing.push({
      ok: false,
      text: `invalid output_corruption_type '${corruptionType}'`,
    });
  }
  if (!Number.isFinite(corruptionRate) || corruptionRate < 0 || corruptionRate > 1) {
    onlyIfFailing.push({
      ok: false,
      text: `output_corruption_rate must be in 0.0..1.0 and finite, got ${corruptionRate}`,
    });
  } else if (corruptionRate === 0) {
    if (corruptionType !== "wrong_in_alphabet") {
      onlyIfFailing.push({
        ok: false,
        text: `output_corruption_type is unused when output_corruption_rate == 0.0; leave 'wrong_in_alphabet', got '${corruptionType}'`,
      });
    }
  } else {
    if (xLength < 2) {
      onlyIfFailing.push({
        ok: false,
        text: `x_length must be >= 2 when output_corruption_rate > 0, got ${xLength}`,
      });
    }
    if (corruptionType === "out_of_alphabet" && maxTrainSize !== null && maxTrainSize >= poolLen) {
      onlyIfFailing.push({
        ok: false,
        text: `output_corruption_type='out_of_alphabet' requires all training alphabet sizes < ${poolLen} (len(symbol_pool)), got max ${maxTrainSize}`,
      });
    }
  }

  // 8. eval_output_corruption_types, eval_output_corruption_positions, eval_output_corruption_count
  const evalCorruptTypesRaw = normalizeOptionalStr(values.eval_output_corruption_types);
  const evalCorruptPositionsRaw = normalizeOptionalStr(values.eval_output_corruption_positions);
  const evalCorruptCount = (values.eval_output_corruption_count ?? null) as number | null;

  if (evalCorruptTypesRaw === null) {
    if (evalCorruptPositionsRaw !== null) {
      onlyIfFailing.push({
        ok: false,
        text: "eval_output_corruption_positions requires eval_output_corruption_types to be set",
      });
    }
    if (evalCorruptCount !== null) {
      onlyIfFailing.push({
        ok: false,
        text: "eval_output_corruption_count requires eval_output_corruption_types to be set",
      });
    }
  } else {
    const parsedEvalTypes = parseCorruptionTypesCsv(
      evalCorruptTypesRaw,
      "eval_output_corruption_types",
    );
    if (!parsedEvalTypes.ok) {
      onlyIfFailing.push({ ok: false, text: parsedEvalTypes.error });
    } else {
      if (xLength < 2) {
        onlyIfFailing.push({
          ok: false,
          text: `x_length must be >= 2 when eval_output_corruption_types is set, got ${xLength}`,
        });
      }
      if (
        parsedEvalTypes.value.includes("out_of_alphabet") &&
        maxTrainSize !== null &&
        maxTrainSize >= poolLen
      ) {
        onlyIfFailing.push({
          ok: false,
          text: `eval_output_corruption_types='out_of_alphabet' requires all training alphabet sizes < ${poolLen} (len(symbol_pool)), got max ${maxTrainSize}`,
        });
      }
    }
    if (evalCorruptPositionsRaw !== null && evalCorruptCount !== null) {
      onlyIfFailing.push({
        ok: false,
        text: "specify at most one of eval_output_corruption_positions or eval_output_corruption_count",
      });
    }
    if (evalCorruptPositionsRaw !== null) {
      const parsedPositions = parseDistinctIntCsv(
        evalCorruptPositionsRaw,
        "eval_output_corruption_positions",
        0,
        "position",
      );
      if (!parsedPositions.ok) {
        onlyIfFailing.push({ ok: false, text: parsedPositions.error });
      } else {
        for (const pos of parsedPositions.value) {
          if (pos >= xLength - 1) {
            onlyIfFailing.push({
              ok: false,
              text: `eval_output_corruption_positions entry ${pos} must be < x_length - 1 (${xLength - 1})`,
            });
          }
        }
      }
    }
    if (evalCorruptCount !== null) {
      if (!Number.isInteger(evalCorruptCount) || evalCorruptCount < 1 || evalCorruptCount > xLength - 1) {
        onlyIfFailing.push({
          ok: false,
          text: `eval_output_corruption_count must be an int in 1..${xLength - 1} (x_length - 1), got ${evalCorruptCount}`,
        });
      }
    }
  }

  // 9. Model, d_position / d_model, training & eval bounds
  const dModel = checkEmbeddingAndDModel(fieldNames, values, always, onlyIfFailing);
  checkCommonTrainingAndModelBounds(values, always, onlyIfFailing);

  return { checks: [...onlyIfFailing, ...always], summary: `d_model=${dModel} · pool=${poolLen}` };
}

/**
 * Validation rules for `addition`, mirroring `experiments/addition/config.py`.
 */
function additionChecks(
  fields: FieldSchema[],
  values: Record<string, unknown>,
): { checks: Check[]; summary: string } {
  const fieldNames = new Set(fields.map((f) => f.name));
  const always: Check[] = [];
  const onlyIfFailing: Check[] = [];

  // 1. Symbol set & symbol_pool_size
  const symbolSet = String(values.symbol_set ?? "all");
  const fullPoolLen = SYMBOL_SET_LENGTHS[symbolSet];
  if (fullPoolLen === undefined) {
    onlyIfFailing.push({ ok: false, text: `unknown symbol_set '${symbolSet}'` });
  }
  const resolvedFullPool = fullPoolLen ?? 240;
  const symbolPoolSize = (values.symbol_pool_size ?? null) as number | null;
  always.push({
    ok: symbolPoolSize === null || (symbolPoolSize >= 2 && symbolPoolSize <= resolvedFullPool),
    text:
      symbolPoolSize === null
        ? `symbol_pool_size None uses all of '${symbolSet}' (${resolvedFullPool})`
        : `symbol_pool_size ${symbolPoolSize} within 2..len('${symbolSet}') ${resolvedFullPool}`,
  });
  const poolLen = symbolPoolSize !== null ? symbolPoolSize : resolvedFullPool;

  // 2. bases & eval_ood_bases
  const basesRaw = String(values.bases ?? "");
  const parsedBases = parseDistinctIntCsv(basesRaw, "bases", 2, "base");
  let trainBases: number[] | null = null;
  let maxTrainBase: number | null = null;

  if (!parsedBases.ok) {
    onlyIfFailing.push({ ok: false, text: parsedBases.error });
  } else {
    trainBases = parsedBases.value;
    maxTrainBase = Math.max(...trainBases);
    always.push({
      ok: maxTrainBase <= poolLen,
      text: `max(bases) ${maxTrainBase} <= ${poolLen} (symbol pool)`,
    });
  }

  const evalOodBasesRaw = normalizeOptionalStr(values.eval_ood_bases);
  let oodBases: number[] = [];
  if (evalOodBasesRaw !== null) {
    const parsedOod = parseDistinctIntCsv(evalOodBasesRaw, "eval_ood_bases", 2, "base");
    if (!parsedOod.ok) {
      onlyIfFailing.push({ ok: false, text: parsedOod.error });
    } else {
      const trainSet = new Set(trainBases ?? []);
      oodBases = parsedOod.value.filter((b) => !trainSet.has(b));
      for (const b of oodBases) {
        if (b > poolLen) {
          onlyIfFailing.push({
            ok: false,
            text: `eval_ood_bases entry ${b} exceeds symbol_pool size (${poolLen})`,
          });
        }
      }
    }
  }

  // 3. Probabilities & prior/canonical constraints
  const pPrior = Number(values.p_prior);
  const pChain = Number(values.p_chain);
  const evalPChain = Number(values.eval_p_chain);
  const evalPermutedCanonical = Boolean(values.eval_permuted_canonical ?? true);

  if (!Number.isFinite(pPrior) || pPrior < 0 || pPrior > 1) {
    onlyIfFailing.push({ ok: false, text: `p_prior must be in 0.0..1.0, got ${pPrior}` });
  }
  if (!Number.isFinite(pChain) || pChain < 0 || pChain > 1) {
    onlyIfFailing.push({ ok: false, text: `p_chain must be in 0.0..1.0, got ${pChain}` });
  }
  if (!Number.isFinite(evalPChain) || evalPChain < 0 || evalPChain > 1) {
    onlyIfFailing.push({ ok: false, text: `eval_p_chain must be in 0.0..1.0, got ${evalPChain}` });
  }
  if (fieldNames.has("p_terminal")) {
    const pTerminal = Number(values.p_terminal);
    if (!Number.isFinite(pTerminal) || pTerminal < 0 || pTerminal > 1) {
      onlyIfFailing.push({ ok: false, text: `p_terminal must be in 0.0..1.0, got ${pTerminal}` });
    }
  }

  if (maxTrainBase !== null) {
    if (pPrior > 0 && maxTrainBase > HEX_SYMBOL_SET_LENGTH) {
      onlyIfFailing.push({
        ok: false,
        text: `p_prior > 0 requires bases <= ${HEX_SYMBOL_SET_LENGTH} (SymbolSet.HEX), got ${maxTrainBase}`,
      });
    }
    if (evalPermutedCanonical && maxTrainBase > HEX_SYMBOL_SET_LENGTH) {
      onlyIfFailing.push({
        ok: false,
        text: `eval_permuted_canonical=True requires bases <= ${HEX_SYMBOL_SET_LENGTH} (SymbolSet.HEX), got ${maxTrainBase}`,
      });
    }
  }
  if (pPrior === 1 && oodBases.length === 0 && (symbolSet !== "all" || symbolPoolSize !== null)) {
    onlyIfFailing.push({
      ok: false,
      text: "symbol_set and symbol_pool_size are unused when p_prior == 1.0 and no OOD bases are enabled; leave symbol_set='all' and symbol_pool_size=None",
    });
  }

  // 4. Lengths, interior gap, extrapolation, carry chain
  const minLength = Number(values.min_length);
  const maxLength = Number(values.max_length);
  if (!(minLength >= 1)) {
    onlyIfFailing.push({ ok: false, text: `min_length must be >= 1, got ${minLength}` });
  }
  always.push({
    ok: minLength >= 1 && maxLength >= minLength,
    text: `length range ${minLength}..${maxLength} (min_length <= max_length)`,
  });

  const excludeMin = (values.exclude_min_length ?? null) as number | null;
  const excludeMax = (values.exclude_max_length ?? null) as number | null;
  let hasValidExcludeRange = false;
  if ((excludeMin === null) !== (excludeMax === null)) {
    onlyIfFailing.push({
      ok: false,
      text: `exclude_min_length and exclude_max_length must either both be set or both be None, got (${String(excludeMin)}, ${String(excludeMax)})`,
    });
  } else if (excludeMin !== null && excludeMax !== null) {
    if (excludeMin > excludeMax) {
      onlyIfFailing.push({
        ok: false,
        text: `exclude_min_length (${excludeMin}) must be <= exclude_max_length (${excludeMax})`,
      });
    } else if (!(minLength < excludeMin && excludeMax < maxLength)) {
      onlyIfFailing.push({
        ok: false,
        text: `exclude_length_range (${excludeMin}, ${excludeMax}) must be a strict interior sub-range of min_length..max_length (${minLength}..${maxLength})`,
      });
    } else {
      hasValidExcludeRange = true;
    }
  }

  const evalExtrapMaxLength = (values.eval_extrap_max_length ?? null) as number | null;
  if (evalExtrapMaxLength !== null && evalExtrapMaxLength <= maxLength) {
    onlyIfFailing.push({
      ok: false,
      text: `eval_extrap_max_length (${evalExtrapMaxLength}) must be > max_length (${maxLength}), or None to disable`,
    });
  }

  const evalCarryChain = Boolean(values.eval_carry_chain ?? false);
  if (evalCarryChain) {
    if (maxLength < 4) {
      onlyIfFailing.push({
        ok: false,
        text: `eval_carry_chain=True requires max_length >= 4, got ${maxLength}`,
      });
    } else if (excludeMin !== null && excludeMax !== null && excludeMin <= excludeMax) {
      const ccMin = Math.max(minLength, 4);
      if (!hasValidLengthOutsideGap(ccMin, maxLength, excludeMin, excludeMax)) {
        onlyIfFailing.push({
          ok: false,
          text: `eval_carry_chain=True leaves no valid operand lengths in [${ccMin}, ${maxLength}] outside [${excludeMin}, ${excludeMax}]`,
        });
      }
    }
  }

  // 5. Zero-preamble (`include_alphabet = false`) constraints on addressed variants
  if (fieldNames.has("include_alphabet") && values.include_alphabet === false && trainBases !== null && maxTrainBase !== null) {
    if (maxLength < maxTrainBase) {
      onlyIfFailing.push({
        ok: false,
        text: `include_alphabet=False requires max_length (${maxLength}) >= max(bases) (${maxTrainBase}) so every alphabet symbol appears in operand addresses`,
      });
    }
    if (excludeMin !== null && excludeMax !== null && (hasValidExcludeRange || excludeMin <= excludeMax)) {
      for (const b of trainBases) {
        const effMin = Math.max(minLength, b);
        if (!hasValidLengthOutsideGap(effMin, maxLength, excludeMin, excludeMax)) {
          onlyIfFailing.push({
            ok: false,
            text: `include_alphabet=False leaves no valid training lengths for base ${b} in [${effMin}, ${maxLength}] outside [${excludeMin}, ${excludeMax}]`,
          });
        }
        if (evalCarryChain) {
          const ccEffMin = Math.max(minLength, 4, b);
          if (!hasValidLengthOutsideGap(ccEffMin, maxLength, excludeMin, excludeMax)) {
            onlyIfFailing.push({
              ok: false,
              text: `include_alphabet=False with eval_carry_chain=True leaves no valid operand lengths for base ${b} in [${ccEffMin}, ${maxLength}] outside [${excludeMin}, ${excludeMax}]`,
            });
          }
        }
      }
      if (excludeMax < maxTrainBase) {
        onlyIfFailing.push({
          ok: false,
          text: `include_alphabet=False requires exclude_max_length (${excludeMax}) >= max(bases) (${maxTrainBase}) so interp_len can sample L >= B within [${excludeMin}, ${excludeMax}]`,
        });
      }
    }
    for (const b of oodBases) {
      if (maxLength < b) {
        onlyIfFailing.push({
          ok: false,
          text: `include_alphabet=False requires max_length (${maxLength}) >= eval_ood_bases entry (${b}) so OOD splits can sample L >= B`,
        });
      }
    }
  }

  // 5b. Operand permutation & random multi-width address offsets (`addressed_ar`)
  if (fieldNames.has("permute_operands") && values.permute_operands === true && values.include_alphabet === false) {
    onlyIfFailing.push({
      ok: false,
      text: "permute_operands=True requires include_alphabet=True (zero-preamble mode relies on addr(0)..addr(B-1) appearing in ascending order)",
    });
  }
  if (fieldNames.has("max_address_width") && values.max_address_width !== null && values.max_address_width !== undefined) {
    const maxAddrWidth = Number(values.max_address_width);
    if (!Number.isInteger(maxAddrWidth) || maxAddrWidth < 2) {
      onlyIfFailing.push({
        ok: false,
        text: `max_address_width must be an int >= 2 or None, got ${String(values.max_address_width)}`,
      });
    } else {
      if (values.include_alphabet === false) {
        onlyIfFailing.push({
          ok: false,
          text: "max_address_width requires include_alphabet=True (zero-preamble mode relies on addr(0)..addr(B-1) appearing at the start)",
        });
      }
      if (trainBases !== null && trainBases.length > 0) {
        const allBases = [...trainBases, ...oodBases];
        const minBase = Math.min(...allBases);
        const maxAddressedLen = evalExtrapMaxLength !== null ? evalExtrapMaxLength : maxLength;
        const boundName = evalExtrapMaxLength !== null ? "eval_extrap_max_length" : "max_length";
        if (minBase ** maxAddrWidth <= maxAddressedLen) {
          onlyIfFailing.push({
            ok: false,
            text: `max_address_width=${maxAddrWidth} is too small for base=${minBase} and ${boundName}=${maxAddressedLen} (need ${minBase}**max_address_width > ${maxAddressedLen})`,
          });
        }
      }
    }
  }

  // 6. Model, d_position / d_model, training & eval bounds
  const dModel = checkEmbeddingAndDModel(fieldNames, values, always, onlyIfFailing);
  checkCommonTrainingAndModelBounds(values, always, onlyIfFailing);

  return { checks: [...onlyIfFailing, ...always], summary: `d_model=${dModel} · pool=${poolLen}` };
}

export function validateConfig(
  expName: string,
  fields: FieldSchema[],
  values: Record<string, unknown>,
  drafts: Record<string, string> = {},
): ValidationResult {
  const failures = fieldChecks(fields, values, drafts);
  // Cross-field rules need every field to hold a real value first.
  if (failures.length > 0) return { valid: false, checks: failures };
  if (expName === "successor") {
    const { checks, summary } = successorChecks(fields, values);
    return { valid: checks.every((c) => c.ok), checks, summary };
  }
  if (expName === "addition") {
    const { checks, summary } = additionChecks(fields, values);
    return { valid: checks.every((c) => c.ok), checks, summary };
  }
  return { valid: true, checks: [] };
}

// ---------------------------------------------------------------------------
// Command line & config comparison / variant switching
// ---------------------------------------------------------------------------

/** POSIX-shell-safe single-quoting when `value` is empty or contains whitespace / metacharacters. */
export function shellQuote(value: string): string {
  if (value.length === 0) return "''";
  if (SHELL_SAFE_RE.test(value)) return value;
  return `'${value.replaceAll("'", "'\\''")}'`;
}

export function formatCliFlag(field: FieldSchema, value: unknown): string {
  const flag = `--${field.name.replaceAll("_", "-")}`;
  if (value === null || value === undefined) {
    return `${flag} none`;
  }
  if (field.type === "bool" && !field.is_optional) {
    return value ? flag : `--no-${field.name.replaceAll("_", "-")}`;
  }
  return `${flag} ${shellQuote(String(value))}`;
}

export function buildCliCommand(
  experiment: string,
  variant: VariantSchema,
  values: Record<string, unknown>,
  includeDefaults = false,
): { flags: string[]; shownCommand: string; cliCommand: string } {
  const flags = variant.fields
    .filter((f) => includeDefaults || values[f.name] !== f.default)
    .map((f) => formatCliFlag(f, values[f.name]));
  const commandHead = `./yessir.sh run ${experiment} ${variant.name}`;
  return {
    flags,
    shownCommand: [commandHead, ...flags].join(" \\\n  "),
    cliCommand: [commandHead, ...flags].join(" "),
  };
}

export function configsEqual(
  fields: FieldSchema[],
  defaults: Record<string, unknown>,
  a: Record<string, unknown>,
  b: Record<string, unknown>,
): boolean {
  const known = new Set(fields.map((f) => f.name));
  for (const k of Object.keys(a)) {
    if (!known.has(k) && (!(k in b) || a[k] !== b[k])) return false;
  }
  for (const k of Object.keys(b)) {
    if (!known.has(k) && (!(k in a) || a[k] !== b[k])) return false;
  }
  return fields.every((f) => {
    const valA = f.name in a ? a[f.name] : defaults[f.name];
    const valB = f.name in b ? b[f.name] : defaults[f.name];
    return valA === valB;
  });
}

/** Variant defaults overlaid with a past run's values for the fields this variant has. */
export function valuesFromRun(
  variant: VariantSchema,
  run: ExistingRunConfig,
): Record<string, unknown> {
  const next: Record<string, unknown> = { ...variant.default_config };
  for (const f of variant.fields) {
    if (f.name in run.config) next[f.name] = run.config[f.name];
  }
  return next;
}

/**
 * Switch from `fromVariant` to `toVariant`, preserving only fields the user
 * actually changed from `fromVariant`'s defaults so untouched defaults never
 * clobber `toVariant`'s own defaults (e.g. `d_scratch` or `embedding_mode`).
 */
export function switchVariantValues(
  fromVariant: VariantSchema,
  toVariant: VariantSchema,
  currentValues: Record<string, unknown>,
): Record<string, unknown> {
  const fromFieldNames = new Set(fromVariant.fields.map((f) => f.name));
  const next: Record<string, unknown> = { ...toVariant.default_config };
  for (const f of toVariant.fields) {
    if (
      fromFieldNames.has(f.name) &&
      f.name in currentValues &&
      currentValues[f.name] !== fromVariant.default_config[f.name]
    ) {
      next[f.name] = currentValues[f.name];
    }
  }
  return next;
}
