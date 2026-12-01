// Eval split names from `eval.jsonl` / `eval_splits.json`. No node imports, so
// client-side components can use it.

type SliceKind = "base" | "b" | "n";

interface ParsedSlice {
  parent: string;
  kind: SliceKind;
  value: number;
}

const SLICE_RE = /^(.+)_(base|b|n)(\d+)$/;
const KIND_ORDER: Record<SliceKind, number> = { base: 0, b: 1, n: 2 };

function parseSlice(name: string): ParsedSlice | null {
  const match = SLICE_RE.exec(name);
  if (!match) return null;
  return {
    parent: match[1],
    kind: match[2] as SliceKind,
    value: Number(match[3]),
  };
}

/**
 * Split names in the order given, without the diagnostic slices written for
 * multi-value splits: per-base (`id_base2` under `id` in `addition`), per-size
 * (`ood_alphabet_size_b4` under `ood_alphabet_size` in `successor`), and
 * per-offset (`ood_offset_n3` under `ood_offset` in `successor`). A name only
 * counts as a slice when its parent is also present, so `ood_base3` (no `ood`
 * split) stays a split of its own.
 */
export function topLevelSplits(names: string[]): string[] {
  const all = new Set(names);
  return names.filter((name) => {
    const parsed = parseSlice(name);
    return !(parsed && all.has(parsed.parent));
  });
}

/**
 * Diagnostic slices in `names` that belong to `parent`, sorted numerically by
 * their trailing integer (`b4, b8, b16, b128`; `n1, n2, n10`; `base2, base10`).
 * Returns `[]` if `parent` itself is absent from `names`.
 */
export function slicesOf(parent: string, names: string[]): string[] {
  if (!names.includes(parent)) return [];
  const matches: Array<{ name: string; parsed: ParsedSlice }> = [];
  for (const name of names) {
    const parsed = parseSlice(name);
    if (parsed && parsed.parent === parent) {
      matches.push({ name, parsed });
    }
  }
  matches.sort(
    (a, b) => KIND_ORDER[a.parsed.kind] - KIND_ORDER[b.parsed.kind] || a.parsed.value - b.parsed.value,
  );
  return matches.map((m) => m.name);
}

/**
 * Human-readable noun for a list of folded slices, based on their suffix
 * (`_base{b}` → base/bases, `_b{B}` → size/sizes, `_n{n}` → offset/offsets,
 * otherwise slice/slices).
 */
export function sliceNoun(slices: string[]): string {
  const singular = slices.length === 1;
  const kinds = new Set(slices.map((s) => parseSlice(s)?.kind));
  if (kinds.size === 1) {
    const [kind] = kinds;
    if (kind === "base") return singular ? "base" : "bases";
    if (kind === "b") return singular ? "size" : "sizes";
    if (kind === "n") return singular ? "offset" : "offsets";
  }
  return singular ? "slice" : "slices";
}
