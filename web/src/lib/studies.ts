// Derived values for studies, shared by the Studies list and Study detail pages.
import type { EvalPoint, ExperimentData, RunData, StudyData } from "./data";

export interface StudyEntry {
  runName: string;
  label: string | null;
  note: string | null;
  /** null when the study cites a run that isn't in results/. */
  run: RunData | null;
}

/** The study's runs in the order the study file lists them. */
export function resolveStudyRuns(exp: ExperimentData, study: StudyData): StudyEntry[] {
  return study.runs.map((r) => ({
    runName: r.run_name,
    label: r.label,
    note: r.note,
    run: exp.runsByName.get(r.run_name) ?? null,
  }));
}

/** "Valid" for bests and charts: evaluated and not flawed. */
export function isValid(run: RunData | null): run is RunData {
  return run !== null && run.status === "evaluated";
}

// Seeds often differ between runs of a sweep, so ignore them whenever another setting varies.
const IGNORED_FOR_SWEEP = new Set(["seed", "eval_seed"]);

/**
 * The one setting whose value differs across the study's runs, or null if none
 * or several do. Seeds are ignored when another hyperparameter varies; if no
 * non-seed setting varies and `"seed"` does, returns `"seed"`. Used for
 * "sweeps <param>" and the sweep chart's x axis.
 */
export function sweptSetting(runs: ReadonlyArray<Pick<RunData, "config">>): string | null {
  if (runs.length < 2) return null;
  const keys = new Set(runs.flatMap((r) => Object.keys(r.config)));
  const varying = [...keys].filter((k) => {
    if (IGNORED_FOR_SWEEP.has(k)) return false;
    const values = new Set(runs.map((r) => JSON.stringify(r.config[k])));
    return values.size > 1;
  });
  if (varying.length === 1) return varying[0];
  if (varying.length > 1) return null;
  const seeds = new Set(runs.map((r) => JSON.stringify(r.config.seed)));
  return seeds.size > 1 ? "seed" : null;
}

type SweepValueKind =
  | { rank: 0; num: number }
  | { rank: 1; text: string }
  | { rank: 2 };

function classifySweepValue(value: unknown): SweepValueKind {
  if (value === null || value === undefined || value === "null") {
    return { rank: 2 };
  }
  if (typeof value === "number" && Number.isFinite(value)) {
    return { rank: 0, num: value };
  }
  if (typeof value === "string") {
    const trimmed = value.trim();
    if (trimmed !== "") {
      const parsed = Number(trimmed);
      if (Number.isFinite(parsed)) return { rank: 0, num: parsed };
    }
    return { rank: 1, text: value };
  }
  return { rank: 1, text: String(value) };
}

/**
 * Ordering comparator for sweep x-axis values: finite numbers (including
 * numeric strings) sort ascending numerically, non-numeric non-null labels
 * sort lexicographically after numbers, and `null` / `"null"` sentinels sort
 * cleanly at the end.
 */
export function compareSweepValues(a: unknown, b: unknown): number {
  const ca = classifySweepValue(a);
  const cb = classifySweepValue(b);
  if (ca.rank !== cb.rank) return ca.rank - cb.rank;
  if (ca.rank === 0 && cb.rank === 0) return ca.num - cb.num;
  if (ca.rank === 1 && cb.rank === 1) return ca.text.localeCompare(cb.text);
  return 0;
}

/**
 * Return a sorted copy of sweep points ordered by `raw` (when provided) or `x`,
 * keeping numeric values in numerical order with `null` sentinels at the end.
 */
export function sortSweepPoints<T extends { x: string; raw?: unknown }>(points: readonly T[]): T[] {
  return [...points].sort((a, b) =>
    compareSweepValues(a.raw !== undefined ? a.raw : a.x, b.raw !== undefined ? b.raw : b.x),
  );
}

export interface PeakMetric {
  value: number;
  step: number;
}

function evalPointMetric(point: EvalPoint, metricKey: string): number | null {
  if (metricKey !== "step" && metricKey !== "elapsed_sec" && metricKey !== "splits") {
    const topLevel = (point as unknown as Record<string, unknown>)[metricKey];
    if (typeof topLevel === "number" && Number.isFinite(topLevel)) return topLevel;
  }
  const splits = point.splits;
  if (!splits || typeof splits !== "object") return null;

  const idValue = splits.id?.[metricKey];
  if (typeof idValue === "number" && Number.isFinite(idValue)) return idValue;

  for (const [splitName, metrics] of Object.entries(splits)) {
    if (!metrics || !metricKey.startsWith(`${splitName}_`)) continue;
    const subKey = metricKey.slice(splitName.length + 1);
    const val = metrics[subKey];
    if (typeof val === "number" && Number.isFinite(val)) return val;
  }
  return null;
}

/**
 * Highest observed value of `metricKey` across a run's `eval.jsonl` checkpoints,
 * paired with the earliest step at which that peak was reached. Returns null
 * when no checkpoint records a finite value for `metricKey`.
 */
export function peakMetric(
  run: Pick<RunData, "evalPoints"> | null | undefined,
  metricKey: string | null | undefined,
): PeakMetric | null {
  if (!run || !metricKey || run.evalPoints.length === 0) return null;
  let best: PeakMetric | null = null;
  for (const point of run.evalPoints) {
    const value = evalPointMetric(point, metricKey);
    if (value === null) continue;
    if (best === null || value > best.value || (value === best.value && point.step < best.step)) {
      best = { value, step: point.step };
    }
  }
  return best;
}

/** Newest run date (from the run name) or, with no runs, the file's modification date. */
export function studyUpdated(entries: StudyEntry[], study: StudyData): string {
  const dates = entries.map((e) => e.runName.slice(0, 10)).filter((d) => /^\d{4}-\d{2}-\d{2}$/.test(d));
  return dates.length > 0 ? dates.sort().at(-1)! : study.fileModified;
}
