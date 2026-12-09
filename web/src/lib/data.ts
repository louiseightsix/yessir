// Reads `results/`, `studies/` and the experiment schemas from disk.
// Runs at build time only (and on each request under `astro dev`).
import { execFileSync } from "node:child_process";
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { resolve } from "node:path";
import type { ExperimentSchema, VariantSchema } from "../components/ConfigBuilder";
import type { CircuitData } from "./circuit";

// Astro runs with web/ as the working directory; the repo root is one up.
export const repoRoot = resolve(process.cwd(), "..");
const resultsDir = resolve(repoRoot, "results");
const studiesDir = resolve(repoRoot, "studies");

// Plain python3, not `uv run`: the export needs only the standard library,
// so the build doesn't have to install torch. YESSIR_PYTHON overrides it.
const python = process.env.YESSIR_PYTHON ?? "python3";

// ---------------------------------------------------------------------------
// Raw file shapes
// ---------------------------------------------------------------------------

export interface ConfigFile {
  experiment?: string;
  variant?: string;
  device?: string;
  /** When the run started, as UTC ISO 8601 (written by `write_config_json` in `yessir/artefacts.py`). */
  started_at?: string;
  git_commit_sha?: string;
  git_short_sha?: string;
  git_commit_date?: string;
  git_dirty?: boolean;
  config?: Record<string, unknown>;
}

export interface TrainPoint {
  step: number;
  elapsed_sec: number;
  loss: number;
}

/**
 * One checkpoint in `eval.jsonl`. `splits` maps a split name (`id`, `ood_base3`,
 * `ood_alphabet_size`, `ood_offset`, ..., plus diagnostic slices such as
 * `id_base2` in `addition`, or `ood_alphabet_size_b4` and `ood_offset_n3` in
 * `successor`) to its metrics; a metric is `null` where it is undefined (e.g.
 * `address_accuracy` outside `addressed_ar`, or `wrap_around_accuracy` when no
 * wrap steps occur). The top level also repeats the headline pairs from `eval.json`.
 */
export interface EvalPoint {
  step: number;
  elapsed_sec: number;
  splits: Record<string, Record<string, number | null>>;
}

// Keep in sync with `Study` / `StudyRun` in `yessir/artefacts.py`.
interface StudyRunEntry {
  run_name: string;
  label?: string | null;
  note?: string | null;
}

interface StudyFile {
  title?: string;
  status?: string;
  kind?: string | null;
  question?: string | null;
  headline_metric?: string | null;
  notes?: string[] | null;
  runs?: StudyRunEntry[];
  conclusion?: string | null;
}

// ---------------------------------------------------------------------------
// Loaded and derived shapes
// ---------------------------------------------------------------------------

/** Flawed wins over everything; otherwise a run without `eval.json` is still in progress. */
export type RunStatus = "evaluated" | "in_progress" | "flawed";

/** One setting whose value differs from the run's variant default. */
export interface ChangedSetting {
  name: string;
  value: unknown;
  default: unknown;
}

export interface RunData {
  name: string;
  meta: ConfigFile | null;
  evalMetrics: Record<string, number> | null;
  trainPoints: TrainPoint[];
  /** Periodic checkpoints from `eval.jsonl`, oldest first (empty for runs that predate it). */
  evalPoints: EvalPoint[];
  /**
   * Final-step metrics per split (and any diagnostic `_base{b}`, `_b{B}`, or
   * `_n{n}` slices) from `eval_splits.json` (written at `max_steps`), or null
   * when the file is absent.
   */
  evalSplits: Record<string, Record<string, number | null>> | null;
  readmeBody: string | null;
  flawedReason: string | null;
  /** Reason from an `OUTDATED:` first line: sound under an earlier spec, not the current one. */
  outdatedReason: string | null;
  // Derived:
  status: RunStatus;
  variant: string | null;
  config: Record<string, unknown>;
  changed: ChangedSetting[];
  /** `config.max_steps` (or legacy `config.steps`), if the run recorded it. */
  totalSteps: number | null;
  /** When the run started (ms since epoch), to order runs from the same day: see `runStartMs`. */
  startedAtMs: number;
  /** True when `results/<experiment>/<run>/circuit.json` exists (checked without parsing it). */
  hasCircuit: boolean;
}

export interface StudyData {
  slug: string;
  title: string;
  status: string;
  kind: string | null;
  question: string | null;
  headlineMetric: string | null;
  notes: string[];
  runs: Array<{ run_name: string; label: string | null; note: string | null }>;
  conclusion: string | null;
  /** The study file's modification date (YYYY-MM-DD), for studies with no runs yet. */
  fileModified: string;
}

export interface StudyRef {
  slug: string;
  title: string;
  label: string | null;
}

export interface ExperimentData {
  name: string;
  schema: ExperimentSchema | null;
  /** Newest first: see `compareNewestFirst`. */
  runs: RunData[];
  studies: StudyData[];
  runsByName: Map<string, RunData>;
  /** Reverse index: run name → the studies that cite it. */
  studiesByRun: Map<string, StudyRef[]>;
  /** The metric that drives run bars and sweep charts: the first key in `eval.json`. */
  headlineMetric: string | null;
  /** Union of eval metric names across runs, in first-seen order. */
  metricNames: string[];
}

// ---------------------------------------------------------------------------
// File readers (unchanged from the old single-page browser)
// ---------------------------------------------------------------------------

function readJsonIfExists<T>(path: string): T | null {
  if (!existsSync(path)) return null;
  try {
    return JSON.parse(readFileSync(path, "utf8")) as T;
  } catch {
    return null;
  }
}

/** One JSON object per line; missing file → `[]`. */
function readJsonl<T>(path: string): T[] {
  if (!existsSync(path)) return [];
  const rows: T[] = [];
  for (const line of readFileSync(path, "utf8").split("\n")) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    try {
      rows.push(JSON.parse(trimmed) as T);
    } catch {
      // Ignore a trailing half-written line while a run is in progress.
    }
  }
  return rows;
}

export function readTrainJsonl(path: string): TrainPoint[] {
  return readJsonl<TrainPoint>(path);
}

/** Checkpoints without a `splits` object (malformed or foreign rows) are skipped. */
export function readEvalJsonl(path: string): EvalPoint[] {
  return readJsonl<EvalPoint>(path).filter(
    (p) => typeof p.step === "number" && p.splits !== null && typeof p.splits === "object",
  );
}

function listSubdirs(dir: string): string[] {
  if (!existsSync(dir)) return [];
  return readdirSync(dir, { withFileTypes: true })
    .filter((entry) => entry.isDirectory())
    .map((entry) => entry.name);
}

/** Default config for a run's variant, falling back to the first variant. */
export function variantDefaults(
  schema: ExperimentSchema | null,
  variant: string | null | undefined,
): Record<string, unknown> {
  const variants: VariantSchema[] = schema?.variants ?? [];
  return (
    variants.find((v) => v.name === variant)?.default_config ??
    variants[0]?.default_config ??
    {}
  );
}

export function loadRun(
  runDir: string,
  name: string,
  schema: ExperimentSchema | null,
): RunData {
  const meta = readJsonIfExists<ConfigFile>(resolve(runDir, "config.json"));
  const evalMetrics = readJsonIfExists<Record<string, number>>(resolve(runDir, "eval.json"));
  const trainPoints = readTrainJsonl(resolve(runDir, "train.jsonl"));
  const evalPoints = readEvalJsonl(resolve(runDir, "eval.jsonl"));
  const evalSplits = readJsonIfExists<Record<string, Record<string, number | null>>>(
    resolve(runDir, "eval_splits.json"),
  );
  const readmePath = resolve(runDir, "README.md");
  const rawReadme = existsSync(readmePath) ? readFileSync(readmePath, "utf8").trim() : null;
  const lines = rawReadme ? rawReadme.split("\n") : [];
  const firstLine = lines[0] ?? "";
  const isFlawed = firstLine.startsWith("FLAWED:");
  const flawedReason = isFlawed ? firstLine.slice("FLAWED:".length).trim() : null;
  const isOutdated = firstLine.startsWith("OUTDATED:");
  const outdatedReason = isOutdated ? firstLine.slice("OUTDATED:".length).trim() : null;
  const remaining = (isFlawed || isOutdated ? lines.slice(1) : lines).join("\n").trim();
  const readmeBody = remaining.length > 0 ? remaining : null;

  const variant = meta?.variant ?? null;
  const config = meta?.config ?? {};
  const defaults = variantDefaults(schema, variant);
  const changed = Object.entries(config)
    .filter(([k, v]) => k in defaults && defaults[k] !== v)
    .map(([k, v]) => ({ name: k, value: v, default: defaults[k] }));
  const status: RunStatus =
    flawedReason !== null ? "flawed" : evalMetrics === null ? "in_progress" : "evaluated";

  return {
    name,
    meta,
    evalMetrics,
    trainPoints,
    evalPoints,
    evalSplits,
    readmeBody,
    flawedReason,
    outdatedReason,
    status,
    variant,
    config,
    changed,
    totalSteps:
      typeof config.max_steps === "number"
        ? config.max_steps
        : typeof config.steps === "number"
          ? config.steps
          : null,
    startedAtMs: runStartMs(meta, resolve(runDir, "config.json")),
    hasCircuit: existsSync(resolve(runDir, "circuit.json")),
  };
}

/** Load `results/<experiment>/<runName>/circuit.json` on demand (null if absent or invalid). */
export function loadRunCircuit(experiment: string, runName: string): CircuitData | null {
  return readJsonIfExists<CircuitData>(resolve(resultsDir, experiment, runName, "circuit.json"));
}

/**
 * The run's start time, from `started_at` in `config.json`. Runs written before
 * that field existed fall back to the file's modification time, which a
 * `git checkout` resets, so their order among same-day runs may be wrong.
 */
function runStartMs(meta: ConfigFile | null, configPath: string): number {
  const parsed = meta?.started_at ? Date.parse(meta.started_at) : Number.NaN;
  return Number.isNaN(parsed) ? fileMtimeMs(configPath) : parsed;
}

/** YYYY-MM-DD in local time, matching the dates in run names. */
function localDate(ms: number): string {
  const d = new Date(ms);
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
}

function fileMtimeMs(path: string): number {
  return existsSync(path) ? statSync(path).mtimeMs : 0;
}

/**
 * Newest first. Run names start with the date (`2026-11-12-…`) but not the time,
 * so runs from the same day are ordered by when their `config.json` was written.
 * (A fresh git checkout resets mtimes, which only affects order within a day.)
 */
function compareNewestFirst(a: RunData, b: RunData): number {
  const byDate = b.name.slice(0, 10).localeCompare(a.name.slice(0, 10));
  if (byDate !== 0) return byDate;
  return b.startedAtMs - a.startedAtMs || b.name.localeCompare(a.name);
}

export function loadStudies(expStudiesDir: string): StudyData[] {
  if (!existsSync(expStudiesDir)) return [];
  return readdirSync(expStudiesDir, { withFileTypes: true })
    .filter((entry) => entry.isFile() && entry.name.endsWith(".json"))
    .sort((a, b) => a.name.localeCompare(b.name))
    .flatMap((entry) => {
      const raw = readJsonIfExists<StudyFile>(resolve(expStudiesDir, entry.name));
      if (!raw || typeof raw.title !== "string") return [];
      const slug = entry.name.slice(0, -".json".length);
      const runs = Array.isArray(raw.runs)
        ? raw.runs
            .filter((r): r is StudyRunEntry => Boolean(r && typeof r.run_name === "string"))
            .map((r) => ({
              run_name: r.run_name,
              label: typeof r.label === "string" ? r.label : null,
              note: typeof r.note === "string" && r.note.trim().length > 0 ? r.note : null,
            }))
        : [];
      const notes = Array.isArray(raw.notes)
        ? raw.notes.filter((n): n is string => typeof n === "string" && n.trim().length > 0)
        : [];
      return [
        {
          slug,
          title: raw.title,
          status: typeof raw.status === "string" ? raw.status : "draft",
          kind: typeof raw.kind === "string" ? raw.kind : null,
          question: typeof raw.question === "string" ? raw.question : null,
          headlineMetric:
            typeof raw.headline_metric === "string" && raw.headline_metric.trim().length > 0
              ? raw.headline_metric
              : null,
          notes,
          runs,
          conclusion: typeof raw.conclusion === "string" ? raw.conclusion : null,
          fileModified: localDate(fileMtimeMs(resolve(expStudiesDir, entry.name))),
        },
      ];
    });
}

// ---------------------------------------------------------------------------
// Whole-repo loaders
// ---------------------------------------------------------------------------

function loadSchemas(): Record<string, ExperimentSchema> {
  return JSON.parse(
    execFileSync(python, ["-m", "experiments.web_export"], { cwd: repoRoot, encoding: "utf8" }),
  );
}

function loadExperiment(name: string, schema: ExperimentSchema | null): ExperimentData {
  const expResultsDir = resolve(resultsDir, name);
  const runs = listSubdirs(expResultsDir)
    .map((runName) => loadRun(resolve(expResultsDir, runName), runName, schema))
    .sort(compareNewestFirst);
  const studies = loadStudies(resolve(studiesDir, name));
  const runsByName = new Map(runs.map((r) => [r.name, r]));
  const studiesByRun = new Map<string, StudyRef[]>();
  for (const study of studies) {
    for (const entry of study.runs) {
      const list = studiesByRun.get(entry.run_name) ?? [];
      list.push({ slug: study.slug, title: study.title, label: entry.label });
      studiesByRun.set(entry.run_name, list);
    }
  }

  const metricNames: string[] = [];
  for (const run of [...runs].reverse()) {
    for (const key of Object.keys(run.evalMetrics ?? {})) {
      if (!metricNames.includes(key)) metricNames.push(key);
    }
  }

  return {
    name,
    schema,
    runs,
    studies,
    runsByName,
    studiesByRun,
    headlineMetric: metricNames[0] ?? null,
    metricNames,
  };
}

export interface SiteData {
  experiments: ExperimentData[];
  schemas: Record<string, ExperimentSchema>;
  headShortSha: string | null;
}

function readSiteData(): SiteData {
  const schemas = loadSchemas();
  const names = Array.from(
    new Set([...Object.keys(schemas), ...listSubdirs(resultsDir), ...listSubdirs(studiesDir)]),
  ).sort((a, b) => a.localeCompare(b));
  const experiments = names.map((name) => loadExperiment(name, schemas[name] ?? null));

  let headShortSha: string | null = null;
  try {
    headShortSha = execFileSync("git", ["rev-parse", "--short", "HEAD"], {
      cwd: repoRoot,
      encoding: "utf8",
    }).trim();
  } catch {
    // Not a git checkout (e.g. a deployed copy): leave the footer without a SHA.
  }

  return { experiments, schemas, headShortSha };
}

// A static build renders one page per run and study, so read the disk once.
// Under `astro dev` re-read on every request: the dev server reloads the page
// when `results/` changes, and a cache would serve the old data.
let cached: SiteData | null = null;

export function getSiteData(): SiteData {
  if (import.meta.env.DEV) return readSiteData();
  cached ??= readSiteData();
  return cached;
}

export function getExperiment(name: string): ExperimentData {
  const exp = getSiteData().experiments.find((e) => e.name === name);
  if (!exp) throw new Error(`unknown experiment: ${name}`);
  return exp;
}
