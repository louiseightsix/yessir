---
name: study-code-review
description: >-
  Run a fresh, unanchored per-study code-correctness and experimental-validity
  audit across `studies/<experiment>/*.json` using `.agents/reviewer-code.md`,
  launching one read-only subagent per study, empirically verifying claims, and
  writing a date-stamped synthesised report to `.agents/plans/`. Use when asked
  to review or audit studies, experiment implementations, or specs for validity
  before or after running experiments.
---

# Per-Study Code & Experimental-Validity Review (`reviewer-code`)

Orchestrates a from-scratch adversarial audit across `studies/<experiment>/<slug>.json` using the skeptical ML researcher persona in [reviewer-code.md](../../reviewer-code.md): **does the code do what the spec and the study claim it does, and could any bug, metric flaw, split leak, or confounder invalidate the results?**

## 1. Resolve Scope, Mode, and Baseline Health (Once in Coordinator)

1. **Determine target studies:**
   - Default: every `studies/<experiment>/<slug>.json` across live experiments (`experiments/*`).
   - Scoped: a single `<experiment>` or an explicit list of study slugs if requested by the user.
2. **Check git state and select audit mode:**
   - Run `git status -sb` and `git rev-parse --short HEAD` in one command.
   - Read the target `studies/<experiment>/<slug>.json` files:
     - **Pre-flight mode (`"runs": []`, or when explicitly auditing current `HEAD`):** Audit live `HEAD` before compute is spent. Check both code correctness and whether the study's `question` and `notes` (mathematical floors, chance baselines, sample sizes, split definitions, confounders, and `web/` rendering) hold up.
     - **Post-run mode (`"runs"` populated, unless `HEAD` was requested):** Follow [reviewer-code.md](../../reviewer-code.md) strictly—inspect code at each cited run's `git_commit_sha` from `results/<experiment>/<run>/config.json` via `git show <sha>:path/to/file` (never `git checkout` in the main working tree) and flag `git_dirty: true`.
3. **Run the test and static-analysis baseline once up front** (so 20 subagents do not duplicate test runs):
   ```bash
   ./yessir.sh test && ./yessir.sh check
   ```
   *(Container fallback: if `.venv-linux/bin/pytest` has a stale host shebang, run `./yessir.sh uv run python -m pytest -m "not convergence" -q && ./yessir.sh check` and note the shebang issue honestly in the report.)*
4. **Build coordinator ground-truth context:** Read [reviewer-code.md](../../reviewer-code.md), [AGENTS.md](../../../AGENTS.md), shared specs/code (`yessir/spec/`, `yessir/`), and the target experiments' specs, implementations, tests, and relevant `web/src/` files in parallel batches.

## 2. Enforce Anti-Anchoring (Fresh Eyes Every Pass)

- **Never read prior review outputs** (`.agents/review-*.md`, `.agents/plans/*review*.md`) or `.prototypes/` before or during the audit—neither in the coordinator nor in any subagent.
- Every finding must be derived directly from the specs, study JSONs, tests, `web/`, and code under review. Compare against an earlier `.agents/plans/` report only if the user explicitly asks after the fresh review is complete.

## 3. Fan Out One Read-Only Subagent Per Study

1. **Define a read-only subagent** via `define_subagent` (`Name: "study-code-reviewer"`, `EnableWriteTools: false`, `EnableSubagentTools: false`, `EnableMCPTools: false`) whose system prompt embeds [reviewer-code.md](../../reviewer-code.md) plus four study-specific mandates:
   - **End-to-end lever trace:** Trace every config field, CLI flag, dataset constructor, `EvalSplit`, checkpoint/artefact writer, and `EvalMetrics` key needed by the study. Flag unwired evaluation functions, discarded model weights when post-hoc probing is required, silent no-op flags, and mismatched helper vs config defaults.
   - **Mathematical & statistical fact-check of study notes:** Independently derive and check every claim in the study's `question` and `notes`—expressivity/depth/head capacity floors, train/eval overlap probabilities (`B^L`), permutation/derangement chance baselines, carry/corruption conditional shortcuts, per-slice evaluation sample sizes (`num_eval_problems` divided across pooled OOD slices or rare wrap-around events), hidden zero-input coordinates in `SubspaceEmbedding`, cosine LR horizon / `eval_every` coupling to `max_steps`, and wall-clock `elapsed_sec` contamination by periodic rollouts.
   - **Web UI fidelity:** Check `web/src/components/ConfigBuilder.tsx`, `web/src/lib/studies.ts`, `web/src/lib/splits.ts`, `web/src/components/charts.tsx`, and study/run Astro pages for config validation bugs, default clobbering on variant switches, sweep-axis detection/sorting bugs, OOD slice folding, series truncation, and final-step vs peak-step reporting.
   - **Full test inventory check:** Inspect *all* files in `yessir/tests/` and `experiments/<experiment>/tests/` before claiming any path is untested, and prohibit reading `.agents/review-*.md`, `.agents/plans/`, or `.prototypes/`.
2. **Launch all per-study subagents in parallel** (`invoke_subagent` with `Model: "inherit"`, `Workspace: "inherit"`), assigning each subagent **one** `studies/<experiment>/<slug>.json` file and requiring a structured report:
   - Verdict (`READY`, `READY WITH CAVEATS`, or `BLOCKED`)
   - Concrete bugs, metric flaws, confounders, or spec/note mismatches (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`) with exact `file:line` and concrete triggering input/config
   - Test coverage gaps for that study's surface
   - Invariants verified clean
3. **Handle stragglers cleanly:** Wait for reactive wakeup as subagents complete. If one subagent stalls (`state: "running"` with no transcript progress for >10 minutes after peers finish), inspect its transcript tail, terminate it cleanly via `manage_subagents(Action="kill")`, and complete that study's audit directly in the coordinator so 100% of target studies are covered.

## 4. Coordinator Cross-Check & Empirical Verification (Mandatory Gate)

Subagents can hallucinate missing tests or make unverified algebraic approximations. Before writing a single finding into the report:

1. **Filter false positives against disk:** Check every cited `file:line` and every "untested function" claim against the actual source and test files (e.g. shared test modules such as `test_evaluation_and_generation.py`). Discard any claim that does not hold up.
2. **Verify nontrivial quantitative claims empirically:** Write a scratch verification script in `<appDataDir>/brain/<conversation-id>/scratch/verify_findings.py` and run it via `./yessir.sh uv run python <script>` to compute exact numbers:
   - Exact parameter counts, `d_model` / `d_head` dimensions, and step-0 losses / gradient norms.
   - Exact metric outputs (`EvalMetrics`) on scripted oracle/fallback predictions (e.g. feeding a 100% canonical-arithmetic oracle into `score_predictions` / `_parse_addressed_ar_rollout`).
   - Exact empirical frequencies on sampled streams (`iter_problems`, `corrupt_output_tokens`, RNG seed domain separation, slice emptiness / `null`-metric probabilities).
3. Quote only numbers you verified against the actual files or Python execution.

## 5. Write Date-Stamped Report in `.agents/plans/`

1. **Output path:**
   - Full repo audit: `.agents/plans/YYYY-MM-DD-study-code-review-<short-sha>.md`
   - Scoped audit: `.agents/plans/YYYY-MM-DD-<scope>-study-code-review-<short-sha>.md`
   *(Use current local `YYYY-MM-DD` and `git rev-parse --short HEAD`.)*
2. **Required structure:**
   - **1. Executive Summary & Per-Study Readiness Matrix:** Audited commit, baseline test/check results, top cross-cutting blockers/risks, and a table of every audited study (`BLOCKED` / `READY WITH CAVEATS` / `READY` + primary reason).
   - **2. Critical & High-Severity Findings:** Deduplicated across studies; each with severity, affected studies, exact `file:line`, concrete triggering input/config, empirically verified numbers, and recommended fix or experimental control.
   - **3. Medium & Low Code, Spec, Study-Note, and Web UI Findings.**
   - **4. Per-Study Pre-Run Checklists & Note Refinements:** Concise actionable checklist for each audited study.
   - **5. Genuine Test Coverage Gaps:** Filtered strictly against existing `yessir/tests/` and `experiments/*/tests/`.
   - **6. Verified Clean:** Explicit list of invariants traced end-to-end and confirmed sound.
3. **House-style & repo-hygiene validation (run in one shell check after writing):**
   - **British English** throughout (*generalisation*, *behaviour*, *normalisation*, *optimiser*, *artefacts*, *memorised*).
   - **Plain text and code formatting only — never LaTeX maths** (`$...$`, `\mathcal`, `\mathbb`, `\approx`, etc.). Assert `'$' not in text` and no LaTeX commands appear in the written file.
   - **Never commit** and **do not edit code** in `experiments/`, `yessir/`, `studies/`, or `web/` during the review skill. Verify `git status -sb` shows only the new `.agents/plans/` report (plus any pre-existing uncommitted files), summarise the headline findings with clickable `file://` links, and stop for user review.
