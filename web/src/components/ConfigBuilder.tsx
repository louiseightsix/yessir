import { useEffect, useState } from "react";
import {
  buildCliCommand,
  configsEqual,
  parseNumericInputValue,
  parseTextInputValue,
  switchVariantValues,
  validateConfig,
  valuesFromRun,
  type ExistingRunConfig,
  type ExperimentSchema,
  type FieldSchema,
  type VariantSchema,
} from "../lib/configBuilder";
import { DiffChips } from "./badges";
import { SegmentedControl } from "./controls";

export type { ExistingRunConfig, ExperimentSchema, FieldSchema, VariantSchema };

interface Props {
  experiment: string;
  schema: ExperimentSchema;
  existingRuns: ExistingRunConfig[];
}

const NONE_SENTINEL = "__NONE__";

export default function ConfigBuilder({ experiment, schema, existingRuns }: Props) {
  const [variantName, setVariantName] = useState<string>(schema.variants[0]?.name ?? "");
  const [values, setValues] = useState<Record<string, unknown>>(() => ({
    ...(schema.variants[0]?.default_config ?? {}),
  }));
  // Holds raw text for any numeric input that is currently empty/mid-edit so
  // backspacing all digits works naturally without snapping back to the old number.
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const [startFrom, setStartFrom] = useState("");
  const [includeDefaults, setIncludeDefaults] = useState(false);
  const [copied, setCopied] = useState(false);

  // `?from=<run_name>` (from a run's "New run from this config") preloads that run.
  // Done after the first render so the server HTML and the browser's first render match.
  useEffect(() => {
    const from = new URLSearchParams(window.location.search).get("from");
    if (from) loadRun(from);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  if (schema.variants.length === 0) {
    return <p>No variants registered for this experiment.</p>;
  }

  const activeVariant = schema.variants.find((v) => v.name === variantName) ?? schema.variants[0];

  function selectVariant(name: string) {
    const target = schema.variants.find((v) => v.name === name) ?? schema.variants[0];
    if (target.name === activeVariant.name) return;
    setVariantName(target.name);
    setValues((current) => switchVariantValues(activeVariant, target, current));
    const targetFields = new Set(target.fields.map((f) => f.name));
    setDrafts((prev) => {
      const next: Record<string, string> = {};
      for (const [k, v] of Object.entries(prev)) {
        if (targetFields.has(k)) next[k] = v;
      }
      return next;
    });
    setStartFrom("");
    setCopied(false);
  }

  function loadRun(runName: string) {
    const run = existingRuns.find((r) => r.name === runName);
    if (!run) return;
    const variant = schema.variants.find((v) => v.name === run.variant) ?? schema.variants[0];
    setVariantName(variant.name);
    setValues(valuesFromRun(variant, run));
    setDrafts({});
    setStartFrom(runName);
    setCopied(false);
  }

  function setFieldValue(fieldName: string, value: unknown) {
    setValues((prev) => ({ ...prev, [fieldName]: value }));
    setDrafts((prev) => {
      const next = { ...prev };
      delete next[fieldName];
      return next;
    });
    setCopied(false);
  }

  function handleNumericInput(field: FieldSchema, raw: string) {
    setCopied(false);
    const result = parseNumericInputValue(field, raw);
    if (result.kind === "draft") {
      setDrafts((prev) => ({ ...prev, [field.name]: result.raw }));
      return;
    }
    setFieldValue(field.name, result.value);
  }

  function resetToDefaults() {
    setValues({ ...activeVariant.default_config });
    setDrafts({});
    setStartFrom("");
    setCopied(false);
  }

  const validation = validateConfig(experiment, activeVariant.fields, values, drafts);

  const isChanged = (f: FieldSchema) => f.name in drafts || values[f.name] !== f.default;
  const changed = activeVariant.fields
    .filter(isChanged)
    .map((f) => ({ name: f.name, value: f.name in drafts ? drafts[f.name] : values[f.name], default: f.default }));

  const { shownCommand, cliCommand } = buildCliCommand(
    experiment,
    activeVariant,
    values,
    includeDefaults,
  );

  const matchingRuns = validation.valid
    ? existingRuns
        .filter(
          (run) =>
            run.variant === activeVariant.name &&
            configsEqual(activeVariant.fields, activeVariant.default_config, values, run.config),
        )
        .map((run) => run.name)
    : [];

  async function copyCommand() {
    try {
      await navigator.clipboard.writeText(cliCommand);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // Clipboard access refused (e.g. not https): leave the label as it was.
    }
  }

  return (
    <div className="builder">
      <div className="panel builder-toolbar">
        <div className="toolbar-item">
          Variant
          <SegmentedControl
            label="Variant"
            options={schema.variants.map((v) => ({ value: v.name, label: v.name }))}
            selected={activeVariant.name}
            onSelect={selectVariant}
          />
        </div>
        <span className="muted variant-description">{activeVariant.description}</span>
        <label className="inline-select">
          Start from
          <select value={startFrom} onChange={(e) => (e.target.value ? loadRun(e.target.value) : resetToDefaults())}>
            <option value="">variant defaults</option>
            {existingRuns.map((r) => (
              <option key={r.name} value={r.name}>
                {r.name}
              </option>
            ))}
          </select>
        </label>
        <button type="button" className="button-secondary small-button" onClick={resetToDefaults}>
          Reset to defaults
        </button>
      </div>

      <div className="builder-columns">
        <div className="panel builder-form">
          <div className="builder-rows">
            {activeVariant.fields.map((field) => {
              const val = values[field.name];
              const hasDraft = field.name in drafts;
              const fieldChanged = isChanged(field);
              const id = `field-${field.name}`;
              return (
                <div key={field.name} className={`field-row${fieldChanged ? " is-changed" : ""}`}>
                  <label htmlFor={id} className="field-name">
                    <span className="field-dot" aria-hidden="true" />
                    {field.name}
                  </label>
                  <div className="field-control">
                    {field.choices !== null ? (
                      <SegmentedControl
                        label={field.name}
                        size="small"
                        options={[
                          ...field.choices.map((c) => ({ value: String(c), label: String(c) })),
                          ...(field.is_optional ? [{ value: NONE_SENTINEL, label: "None" }] : []),
                        ]}
                        selected={val === null ? NONE_SENTINEL : String(val)}
                        onSelect={(raw) => {
                          if (raw === NONE_SENTINEL) setFieldValue(field.name, null);
                          else setFieldValue(field.name, field.choices!.find((c) => String(c) === raw));
                        }}
                      />
                    ) : field.type === "int" || field.type === "float" ? (
                      <input
                        id={id}
                        type="number"
                        step={field.step}
                        placeholder={field.is_optional ? "None" : undefined}
                        value={hasDraft ? drafts[field.name] : typeof val === "number" ? val : ""}
                        onChange={(e) => handleNumericInput(field, e.target.value)}
                      />
                    ) : (
                      <input
                        id={id}
                        type="text"
                        placeholder={field.is_optional ? "None" : undefined}
                        value={val === null ? "" : String(val)}
                        onChange={(e) => setFieldValue(field.name, parseTextInputValue(field, e.target.value))}
                      />
                    )}
                    {fieldChanged && (
                      <button
                        type="button"
                        className="field-reset"
                        aria-label={`Reset ${field.name} to default`}
                        onClick={() => setFieldValue(field.name, field.default)}
                      >
                        ↺ reset
                      </button>
                    )}
                  </div>
                  <span className="field-meta">default {field.default === null ? "None" : String(field.default)}</span>
                  <span className="field-meta">{field.domain}</span>
                </div>
              );
            })}
          </div>
        </div>

        <aside aria-label="Run summary" className="builder-side">
          <section className="panel side-card">
            <h2 className="section-heading">
              {changed.length} {changed.length === 1 ? "change" : "changes"} from {activeVariant.name} defaults
            </h2>
            {changed.length > 0 ? (
              <DiffChips changed={changed} />
            ) : (
              <span className="muted small-text">Nothing changed — this is the variant baseline.</span>
            )}
          </section>

          <section className={`side-card validity ${validation.valid ? "is-valid" : "is-invalid"}`}>
            <div className="validity-head">
              <h2 className="section-heading">{validation.valid ? "Valid" : "Invalid — fix before running"}</h2>
              {validation.summary && <span className="validity-summary">{validation.summary}</span>}
            </div>
            {validation.checks.length > 0 && (
              <ul className="checklist">
                {validation.checks.map((c, i) => (
                  <li key={i}>
                    <span aria-hidden="true" className={c.ok ? "check-pass" : "check-fail"}>
                      {c.ok ? "✓" : "✕"}
                    </span>
                    <span>
                      <span className="visually-hidden">{c.ok ? "Passes: " : "Fails: "}</span>
                      {c.text}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </section>

          {validation.valid &&
            (matchingRuns.length > 0 ? (
              <section role="status" className="side-card duplicate-card">
                <h2 className="section-heading">Already run</h2>
                <p>
                  This exact config matches{" "}
                  {matchingRuns.map((name, i) => (
                    <span key={name}>
                      {i > 0 && ", "}
                      <a href={`/${experiment}/runs/${name}/`}>{name}</a>
                    </span>
                  ))}
                  . Change something, or rerun on purpose with a new seed.
                </p>
              </section>
            ) : (
              <section role="status" className="panel side-card new-config-card">
                <strong>New config</strong> — no existing run matches.
              </section>
            ))}

          <section className="side-card command-card">
            <div className="command-head">
              <h2 className="section-heading">Command</h2>
              <button type="button" onClick={copyCommand} disabled={!validation.valid}>
                {copied ? "Copied" : "Copy"}
              </button>
            </div>
            <pre>{shownCommand}</pre>
            <label className="command-defaults">
              <input
                type="checkbox"
                checked={includeDefaults}
                onChange={(e) => {
                  setIncludeDefaults(e.target.checked);
                  setCopied(false);
                }}
              />
              Include default flags
            </label>
          </section>
        </aside>
      </div>
    </div>
  );
}
