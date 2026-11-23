// Interpretation direction (P12 §6): English → Russian or Russian → English, with what is really built for each.
import { useEffect, useState } from "react";
import { ArrowRight, Check, CircleDashed } from "lucide-react";
import { api } from "../lib/api";
import type { DirectionId, DirectionInfo } from "../lib/types";
import { Badge, cx } from "./ui";

export function useDirections(refresh = 0) {
  const [d, setD] = useState<DirectionInfo[] | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    api<{ directions: DirectionInfo[] }>("/api/languages")
      .then((r) => setD(r.directions))
      .catch((e: Error) => setErr(e.message));
  }, [refresh]);
  return { directions: d, error: err };
}

const NAMES: Record<string, string> = { en: "English", ru: "Русский" };

export function DirectionPicker({
  value,
  onChange,
  live,
}: {
  value: DirectionId;
  onChange: (v: DirectionId) => void;
  live: boolean;
}) {
  const { directions, error } = useDirections();
  if (error) return <span className="text-sm text-danger">{error}</span>;
  if (!directions) return <span className="text-sm text-muted">Loading…</span>;
  return (
    <div className="flex flex-col gap-2 w-full max-w-2xl">
      <div role="radiogroup" aria-label="Interpretation direction" className="grid gap-3 sm:grid-cols-2">
        {directions.map((d) => {
          const selected = d.id === value;
          return (
            <button
              key={d.id}
              type="button"
              role="radio"
              aria-checked={selected}
              disabled={live && !selected}
              onClick={() => onChange(d.id)}
              className={cx(
                "text-left rounded-xl border p-4 flex flex-col gap-3 transition-colors",
                "disabled:opacity-50 disabled:cursor-not-allowed",
                selected
                  ? "border-accent bg-accent-soft/40 ring-1 ring-accent"
                  : "border-line bg-surface-2 hover:border-faint",
              )}
            >
              <div className="flex items-center gap-2">
                <span
                  className={cx(
                    "size-4 rounded-full border-2 grid place-items-center shrink-0",
                    selected ? "border-accent" : "border-faint",
                  )}
                  aria-hidden
                >
                  {selected && <span className="size-2 rounded-full bg-accent" />}
                </span>
                <span className="font-semibold text-[15px] flex items-center gap-1.5">
                  {NAMES[d.source]} <ArrowRight size={14} className="text-muted" /> {NAMES[d.target]}
                </span>
                <span className="flex-1" />
                {d.status === "ready" ? (
                  <Badge tone="ok">Ready</Badge>
                ) : (
                  <Badge tone="warn">In development</Badge>
                )}
              </div>
              <p className="text-[13px] text-muted leading-snug">{d.summary}</p>
              <ul className="flex flex-col gap-1">
                {d.parts.map((p) => (
                  <li key={p.id} className="flex items-start gap-2 text-[12.5px]" title={p.note}>
                    {p.built ? (
                      <Check size={14} className="text-ok mt-0.5 shrink-0" aria-label="built" />
                    ) : (
                      <CircleDashed
                        size={14}
                        className="text-faint mt-0.5 shrink-0"
                        aria-label="not built yet"
                      />
                    )}
                    <span className={p.built ? "text-fg" : "text-faint"}>
                      {p.label}
                      {!p.built && <span className="text-faint"> — {p.note}</span>}
                    </span>
                  </li>
                ))}
              </ul>
              <div className="text-[11px] text-faint tabular">
                {d.built_parts} of {d.total_parts} parts built
              </div>
            </button>
          );
        })}
      </div>
      {live && <span className="text-xs text-warn">A session is live. Stop it to change the direction.</span>}
    </div>
  );
}
