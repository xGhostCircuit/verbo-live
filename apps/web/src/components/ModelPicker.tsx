import { useEffect, useState } from "react";
import { AlertTriangle, Check } from "lucide-react";
import { api } from "../lib/api";
import { Badge, cx } from "./ui";
import { Dropdown, DropdownSummary } from "./Dropdown";

export interface CatalogModel {
  id: string;
  rank: number;
  name: string;
  summary: string;
  memory_gb: number;
  license: string;
  caution: string | null;
  measured: { median_ms?: number; p95_ms?: number; compute_per_audio?: number; on?: string };
  variant: { runtime: string; repo: string; size_gb: number; verified: boolean } | null;
  installed: boolean;
  fits_this_computer: boolean;
  recommended: boolean;
}

export interface Recommendation {
  memory_budget_gb: number;
  budget_basis: string;
  asr: { id: string; name: string; rank: number; repo: string | null; runtime: string | null } | null;
  translation: { id: string; name: string; rank: number; repo: string | null; runtime: string | null } | null;
  reasons: string[];
  warnings: string[];
}

export interface Catalog {
  platform: "mac" | "windows";
  memory_budget_gb: number;
  recommendation: Recommendation;
  selected: { translation: string; asr: string };
  translation: CatalogModel[];
  asr: CatalogModel[];
}

export function useCatalog(refreshKey = 0): Catalog | null {
  const [c, setC] = useState<Catalog | null>(null);
  useEffect(() => {
    let alive = true;
    api<Catalog>("/api/models")
      .then((x) => alive && setC(x))
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [refreshKey]);
  return c;
}

/** Ranked, best-first list of models for one task. `value` is a repo id or "auto". */
export function ModelPicker({
  models,
  value,
  onChange,
  platform,
  budgetGb,
  label = "Model",
}: {
  models: CatalogModel[];
  value: string;
  onChange: (repo: string, m: CatalogModel | null) => void;
  platform: "mac" | "windows";
  budgetGb: number;
  label?: string;
}) {
  const rec = models.find((m) => m.recommended);
  const chosen = value === "auto" ? null : models.find((m) => m.variant?.repo === value);
  const summary =
    value === "auto" ? (
      <DropdownSummary
        title="Automatic"
        badges={<Badge tone="accent">Recommended</Badge>}
        note={rec ? `Currently ${rec.name}` : undefined}
      />
    ) : chosen ? (
      <DropdownSummary
        title={`${chosen.rank}. ${chosen.name}`}
        badges={
          <>
            {chosen.recommended && <Badge tone="accent">★ Best for this computer</Badge>}
            {chosen.installed ? <Badge tone="ok">Installed</Badge> : <Badge>Download needed</Badge>}
          </>
        }
        note={chosen.summary}
      />
    ) : (
      <DropdownSummary title={value} />
    );
  return (
    <Dropdown label={label} summary={summary}>
      {(close) => (
    <div className="flex flex-col gap-1.5" role="radiogroup" aria-label={label}>
      <Option
        selected={value === "auto"}
        onClick={() => {
          onChange("auto", null);
          close();
        }}
        title="Automatic"
        body={`Picks the best model that fits this computer${rec ? ` — currently ${rec.name}` : ""}.`}
        badges={<Badge tone="accent">Recommended</Badge>}
      />
      {models.map((m) => {
        const repo = m.variant?.repo ?? "";
        const timing = m.measured.median_ms
          ? `${(m.measured.median_ms / 1000).toFixed(1)} s typical`
          : m.measured.compute_per_audio
            ? `${Math.round(m.measured.compute_per_audio * 100)}% of real time`
            : null;
        return (
          <Option
            key={m.id}
            selected={value === repo}
            disabled={!m.variant}
            onClick={() => {
              if (!m.variant) return;
              onChange(repo, m);
              close();
            }}
            title={`${m.rank}. ${m.name}`}
            body={m.summary}
            meta={[timing && `${timing}${m.measured.on ? ` on ${m.measured.on}` : ""}`, `needs ~${m.memory_gb} GB`,
                   m.variant && `${m.variant.size_gb} GB download`, m.license].filter(Boolean).join(" · ")}
            caution={m.caution}
            badges={
              <>
                {m.recommended && <Badge tone="accent">★ Best for this computer</Badge>}
                {m.installed ? <Badge tone="ok">Installed</Badge> : <Badge>Download needed</Badge>}
                {!m.fits_this_computer && <Badge tone="warn">Needs more than {budgetGb} GB available</Badge>}
                {platform === "windows" && m.variant && !m.variant.verified && <Badge tone="warn">Not yet tested on Windows</Badge>}
              </>
            }
          />
        );
      })}
    </div>
      )}
    </Dropdown>
  );
}

function Option(p: {
  selected: boolean;
  onClick: () => void;
  title: string;
  body: string;
  meta?: string;
  caution?: string | null;
  badges?: React.ReactNode;
  disabled?: boolean;
}) {
  return (
    <button
      type="button"
      role="radio"
      aria-checked={p.selected}
      disabled={p.disabled}
      onClick={p.onClick}
      className={cx(
        "text-left rounded-lg border px-3 py-2.5 flex gap-3 transition-colors disabled:opacity-40",
        p.selected ? "border-accent bg-accent-soft" : "border-line bg-surface-2 hover:border-faint",
      )}
    >
      <span className={cx("mt-0.5 size-4 rounded-full border grid place-items-center shrink-0", p.selected ? "border-accent bg-accent text-white" : "border-line")}>
        {p.selected && <Check size={11} strokeWidth={3} />}
      </span>
      <span className="flex-1 min-w-0">
        <span className="flex flex-wrap items-center gap-1.5">
          <span className="text-sm font-semibold mr-1">{p.title}</span>
          {p.badges}
        </span>
        <span className="block text-xs text-muted mt-1 leading-relaxed">{p.body}</span>
        {p.meta && <span className="block text-[11px] text-faint mt-0.5">{p.meta}</span>}
        {p.caution && (
          <span className="flex gap-1.5 text-[11px] text-warn mt-1">
            <AlertTriangle size={12} className="shrink-0 mt-px" /> {p.caution}
          </span>
        )}
      </span>
    </button>
  );
}
