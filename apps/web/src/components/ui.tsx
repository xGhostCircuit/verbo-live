import type { ButtonHTMLAttributes, ReactNode } from "react";
import { dbToPct } from "../lib/live";

const cx = (...c: (string | false | null | undefined)[]) => c.filter(Boolean).join(" ");
export { cx };

type Variant = "primary" | "secondary" | "ghost" | "danger" | "live";

export function Button({
  variant = "secondary",
  size = "md",
  icon,
  className,
  children,
  ...p
}: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant; size?: "sm" | "md" | "lg"; icon?: ReactNode }) {
  const v: Record<Variant, string> = {
    primary: "bg-accent text-white hover:brightness-110",
    secondary: "bg-surface-3 text-fg border border-line hover:bg-surface-2",
    ghost: "text-muted hover:text-fg hover:bg-surface-3",
    danger: "bg-danger/90 text-white hover:bg-danger",
    live: "bg-live text-white hover:brightness-110 shadow-[0_0_0_3px_rgb(240_68_68/0.18)]",
  };
  const s = { sm: "h-7 px-2.5 text-xs gap-1.5", md: "h-9 px-3.5 text-sm gap-2", lg: "h-11 px-5 text-[15px] gap-2" };
  return (
    <button
      {...p}
      className={cx(
        "inline-flex items-center justify-center rounded-lg font-medium transition-colors disabled:opacity-40 disabled:pointer-events-none select-none",
        v[variant],
        s[size],
        className,
      )}
    >
      {icon}
      {children}
    </button>
  );
}

export function Card({
  title,
  subtitle,
  actions,
  children,
  className,
  bodyClass,
}: {
  title?: ReactNode;
  subtitle?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
  bodyClass?: string;
}) {
  return (
    <section className={cx("rounded-xl border border-line bg-surface flex flex-col min-h-0", className)}>
      {(title || actions) && (
        <header className="flex items-center justify-between gap-3 px-4 py-3 border-b border-line">
          <div className="min-w-0">
            <h2 className="text-[13px] font-semibold tracking-wide text-fg">{title}</h2>
            {subtitle && <p className="text-xs text-muted mt-0.5 truncate">{subtitle}</p>}
          </div>
          {actions && <div className="flex items-center gap-2 shrink-0">{actions}</div>}
        </header>
      )}
      <div className={cx("p-4 min-h-0", bodyClass)}>{children}</div>
    </section>
  );
}

type Tone = "neutral" | "ok" | "warn" | "danger" | "accent" | "live";
export function Badge({ tone = "neutral", children, dot }: { tone?: Tone; children: ReactNode; dot?: boolean }) {
  const t: Record<Tone, string> = {
    neutral: "bg-surface-3 text-muted",
    ok: "bg-ok/12 text-ok",
    warn: "bg-warn/12 text-warn",
    danger: "bg-danger/12 text-danger",
    accent: "bg-accent-soft text-accent",
    live: "bg-live/15 text-live",
  };
  return (
    <span className={cx("inline-flex items-center gap-1.5 rounded-md px-2 py-0.5 text-[11px] font-semibold", t[tone])}>
      {dot && <span className={cx("size-1.5 rounded-full bg-current", tone === "live" && "animate-pulse")} />}
      {children}
    </span>
  );
}

export function Meter({ db, peakDb, clipping, vertical, className }: {
  db: number; peakDb?: number; clipping?: boolean; vertical?: boolean; className?: string;
}) {
  const pct = dbToPct(db);
  const peak = peakDb !== undefined ? dbToPct(peakDb) : undefined;
  const color = clipping ? "bg-danger" : pct > 85 ? "bg-warn" : "bg-ok";
  return (
    <div
      role="meter"
      aria-valuemin={-60}
      aria-valuemax={0}
      aria-valuenow={Math.round(Math.max(db, -60))}
      aria-label="Input level"
      className={cx("relative overflow-hidden rounded-sm bg-meter", vertical ? "w-2.5 h-full" : "h-2 w-full", className)}
    >
      <div
        className={cx("absolute transition-[height,width] duration-75", color, vertical ? "bottom-0 left-0 right-0" : "inset-y-0 left-0")}
        style={vertical ? { height: `${pct}%` } : { width: `${pct}%` }}
      />
      {peak !== undefined && (
        <div
          className={cx("absolute bg-fg/70", vertical ? "left-0 right-0 h-px" : "top-0 bottom-0 w-px")}
          style={vertical ? { bottom: `${peak}%` } : { left: `${peak}%` }}
        />
      )}
    </div>
  );
}

export function Switch({ checked, onChange, label, disabled }: {
  checked: boolean; onChange: (v: boolean) => void; label: string; disabled?: boolean;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={label}
      disabled={disabled}
      onClick={() => onChange(!checked)}
      className={cx(
        // p-0 + an inset ring (not a border) keep the knob inside the track in both states; the knob is placed from the
        // left edge (without left-0.5 a button centres it, and "on" pushed it past the end — owner 2026-11-14)
        "relative inline-block h-5 w-9 p-0 rounded-full transition-colors shrink-0 disabled:opacity-40",
        checked ? "bg-accent" : "bg-surface-3 ring-1 ring-inset ring-line",
      )}
    >
      <span
        className={cx(
          "absolute top-0.5 left-0.5 size-4 rounded-full bg-white shadow transition-transform",
          checked ? "translate-x-4" : "translate-x-0",
        )}
      />
    </button>
  );
}

export function Field({ label, hint, children, error }: { label: string; hint?: ReactNode; children: ReactNode; error?: string }) {
  return (
    <div className="grid grid-cols-1 md:grid-cols-[minmax(180px,260px)_1fr] gap-x-6 gap-y-1.5 py-3.5 border-b border-line last:border-0">
      <div>
        <div className="text-sm font-medium">{label}</div>
        {hint && <div className="text-xs text-muted mt-0.5 leading-relaxed">{hint}</div>}
      </div>
      <div className="flex flex-col gap-1 justify-center">
        {children}
        {error && <div className="text-xs text-danger">{error}</div>}
      </div>
    </div>
  );
}

export const inputCls =
  "h-9 rounded-lg border border-line bg-surface-2 px-3 text-sm text-fg placeholder:text-faint focus:border-accent outline-none transition-colors";

export function Empty({ icon, title, children }: { icon: ReactNode; title: string; children?: ReactNode }) {
  return (
    <div className="flex flex-col items-center justify-center text-center py-12 px-6 gap-2">
      <div className="text-faint">{icon}</div>
      <div className="text-sm font-medium">{title}</div>
      {children && <div className="text-xs text-muted max-w-sm leading-relaxed">{children}</div>}
    </div>
  );
}

export function Stat({ label, value, tone }: { label: string; value: ReactNode; tone?: "ok" | "warn" | "danger" }) {
  const c = tone === "ok" ? "text-ok" : tone === "warn" ? "text-warn" : tone === "danger" ? "text-danger" : "text-fg";
  return (
    <div className="min-w-0">
      <div className="text-[11px] uppercase tracking-wider text-faint font-medium">{label}</div>
      <div className={cx("text-sm font-semibold tabular mt-0.5 truncate", c)}>{value}</div>
    </div>
  );
}
