// Click-to-open chooser (owner 2026-11-14: "make it click and drop down … to eliminate scrolling, especially models
// and voices"). The closed button shows the current choice; the open panel shows the full cards with their details.
import { useEffect, useRef, useState, type ReactNode } from "react";
import { ChevronDown } from "lucide-react";
import { cx } from "./ui";

export function Dropdown({
  label,
  summary,
  children,
  className,
}: {
  /** Accessible name of the button and the panel, e.g. "Russian voice". */
  label: string;
  /** What the closed button shows: the current choice. */
  summary: ReactNode;
  /** The options; call `close` after a choice is made. */
  children: (close: () => void) => ReactNode;
  className?: string;
}) {
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  const panel = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!open) return;
    const down = (e: MouseEvent) => {
      if (box.current && !box.current.contains(e.target as Node)) setOpen(false);
    };
    const key = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setOpen(false);
        trigger.current?.focus();
      }
    };
    document.addEventListener("mousedown", down);
    document.addEventListener("keydown", key);
    const p = panel.current;
    if (p) {
      p.scrollIntoView?.({ block: "nearest" });
      const current = p.querySelector<HTMLElement>('[aria-checked="true"], input:checked');
      current?.scrollIntoView?.({ block: "nearest" });
    }
    return () => {
      document.removeEventListener("mousedown", down);
      document.removeEventListener("keydown", key);
    };
  }, [open]);

  const close = () => setOpen(false);

  return (
    <div ref={box} className={cx("relative w-full min-w-0 max-w-2xl", className)}>
      <button
        ref={trigger}
        type="button"
        aria-haspopup="dialog"
        aria-expanded={open}
        aria-label={label}
        onClick={() => setOpen((o) => !o)}
        className={cx(
          "w-full text-left rounded-lg border px-3 py-2 flex items-center gap-3 bg-surface-2 transition-colors",
          open ? "border-accent" : "border-line hover:border-faint",
        )}
      >
        <span className="flex-1 min-w-0">{summary}</span>
        <ChevronDown
          size={16}
          className={cx("shrink-0 text-muted transition-transform", open && "rotate-180")}
        />
      </button>
      {open && (
        <div
          ref={panel}
          role="dialog"
          aria-label={label}
          className="absolute right-0 top-full mt-1 z-40 min-w-full w-[40rem] max-w-[calc(100vw-2rem)] max-h-[min(60vh,560px)] overflow-y-auto rounded-xl border border-line bg-surface p-1.5 shadow-2xl"
        >
          {children(close)}
        </div>
      )}
    </div>
  );
}

/** One line for the closed button: title, optional badges, optional short note. */
export function DropdownSummary({
  title,
  badges,
  note,
}: {
  title: ReactNode;
  badges?: ReactNode;
  note?: ReactNode;
}) {
  return (
    <>
      <span className="flex flex-wrap items-center gap-1.5">
        <span className="text-sm font-semibold mr-1">{title}</span>
        {badges}
      </span>
      {note && <span className="block text-xs text-muted mt-0.5 line-clamp-1 break-words">{note}</span>}
    </>
  );
}

/** A short list of [key, title, description] choices as a drop-down (Settings: profile, timing, checking, style). */
export function CardChoice<K extends string>({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: K;
  options: readonly (readonly [K, string, string])[];
  onChange: (k: K) => void;
}) {
  const current = options.find(([k]) => k === value);
  return (
    <Dropdown
      label={label}
      className="max-w-xl"
      summary={<DropdownSummary title={current?.[1] ?? value} note={current?.[2]} />}
    >
      {(close) => (
        <div className="flex flex-col gap-1.5" role="radiogroup" aria-label={label}>
          {options.map(([k, title, hint]) => (
            <button
              key={k}
              type="button"
              role="radio"
              aria-checked={value === k}
              onClick={() => {
                onChange(k);
                close();
              }}
              className={cx(
                "text-left rounded-lg border px-3 py-2",
                value === k ? "border-accent bg-accent-soft" : "border-line bg-surface-2 hover:border-faint",
              )}
            >
              <div className="text-sm font-semibold">{title}</div>
              <div className="text-xs text-muted mt-0.5">{hint}</div>
            </button>
          ))}
        </div>
      )}
    </Dropdown>
  );
}
