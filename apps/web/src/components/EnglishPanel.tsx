import { useEffect, useRef, useState } from "react";
import { Languages, Loader2 } from "lucide-react";
import { fmtDuration, useLive } from "../lib/live";
import { Badge, Card, Empty, cx } from "./ui";
import { FlagBadges, PassageLine, ruText } from "./Attention";

/** Russian → English (step RE2): the English interpretation, in spoken order. `en_text` holds the Russian source and
 *  `ru_text` the English translation (field names shared with English → Russian; see contracts.py). */
export function EnglishPanel({ live, advanced }: { live: boolean; advanced: boolean }) {
  const [state] = useLive();
  const box = useRef<HTMLDivElement>(null);
  const [follow, setFollow] = useState(true);
  const items = state.translations.filter((t) => t.target_language === "en");
  useEffect(() => {
    if (follow && box.current) box.current.scrollTop = box.current.scrollHeight;
  }, [state.translations, follow]);
  return (
    <Card
      title="English interpretation"
      subtitle="Text translation on this computer. Each block covers 1–3 Russian sentences, in spoken order. The block being spoken is highlighted here and in the Russian transcript."
      className="flex-1"
      bodyClass="flex-1 relative p-0"
      actions={<Badge tone="accent">EN</Badge>}
    >
      <div
        ref={box}
        lang="en"
        onScroll={(e) => {
          const el = e.currentTarget;
          setFollow(el.scrollHeight - el.scrollTop - el.clientHeight < 40);
        }}
        className="absolute inset-0 overflow-auto px-6 py-5 text-[17px] leading-[1.75] flex flex-col gap-3"
      >
        {items.length === 0 ? (
          <Empty
            icon={<Languages size={28} />}
            title={live ? "Waiting for the first complete thought…" : "No translation yet"}
          >
            English appears here after each complete Russian thought.
          </Empty>
        ) : (
          items.map((t) => (
            <div
              key={t.thought_id}
              className={cx(
                state.speech?.current?.thought_id === t.thought_id &&
                  "rounded-lg bg-accent-soft -mx-2 px-2 ring-1 ring-accent/40",
              )}
              data-speaking={state.speech?.current?.thought_id === t.thought_id || undefined}
            >
              {t.status === "pending" ? (
                <span className="italic text-faint flex items-center gap-2">
                  <Loader2 size={13} className="animate-spin" /> translating…
                </span>
              ) : t.status === "failed" ? (
                <div className="rounded-lg border border-danger/40 bg-danger/10 px-3 py-2 text-sm" lang="ru">
                  <div className="text-danger font-semibold text-xs mb-1" lang="en">
                    Translation failed — Russian shown ({t.error})
                  </div>
                  {t.en_text}
                </div>
              ) : (
                <>
                  <span
                    className={cx(
                      t.needs_attention && "underline decoration-warn decoration-2 underline-offset-4",
                    )}
                  >
                    {ruText(t)}
                  </span>
                  <FlagBadges t={t} />
                  <PassageLine t={t} side="target" />
                  {advanced && (
                    <div className="text-[10px] font-mono text-faint mt-0.5">
                      #{t.sequence} · {fmtDuration(t.start_s)} ·{" "}
                      {((t.latency_ms.translate ?? 0) / 1000).toFixed(1)} s ·{" "}
                      <span lang="ru">
                        {t.en_text.slice(0, 80)}
                        {t.en_text.length > 80 ? "…" : ""}
                      </span>
                    </div>
                  )}
                </>
              )}
            </div>
          ))
        )}
      </div>
    </Card>
  );
}
