import { useState } from "react";
import { AlertTriangle, BookOpen, Check, Pencil } from "lucide-react";
import { api } from "../lib/api";
import type { ThoughtTranslation } from "../lib/types";
import { Badge, Button, cx, inputCls } from "./ui";

export const ruText = (t: ThoughtTranslation) =>
  t.effective_ru ?? t.revisions?.findLast?.((r) => r.field === "ru_text")?.new ?? t.ru_text;

/** One flagged translation with the operator's two choices: accept as correct, or correct the Russian. */
export function AttentionItem({
  t,
  onDone,
}: {
  t: ThoughtTranslation;
  onDone?: (t: ThoughtTranslation) => void;
}) {
  const [editing, setEditing] = useState(false);
  const [text, setText] = useState(ruText(t) ?? "");
  const [error, setError] = useState<string | null>(null);
  const base = `/api/sessions/${t.session_id}/translations/${t.thought_id}`;
  const act = async (path: string, json: unknown) => {
    try {
      const r = await api<{ translation: ThoughtTranslation }>(`${base}/${path}`, { json });
      setEditing(false);
      onDone?.(r.translation);
    } catch (e) {
      setError((e as Error).message);
    }
  };
  const problems = t.flags.filter((f) => f.severity !== "low");
  return (
    <div className="rounded-lg border border-warn/50 bg-warn/5 p-3 flex flex-col gap-2">
      <div className="text-xs text-muted" translate="no">
        {t.en_text}
      </div>
      {editing ? (
        <textarea
          className={cx(inputCls, "h-20 py-2 w-full")}
          lang="ru"
          value={text}
          onChange={(e) => setText(e.target.value)}
          aria-label="Corrected Russian"
          autoFocus
        />
      ) : (
        <div className="text-sm" lang="ru">
          {ruText(t)}
        </div>
      )}
      <ul className="flex flex-col gap-1">
        {problems.map((f, i) => (
          <li key={i} className="text-[11px] text-warn flex gap-1.5">
            <AlertTriangle size={12} className="shrink-0 mt-px" />
            <span>
              <b>{f.source === "reviewer" ? "Reviewer" : "Check"}:</b> {f.message}
            </span>
          </li>
        ))}
      </ul>
      {error && <div className="text-xs text-danger">{error}</div>}
      <div className="flex gap-2">
        {editing ? (
          <>
            <Button
              size="sm"
              variant="primary"
              icon={<Check size={12} />}
              onClick={() => act("revisions", { text, reason: "operator correction" })}
              disabled={!text.trim()}
            >
              Save correction
            </Button>
            <Button size="sm" variant="ghost" onClick={() => setEditing(false)}>
              Cancel
            </Button>
          </>
        ) : (
          <>
            <Button size="sm" icon={<Check size={12} />} onClick={() => act("acknowledge", { note: "" })}>
              Correct as is
            </Button>
            <Button size="sm" variant="ghost" icon={<Pencil size={12} />} onClick={() => setEditing(true)}>
              Fix Russian…
            </Button>
          </>
        )}
      </div>
    </div>
  );
}

/** App-level event: open the Bible Library at an English reference (detail = "Psalm 68:1"). */
export const OPEN_BIBLE_EVENT = "ct:open-bible";

/** Russian → English (RE4): Russian reference as spoken -> English reference; tooltip has the English text. */
function EnglishScriptureChips({ t }: { t: ThoughtTranslation }) {
  return (
    <>
      {t.scripture!.map((s) => (
        <span
          key={s.en_ref + s.syn_ref}
          lang="en"
          title={
            (s.renumbered ? "English numbering differs from the Russian. " : "") +
            (s.relative ? "The speaker did not repeat the book name; assumed from their last reference. " : "") +
            (s.english_text?.length
              ? `${(s.english_edition ?? "").toUpperCase()} text given to the translator:\n${s.english_text.join("\n")}`
              : "")
          }
          className="ml-2 align-middle inline-flex items-center gap-1 h-5 px-1.5 rounded-md border border-line bg-surface-2 text-[11px] text-muted"
        >
          <BookOpen size={11} />
          {s.renumbered && (
            <>
              <span lang="ru">{s.syn_ref}</span>
              <span className="text-faint">→</span>
            </>
          )}
          <span className="text-fg font-medium">{s.en_ref}</span>
          <span className="text-faint">{(s.english_edition ?? "").toUpperCase()}</span>
        </span>
      ))}
    </>
  );
}

/** Bible references detected in this thought: as spoken -> Synodal. Click opens the passage. */
export function ScriptureChips({ t }: { t: ThoughtTranslation }) {
  if (!t.scripture?.length) return null;
  if (t.target_language === "en") return <EnglishScriptureChips t={t} />;
  return (
    <>
      {t.scripture.map((s) => (
        <button
          key={s.en_ref + s.syn_ref}
          lang="en"
          onClick={() => window.dispatchEvent(new CustomEvent(OPEN_BIBLE_EVENT, { detail: s.en_ref }))}
          title={
            (s.renumbered ? "Synodal numbering differs from the English. " : "") +
            (s.relative ? "Resolved from the previous reference. " : "") +
            (s.synodal_text.length
              ? `Synodal text given to the translator:\n${s.synodal_text.join("\n")}`
              : "") +
            "\nClick to open in the Bible Library."
          }
          className="ml-2 align-middle inline-flex items-center gap-1 h-5 px-1.5 rounded-md border border-line bg-surface-2 text-[11px] text-muted hover:text-fg hover:border-accent"
        >
          <BookOpen size={11} />
          {s.en_ref}
          {s.renumbered && (
            <>
              <span className="text-faint">→</span>
              <span lang="ru" className="text-fg font-medium">
                {s.syn_ref}
              </span>
            </>
          )}
        </button>
      ))}
    </>
  );
}

const EDITION_NAMES: Record<string, string> = { esv: "ESV", kjv: "KJV" };

/** The Bible passage of a thought, in ONE side's language, shown right below that side's text (owner 2026-11-18:
 * "any time the Bible is read, put right below the translation and the original what passage, and which
 * translation"). Russian side: Synodal reference + «Синодальный перевод»; English side: English reference + the
 * edition used (ESV / KJV) for Russian → English, the reference as spoken for English → Russian. */
export function PassageLine({ t, side }: { t: ThoughtTranslation; side: "source" | "target" }) {
  if (!t.scripture?.length) return null;
  const ruEn = t.target_language === "en";
  const lang = (side === "source") === ruEn ? "ru" : "en";
  const seen = new Set<string>();
  const items = t.scripture.filter((s) => {
    const k = lang === "ru" ? s.syn_ref : s.en_ref;
    if (seen.has(k)) return false;
    seen.add(k);
    return true;
  });
  return (
    <div
      lang={lang}
      data-passage={side}
      className="mt-1 mb-2 flex flex-wrap gap-x-3 gap-y-1 text-xs text-accent"
    >
      {items.map((s) => {
        const edition = lang === "ru" ? "Синодальный перевод" : EDITION_NAMES[s.english_edition ?? ""];
        return (
          <span
            key={(lang === "ru" ? s.syn_ref : s.en_ref) + side}
            className="inline-flex items-center gap-1"
          >
            <BookOpen size={12} />
            <span className="font-medium">{lang === "ru" ? s.syn_ref : s.en_ref}</span>
            {edition && <span className="text-muted">· {edition}</span>}
            {s.read_aloud && (
              <span className="text-muted" lang="en">
                · read aloud
              </span>
            )}
          </span>
        );
      })}
    </div>
  );
}

export function FlagBadges({ t }: { t: ThoughtTranslation }) {
  const corrected = t.revisions?.some((r) => r.field === "ru_text");
  return (
    <>
      <ScriptureChips t={t} />
      {t.needs_attention && (
        <span
          className="ml-2 align-middle"
          title={t.flags
            .filter((f) => f.severity !== "low")
            .map((f) => f.message)
            .join("\n")}
        >
          <Badge tone="warn">needs attention</Badge>
        </span>
      )}
      {t.verification?.kept === "retry" && (
        <span
          className="ml-2 align-middle"
          title="A problem was found and fixed automatically by re-translating."
        >
          <Badge tone="ok">auto-fixed</Badge>
        </span>
      )}
      {t.verification?.review_skipped && (
        <span
          className="ml-2 align-middle"
          title="The meaning review was skipped to keep up with the preacher. The automatic checks still ran."
        >
          <Badge>not reviewed (busy)</Badge>
        </span>
      )}
      {corrected && (
        <span className="ml-2 align-middle">
          <Badge tone="accent">corrected</Badge>
        </span>
      )}
      {t.verification?.operator_accepted && (
        <span className="ml-2 align-middle">
          <Badge>accepted</Badge>
        </span>
      )}
    </>
  );
}
