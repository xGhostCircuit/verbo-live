import { useCallback, useEffect, useRef, useState, type SubmitEvent } from "react";
import {
  Download,
  FlaskConical,
  History,
  Languages,
  Pencil,
  Plus,
  RotateCcw,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import { api, download } from "../lib/api";
import type { DirectionId, GlossaryAlternative, GlossaryTerm, GlossaryVersion, Settings } from "../lib/types";
import { Badge, Button, Card, Empty, cx, inputCls } from "../components/ui";

const CATEGORY_LABEL: Record<string, string> = {
  theology: "Theology",
  bible_book: "Bible book",
  names: "People",
  place: "Place",
  church: "Church life",
  liturgy: "Worship / liturgy",
  social: "Social",
  idiom: "Idiom",
  phrase: "Preferred phrase",
  other: "Other",
};

type Draft = Omit<GlossaryTerm, "id"> & { id?: string };
type Dir = DirectionId;
/** Russian → English (step RE5) has its own glossary: Russian term first, English alternatives. */
const altLang = (dir: Dir) => (dir === "ru-en" ? "en" : "ru");
const DIR_LABEL: Record<Dir, string> = { "en-ru": "English → Russian", "ru-en": "Russian → English" };
const EMPTY: Draft = { en: "", ru: "", category: "theology", notes: "", alternatives: [] };

const ACTION_TONE: Record<GlossaryVersion["action"], "ok" | "warn" | "danger" | "accent" | "neutral"> = {
  seed: "neutral",
  add: "ok",
  edit: "accent",
  delete: "danger",
  import: "accent",
  restore: "warn",
};

function TermForm({
  dir,
  draft,
  categories,
  onChange,
  onSave,
  onCancel,
  error,
}: {
  dir: Dir;
  draft: Draft;
  categories: string[];
  onChange: (d: Draft) => void;
  onSave: () => void;
  onCancel: () => void;
  error: string | null;
}) {
  const ruEn = dir === "ru-en";
  const lang = altLang(dir);
  const setAlt = (i: number, a: Partial<GlossaryAlternative>) =>
    onChange({ ...draft, alternatives: draft.alternatives.map((x, j) => (j === i ? { ...x, ...a } : x)) });
  const submit = (e: SubmitEvent) => {
    e.preventDefault();
    onSave();
  };
  return (
    <form onSubmit={submit} className="flex flex-col gap-3" aria-label={draft.id ? "Edit term" : "Add term"}>
      <div className={cx("grid grid-cols-2 gap-2", ruEn && "[&>label:first-child]:order-2")}>
        <label className="flex flex-col gap-1 text-xs text-muted">
          English
          <input
            className={inputCls}
            value={draft.en}
            onChange={(e) => onChange({ ...draft, en: e.target.value })}
            placeholder="grace"
            autoFocus={!ruEn}
          />
        </label>
        <label className="flex flex-col gap-1 text-xs text-muted">
          Russian
          <input
            className={inputCls}
            lang="ru"
            value={draft.ru}
            onChange={(e) => onChange({ ...draft, ru: e.target.value })}
            placeholder="благодать"
            autoFocus={ruEn}
          />
        </label>
      </div>
      <label className="flex flex-col gap-1 text-xs text-muted">
        Category
        <select
          className={inputCls}
          value={draft.category}
          onChange={(e) => onChange({ ...draft, category: e.target.value })}
        >
          {categories.map((c) => (
            <option key={c} value={c}>
              {CATEGORY_LABEL[c] ?? c}
            </option>
          ))}
        </select>
      </label>
      <label className="flex flex-col gap-1 text-xs text-muted">
        Note for the translator (optional)
        <input
          className={inputCls}
          value={draft.notes}
          onChange={(e) => onChange({ ...draft, notes: e.target.value })}
          placeholder="e.g. always capitalized"
        />
      </label>
      <div className="flex flex-col gap-2">
        <div className="text-xs text-muted">
          Other translations for a different context (optional). The translator is told when to use them,
          never forced.
        </div>
        {draft.alternatives.map((a, i) => (
          <div key={i} className="flex gap-2">
            <input
              className={cx(inputCls, "w-36")}
              lang={lang}
              value={a[lang] ?? ""}
              onChange={(e) => setAlt(i, { [lang]: e.target.value })}
              placeholder={ruEn ? "favor" : "милость"}
              aria-label={ruEn ? "Alternative English" : "Alternative Russian"}
            />
            <input
              className={cx(inputCls, "flex-1")}
              value={a.when}
              onChange={(e) => setAlt(i, { when: e.target.value })}
              placeholder={
                ruEn
                  ? "when: kindness between people, not God's grace"
                  : "when: general kindness, not theological grace"
              }
              aria-label="When to use it"
            />
            <button
              type="button"
              aria-label="Remove alternative"
              className="text-faint hover:text-danger"
              onClick={() =>
                onChange({ ...draft, alternatives: draft.alternatives.filter((_, j) => j !== i) })
              }
            >
              <X size={15} />
            </button>
          </div>
        ))}
        <Button
          type="button"
          size="sm"
          variant="ghost"
          className="self-start"
          icon={<Plus size={13} />}
          onClick={() =>
            onChange({ ...draft, alternatives: [...draft.alternatives, { [lang]: "", when: "" }] })
          }
        >
          Add alternative
        </Button>
      </div>
      {error && <div className="text-xs text-danger">{error}</div>}
      <div className="flex gap-2">
        <Button variant="primary" type="submit" disabled={!draft.en.trim() || !draft.ru.trim()}>
          {draft.id ? "Save changes" : "Add to glossary"}
        </Button>
        <Button type="button" variant="ghost" onClick={onCancel}>
          Cancel
        </Button>
      </div>
    </form>
  );
}

function TermTester({ dir }: { dir: Dir }) {
  const [text, setText] = useState("");
  const [found, setFound] = useState<GlossaryTerm[] | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const ruEn = dir === "ru-en";
  const run = async () => {
    setErr(null);
    try {
      const r = await api<{ terms: GlossaryTerm[] }>(
        `/api/glossary/test?direction=${dir}&text=${encodeURIComponent(text)}`,
      );
      setFound(r.terms);
    } catch (e) {
      setErr((e as Error).message);
    }
  };
  return (
    <Card title="Test terms" subtitle="Which glossary terms the translator gets for a sentence.">
      <div className="flex flex-col gap-2">
        <textarea
          className={cx(inputCls, "h-16 py-2")}
          lang={ruEn ? "ru" : "en"}
          value={text}
          onChange={(e) => {
            setText(e.target.value);
            setFound(null);
          }}
          placeholder={ruEn ? "Мы спасены по благодати через веру." : "We are saved by grace through faith."}
          aria-label="Sentence to test"
        />
        <Button
          size="sm"
          className="self-start"
          icon={<FlaskConical size={13} />}
          disabled={!text.trim()}
          onClick={() => void run()}
        >
          Test
        </Button>
        {err && <div className="text-xs text-danger">{err}</div>}
        {found &&
          (found.length === 0 ? (
            <div className="text-xs text-muted">No glossary term in this sentence.</div>
          ) : (
            <ul className="text-sm flex flex-col gap-1" aria-label="Terms found">
              {found.map((t) => (
                <li key={t.ru + t.en}>
                  {ruEn ? (
                    <>
                      <span lang="ru">{t.ru}</span> → <b>{t.en}</b>
                    </>
                  ) : (
                    <>
                      {t.en} → <b lang="ru">{t.ru}</b>
                    </>
                  )}
                </li>
              ))}
            </ul>
          ))}
      </div>
    </Card>
  );
}

export default function Glossary() {
  const [dir, setDir] = useState<Dir>("en-ru");
  const ruEn = dir === "ru-en";
  const lang = altLang(dir);
  const [terms, setTerms] = useState<GlossaryTerm[]>([]);
  const [categories, setCategories] = useState<string[]>([]);
  const [version, setVersion] = useState(0);
  const [q, setQ] = useState("");
  const [cat, setCat] = useState("");
  const [draft, setDraft] = useState<Draft | null>(null);
  const [formError, setFormError] = useState<string | null>(null);
  const [message, setMessage] = useState<{ tone: "ok" | "danger"; text: string } | null>(null);
  const [history, setHistory] = useState<GlossaryVersion[] | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  const qs = `direction=${dir}`;
  useEffect(() => {
    // open on the direction this computer interprets (Settings → Languages & direction)
    api<{ settings: Settings }>("/api/settings").then(
      (r) => setDir(r.settings.languages.direction),
      () => undefined,
    );
  }, []);

  const load = useCallback(async () => {
    const r = await api<{ version: number; terms: GlossaryTerm[]; categories: string[] }>(
      `/api/glossary?q=${encodeURIComponent(q)}&category=${encodeURIComponent(cat)}&${qs}`,
    );
    setTerms(r.terms);
    setCategories(r.categories);
    setVersion(r.version);
  }, [q, cat, qs]);

  const loadHistory = useCallback(async () => {
    setHistory((await api<{ versions: GlossaryVersion[] }>(`/api/glossary/history?${qs}`)).versions);
  }, [qs]);

  const switchDir = (d: Dir) => {
    setDir(d);
    setDraft(null);
    setHistory(null);
    setMessage(null);
  };
  const name = (t: { en: string; ru: string }) => (ruEn ? `«${t.ru}»` : `“${t.en}”`);

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- async fetch; state is set after the response
    load().catch((e: Error) => setMessage({ tone: "danger", text: e.message }));
  }, [load]);

  const changed = async (text: string) => {
    setMessage({ tone: "ok", text });
    await load();
    if (history) await loadHistory();
  };

  const save = async () => {
    if (!draft) return;
    setFormError(null);
    const body = {
      en: draft.en,
      ru: draft.ru,
      category: draft.category,
      notes: draft.notes,
      alternatives: draft.alternatives.filter((a) => (a[lang] ?? "").trim()),
    };
    try {
      if (draft.id) await api(`/api/glossary/${draft.id}?${qs}`, { method: "PUT", json: body });
      else await api(`/api/glossary?${qs}`, { json: body });
      setDraft(null);
      await changed(
        draft.id
          ? `Saved ${name(draft)}.`
          : `Added ${name(draft)}. The translator uses it from the next sentence.`,
      );
    } catch (e) {
      setFormError((e as Error).message);
    }
  };

  const remove = async (t: GlossaryTerm) => {
    const pair = ruEn ? `«${t.ru}» = ${t.en}` : `“${t.en}” = ${t.ru}`;
    if (!confirm(`Delete ${pair}? You can restore it from History.`)) return;
    try {
      await api(`/api/glossary/${t.id}?${qs}`, { method: "DELETE" });
      await changed(`Deleted ${name(t)}.`);
    } catch (e) {
      setMessage({ tone: "danger", text: (e as Error).message });
    }
  };

  const restore = async (v: GlossaryVersion) => {
    if (
      !confirm(
        `Restore the glossary as it was at version ${v.version} (${v.terms} terms)? This is saved as a new version; nothing is lost.`,
      )
    )
      return;
    try {
      await api(`/api/glossary/restore/${v.version}?${qs}`, { method: "POST" });
      await changed(`Restored version ${v.version}.`);
    } catch (e) {
      setMessage({ tone: "danger", text: (e as Error).message });
    }
  };

  const importFile = async (file: File) => {
    try {
      const r = await api<{ added: number; updated: number; unchanged: number }>(
        `/api/glossary/import?${qs}`,
        {
          json: { csv: await file.text() },
        },
      );
      await changed(
        `Imported ${file.name}: ${r.added} added, ${r.updated} updated, ${r.unchanged} unchanged.`,
      );
    } catch (e) {
      setMessage({ tone: "danger", text: (e as Error).message });
    }
  };

  return (
    <div className="p-5 grid grid-cols-1 xl:grid-cols-[1fr_400px] gap-4 h-full min-h-0">
      <Card
        title={`Church glossary · ${DIR_LABEL[dir]}`}
        subtitle={`Version ${version} · ${terms.length} term${terms.length === 1 ? "" : "s"}${q || cat ? " shown" : ""} · used by the translator and the meaning reviewer`}
        bodyClass="flex-1 flex flex-col min-h-0 p-0"
        className="min-h-[480px]"
        actions={
          <>
            <div
              className="flex rounded-lg border border-line p-0.5"
              role="radiogroup"
              aria-label="Glossary direction"
            >
              {(["en-ru", "ru-en"] as const).map((d) => (
                <button
                  key={d}
                  role="radio"
                  aria-checked={dir === d}
                  onClick={() => switchDir(d)}
                  className={cx(
                    "h-7 px-2.5 rounded-md text-xs",
                    dir === d ? "bg-accent-soft text-accent font-medium" : "text-muted hover:text-fg",
                  )}
                >
                  {DIR_LABEL[d]}
                </button>
              ))}
            </div>
            <Button size="sm" icon={<Upload size={13} />} onClick={() => fileRef.current?.click()}>
              Import CSV
            </Button>
            <input
              ref={fileRef}
              type="file"
              accept=".csv,text/csv"
              className="hidden"
              aria-label="CSV file to import"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void importFile(f);
                e.target.value = "";
              }}
            />
            <Button
              size="sm"
              icon={<Download size={13} />}
              onClick={() =>
                void download(
                  `/api/glossary/export.csv?${qs}`,
                  ruEn ? "glossary_ru_en.csv" : "glossary_en_ru.csv",
                )
              }
            >
              Export CSV
            </Button>
            <Button
              size="sm"
              variant="primary"
              icon={<Plus size={13} />}
              onClick={() => {
                setDraft({ ...EMPTY });
                setFormError(null);
              }}
            >
              Add term
            </Button>
          </>
        }
      >
        <div className="flex gap-2 px-4 py-3 border-b border-line">
          <input
            className={cx(inputCls, "flex-1")}
            value={q}
            onChange={(e) => setQ(e.target.value)}
            placeholder="Search English, Russian or notes"
            aria-label="Search glossary"
          />
          <select
            className={inputCls}
            value={cat}
            onChange={(e) => setCat(e.target.value)}
            aria-label="Category filter"
          >
            <option value="">All categories</option>
            {categories.map((c) => (
              <option key={c} value={c}>
                {CATEGORY_LABEL[c] ?? c}
              </option>
            ))}
          </select>
        </div>
        {message && (
          <div
            className={cx(
              "mx-4 mt-3 rounded-lg px-3 py-2 text-xs flex gap-2",
              message.tone === "ok" ? "bg-ok/10 text-ok" : "bg-danger/10 text-danger",
            )}
            role="status"
          >
            <span className="flex-1">{message.text}</span>
            <button aria-label="Dismiss" onClick={() => setMessage(null)}>
              <X size={13} />
            </button>
          </div>
        )}
        <div className="flex-1 overflow-auto min-h-0">
          {terms.length === 0 ? (
            <Empty
              icon={<Languages size={28} />}
              title={q || cat ? "No matching terms" : "The glossary is empty"}
            >
              Add terms the church wants translated a specific way.
            </Empty>
          ) : (
            <table className="w-full text-sm">
              <thead className="text-[11px] uppercase tracking-wider text-faint sticky top-0 bg-surface">
                <tr className="text-left">
                  <th className="px-4 py-2 font-medium">{ruEn ? "Russian" : "English"}</th>
                  <th className="px-4 py-2 font-medium">{ruEn ? "English" : "Russian"}</th>
                  <th className="px-4 py-2 font-medium">Category</th>
                  <th className="px-2 py-2" />
                </tr>
              </thead>
              <tbody>
                {terms.map((t) => (
                  <tr key={t.id} className="border-t border-line align-top hover:bg-surface-2/60">
                    <td className="px-4 py-2.5 font-medium" lang={ruEn ? "ru" : "en"}>
                      {ruEn ? t.ru : t.en}
                    </td>
                    <td className="px-4 py-2.5" lang={ruEn ? "en" : "ru"}>
                      {ruEn ? t.en : t.ru}
                      {t.alternatives.map((a) => (
                        <div key={a[lang]} className="text-xs text-muted">
                          or {a[lang]} <span className="text-faint">— {a.when}</span>
                        </div>
                      ))}
                      {t.notes && <div className="text-xs text-faint">{t.notes}</div>}
                    </td>
                    <td className="px-4 py-2.5 text-xs text-muted">
                      {CATEGORY_LABEL[t.category] ?? t.category}
                    </td>
                    <td className="px-2 py-2 whitespace-nowrap text-right">
                      <button
                        aria-label={`Edit ${ruEn ? t.ru : t.en}`}
                        className="p-1.5 text-faint hover:text-fg"
                        onClick={() => {
                          setDraft({ ...t, alternatives: [...t.alternatives] });
                          setFormError(null);
                        }}
                      >
                        <Pencil size={14} />
                      </button>
                      <button
                        aria-label={`Delete ${ruEn ? t.ru : t.en}`}
                        className="p-1.5 text-faint hover:text-danger"
                        onClick={() => void remove(t)}
                      >
                        <Trash2 size={14} />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </Card>

      <div className="flex flex-col gap-4 min-h-0">
        {draft && (
          <Card
            title={draft.id ? `Edit ${(ruEn ? draft.ru : draft.en) ? name(draft) : "term"}` : "Add a term"}
          >
            <TermForm
              dir={dir}
              draft={draft}
              categories={categories}
              onChange={setDraft}
              onSave={() => void save()}
              onCancel={() => setDraft(null)}
              error={formError}
            />
          </Card>
        )}
        <TermTester key={dir} dir={dir} />
        <Card
          title="History"
          subtitle="Every change is a version. Restoring saves a new version."
          className="flex-1"
          bodyClass="flex-1 overflow-auto min-h-0"
          actions={
            history === null ? (
              <Button size="sm" icon={<History size={13} />} onClick={() => void loadHistory()}>
                Show
              </Button>
            ) : undefined
          }
        >
          {history === null ? (
            <div className="text-xs text-muted">
              Show the change history to see who changed what and to restore an earlier version.
            </div>
          ) : (
            <ol className="flex flex-col gap-2">
              {history.map((v, i) => (
                <li key={v.version} className="flex gap-2 items-start text-sm">
                  <span className="tabular text-xs text-faint w-8 pt-0.5">v{v.version}</span>
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center gap-2">
                      <Badge tone={ACTION_TONE[v.action]}>{v.action}</Badge>
                      <span className="text-xs text-faint">{new Date(v.created_ms).toLocaleString()}</span>
                    </div>
                    <div className="text-xs mt-0.5 break-words">{v.summary}</div>
                  </div>
                  {i > 0 && (
                    <button
                      aria-label={`Restore version ${v.version}`}
                      title={`Restore version ${v.version}`}
                      className="p-1 text-faint hover:text-fg"
                      onClick={() => void restore(v)}
                    >
                      <RotateCcw size={14} />
                    </button>
                  )}
                </li>
              ))}
            </ol>
          )}
        </Card>
      </div>
    </div>
  );
}
