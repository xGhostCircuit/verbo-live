import { useCallback, useEffect, useRef, useState } from "react";
import { ChevronLeft, ChevronRight, ClipboardCheck, Eye, Star } from "lucide-react";
import { api } from "../lib/api";
import { Badge, Button, Card, Empty, cx, inputCls } from "../components/ui";

interface Option {
  key: string;
  ru: string;
}
interface Sentence {
  id: string;
  passage: string;
  en: string;
  options: Option[];
}
interface SentenceAnswer {
  best: string | null;
  options: Record<string, { issues: string[] }>;
  reference: string;
  note: string;
}
interface Answers {
  reviewer: string;
  sentences: Record<string, SentenceAnswer>;
}
interface Summary {
  reviewed: number;
  total: number;
  models: { model: string; best: number; issues: Record<string, number> }[];
}

const ISSUE_LABEL: Record<string, string> = {
  omission: "Something missing",
  addition: "Something added",
  meaning_changed: "Meaning changed",
  wrong_term: "Wrong term",
  unnatural: "Unnatural Russian",
};

const empty = (): SentenceAnswer => ({ best: null, options: {}, reference: "", note: "" });
const done = (a?: SentenceAnswer) => !!a && (!!a.best || a.reference.trim().length > 0);

export default function Review() {
  const [setName, setSetName] = useState<string | null>(null);
  const [sentences, setSentences] = useState<Sentence[]>([]);
  const [issues, setIssues] = useState<string[]>([]);
  const [answers, setAnswers] = useState<Answers>({ reviewer: "", sentences: {} });
  const [idx, setIdx] = useState(0);
  const [saved, setSaved] = useState<"idle" | "saving" | "saved" | "error">("idle");
  const [summary, setSummary] = useState<Summary | null>(null);
  const [error, setError] = useState<string | null>(null);
  const timer = useRef<number | undefined>(undefined);

  useEffect(() => {
    (async () => {
      try {
        const sets = await api<{ sets: string[] }>("/api/review");
        const name = sets.sets.at(-1);
        if (!name) return;
        const d = await api<{ sentences: Sentence[]; answers: Answers; issues: string[] }>(`/api/review/${name}`);
        setSetName(name);
        setSentences(d.sentences);
        setIssues(d.issues);
        setAnswers(d.answers);
        const firstOpen = d.sentences.findIndex((s) => !done(d.answers.sentences[s.id]));
        setIdx(firstOpen < 0 ? 0 : firstOpen);
      } catch (e) {
        setError((e as Error).message);
      }
    })();
  }, []);

  const persist = useCallback(
    (next: Answers) => {
      setAnswers(next);
      setSaved("saving");
      window.clearTimeout(timer.current);
      timer.current = window.setTimeout(async () => {
        try {
          await api(`/api/review/${setName}/answers`, { method: "PUT", json: next });
          setSaved("saved");
        } catch {
          setSaved("error");
        }
      }, 600);
    },
    [setName],
  );

  if (error) return <div className="p-5 text-danger text-sm">{error}</div>;
  if (!setName || sentences.length === 0)
    return <Empty icon={<ClipboardCheck size={26} />} title="No translation review available" />;

  const s = sentences[idx]!;
  const a = answers.sentences[s.id] ?? empty();
  const update = (patch: Partial<SentenceAnswer>) =>
    persist({ ...answers, sentences: { ...answers.sentences, [s.id]: { ...a, ...patch } } });
  const toggleIssue = (key: string, issue: string) => {
    const cur = a.options[key]?.issues ?? [];
    const nextIssues = cur.includes(issue) ? cur.filter((x) => x !== issue) : [...cur, issue];
    update({ options: { ...a.options, [key]: { issues: nextIssues } } });
  };
  const doneCount = sentences.filter((x) => done(answers.sentences[x.id])).length;

  return (
    <div className="p-5 grid gap-4 grid-cols-1 xl:grid-cols-[260px_1fr] max-w-7xl">
      <div className="flex flex-col gap-3">
        <Card title="Translation review" subtitle="Blind: models are shown as A–E in random order">
          <div className="text-sm">
            <b className="tabular">{doneCount}</b> of {sentences.length} sentences reviewed
          </div>
          <div className="h-2 rounded-full bg-meter mt-2 overflow-hidden">
            <div className="h-full bg-ok" style={{ width: `${(doneCount / sentences.length) * 100}%` }} />
          </div>
          <input
            className={cx(inputCls, "w-full mt-3")}
            placeholder="Your name (optional)"
            value={answers.reviewer}
            onChange={(e) => persist({ ...answers, reviewer: e.target.value })}
            aria-label="Reviewer name"
          />
          <div className="text-[11px] mt-2 text-faint">
            {saved === "saving" ? "Saving…" : saved === "saved" ? "All changes saved" : saved === "error" ? "Could not save" : "Changes save automatically"}
          </div>
          <Button
            size="sm"
            className="mt-3 w-full"
            icon={<Eye size={13} />}
            onClick={async () => setSummary(await api<Summary>(`/api/review/${setName}/summary`))}
          >
            Reveal models & scores
          </Button>
        </Card>
        <div className="grid grid-cols-8 gap-1">
          {sentences.map((x, i) => (
            <button
              key={x.id}
              onClick={() => setIdx(i)}
              aria-label={`Sentence ${i + 1}`}
              className={cx(
                "h-7 rounded text-[11px] tabular font-medium",
                i === idx ? "bg-accent text-white" : done(answers.sentences[x.id]) ? "bg-ok/20 text-ok" : "bg-surface-3 text-muted",
              )}
            >
              {i + 1}
            </button>
          ))}
        </div>
      </div>

      <div className="flex flex-col gap-4 min-w-0">
        {summary && (
          <Card title={`Results so far (${summary.reviewed} of ${summary.total} reviewed)`} actions={<Button size="sm" variant="ghost" onClick={() => setSummary(null)}>Hide</Button>}>
            <table className="w-full text-sm">
              <thead className="text-[11px] uppercase tracking-wider text-faint">
                <tr>
                  <th className="text-left py-1">Model</th>
                  <th className="text-right">Best</th>
                  {issues.map((i) => <th key={i} className="text-right">{ISSUE_LABEL[i]}</th>)}
                </tr>
              </thead>
              <tbody>
                {[...summary.models].sort((x, y) => y.best - x.best).map((m) => (
                  <tr key={m.model} className="border-t border-line">
                    <td className="py-1.5 font-medium">{m.model}</td>
                    <td className="text-right tabular">{m.best}</td>
                    {issues.map((i) => <td key={i} className={cx("text-right tabular", m.issues[i] ? "text-warn" : "text-faint")}>{m.issues[i]}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </Card>
        )}

        <Card
          title={`Sentence ${idx + 1} of ${sentences.length}`}
          subtitle={s.passage.replaceAll("_", " ")}
          actions={
            <>
              <Button size="sm" icon={<ChevronLeft size={13} />} disabled={idx === 0} onClick={() => setIdx(idx - 1)}>Previous</Button>
              <Button size="sm" variant="primary" disabled={idx === sentences.length - 1} onClick={() => setIdx(idx + 1)}>
                Next <ChevronRight size={13} />
              </Button>
            </>
          }
        >
          <div className="text-[11px] uppercase tracking-wider text-faint font-medium">English (as recognized from the sermon)</div>
          <p className="text-[17px] leading-relaxed mt-1" translate="no">{s.en}</p>

          <div className="flex flex-col gap-2.5 mt-5">
            {s.options.map((o) => {
              const sel = a.best === o.key;
              const oi = a.options[o.key]?.issues ?? [];
              return (
                <div key={o.key} className={cx("rounded-lg border p-3", sel ? "border-ok bg-ok/10" : "border-line bg-surface-2")}>
                  <div className="flex gap-3">
                    <span className="size-7 rounded-md bg-surface-3 grid place-items-center text-sm font-semibold shrink-0">{o.key}</span>
                    <p className="flex-1 text-[16px] leading-relaxed" lang="ru">{o.ru}</p>
                    <Button size="sm" variant={sel ? "primary" : "secondary"} icon={<Star size={12} />} onClick={() => update({ best: sel ? null : o.key })}>
                      {sel ? "Best" : "Mark best"}
                    </Button>
                  </div>
                  <div className="flex flex-wrap gap-1.5 mt-2 ml-10">
                    {issues.map((i) => (
                      <button
                        key={i}
                        onClick={() => toggleIssue(o.key, i)}
                        aria-pressed={oi.includes(i)}
                        className={cx("h-6 px-2 rounded-md text-[11px] font-medium border", oi.includes(i) ? "border-warn bg-warn/15 text-warn" : "border-line text-muted hover:text-fg")}
                      >
                        {ISSUE_LABEL[i]}
                      </button>
                    ))}
                  </div>
                </div>
              );
            })}
          </div>

          <label className="block mt-5">
            <span className="text-sm font-medium">Your correct translation <span className="text-faint font-normal">(optional, very valuable — becomes the reference for automatic tests)</span></span>
            <textarea className={cx(inputCls, "w-full h-20 py-2 mt-1.5")} lang="ru" value={a.reference} onChange={(e) => update({ reference: e.target.value })} />
          </label>
          <label className="block mt-3">
            <span className="text-sm font-medium">Notes</span>
            <input className={cx(inputCls, "w-full mt-1.5")} value={a.note} onChange={(e) => update({ note: e.target.value })} />
          </label>
          {done(a) && <div className="mt-3"><Badge tone="ok">Reviewed</Badge></div>}
        </Card>
      </div>
    </div>
  );
}
