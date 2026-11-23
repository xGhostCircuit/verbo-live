// AI Accounts (step 14): honest labels. Local AI is the default engine; paid option A (PaidAi.tsx) only runs when
// the operator turns it on. Chat assistants are used by hand only (review pack out, reply in). Nothing signs in anywhere.
import { useEffect, useState } from "react";
import { Download, Eye, Check } from "lucide-react";
import { api, token } from "../lib/api";
import type { ModelListing } from "../lib/types";
import { Badge, Button, Card, Field, cx, inputCls } from "./ui";
import { PaidAiPanel } from "./PaidAi";

interface SessionRow {
  session_id: string;
  name: string;
  started_ms: number;
}
interface Change {
  n: number;
  thought_id: string | null;
  en: string;
  old: string;
  new: string;
  why: string;
  problem: string | null;
}

function ManualReview() {
  const [sessions, setSessions] = useState<SessionRow[]>([]);
  const [sel, setSel] = useState("");
  const [reply, setReply] = useState("");
  const [changes, setChanges] = useState<Change[] | null>(null);
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    api<{ sessions: SessionRow[] }>("/api/sessions")
      .then((r) => {
        setSessions(r.sessions);
        if (r.sessions[0]) setSel(r.sessions[0].session_id);
      })
      .catch(() => {});
  }, []);

  const download = async () => {
    const r = await fetch(`/api/sessions/${sel}/review-pack.txt`, {
      headers: { "x-operator-token": token() },
    });
    if (!r.ok) return setMsg({ ok: false, text: `Could not make the review pack (${r.status}).` });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(await r.blob());
    a.download = `${sel}-review-pack.txt`;
    a.click();
    URL.revokeObjectURL(a.href);
  };
  const send = async (applyIt: boolean) => {
    setBusy(true);
    setMsg(null);
    try {
      const r = await api<{ changes: Change[]; applied: number; usable: number }>(
        `/api/sessions/${sel}/review-import`,
        { method: "POST", json: { reply, apply: applyIt } },
      );
      setChanges(r.changes);
      if (applyIt) {
        setMsg({
          ok: true,
          text: `Applied ${r.applied} correction(s). The earlier Russian stays in the history.`,
        });
        setReply("");
      } else if (r.changes.length === 0) {
        setMsg({ ok: true, text: "No corrections found in the reply." });
      }
    } catch (e) {
      setMsg({ ok: false, text: (e as Error).message });
    } finally {
      setBusy(false);
    }
  };
  const usable = changes?.filter((c) => !c.problem).length ?? 0;

  return (
    <>
      <Field label="1. Session" hint="Pick a session that has Russian translations.">
        <select className={cx(inputCls, "w-80")} value={sel} onChange={(e) => setSel(e.target.value)}>
          {sessions.length === 0 && <option value="">No sessions yet</option>}
          {sessions.map((s) => (
            <option key={s.session_id} value={s.session_id}>
              {s.name} · {new Date(s.started_ms).toLocaleString()}
            </option>
          ))}
        </select>
      </Field>
      <Field
        label="2. Review pack"
        hint="A text file with instructions and every sentence pair, numbered. Paste it into Claude or ChatGPT yourself, or give it to a person."
      >
        <Button icon={<Download size={14} />} disabled={!sel} className="self-start" onClick={download}>
          Download review pack
        </Button>
      </Field>
      <Field
        label="3. Paste the reply"
        hint='Only lines like {"n": 12, "ru": "…", "why": "…"} are read; everything else is ignored. Nothing changes until you press Apply.'
      >
        <div className="flex flex-col gap-2 w-full max-w-2xl">
          <textarea
            className={cx(inputCls, "h-32 font-mono text-xs py-2")}
            value={reply}
            aria-label="Reviewer reply"
            onChange={(e) => {
              setReply(e.target.value);
              setChanges(null);
            }}
          />
          <div className="flex gap-2">
            <Button
              icon={<Eye size={14} />}
              disabled={!sel || !reply.trim() || busy}
              onClick={() => send(false)}
            >
              Preview
            </Button>
            <Button
              variant="primary"
              icon={<Check size={14} />}
              disabled={!changes || usable === 0 || busy}
              onClick={() => send(true)}
            >
              Apply {usable || ""} correction{usable === 1 ? "" : "s"}
            </Button>
          </div>
          {changes?.map((c, i) => (
            <div key={i} className="rounded-lg border border-line bg-surface-2 px-3 py-2 text-xs">
              <div className="flex gap-2 items-center">
                <span className="font-semibold">n={c.n}</span>
                {c.problem ? (
                  <Badge tone="warn">{c.problem}</Badge>
                ) : (
                  <Badge tone="accent">Will be applied</Badge>
                )}
                {c.why && <span className="text-muted">{c.why}</span>}
              </div>
              {c.en && <div className="text-muted mt-1">EN: {c.en}</div>}
              {c.old && <div className="mt-0.5 line-through text-faint">RU: {c.old}</div>}
              <div className="mt-0.5">RU: {c.new}</div>
            </div>
          ))}
          {msg && <div className={msg.ok ? "text-sm text-ok" : "text-sm text-danger"}>{msg.text}</div>}
        </div>
      </Field>
    </>
  );
}

export function AiAccountsPanel() {
  const [models, setModels] = useState<ModelListing | null>(null);
  useEffect(() => {
    api<ModelListing>("/api/models/manager")
      .then(setModels)
      .catch(() => {});
  }, []);
  const parts = models?.readiness.parts.filter(
    (p) => p.role === "speech recognition" || p.role === "translation",
  );
  return (
    <div className="grid gap-4">
      <PaidAiPanel />
      <Card
        title="AI Accounts"
        subtitle="Which AI does the work. By default everything runs on this computer and nothing is sent anywhere; paid AI (below) only runs if you turn it on."
        bodyClass="py-0"
      >
        <Field
          label="Local AI Engine"
          hint="Speech recognition, translation and the voice run on this computer. Free, private, works without internet."
        >
          <div className="flex flex-col gap-1 text-sm">
            <div className="flex gap-2">
              <Badge tone="ok">Local default</Badge>
              <Badge tone="accent">Always ready as backup</Badge>
            </div>
            {parts?.map((p) => (
              <div key={p.role} className="text-xs text-muted">
                {p.role}: {p.name} {p.ready ? "" : "(download needed — Models)"}
              </div>
            ))}
          </div>
        </Field>
        <Field
          label="Claude / ChatGPT (your own account)"
          hint="ChurchTranslate never signs in to chat websites, never reads their cookies and never sends them anything. You can use them by hand to review a finished session (below)."
        >
          <div className="flex gap-2">
            <Badge>Optional</Badge>
            <Badge>Manual review only</Badge>
          </div>
        </Field>
      </Card>
      <Card
        title="Review a session by hand"
        subtitle="Download → paste into an AI chat or give to a person → paste the reply back → check → apply. The English is never changed."
        bodyClass="py-0"
      >
        <ManualReview />
      </Card>
    </div>
  );
}
