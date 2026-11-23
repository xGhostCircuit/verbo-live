import { useEffect, useState } from "react";
import { Check, Download, History, Pencil, X } from "lucide-react";
import { api, download } from "../lib/api";
import { fmtDuration } from "../lib/live";
import type { Segment, ThoughtTranslation } from "../lib/types";
import { Badge, Button, Card, Empty, cx, inputCls } from "../components/ui";
import { AttentionItem, FlagBadges, ruText } from "../components/Attention";

interface SessionRow {
  session_id: string;
  name: string;
  source: string;
  asr_model: string;
  started_ms: number;
  ended_ms: number | null;
  status: string;
  segments: number;
}

const STATUS_TONE: Record<string, "live" | "ok" | "warn" | "danger" | "neutral"> = {
  live: "live",
  ended: "ok",
  interrupted: "warn",
  failed: "danger",
};

export default function Sessions() {
  const [rows, setRows] = useState<SessionRow[]>([]);
  const [sel, setSel] = useState<string | null>(null);
  const [segs, setSegs] = useState<Segment[]>([]);
  const [trs, setTrs] = useState<ThoughtTranslation[]>([]);
  const [view, setView] = useState<"en" | "ru" | "both">("en");
  const [error, setError] = useState<string | null>(null);
  const [editing, setEditing] = useState<string | null>(null);
  const [draft, setDraft] = useState("");
  const [reason, setReason] = useState("");

  const saveCorrection = async (s: Segment) => {
    try {
      const r = await api<{ segment: Segment }>(`/api/sessions/${s.session_id}/segments/${s.segment_id}/revisions`, {
        json: { text: draft, reason },
      });
      setSegs((xs) => xs.map((x) => (x.segment_id === s.segment_id ? r.segment : x)));
      setEditing(null);
    } catch (e) {
      setError((e as Error).message);
    }
  };

  useEffect(() => {
    api<{ sessions: SessionRow[] }>("/api/sessions")
      .then((r) => setRows(r.sessions))
      .catch((e) => setError(e.message));
  }, []);

  useEffect(() => {
    if (!sel) return;
    api<{ segments: Segment[] }>(`/api/sessions/${sel}/segments`)
      .then((r) => setSegs(r.segments))
      .catch((e) => setError(e.message));
    api<{ translations: ThoughtTranslation[] }>(`/api/sessions/${sel}/translations`)
      .then((r) => setTrs(r.translations))
      .catch((e) => setError(e.message));
  }, [sel]);

  const current = rows.find((r) => r.session_id === sel);

  return (
    <div className="p-5 grid gap-4 grid-cols-1 lg:grid-cols-[380px_1fr]">
      <Card title="Session history" subtitle="Stored only on this computer" bodyClass="p-2 flex flex-col gap-1">
        {error && <div className="text-sm text-danger p-2">{error}</div>}
        {rows.length === 0 && <Empty icon={<History size={26} />} title="No sessions yet" />}
        {rows.map((r) => (
          <button
            key={r.session_id}
            onClick={() => setSel(r.session_id)}
            className={cx(
              "text-left rounded-lg px-3 py-2.5 transition-colors",
              sel === r.session_id ? "bg-accent-soft" : "hover:bg-surface-3",
            )}
          >
            <div className="flex items-center gap-2">
              <span className="text-sm font-medium flex-1 truncate">{r.name}</span>
              <Badge tone={STATUS_TONE[r.status] ?? "neutral"}>{r.status}</Badge>
            </div>
            <div className="text-[11px] text-muted mt-0.5 tabular">
              {new Date(r.started_ms).toLocaleString()} · {r.segments} segments
              {r.ended_ms ? ` · ${fmtDuration((r.ended_ms - r.started_ms) / 1000)}` : ""}
            </div>
          </button>
        ))}
      </Card>

      <Card
        title={current?.name ?? "Transcript"}
        subtitle={current ? `${current.source} · ${current.asr_model}` : "Select a session"}
        actions={
          current && (
            <>
              <div className="flex rounded-lg border border-line p-0.5 bg-surface-2 mr-2" role="radiogroup" aria-label="Language view">
                {([["en", "English"], ["ru", "Русский"], ["both", "Both"]] as const).map(([k, label]) => (
                  <button
                    key={k}
                    role="radio"
                    aria-checked={view === k}
                    onClick={() => setView(k)}
                    className={cx("h-7 px-2.5 rounded-md text-xs font-medium", view === k ? "bg-surface-3 text-fg" : "text-muted")}
                  >
                    {label}
                  </button>
                ))}
              </div>
              {(view === "en" ? (["txt", "srt", "vtt", "json"] as const) : (["txt", "srt", "vtt"] as const)).map((f) => (
                <Button
                  key={f}
                  size="sm"
                  icon={<Download size={12} />}
                  onClick={() =>
                    download(`/api/sessions/${current.session_id}/export.${f}?lang=${view}`, `${current.name}-${view}.${f}`)
                  }
                >
                  {f.toUpperCase()}
                </Button>
              ))}
            </>
          )
        }
        bodyClass="max-h-[calc(100vh-180px)] overflow-auto"
      >
        {!current ? (
          <Empty icon={<History size={26} />} title="Choose a session to read its transcript" />
        ) : view !== "en" ? (
          trs.length === 0 ? (
            <div className="text-sm text-muted">No translations saved for this session.</div>
          ) : (
            <div className="flex flex-col gap-4 text-[15px] leading-relaxed">
              {trs.map((t) => (
                <div key={t.thought_id} className="flex gap-3">
                  <span className="text-[11px] font-mono text-faint pt-1 w-12 shrink-0 tabular">{fmtDuration(t.start_s)}</span>
                  <div className="flex-1">
                    {t.status === "translated" && t.needs_attention ? (
                      <AttentionItem t={t} onDone={(nt) => setTrs((xs) => xs.map((x) => (x.thought_id === nt.thought_id ? nt : x)))} />
                    ) : t.status === "translated" ? (
                      <div lang="ru">
                        {ruText(t)}
                        <FlagBadges t={t} />
                      </div>
                    ) : (
                      <div className="text-danger text-sm">Translation {t.status} — {t.error ?? "not completed"}</div>
                    )}
                    {view === "both" && <div className="text-muted text-sm mt-1" translate="no">{t.en_text}</div>}
                  </div>
                </div>
              ))}
            </div>
          )
        ) : segs.length === 0 ? (
          <div className="text-sm text-muted">No saved segments (transcript saving may be off).</div>
        ) : (
          <div className="text-[15px] leading-relaxed">
            {segs.map((s) => (
              <div key={s.segment_id} className={cx("group flex gap-3", s.paragraph_start && s.sequence > 0 && "mt-4")}>
                <span className="text-[11px] font-mono text-faint pt-1 w-12 shrink-0 tabular">{fmtDuration(s.start_s)}</span>
                {editing === s.segment_id ? (
                  <div className="flex-1 flex flex-col gap-2 py-1">
                    <textarea
                      className={cx(inputCls, "h-20 py-2 w-full")}
                      value={draft}
                      onChange={(e) => setDraft(e.target.value)}
                      aria-label="Corrected text"
                      autoFocus
                    />
                    <div className="flex items-center gap-2">
                      <input
                        className={cx(inputCls, "h-8 flex-1 text-xs")}
                        placeholder="Reason (optional), e.g. name spelling"
                        value={reason}
                        onChange={(e) => setReason(e.target.value)}
                        aria-label="Reason for correction"
                      />
                      <Button size="sm" variant="primary" icon={<Check size={12} />} onClick={() => saveCorrection(s)} disabled={!draft.trim()}>
                        Save correction
                      </Button>
                      <Button size="sm" variant="ghost" icon={<X size={12} />} onClick={() => setEditing(null)}>
                        Cancel
                      </Button>
                    </div>
                    <div className="text-[11px] text-faint">The original recognized text is kept in history; corrections are added as revisions.</div>
                  </div>
                ) : (
                  <>
                    <span className="flex-1" translate="no">
                      {s.revisions && s.revisions.length > 0 ? (
                        <span title={`Originally recognized: “${s.verbatim_text}”`}>
                          {s.effective_text} <Badge tone="accent">corrected</Badge>
                        </span>
                      ) : (
                        s.words.map((w, i) => (
                          <span key={i} className={cx(w.low_confidence && "underline decoration-warn decoration-2 underline-offset-4")}>
                            {w.text}{" "}
                          </span>
                        ))
                      )}
                    </span>
                    <button
                      className="opacity-0 group-hover:opacity-100 focus:opacity-100 text-faint hover:text-fg self-start pt-1"
                      aria-label="Correct this sentence"
                      title="Correct this sentence"
                      onClick={() => {
                        setEditing(s.segment_id);
                        setDraft(s.effective_text ?? s.readable_text);
                        setReason("");
                      }}
                    >
                      <Pencil size={13} />
                    </button>
                  </>
                )}
              </div>
            ))}
          </div>
        )}
      </Card>
    </div>
  );
}
