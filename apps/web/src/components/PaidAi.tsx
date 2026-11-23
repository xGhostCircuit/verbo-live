// Paid AI (owner 2026-11-19). Names (owner 2026-11-22: "Plan A / Plan B" not professional): "Precision" (cloud_chain,
// was option B: OpenAI hears with the church-word list, Claude translates with the glossary and exact Bible verses, our
// voices speak; the main choice of the church editions) and "Instant" (openai_voice, was option A: OpenAI live voice).
// The free local AI is the backup. Keys are write-only here: only "saved" and the last 4 characters ever come back from the server.
import { useEffect, useState } from "react";
import { KeyRound, ShieldCheck, Trash2 } from "lucide-react";
import { api } from "../lib/api";
import type { PaidInfo } from "../lib/types";
import { Badge, Button, Card, Field, Switch, cx, inputCls } from "./ui";

type Engine = "local" | "openai_voice" | "cloud_chain";
type Provider = "openai" | "anthropic";
type BTranslator = "claude" | "openai";

const ENGINES: { id: Engine; title: string; hint: string }[] = [
  {
    id: "cloud_chain",
    title: "Precision (paid, recommended)",
    hint: "OpenAI hears the speaker with your church-word list; Claude translates with your glossary and exact Bible verses; your own voice (Ксения, or the English voice) speaks. Text ready about 1.5 s after each sentence (measured on our test clips), then the voice. Russian → English waits for whole sentences. Needs an OpenAI key (and a Claude key when Claude translates). Both directions. About $1 per hour.",
  },
  {
    id: "openai_voice",
    title: "Instant (paid)",
    hint: "OpenAI's live voice (GPT-Live, the voice model of the ChatGPT app) as a live interpreter: fluent speech in one fixed voice, about 2–6 s behind the speaker (measured on our test clips). Knows the main church words; exact Bible verses are not guaranteed, and it cannot learn your glossary. English → Russian and Russian → English. About $3 per hour.",
  },
  {
    id: "local",
    title: "Free local AI",
    hint: "Runs on this computer, free, works without internet. Your glossary and exact Bible verses.",
  },
];

const PROVIDERS: { id: Provider; label: string; placeholder: string; check: string; hint: string }[] = [
  {
    id: "openai",
    label: "OpenAI API key",
    placeholder: "sk-proj-…",
    check: "/api/paid/check",
    hint: "Precision and Instant. Kept only on this computer (Mac: Keychain). Never shown again, never in settings backups or installers. Each church uses its own key.",
  },
  {
    id: "anthropic",
    label: "Claude API key",
    placeholder: "sk-ant-…",
    check: "/api/paid/check/anthropic",
    hint: "Precision when Claude translates. Kept only on this computer (Mac: Keychain), like the OpenAI key.",
  },
];

export function PaidAiPanel() {
  const [info, setInfo] = useState<PaidInfo | null>(null);
  const [engine, setEngine] = useState<Engine>("local");
  const [limit, setLimit] = useState("0");
  const [bTr, setBTr] = useState<BTranslator>("claude");
  const [backup, setBackup] = useState(true);
  const [keys, setKeys] = useState<Record<Provider, string>>({ openai: "", anthropic: "" });
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const [busy, setBusy] = useState(false);

  const load = () =>
    Promise.all([
      api<PaidInfo>("/api/paid"),
      api<{
        settings: {
          paid_ai: {
            engine: Engine;
            monthly_limit_usd: number;
            b_translator: BTranslator;
            local_backup: boolean;
          };
        };
      }>("/api/settings"),
    ])
      .then(([p, s]) => {
        setInfo(p);
        setEngine(s.settings.paid_ai.engine);
        setLimit(String(s.settings.paid_ai.monthly_limit_usd));
        setBTr(s.settings.paid_ai.b_translator);
        setBackup(s.settings.paid_ai.local_backup);
      })
      .catch((e) => setMsg({ ok: false, text: (e as Error).message }));
  useEffect(() => {
    void load();
  }, []);

  const run = async (f: () => Promise<unknown>, ok?: string) => {
    setBusy(true);
    setMsg(null);
    try {
      await f();
      if (ok) setMsg({ ok: true, text: ok });
      await load();
    } catch (e) {
      setMsg({ ok: false, text: (e as Error).message });
    } finally {
      setBusy(false);
    }
  };
  const save = (patch: {
    engine?: Engine;
    monthly_limit_usd?: number;
    b_translator?: BTranslator;
    local_backup?: boolean;
  }) => run(() => api("/api/settings", { method: "PATCH", json: { paid_ai: patch } }), "Saved.");

  const st = info?.status;
  const limitNum = Number(limit);

  return (
    <Card
      title="Paid AI (optional)"
      subtitle="Off by default. With paid AI, the free local AI is ready as the backup (unless you turn it off below): if the internet or OpenAI drops, it speaks at once; when the connection is back, OpenAI takes over again by itself."
      bodyClass="py-0"
    >
      <Field
        label="Translation engine"
        hint="Applies from the next Start session. During a service, Live Studio has a “Switch to free local” button (when the backup is on)."
      >
        <div className="flex flex-col gap-2 w-full max-w-2xl">
          {ENGINES.map((e) => (
            <label
              key={e.id}
              className={cx(
                "flex gap-3 rounded-lg border px-3 py-2 cursor-pointer",
                engine === e.id ? "border-accent bg-surface-2" : "border-line",
              )}
            >
              <input
                type="radio"
                name="engine"
                className="mt-1"
                checked={engine === e.id}
                disabled={busy}
                onChange={() => {
                  setEngine(e.id);
                  void save({ engine: e.id });
                }}
              />
              <span className="flex flex-col">
                <span className="text-sm font-medium">{e.title}</span>
                <span className="text-xs text-muted">{e.hint}</span>
              </span>
            </label>
          ))}
          {engine === "cloud_chain" && (
            <div className="flex flex-col gap-1 pl-7">
              <span className="text-xs text-muted">Precision — who writes the translation:</span>
              {(
                [
                  ["claude", "Claude Haiku (default) — needs the Claude key"],
                  ["openai", "OpenAI gpt-6-luna — uses the OpenAI key only"],
                ] as const
              ).map(([id, label]) => (
                <label key={id} className="flex gap-2 items-center text-sm cursor-pointer">
                  <input
                    type="radio"
                    name="b_translator"
                    checked={bTr === id}
                    disabled={busy}
                    onChange={() => {
                      setBTr(id);
                      void save({ b_translator: id });
                    }}
                  />
                  {label}
                </label>
              ))}
            </div>
          )}
        </div>
      </Field>

      {engine !== "local" && (
        <Field
          label="Free local AI as backup"
          hint={
            backup
              ? "On (recommended): the free local AI runs beside the paid AI and speaks at once if the internet, OpenAI or Claude stops; when the connection is back, the paid AI takes over again. Needs the computer and AI models of the free AI."
              : "Off: paid AI only. No local speech recognition or translation is loaded or used, so a much smaller computer is enough (Precision still uses this computer's voice). If the connection is lost, nothing is translated until it is back: Live Studio warns at once and the session notes the missed time."
          }
        >
          <div className="flex items-center gap-3">
            <Switch
              checked={backup}
              disabled={busy}
              label="Free local AI as backup"
              onChange={(v) => {
                setBackup(v);
                void save({ local_backup: v });
              }}
            />
            {backup ? (
              <Badge tone="ok">Backup on</Badge>
            ) : (
              <Badge tone="warn">Paid AI only — no backup</Badge>
            )}
          </div>
        </Field>
      )}

      <details className="py-3 border-b border-line text-sm">
        <summary className="cursor-pointer font-medium">How to get your keys (step by step)</summary>
        <div className="flex flex-col gap-3 mt-2 text-muted max-w-2xl">
          <div>
            <div className="font-medium text-fg">OpenAI key (Precision and Instant)</div>
            <ol className="list-decimal pl-5">
              <li>Go to platform.openai.com and sign in (or create an account).</li>
              <li>
                Settings → Billing: add a payment method and a small credit (for example $10). Turn Auto
                recharge off, or give it a maximum.
              </li>
              <li>
                Create a Project for your church. In the project: Limits → Edit spend limit → set a monthly
                limit and turn on “Enforce a hard limit” (without it OpenAI only sends an email).
              </li>
              <li>
                API keys → Create new secret key → choose that project → copy the key (starts with sk-). It is
                shown only once; keep it private.
              </li>
            </ol>
          </div>
          <div>
            <div className="font-medium text-fg">Claude key (Precision when Claude translates)</div>
            <ol className="list-decimal pl-5">
              <li>Go to platform.claude.com (Claude Console) and sign in (or create an account).</li>
              <li>Billing: add a payment method and a small credit (for example $5).</li>
              <li>
                Workspaces → create one for your church → Spend limits → set a monthly limit (the Default
                workspace cannot have its own limit).
              </li>
              <li>
                API keys → Create key → choose that workspace → copy it (starts with sk-ant-). If you give the
                key an expiry date, write it down: after it, the app quietly uses the free AI.
              </li>
            </ol>
          </div>
          <div>
            <div className="font-medium text-fg">Then, here</div>
            <ol className="list-decimal pl-5">
              <li>Paste each key → Save key → Check key (free).</li>
              <li>Set the monthly spending limit (it starts at $0, and at $0 paid AI never runs).</li>
              <li>Choose Precision or Instant above. It applies from the next Start session.</li>
              <li>
                To stop using a key: Remove it here, then delete (revoke) it on the OpenAI or Claude website.
                Never paste a key into an email, a chat or a public post.
              </li>
              <li>
                The same steps, and the free setup, are in “How to set up free and paid AI.txt” next to the
                installer.
              </li>
            </ol>
          </div>
        </div>
      </details>

      {PROVIDERS.map((pr) => {
        const saved = info?.keys[pr.id];
        const value = keys[pr.id];
        return (
          <Field key={pr.id} label={pr.label} hint={pr.hint}>
            <div className="flex flex-col gap-2 w-full max-w-xl">
              <div className="flex gap-2 items-center">
                {saved?.saved ? (
                  <Badge tone="ok">{`Saved · ends with …${saved.ends_with ?? ""}`}</Badge>
                ) : (
                  <Badge tone="warn">No key on this computer</Badge>
                )}
                {saved?.saved && (
                  <>
                    <Button
                      icon={<ShieldCheck size={14} />}
                      disabled={busy}
                      onClick={() =>
                        run(async () => {
                          const r = await api<{ ok: boolean; message: string }>(pr.check, {
                            method: "POST",
                          });
                          setMsg({ ok: r.ok, text: r.message });
                        })
                      }
                    >
                      Check key (free)
                    </Button>
                    <Button
                      icon={<Trash2 size={14} />}
                      disabled={busy}
                      onClick={() =>
                        run(
                          () => api(`/api/paid/key/${pr.id}`, { method: "DELETE" }),
                          "Key removed from this computer.",
                        )
                      }
                    >
                      Remove
                    </Button>
                  </>
                )}
              </div>
              <div className="flex gap-2">
                <input
                  className={cx(inputCls, "flex-1 font-mono text-xs")}
                  type="password"
                  autoComplete="off"
                  placeholder={saved?.saved ? "Paste a new key to replace it" : pr.placeholder}
                  value={value}
                  aria-label={pr.label}
                  onChange={(e) => setKeys((k) => ({ ...k, [pr.id]: e.target.value }))}
                />
                <Button
                  variant="primary"
                  icon={<KeyRound size={14} />}
                  disabled={busy || value.trim().length < 20}
                  onClick={() =>
                    run(async () => {
                      await api("/api/paid/key", {
                        method: "PUT",
                        json: { provider: pr.id, key: value.trim() },
                      });
                      setKeys((k) => ({ ...k, [pr.id]: "" }));
                    }, "Key saved on this computer.")
                  }
                >
                  Save key
                </Button>
              </div>
            </div>
          </Field>
        );
      })}

      <Field
        label="Monthly spending limit"
        hint="The app counts what it sends (Instant: $0.05 per minute ≈ $3 per hour; Precision: $0.017 per minute + Claude ≈ $1 per hour) and switches to the free local AI at the limit. $0 = paid AI never runs. Also set a budget in your OpenAI account."
      >
        <div className="flex flex-col gap-1">
          <div className="flex gap-2 items-center">
            <span className="text-sm">$</span>
            <input
              className={cx(inputCls, "w-24")}
              inputMode="decimal"
              value={limit}
              aria-label="Monthly spending limit in dollars"
              onChange={(e) => setLimit(e.target.value)}
            />
            <Button
              disabled={busy || !Number.isFinite(limitNum) || limitNum < 0 || limitNum > 1000}
              onClick={() => save({ monthly_limit_usd: limitNum })}
            >
              Save limit
            </Button>
          </div>
          {st && (
            <div className="text-xs text-muted">
              {`This month: $${st.month.usd.toFixed(2)} (${st.month.openai_minutes} min) of $${st.limit_usd.toFixed(2)}`}
            </div>
          )}
        </div>
      </Field>
      {msg && <div className={cx("text-sm pb-3", msg.ok ? "text-ok" : "text-danger")}>{msg.text}</div>}
    </Card>
  );
}
