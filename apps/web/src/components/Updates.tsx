// In-app updates (owner 2026-11-20): every edition shows its version and an Update button, with "Update available"
// right below it. Updates are signed by the owner, unpack beside the running version (AI models, settings and keys
// are never touched) and are refused while a service runs. A version that does not start well rolls back by itself.
import { useCallback, useEffect, useState } from "react";
import { Download, MessageCircle, RefreshCw, RotateCcw, Undo2 } from "lucide-react";
import { api, ApiError } from "../lib/api";
import type { UpdateStatus } from "../lib/types";
import { Badge, Button, Card, Field, Switch } from "./ui";

export function useUpdates() {
  const [s, setS] = useState<UpdateStatus | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const load = useCallback(() => {
    api<UpdateStatus>("/api/update/status").then(setS, () => undefined);
  }, []);
  useEffect(() => {
    load();
    const busy = s?.phase === "downloading" || s?.phase === "installing" || s?.phase === "checking";
    const t = setInterval(load, busy ? 1000 : 60000);
    return () => clearInterval(t);
  }, [load, s?.phase]);
  const act = async (path: string, json?: unknown) => {
    setErr(null);
    try {
      const r = await api<UpdateStatus>(path, { method: "POST", json: json ?? {} });
      if (r && "version" in r) setS(r);
      else load();
    } catch (e) {
      setErr(e instanceof ApiError ? e.message : "Something went wrong.");
      load();
    }
  };
  return { s, err, act, load };
}

/** Compact box (Settings sidebar): version, Update button, and "Update available" below it. */
/** Questions, ideas and feedback (owner 2026-11-20): GitHub Discussions, so nobody's email is shown. */
export const DISCUSSIONS = "https://github.com/xGhostCircuit/verbo-live/discussions";

function AskLink({ className }: { className?: string }) {
  return (
    <a
      className={`inline-flex items-center gap-1.5 text-accent hover:underline ${className ?? ""}`}
      href={DISCUSSIONS}
      target="_blank"
      rel="noreferrer"
    >
      <MessageCircle size={13} />
      Questions & ideas
    </a>
  );
}

export function UpdateBox({ onOpen }: { onOpen: () => void }) {
  const { s, err, act } = useUpdates();
  if (!s) return null;
  const working = s.phase === "checking" || s.phase === "downloading" || s.phase === "installing";
  return (
    <div className="rounded-lg border border-line bg-surface px-3 py-2.5 flex flex-col gap-2 text-xs">
      <button className="text-left" onClick={onOpen}>
        <span className="font-medium text-sm">Verbo Live</span>{" "}
        <span className="text-muted">{s.version}</span>
      </button>
      {s.phase === "ready" ? (
        <Button
          size="sm"
          variant="primary"
          icon={<RotateCcw size={13} />}
          disabled={!!s.busy}
          onClick={() => void act("/api/update/restart")}
        >
          Restart now
        </Button>
      ) : s.available && !s.available.needs_installer ? (
        <Button
          size="sm"
          variant="primary"
          icon={<Download size={13} />}
          disabled={!!s.busy || working || !!s.off}
          onClick={() => void act("/api/update/install")}
        >
          {s.phase === "downloading" ? `Downloading ${Math.round(s.progress * 100)}%` : "Update"}
        </Button>
      ) : (
        <Button
          size="sm"
          icon={<RefreshCw size={13} />}
          disabled={working || !!s.off}
          onClick={() => void act("/api/update/check")}
        >
          {s.phase === "checking" ? "Checking…" : "Check for updates"}
        </Button>
      )}
      {s.available ? (
        <button className="text-left text-accent font-medium" onClick={onOpen}>
          Update available: <span>v{s.available.version}</span>
        </button>
      ) : s.off ? (
        <span className="text-faint">{s.off}</span>
      ) : s.last_checked ? (
        <span className="text-faint">Up to date</span>
      ) : null}
      {s.phase === "ready" && <span className="text-ok">Installed. Restart to use it.</span>}
      {s.busy && (s.available || s.phase === "ready") && <span className="text-warn">{s.busy}</span>}
      {(err ?? (s.phase === "error" ? s.error : null)) && (
        <span className="text-danger">{err ?? s.error}</span>
      )}
      <AskLink className="pt-1 border-t border-line" />
    </div>
  );
}

/** Full panel: Settings → About & updates. */
export function UpdatesPanel() {
  const { s, err, act } = useUpdates();
  if (!s)
    return (
      <Card title="About & updates">
        <p className="p-4 text-sm text-muted">Loading…</p>
      </Card>
    );
  const a = s.available;
  const working = s.phase === "checking" || s.phase === "downloading" || s.phase === "installing";
  const ru = document.documentElement.lang === "ru";
  return (
    <Card title="About & updates" subtitle="Your version, new versions, and going back">
      <div className="px-4">
        <Field label="This version">
          <div className="flex flex-wrap items-center gap-2 text-sm">
            <span className="font-medium">Verbo Live {s.version}</span>
            <Badge>{s.edition_name ?? "Developer copy"}</Badge>
            {s.from_update && <Badge tone="accent">installed by update</Badge>}
          </div>
        </Field>
        <Field
          label="Questions & ideas"
          hint="Ask for help, suggest a feature or tell us how it works in your church. Opens GitHub Discussions in your browser (a free GitHub account is needed to write)."
        >
          <AskLink className="text-sm" />
        </Field>
        {s.rolled_back && (
          <Field label="Went back">
            <p className="text-sm text-warn">
              Version <span>{s.rolled_back}</span> did not start well, so this computer went back to the
              version before it by itself. Nothing was lost.
            </p>
          </Field>
        )}
        <Field
          label="Updates"
          hint="Updates bring the new app only: your AI models, settings, keys, Bible and phone link stay as they are. Never during a service."
        >
          <div className="flex flex-col gap-2 text-sm">
            {s.off ? (
              <p className="text-muted">{s.off}</p>
            ) : a ? (
              <>
                <p className="font-medium text-accent">
                  Update available: <span>v{a.version}</span>
                </p>
                {(ru ? a.notes_ru || a.notes : a.notes) && (
                  <pre className="whitespace-pre-wrap font-sans text-sm text-muted bg-surface-2 rounded-lg p-3">
                    {ru ? a.notes_ru || a.notes : a.notes}
                  </pre>
                )}
                {a.needs_installer ? (
                  <p className="text-warn">
                    This version needs the new full installer (it brings new parts). Download it and install
                    it over this one: your models, settings and keys stay.
                    {(a.installer.mac ?? a.installer.windows) && (
                      <>
                        {" "}
                        <a
                          className="text-accent underline"
                          href={a.installer.mac ?? a.installer.windows}
                          target="_blank"
                          rel="noreferrer"
                        >
                          Download the installer
                        </a>
                      </>
                    )}
                  </p>
                ) : s.phase === "ready" ? (
                  <div className="flex items-center gap-3">
                    <Button
                      variant="primary"
                      icon={<RotateCcw size={14} />}
                      disabled={!!s.busy}
                      onClick={() => void act("/api/update/restart")}
                    >
                      Restart now
                    </Button>
                    <span className="text-ok">Installed. Restart to use it.</span>
                  </div>
                ) : (
                  <div className="flex items-center gap-3">
                    <Button
                      variant="primary"
                      icon={<Download size={14} />}
                      disabled={!!s.busy || working}
                      onClick={() => void act("/api/update/install")}
                    >
                      {s.phase === "downloading"
                        ? `Downloading ${Math.round(s.progress * 100)}%`
                        : s.phase === "installing"
                          ? "Installing…"
                          : "Update"}
                    </Button>
                  </div>
                )}
              </>
            ) : (
              <p className="text-muted">
                {s.last_checked ? "You have the newest version." : "Not checked yet."}
              </p>
            )}
            {s.phase === "ready" && !a && (
              <div className="flex items-center gap-3">
                <Button
                  variant="primary"
                  icon={<RotateCcw size={14} />}
                  disabled={!!s.busy}
                  onClick={() => void act("/api/update/restart")}
                >
                  Restart now
                </Button>
                <span className="text-ok">Restart to finish.</span>
              </div>
            )}
            {s.busy && <p className="text-warn">{s.busy}</p>}
            {(err ?? (s.phase === "error" ? s.error : null)) && (
              <p className="text-danger">{err ?? s.error}</p>
            )}
            {!s.off && (
              <div className="flex items-center gap-3">
                <Button
                  size="sm"
                  icon={<RefreshCw size={13} />}
                  disabled={working}
                  onClick={() => void act("/api/update/check")}
                >
                  {s.phase === "checking" ? "Checking…" : "Check for updates"}
                </Button>
                {s.last_checked && (
                  <span className="text-xs text-faint">
                    Last checked <span>{new Date(s.last_checked * 1000).toLocaleString()}</span>
                  </span>
                )}
              </div>
            )}
          </div>
        </Field>
        {!s.off && (
          <Field
            label="Check automatically"
            hint="When this computer starts the app, and once a day. Only looks; it never installs by itself."
          >
            <Switch
              checked={s.auto_check}
              label="Check automatically"
              onChange={(v) => void act("/api/update/auto", { on: v })}
            />
          </Field>
        )}
        {s.can_go_back && (
          <Field
            label="Go back"
            hint="If the new version has a problem: go back to the version before it (after a restart)."
          >
            <Button
              icon={<Undo2 size={14} />}
              disabled={!!s.busy}
              onClick={() => void act("/api/update/go-back")}
            >
              {s.previous ? (
                <>
                  Go back to <span>{s.previous}</span>
                </>
              ) : (
                "Go back to the installed version"
              )}
            </Button>
          </Field>
        )}
      </div>
    </Card>
  );
}
