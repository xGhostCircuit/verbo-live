// Live Studio: who the church hears now — paid Instant (OpenAI live voice), Precision (cloud + church words) or the
// free local AI — and a button to switch during the service (owner 2026-11-19). Shown only when paid AI was chosen.
import { useState } from "react";
import { api } from "../lib/api";
import { useLive } from "../lib/live";
import { Badge, Button, Card } from "./ui";

const STATE_TEXT: Record<string, string> = {
  connecting: "Connecting…",
  live: "Connected",
  offline: "Internet, OpenAI or Claude not available — trying again",
  limit: "Monthly spending limit reached",
  stopped: "Stopped",
  off: "Not running",
};

function clock(s: number): string {
  const t = Math.max(0, Math.floor(s));
  const mm = String(Math.floor(t / 60) % 60).padStart(2, "0");
  const ss = String(t % 60).padStart(2, "0");
  return t >= 3600 ? `${Math.floor(t / 3600)}:${mm}:${ss}` : `${Math.floor(t / 60)}:${ss}`;
}

export function EngineCard() {
  const [state] = useLive();
  const [msg, setMsg] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const p = state.paid;
  if (!p || (p.chosen === "local" && p.state === "off")) return null;
  const b = p.chosen === "cloud_chain";
  const paidName = b ? "Precision" : "Instant (OpenAI live voice)";
  const openai = p.speaking !== "local";
  const live = !!state.session;
  const only = p.paid_only; // "Free local AI as backup" off (owner 2026-11-20)
  const use = async (engine: "local" | "openai_voice" | "cloud_chain") => {
    setBusy(true);
    setMsg(null);
    try {
      await api("/api/session/engine", { json: { engine } });
    } catch (e) {
      setMsg((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  return (
    <Card
      title="Translation engine"
      subtitle={
        only
          ? `Paid ${b ? "Precision" : "Instant"} only: the free local AI is off (Settings → Paid AI), so there is no backup.`
          : `Paid ${b ? "Precision" : "Instant"}, with the free local AI always ready as the backup.`
      }
      actions={
        only && live && p.gap_from_s !== null ? (
          <Badge tone="danger" dot>
            Not translating
          </Badge>
        ) : openai || only ? (
          <Badge tone="accent" dot>
            {paidName}
          </Badge>
        ) : (
          <Badge tone="ok" dot>
            Free local AI
          </Badge>
        )
      }
    >
      <div className="flex flex-col gap-2 text-sm">
        {only && live && p.gap_from_s !== null && (
          <div className="rounded-md border border-danger/40 bg-danger/10 px-3 py-2 text-danger text-xs">
            {`No connection since ${clock(p.gap_from_s)}: speech is NOT being translated (no backup). It continues by itself when the connection is back; the missed time is noted in the session.`}
          </div>
        )}
        {live && (
          <div className="text-muted">
            {paidName}: {STATE_TEXT[p.state] ?? p.state}
          </div>
        )}
        {p.error && p.state !== "live" && <div className="text-warn text-xs">{p.error}</div>}
        {p.note && !openai && <div className="text-xs text-muted">{p.note}</div>}
        <div className="text-xs text-muted">
          {`This service: $${p.session_cost_usd.toFixed(2)} · this month $${p.month.usd.toFixed(2)} of $${p.limit_usd.toFixed(2)}`}
          {p.reconnects > 0 && ` · reconnected ${p.reconnects}×`}
        </div>
        {live && !only && (
          <div className="flex gap-2">
            {p.state !== "off" && p.state !== "stopped" && p.state !== "limit" ? (
              <Button disabled={busy} onClick={() => use("local")}>
                Switch to free local
              </Button>
            ) : (
              <Button disabled={busy} onClick={() => use(b ? "cloud_chain" : "openai_voice")}>
                {b ? "Use Precision again" : "Use Instant again"}
              </Button>
            )}
          </div>
        )}
        {msg && <div className="text-xs text-danger">{msg}</div>}
      </div>
    </Card>
  );
}
