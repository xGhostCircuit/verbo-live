// Russian voice controls in Live Studio: state, sentence being spoken (subtitle), pause/mute.
import { useState } from "react";
import { Laptop, Loader2, Pause, Play, Speaker, Volume2, VolumeX } from "lucide-react";
import { api } from "../lib/api";
import { useLive } from "../lib/live";
import type { SpeechPlanSummary, SpeechStatusInfo } from "../lib/types";
import { Badge, Button, Card, Stat } from "./ui";

export function VoiceCard({ goSettings, english = false }: { goSettings: () => void; english?: boolean }) {
  // english: Russian → English speaks the English interpretation (step RE6); same controls
  const [state, dispatch] = useLive();
  const [error, setError] = useState<string | null>(null);
  const sp = state.speech;
  const control = async (action: "pause" | "resume" | "mute" | "unmute" | "listen" | "unlisten") => {
    setError(null);
    try {
      dispatch({
        type: "speech.state",
        data: await api<SpeechStatusInfo>(`/api/speech/${action}`, { json: {} }),
      });
    } catch (e) {
      setError((e as Error).message);
    }
  };
  const lag = sp?.lag_s ?? sp?.current?.lag_s ?? null;
  return (
    <Card
      title={english ? "English voice" : "Russian voice"}
      subtitle={sp?.enabled ? sp.voice : "Off"}
      actions={
        sp?.state === "ready" ? (
          <Badge tone={sp.paused ? "warn" : sp.muted ? "warn" : "ok"}>
            {sp.paused ? "Paused" : sp.muted ? "Muted (screen and phones)" : "On"}
          </Badge>
        ) : sp?.state === "error" ? (
          <Badge tone="danger">Problem</Badge>
        ) : null
      }
    >
      {!sp?.enabled ? (
        <div className="text-sm text-muted">
          The translation is not spoken aloud.{" "}
          <button className="text-accent underline" onClick={goSettings}>
            Turn on the voice
          </button>
        </div>
      ) : sp.state === "loading" ? (
        <div className="text-sm text-muted flex items-center gap-2">
          <Loader2 size={14} className="animate-spin" /> Starting the voice (first use downloads it)…
        </div>
      ) : sp.state === "error" ? (
        <div className="text-sm text-danger">{sp.error}</div>
      ) : (
        <div className="flex flex-col gap-3">
          <div
            lang={english ? "en" : "ru"}
            aria-live="polite"
            className="rounded-lg bg-surface-2 px-3 py-2 min-h-[48px] text-[15px] leading-snug"
            data-testid="speaking-now"
          >
            {sp.current ? (
              sp.current.text
            ) : (
              <span className="text-faint text-sm">
                {sp.queued ? "Preparing…" : "Silent — waiting for the next translation"}
              </span>
            )}
          </div>
          <div className="flex gap-2">
            {sp.paused ? (
              <Button size="sm" variant="primary" icon={<Play size={13} />} onClick={() => control("resume")}>
                Resume
              </Button>
            ) : (
              <Button size="sm" icon={<Pause size={13} />} onClick={() => control("pause")}>
                Pause
              </Button>
            )}
            {sp.muted ? (
              <Button size="sm" icon={<Volume2 size={13} />} onClick={() => control("unmute")}>
                Unmute
              </Button>
            ) : (
              <Button
                size="sm"
                icon={<VolumeX size={13} />}
                onClick={() => control("mute")}
                title="Silent on this computer, the sound system and phones; new lines stay off this screen too. Translation keeps going and is saved (Sessions)."
              >
                Mute all
              </Button>
            )}
            {sp.listen_here ? (
              <Button
                size="sm"
                variant="primary"
                icon={<Laptop size={13} />}
                onClick={() => control("unlisten")}
                data-testid="listen-here"
              >
                Hearing on this computer
              </Button>
            ) : (
              <Button
                size="sm"
                icon={<Laptop size={13} />}
                onClick={() => control("listen")}
                disabled={!sp.computer_name}
                data-testid="listen-here"
              >
                Hear on this computer
              </Button>
            )}
          </div>
          <div className="flex items-center gap-1.5 text-xs text-muted" data-testid="voice-output">
            <Speaker size={12} />
            {sp.output_name ? (
              <span>
                Plays to: <b>{sp.output_name}</b>
              </span>
            ) : (
              <span>Plays to: phones only</span>
            )}
            <span className="text-faint">
              {sp.listen_here ? "· also on this computer" : "· this computer is silent"}
            </span>
          </div>
          <div className="grid grid-cols-2 gap-4">
            <Stat
              label="Behind the speaker"
              value={lag != null ? `${lag.toFixed(1)} s` : "—"}
              tone={(lag ?? 0) > 10 ? "warn" : undefined}
            />
            <Stat label="Waiting to speak" value={sp.queued} tone={sp.queued > 3 ? "warn" : undefined} />
            <Stat label="Spoken" value={sp.spoken} />
            <Stat label="Not spoken" value={sp.not_spoken} tone={sp.not_spoken > 0 ? "danger" : undefined} />
          </div>
          <p className="text-[11px] text-faint leading-relaxed">
            Pause stops mid-sentence; Resume repeats that sentence from the start. Mute keeps the subtitles
            moving. Nothing is skipped. This computer stays silent at every Start session; Hear on this
            computer plays it here too (from the next sentence).
          </p>
        </div>
      )}
      {error && <div className="text-xs text-danger mt-2">{error}</div>}
    </Card>
  );
}

/** What the expressive voice did with this sentence (stress, pace, pauses); hover shows the reasons. */
export function PlanBadge({ plan }: { plan?: SpeechPlanSummary | null }) {
  if (!plan || plan.profile === "natural") return null;
  const parts: string[] = [];
  if (plan.stress.length) parts.push(`stressed ${plan.stress.map((s) => `«${s}»`).join(", ")}`);
  const pct = Math.round((plan.rate - 1) * 100);
  if (pct) parts.push(`pace ${pct > 0 ? "+" : ""}${pct}%`);
  const pauses = plan.breaks_s.filter((b) => b > 0).length;
  if (pauses) parts.push(`${pauses} pause${pauses > 1 ? "s" : ""}`);
  if (!parts.length) return null;
  const why = [
    ...plan.stress.map((s, i) => `«${s}» ← speaker stressed “${plan.stress_from[i]}”`),
    ...plan.reasons,
    ...(plan.instruct ? [`Style: ${plan.instruct}`] : []),
  ].join("\n");
  return (
    <span className="ml-1" title={why}>
      <Badge tone="neutral">Voice: {parts.join(" · ")}</Badge>
    </span>
  );
}
