import { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowDown,
  AudioWaveform,
  FileAudio,
  Languages,
  Loader2,
  Mic,
  Play,
  SlidersHorizontal,
  Square,
  Volume2,
  VolumeX,
} from "lucide-react";
import { api } from "../lib/api";
import { fmtDuration, useLive } from "../lib/live";
import type { Settings, SpeechStatusInfo, Word } from "../lib/types";
import { Badge, Button, Card, Empty, Meter, Stat, Switch, cx, inputCls } from "../components/ui";
import { AttentionItem, FlagBadges, PassageLine, ruText } from "../components/Attention";
import { PlanBadge, VoiceCard } from "../components/Voice";
import { EngineCard } from "../components/EngineCard";
import { EnglishPanel } from "../components/EnglishPanel";
import { sourceBlocks } from "../lib/blocks";

function WordSpan({ w }: { w: Word }) {
  return (
    <span
      translate="no"
      title={
        w.low_confidence
          ? `Low recognition confidence (${Math.round((w.probability ?? 0) * 100)}%)`
          : undefined
      }
      className={cx(w.low_confidence && "underline decoration-warn decoration-2 underline-offset-4")}
    >
      {w.text}{" "}
    </span>
  );
}

export default function LiveStudio({
  settings,
  goAudio,
  goSettings,
}: {
  settings: Settings | null;
  goAudio: () => void;
  goSettings: () => void;
}) {
  const [state, dispatch] = useLive();
  // The live session's direction wins; otherwise the one chosen in Settings (the next session will use it)
  const direction = state.session?.direction ?? settings?.languages.direction ?? "en-ru";
  const ruEn = direction === "ru-en";
  const [name, setName] = useState("");
  const [source, setSource] = useState<"device" | "file">("device");
  const [filePath, setFilePath] = useState("");
  const [realtime, setRealtime] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [advanced, setAdvanced] = useState(!(settings?.general.volunteer_mode ?? true));
  const [now, setNow] = useState(() => Date.now());
  const [follow, setFollow] = useState(true);
  const scroller = useRef<HTMLDivElement>(null);

  const live = state.session;
  const routing = settings?.audio_routing;
  const configured = !!routing?.device_id;

  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, []);

  useEffect(() => {
    if (follow && scroller.current) scroller.current.scrollTop = scroller.current.scrollHeight;
  }, [state.segments, state.pending, state.provisional, follow]);

  const start = async () => {
    setBusy(true);
    setError(null);
    try {
      await api("/api/session/start", {
        json: { name, source, file_path: source === "file" ? filePath : null, realtime },
      });
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  const testInput = async () => {
    if (!routing?.device_id) return goAudio();
    setError(null);
    try {
      await api("/api/audio/monitor/start", { json: { device_id: routing.device_id, routing } });
    } catch (e) {
      setError((e as Error).message);
    }
  };
  const muteAll = async (on: boolean) => {
    // Mute all (owner 2026-12-06, songs): silent on this computer, the sound system and phones; translation goes on
    setError(null);
    try {
      dispatch({
        type: "speech.state",
        data: await api<SpeechStatusInfo>(`/api/speech/${on ? "mute" : "unmute"}`, { json: {} }),
      });
    } catch (e) {
      setError((e as Error).message);
    }
  };
  const stop = async () => {
    setBusy(true);
    try {
      await api("/api/session/stop", { json: {} });
    } finally {
      setBusy(false);
    }
  };

  const muted = !!state.speech?.muted;
  // Mute all sits next to Start and Stop session; it can be on before the session starts (owner 2026-12-06)
  const muteButton = (
    <Button
      size="lg"
      variant={muted ? "primary" : undefined}
      icon={muted ? <Volume2 size={16} /> : <VolumeX size={16} />}
      onClick={() => muteAll(!muted)}
      title="Silent on this computer, the sound system and phones; new lines stay off this screen too. Translation keeps going and is saved (Sessions)."
      data-testid="mute-all"
    >
      {muted ? "Unmute all" : "Mute all"}
    </Button>
  );
  const lv = state.levels;
  const lastSeg = state.segments.at(-1);
  const stats = state.asrStats;

  return (
    <div className="p-5 grid gap-4 grid-cols-1 xl:grid-cols-[1fr_340px] h-full min-h-[640px]">
      <div className="flex flex-col gap-4 min-h-0">
        {/* Session control */}
        <Card bodyClass="flex flex-wrap items-center gap-3">
          {live ? (
            <>
              <div className="flex items-center gap-3 flex-1 min-w-0">
                <span className="size-2.5 rounded-full bg-live animate-pulse" />
                <div className="min-w-0">
                  <div className="font-semibold truncate">{live.name}</div>
                  <div className="text-xs text-muted truncate">
                    {live.source === "device" ? (routing?.device_name ?? "Live input") : live.source} ·{" "}
                    <span className="tabular">{fmtDuration(now / 1000 - live.started)}</span>
                  </div>
                </div>
              </div>
              {muteButton}
              <Button variant="danger" size="lg" icon={<Square size={16} />} onClick={stop} disabled={busy}>
                Stop session
              </Button>
            </>
          ) : (
            <>
              <input
                className={cx(inputCls, "w-56")}
                placeholder={settings?.general.default_session_name ?? "Session name"}
                value={name}
                onChange={(e) => setName(e.target.value)}
                aria-label="Session name"
              />
              <div
                className="flex rounded-lg border border-line p-0.5 bg-surface-2"
                role="radiogroup"
                aria-label="Source"
              >
                {(["device", "file"] as const).map((s) => (
                  <button
                    key={s}
                    role="radio"
                    aria-checked={source === s}
                    onClick={() => setSource(s)}
                    className={cx(
                      "h-8 px-3 rounded-md text-xs font-medium flex items-center gap-1.5",
                      source === s ? "bg-surface-3 text-fg" : "text-muted",
                    )}
                  >
                    {s === "device" ? <Mic size={13} /> : <FileAudio size={13} />}
                    {s === "device" ? "Live input" : "Replay recording"}
                  </button>
                ))}
              </div>
              {source === "device" ? (
                <div className="text-xs text-muted flex items-center gap-2">
                  {configured ? (
                    <>
                      <span className="text-fg font-medium">{routing?.device_name}</span>· channel
                      {routing!.selected_channels.length > 1 ? "s" : ""}{" "}
                      {routing!.selected_channels.map((c) => c + 1).join(" + ")}
                    </>
                  ) : (
                    <Button size="sm" variant="ghost" onClick={goAudio}>
                      Choose an input in Audio Studio →
                    </Button>
                  )}
                </div>
              ) : (
                <>
                  <input
                    className={cx(inputCls, "flex-1 min-w-64 font-mono text-xs")}
                    placeholder="/path/to/sermon.wav"
                    value={filePath}
                    onChange={(e) => setFilePath(e.target.value)}
                    aria-label="Recording path"
                  />
                  <label className="flex items-center gap-2 text-xs text-muted">
                    <Switch checked={realtime} onChange={setRealtime} label="Real-time pace" /> Real-time pace
                  </label>
                </>
              )}
              <div className="flex-1" />
              {muteButton}
              <Button
                variant="live"
                size="lg"
                icon={busy ? <Loader2 size={16} className="animate-spin" /> : <Play size={16} />}
                onClick={start}
                disabled={busy || (source === "device" && !configured) || (source === "file" && !filePath)}
              >
                {busy && (state.asrLoading || state.translationLoading) ? "Loading models…" : "Start session"}
              </Button>
            </>
          )}
          {error && (
            <div className="basis-full text-sm text-danger flex items-center gap-2">
              <AlertTriangle size={15} /> {error}
            </div>
          )}
        </Card>

        {/* Transcript + interpretation */}
        <div className="flex-1 grid grid-cols-1 2xl:grid-cols-2 gap-4 min-h-[420px]">
          <Card
            title={ruEn ? "Russian transcript" : "English transcript"}
            subtitle="Source of truth. Committed words never change; grey italic words are still being recognized. Each block matches the translation block beside it."
            className="flex-1"
            bodyClass="flex-1 relative p-0"
            actions={<Badge tone="accent">Verbatim</Badge>}
          >
            <div
              ref={scroller}
              onScroll={(e) => {
                const el = e.currentTarget;
                setFollow(el.scrollHeight - el.scrollTop - el.clientHeight < 40);
              }}
              className="absolute inset-0 overflow-auto px-6 py-5 text-[17px] leading-[1.75]"
            >
              {state.segments.length === 0 && state.pending.length === 0 && state.provisional.length === 0 ? (
                <Empty icon={<Mic size={28} />} title={live ? "Listening…" : "No session running"}>
                  {live
                    ? "Speech appears here as it is recognized."
                    : "Start a session to transcribe and translate the selected input."}
                </Empty>
              ) : (
                <div className="flex flex-col gap-3">
                  {(() => {
                    // Same blocks as the translation column: each block = the sentences one translation covers
                    const blocks = sourceBlocks(state.segments, state.translations);
                    const waiting = state.pending.length > 0 || state.provisional.length > 0;
                    const tailOpen = blocks.length > 0 && blocks.at(-1)?.thought === undefined;
                    const tail = (
                      <>
                        {state.pending.map((w, i) => (
                          <WordSpan key={`p${i}`} w={w} />
                        ))}
                        {state.provisional.length > 0 && (
                          <span className="italic text-faint underline decoration-dotted decoration-faint/60 underline-offset-4">
                            {state.provisional.map((w) => w.text).join(" ")}
                          </span>
                        )}
                      </>
                    );
                    return (
                      <>
                        {blocks.map((b, bi) => (
                          <div
                            key={b.key}
                            data-thought={b.thought}
                            className={cx(
                              b.thought !== undefined &&
                                state.speech?.current?.thought_id === b.thought &&
                                "rounded-lg bg-accent-soft -mx-2 px-2 ring-1 ring-accent/40",
                            )}
                          >
                            {b.text !== undefined && <span>{b.text} </span>}
                            {b.segments.map((s) => (
                              <span key={s.segment_id} className="group">
                                {advanced && (
                                  <span className="text-[10px] font-mono text-faint align-top mr-1 select-none">
                                    {fmtDuration(s.start_s)}
                                  </span>
                                )}
                                {s.words.map((w, i) => (
                                  <WordSpan key={i} w={w} />
                                ))}
                              </span>
                            ))}
                            {bi === blocks.length - 1 && tailOpen && tail}
                            {(() => {
                              const tt = state.translations.find((x) => x.thought_id === b.thought);
                              return tt ? <PassageLine t={tt} side="source" /> : null;
                            })()}
                          </div>
                        ))}
                        {waiting && !tailOpen && <div>{tail}</div>}
                      </>
                    );
                  })()}
                </div>
              )}
            </div>
            {!follow && (
              <button
                onClick={() => setFollow(true)}
                className="absolute bottom-3 right-4 h-8 px-3 rounded-full bg-accent text-white text-xs font-medium flex items-center gap-1.5 shadow-lg"
              >
                <ArrowDown size={13} /> Jump to live
              </button>
            )}
          </Card>
          {ruEn ? (
            <EnglishPanel live={!!live} advanced={advanced} />
          ) : (
            <RussianPanel live={!!live} advanced={advanced} />
          )}
        </div>
      </div>

      {/* Side panel: scrolls as a whole; cards keep their full height (never squeezed into each other) */}
      <div className="flex flex-col gap-4 min-h-0 overflow-y-auto pr-1 [&>*]:shrink-0">
        <Card
          title="Input"
          subtitle={
            state.audio?.device?.name ??
            state.audio?.source ??
            (configured ? `${routing?.device_name} (not running)` : "No input chosen")
          }
          actions={
            <>
              {!live && state.audio?.state !== "running" && (
                <Button
                  size="sm"
                  icon={<AudioWaveform size={12} />}
                  onClick={testInput}
                  title="Start the meter on the saved live input"
                >
                  Test input
                </Button>
              )}
              <Button
                size="sm"
                variant="ghost"
                icon={<SlidersHorizontal size={12} />}
                onClick={goAudio}
                disabled={!!live}
                title={live ? "Stop the session to change input" : "Open Audio Studio"}
              >
                Change
              </Button>
            </>
          }
        >
          <div className="flex items-center gap-3">
            <Meter db={lv?.routed_peak_dbfs ?? -120} className="h-3" />
            <span className="text-xs tabular w-14 text-right text-muted">
              {lv ? `${lv.routed_peak_dbfs.toFixed(0)} dB` : "—"}
            </span>
          </div>
          <div className="flex gap-2 mt-3 flex-wrap">
            <Badge tone={lv?.speech_detected ? "ok" : "neutral"} dot>
              {lv?.speech_detected ? "Signal present" : "Quiet"}
            </Badge>
            {lv?.too_quiet && <Badge tone="warn">Too quiet for recognition — raise the gain</Badge>}
            {lv?.channels.some((c) => c.clipping) && <Badge tone="danger">Clipping — lower the gain</Badge>}
            {(lv?.dropped_blocks ?? 0) > 0 && (
              <Badge tone="danger">{lv!.dropped_blocks} audio blocks dropped</Badge>
            )}
            {state.audio?.state === "device_lost" && <Badge tone="danger">Device lost — waiting</Badge>}
          </div>
        </Card>

        <Card
          title="Speech recognition"
          subtitle={live ? live.asr_model.replace("mlx-community/", "") : "Local Whisper"}
          actions={
            <label className="flex items-center gap-2 text-[11px] text-muted">
              Details <Switch checked={advanced} onChange={setAdvanced} label="Show engineering details" />
            </label>
          }
        >
          {state.asrLoading ? (
            <div className="text-sm text-muted flex items-center gap-2">
              <Loader2 size={14} className="animate-spin" /> Loading {state.asrLoading.split("/").pop()}{" "}
              (first run downloads it)…
            </div>
          ) : (
            <div className="grid grid-cols-2 gap-4">
              <Stat
                label="Commit lag"
                value={
                  lastSeg?.latency_ms.asr_commit_lag !== undefined
                    ? `${(lastSeg.latency_ms.asr_commit_lag / 1000).toFixed(1)} s`
                    : "—"
                }
                tone={(lastSeg?.latency_ms.asr_commit_lag ?? 0) > 4000 ? "warn" : undefined}
              />
              <Stat label="Segments" value={state.segments.length} />
              {advanced && (
                <>
                  <Stat
                    label="Pass time"
                    value={stats ? `${stats.avg_inference_ms.toFixed(0)} ms` : "—"}
                    tone={
                      stats && settings && stats.avg_inference_ms > settings.asr.step_s * 1000
                        ? "warn"
                        : undefined
                    }
                  />
                  <Stat label="Window" value={stats ? `${stats.buffer_s.toFixed(1)} s` : "—"} />
                  <Stat label="Passes" value={stats?.passes ?? "—"} />
                  <Stat label="Silent skips" value={stats?.skipped_silent ?? "—"} />
                </>
              )}
            </div>
          )}
          {advanced && stats && settings && stats.avg_inference_ms > settings.asr.step_s * 1000 && (
            <p className="text-xs text-warn mt-3 leading-relaxed">
              Recognition passes take longer than the {settings.asr.step_s}s step. Text will lag; consider a
              smaller model in Settings → Speech recognition.
            </p>
          )}
        </Card>

        <Card
          title={ruEn ? "English translation" : "Russian translation"}
          subtitle={
            (state.translation?.model?.replace("mlx-community/", "") ?? "Local model") +
            (state.translation && !state.session && state.translation.completed > 0 ? " · last session" : "")
          }
        >
          {!settings?.translation.enabled ? (
            <div className="text-sm text-muted">Translation is off (Settings → Translation).</div>
          ) : state.translationLoading ? (
            <div className="text-sm text-muted flex items-center gap-2">
              <Loader2 size={14} className="animate-spin" /> Loading translation model (first run downloads
              it)…
            </div>
          ) : (
            <div className="grid grid-cols-2 gap-4">
              <Stat
                label="Translation time"
                value={
                  state.translation?.last_latency_ms != null
                    ? `${(state.translation.last_latency_ms / 1000).toFixed(1)} s`
                    : "—"
                }
                tone={(state.translation?.last_latency_ms ?? 0) > 6000 ? "warn" : undefined}
              />
              <Stat
                label="Waiting"
                value={state.translation?.backlog ?? 0}
                tone={(state.translation?.backlog ?? 0) > 3 ? "warn" : undefined}
              />
              <Stat label="Translated" value={state.translation?.completed ?? 0} />
              <Stat
                label="Failed"
                value={state.translation?.failed ?? 0}
                tone={(state.translation?.failed ?? 0) > 0 ? "danger" : undefined}
              />
              <Stat label="Meaning-checked" value={state.translation?.reviewed ?? 0} />
              <Stat
                label="Auto-fixed"
                value={state.translation?.fixed ?? 0}
                tone={(state.translation?.fixed ?? 0) > 0 ? "ok" : undefined}
              />
              <Stat
                label="Not reviewed (busy)"
                value={state.translation?.review_skipped ?? 0}
                tone={(state.translation?.review_skipped ?? 0) > 0 ? "warn" : undefined}
              />
              <Stat
                label="Needs attention"
                value={state.translation?.attention ?? 0}
                tone={(state.translation?.attention ?? 0) > 0 ? "warn" : undefined}
              />
            </div>
          )}
          <div className="text-[11px] text-faint mt-3">
            Checking:{" "}
            {
              {
                fast: "Fast — automatic checks only",
                balanced: "Balanced — meaning review of important sentences",
                maximum: "Maximum — meaning review of every sentence",
              }[settings?.translation.verification_mode ?? "balanced"]
            }
          </div>
        </Card>

        {ruEn ? (
          <>
            <EngineCard />
            <VoiceCard goSettings={goSettings} english />
          </>
        ) : (
          <>
            <EngineCard />
            <VoiceCard goSettings={goSettings} />
          </>
        )}

        <AttentionCard />

        <Card title="Problems" bodyClass="overflow-auto max-h-64">
          {state.errors.length === 0 ? (
            <div className="text-xs text-muted">No problems reported.</div>
          ) : (
            <ul className="flex flex-col gap-2">
              {state.errors.map((e) => (
                <li key={e.error_id} className="text-xs">
                  <span className="text-danger font-semibold">{e.stage}</span>{" "}
                  <span className="text-faint tabular">{new Date(e.at_ms).toLocaleTimeString()}</span>
                  <div className="text-muted mt-0.5">{e.message}</div>
                </li>
              ))}
            </ul>
          )}
        </Card>

        <div className="rounded-xl border border-dashed border-line px-4 py-3 text-[11px] text-faint leading-relaxed">
          Implemented now: capture, routing, local English transcription, Russian translation with Bible
          references, the Russian voice, history. Listener phones are a later step and are not active in this
          build.
        </div>
      </div>
    </div>
  );
}

function RussianPanel({ live, advanced }: { live: boolean; advanced: boolean }) {
  const [state] = useLive();
  const box = useRef<HTMLDivElement>(null);
  const [follow, setFollow] = useState(true);
  useEffect(() => {
    if (follow && box.current) box.current.scrollTop = box.current.scrollHeight;
  }, [state.translations, follow]);
  return (
    <Card
      title="Russian interpretation"
      subtitle="Text translation on this computer. Each block covers 1–3 English sentences, in spoken order."
      className="flex-1"
      bodyClass="flex-1 relative p-0"
      actions={<Badge tone="accent">RU</Badge>}
    >
      <div
        ref={box}
        lang="ru"
        onScroll={(e) => {
          const el = e.currentTarget;
          setFollow(el.scrollHeight - el.scrollTop - el.clientHeight < 40);
        }}
        className="absolute inset-0 overflow-auto px-6 py-5 text-[17px] leading-[1.75] flex flex-col gap-3"
      >
        {state.translations.length === 0 ? (
          <Empty
            icon={<Languages size={28} />}
            title={live ? "Waiting for the first complete thought…" : "No translation yet"}
          >
            Russian appears here after each complete English thought.
          </Empty>
        ) : (
          state.translations.map((t) => (
            <div
              key={t.thought_id}
              className={cx(
                "group",
                state.speech?.current?.thought_id === t.thought_id &&
                  "rounded-lg bg-accent-soft -mx-2 px-2 ring-1 ring-accent/40",
              )}
              data-speaking={state.speech?.current?.thought_id === t.thought_id || undefined}
            >
              {t.status === "pending" ? (
                <span className="italic text-faint flex items-center gap-2">
                  <Loader2 size={13} className="animate-spin" /> перевод…
                </span>
              ) : t.status === "failed" ? (
                <div className="rounded-lg border border-danger/40 bg-danger/10 px-3 py-2 text-sm" lang="en">
                  <div className="text-danger font-semibold text-xs mb-1">
                    Translation failed — English shown ({t.error})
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
                  {state.spoken[t.thought_id]?.status === "not_spoken" && (
                    <span className="ml-1">
                      <Badge tone="danger">Not spoken: {state.spoken[t.thought_id]?.reason}</Badge>
                    </span>
                  )}
                  <PlanBadge plan={state.spoken[t.thought_id]?.plan} />
                  {advanced && (
                    <div className="text-[10px] font-mono text-faint mt-0.5" lang="en">
                      #{t.sequence} · {fmtDuration(t.start_s)} ·{" "}
                      {((t.latency_ms.translate ?? 0) / 1000).toFixed(1)} s · {t.en_text.slice(0, 80)}
                      {t.en_text.length > 80 ? "…" : ""}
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

function AttentionCard() {
  const [state, dispatch] = useLive();
  const flagged = state.translations.filter((t) => t.status === "translated" && t.needs_attention);
  return (
    <Card
      title="Needs attention"
      subtitle="Translations a check or the reviewer is not sure about. Nothing was hidden from listeners."
      actions={flagged.length > 0 ? <Badge tone="warn">{flagged.length}</Badge> : <Badge tone="ok">0</Badge>}
      bodyClass="flex flex-col gap-2 max-h-96 overflow-auto"
    >
      {flagged.length === 0 ? (
        <div className="text-xs text-muted">Nothing needs attention.</div>
      ) : (
        flagged
          .slice(-10)
          .map((t) => (
            <AttentionItem
              key={t.thought_id}
              t={t}
              onDone={(nt) => dispatch({ type: "translation.segment", data: nt })}
            />
          ))
      )}
    </Card>
  );
}
