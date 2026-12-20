import { useCallback, useEffect, useMemo, useState } from "react";
import {
  AudioWaveform,
  Check,
  Headphones,
  Info,
  Loader2,
  RefreshCw,
  Save,
  Search,
  Square,
  Usb,
} from "lucide-react";
import { api } from "../lib/api";
import { useLive } from "../lib/live";
import type { AudioDevice, ChannelConfig, RoutingMode, RoutingProfile, Settings } from "../lib/types";
import { Badge, Button, Card, Empty, Meter, Switch, cx, inputCls } from "../components/ui";
import AudioOutput from "../components/AudioOutput";
import MixerWizard from "../components/MixerWizard";

interface Suggestion {
  channel: number;
  label: string;
  activity_score: number;
  rms_dbfs: number;
  note: string;
}

const MODES: { id: RoutingMode; label: string; hint: string }[] = [
  {
    id: "single",
    label: "Single channel",
    hint: "One microphone channel (recommended for the speaker's mic).",
  },
  { id: "stereo_pair", label: "Stereo pair", hint: "Two channels averaged to mono, e.g. a main L/R mix." },
  {
    id: "custom_mix",
    label: "Custom mix",
    hint: "Several channels with individual gain. Avoid mixing in music.",
  },
];

const TRANSPORT: Record<string, string> = {
  usb: "USB",
  builtin: "Built in",
  bluetooth: "Bluetooth",
  virtual: "Virtual",
  aggregate: "Aggregate",
  thunderbolt: "Thunderbolt",
  firewire: "FireWire",
  pci: "PCI",
  hdmi: "HDMI",
  displayport: "DisplayPort",
  airplay: "AirPlay",
  continuity: "iPhone (Continuity)",
};

function cfgFor(r: RoutingProfile, ch: number): ChannelConfig {
  return (
    r.channel_configs.find((c) => c.channel === ch) ?? { channel: ch, label: "", gain_db: 0, muted: false }
  );
}

const BOOST_STEPS = [0, 10, 20, 30, 40, 50, 60];
// a value set another way (e.g. +45) is still shown
const boostSteps = (now?: number) =>
  now && !BOOST_STEPS.includes(now) ? [...BOOST_STEPS, now].sort((a, b) => a - b) : BOOST_STEPS;

export default function AudioStudio({
  settings,
  onSettings,
  pendingDevice,
  clearPending,
}: {
  settings: Settings | null;
  onSettings: (s: Settings) => void;
  pendingDevice: string | null;
  clearPending: () => void;
}) {
  const [state] = useLive();
  const [devices, setDevices] = useState<AudioDevice[]>([]);
  const [blocked, setBlocked] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [draftState, setDraft] = useState<RoutingProfile | null>(null);
  const draft = draftState ?? settings?.audio_routing ?? null;
  const [saved, setSaved] = useState(false);
  const [suggestions, setSuggestions] = useState<Suggestion[] | null>(null);
  const [scanning, setScanning] = useState(false);
  const [profileName, setProfileName] = useState("");
  const [wizard, setWizard] = useState(false);

  const audio = state.audio;
  const monitoring = audio?.state === "running" && !!audio.device;
  const listening = audio?.listening ?? null;

  // Solo/monitor (step 15): hear one channel, or what goes to recognition, on this computer's headphones.
  const listen = async (channel: number | null) => {
    setError(null);
    try {
      const same = listening && listening.channel === channel;
      await api(
        same ? "/api/audio/listen/stop" : "/api/audio/listen",
        same ? { json: {} } : { json: { channel } },
      );
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };
  const monitoredId = monitoring ? audio!.device!.device_id : null;
  const live = !!state.session;
  const channelCount = audio?.channels ?? 0;

  const load = useCallback(async () => {
    const r = await api<{ devices: AudioDevice[]; refresh_blocked_by_open_stream: boolean }>(
      "/api/audio/devices",
    );
    setDevices(r.devices);
    setBlocked(r.refresh_blocked_by_open_stream);
  }, []);

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- async fetch; state is set after the response
    load().catch((e) => setError(e.message));
  }, [load, state.deviceEpoch, monitoring]);

  const monitor = useCallback(
    async (d: AudioDevice) => {
      setBusy(d.device_id);
      setError(null);
      setSuggestions(null);
      try {
        const sameDevice = draft?.device_id === d.device_id;
        const routing: RoutingProfile = {
          ...(draft ?? settings!.audio_routing),
          device_id: d.device_id,
          device_name: d.name,
          host_api: d.host_api,
          ...(sameDevice ? {} : { mode: "single", selected_channels: [0], channel_configs: [] }),
        };
        await api("/api/audio/monitor/start", { json: { device_id: d.device_id, routing } });
        setDraft(routing);
      } catch (e) {
        setError((e as Error).message);
      } finally {
        setBusy(null);
      }
    },
    [draft, settings],
  );

  useEffect(() => {
    // the automatic input changed device/channels on the engine: show what is really in use now
    // eslint-disable-next-line react-hooks/set-state-in-effect -- reset local draft after a server-side change
    if (state.autoEpoch) setDraft(null);
  }, [state.autoEpoch]);

  // Boost audio (owner 2026-11-29 / 12-06): a very quiet mixer feed raised by a fixed amount, saved for this device,
  // works at once (also during a service); the meters show the boosted level
  const setBoost = async (deviceId: string, db: number) => {
    const r = await api<{ settings: Settings }>("/api/settings", {
      method: "PATCH",
      json: { audio_processing: { device_boost_db: { [deviceId]: db } } },
    });
    onSettings(r.settings);
  };

  const setAuto = async (enabled: boolean) => {
    const r = await api<{ settings: Settings }>("/api/settings", {
      method: "PATCH",
      json: { audio_auto: { enabled } },
    });
    onSettings(r.settings);
  };

  useEffect(() => {
    if (!pendingDevice || !devices.length || !settings) return;
    const d = devices.find((x) => x.device_id === pendingDevice);
    clearPending();
    // eslint-disable-next-line react-hooks/set-state-in-effect -- one-shot action requested from a device notification
    if (d && !live) void monitor(d);
  }, [pendingDevice, devices, settings, live, monitor, clearPending]);

  const stopMonitor = async () => {
    setBusy("stop");
    try {
      await api("/api/audio/monitor/stop", { json: {} });
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(null);
    }
  };

  const rescan = async () => {
    setBusy("rescan");
    setError(null);
    try {
      await api("/api/audio/devices/refresh", { json: {} });
      await load();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(null);
    }
  };

  const update = (patch: Partial<RoutingProfile>) => {
    setSaved(false);
    setDraft((d) => {
      const base = d ?? settings?.audio_routing;
      return base ? { ...base, ...patch } : d;
    });
  };
  const updateCfg = (ch: number, patch: Partial<ChannelConfig>) => {
    if (!draft) return;
    const others = draft.channel_configs.filter((c) => c.channel !== ch);
    update({
      channel_configs: [...others, { ...cfgFor(draft, ch), ...patch }].sort((a, b) => a.channel - b.channel),
    });
  };
  const toggleChannel = (ch: number) => {
    if (!draft) return;
    const sel = draft.selected_channels;
    if (draft.mode === "single") return update({ selected_channels: [ch] });
    if (draft.mode === "stereo_pair")
      return update({ selected_channels: ch + 1 < channelCount ? [ch, ch + 1] : [ch - 1, ch] });
    update({
      selected_channels: sel.includes(ch) ? sel.filter((c) => c !== ch) : [...sel, ch].sort((a, b) => a - b),
    });
  };
  const setMode = (mode: RoutingMode) => {
    if (!draft) return;
    const first = draft.selected_channels[0] ?? 0;
    const sel =
      mode === "single"
        ? [first]
        : mode === "stereo_pair"
          ? first + 1 < channelCount
            ? [first, first + 1]
            : [0, 1]
          : draft.selected_channels;
    update({ mode, selected_channels: sel });
  };

  const routingError = useMemo(() => {
    if (!draft || !monitoring) return null;
    if (!draft.selected_channels.length) return "Select at least one channel.";
    if (draft.mode === "stereo_pair" && channelCount < 2) return "This device has only one channel.";
    return null;
  }, [draft, monitoring, channelCount]);

  const apply = async (extra: Partial<Settings> = {}) => {
    if (!draft) return;
    setBusy("save");
    setError(null);
    try {
      const r = await api<{ settings: Settings }>("/api/settings", {
        method: "PATCH",
        json: { audio_routing: draft, ...extra },
      });
      onSettings(r.settings);
      setSaved(true);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(null);
    }
  };

  const saveProfile = async () => {
    if (!draft || !settings || !profileName.trim()) return;
    const p = { ...draft, name: profileName.trim() };
    const others = settings.saved_profiles.filter((x) => x.name !== p.name);
    setDraft(p);
    await apply({ saved_profiles: [...others, p] } as Partial<Settings>);
    setProfileName("");
  };

  const findSpeaking = async () => {
    setScanning(true);
    setSuggestions(null);
    try {
      await new Promise((r) => setTimeout(r, 4000)); // collect ~4 s of activity history
      const r = await api<{ suggestions: Suggestion[] }>("/api/audio/activity");
      setSuggestions(r.suggestions);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setScanning(false);
    }
  };

  const levels = state.levels?.channels ?? [];
  const activeDevice = devices.find((d) => d.device_id === settings?.audio_routing.device_id);

  return (
    <div className="p-5 grid gap-4 grid-cols-1 xl:grid-cols-[340px_1fr]">
      {wizard && settings && (
        <MixerWizard settings={settings} onSettings={onSettings} onClose={() => setWizard(false)} />
      )}
      <div className="flex flex-col gap-4">
        <Button
          variant="primary"
          icon={<Usb size={14} />}
          onClick={() => setWizard(true)}
          disabled={live || !settings}
          title={live ? "Stop the live session to set up a mixer" : "Step-by-step setup of a USB mixer"}
        >
          Set up a mixer (step by step)
        </Button>
        <Card
          title="Audio devices"
          subtitle="Microphones, USB mixers and audio interfaces"
          actions={
            <Button
              size="sm"
              variant="ghost"
              icon={<RefreshCw size={13} className={cx(busy === "rescan" && "animate-spin")} />}
              onClick={rescan}
              disabled={blocked || busy === "rescan"}
              title={
                blocked
                  ? "Stop monitoring to rescan (plugged-in devices are still detected automatically)"
                  : "Rescan"
              }
            >
              Rescan
            </Button>
          }
          bodyClass="flex flex-col gap-2 p-3"
        >
          {settings && (
            <div className="flex items-start gap-3 rounded-lg border border-line bg-surface-2 px-3 py-2">
              <Switch
                checked={settings.audio_auto.enabled}
                onChange={setAuto}
                label="Automatic input"
                disabled={live}
              />
              <div className="text-xs text-muted">
                <div className="text-sm text-fg font-medium">Automatic input</div>
                Plug in the mixer’s USB cable and it is used at once; with several channels, the one carrying
                speech is picked as soon as someone talks. Remembers each mixer’s channels. Never changes
                anything during a live session.
              </div>
            </div>
          )}
          {devices.length === 0 && <Empty icon={<Usb size={24} />} title="No input devices found" />}
          {devices.map((d) => {
            const isMon = monitoredId === d.device_id;
            const isCfg = settings?.audio_routing.device_id === d.device_id;
            return (
              <div
                key={d.device_id}
                className={cx(
                  "rounded-lg border p-3 transition-colors",
                  isMon ? "border-accent bg-accent-soft" : "border-line bg-surface-2",
                )}
              >
                <div className="flex items-start gap-2">
                  <div className="flex-1 min-w-0">
                    <div className="text-sm font-medium truncate" title={d.name}>
                      {d.name}
                    </div>
                    <div className="text-[11px] text-muted mt-0.5">
                      {d.host_api} · {d.max_input_channels} in ·{" "}
                      {Math.round(d.default_sample_rate / 100) / 10} kHz
                    </div>
                  </div>
                  {isMon ? (
                    <Button
                      size="sm"
                      variant="secondary"
                      icon={<Square size={11} />}
                      onClick={stopMonitor}
                      disabled={live}
                    >
                      Stop
                    </Button>
                  ) : (
                    <Button
                      size="sm"
                      variant="primary"
                      icon={
                        busy === d.device_id ? (
                          <Loader2 size={12} className="animate-spin" />
                        ) : (
                          <AudioWaveform size={12} />
                        )
                      }
                      onClick={() => monitor(d)}
                      disabled={live || !!busy}
                    >
                      Monitor
                    </Button>
                  )}
                </div>
                <div className="flex flex-wrap gap-1.5 mt-2">
                  {isCfg && <Badge tone="accent">Live input</Badge>}
                  {d.is_default_input && <Badge>System default</Badge>}
                  {d.likely_mixer_or_interface && <Badge tone="ok">Mixer / interface</Badge>}
                  {d.manufacturer &&
                    (d.manufacturer_source === "verified" ? (
                      <span title="Reported by the operating system.">
                        <Badge>{d.manufacturer}</Badge>
                      </span>
                    ) : (
                      <span title="Guessed from the device name; the OS did not report a manufacturer.">
                        <Badge>{d.manufacturer} (from name)</Badge>
                      </span>
                    ))}
                  {TRANSPORT[d.transport] && (
                    <span title="How it is connected, as reported by the operating system.">
                      <Badge>{TRANSPORT[d.transport]}</Badge>
                    </span>
                  )}
                </div>
                {d.supported_sample_rates.length > 0 && (
                  <div className="text-[10px] text-faint mt-1.5 tabular">
                    Rates: {d.supported_sample_rates.map((r) => r / 1000).join(", ")} kHz
                  </div>
                )}
              </div>
            );
          })}
        </Card>

        {settings && settings.saved_profiles.length > 0 && (
          <Card title="Saved mixer profiles" bodyClass="flex flex-col gap-1.5 p-3">
            {settings.saved_profiles.map((p) => {
              const present = devices.some((d) => d.device_id === p.device_id);
              return (
                <div
                  key={p.name}
                  className="flex items-center gap-2 rounded-lg bg-surface-2 border border-line px-3 py-2"
                >
                  <div className="flex-1 min-w-0">
                    <div className="text-sm font-medium truncate">{p.name}</div>
                    <div className={cx("text-[11px] truncate", present ? "text-muted" : "text-warn")}>
                      {present ? p.device_name : `${p.device_name} — not connected`}
                    </div>
                  </div>
                  <Button
                    size="sm"
                    disabled={!present || live}
                    onClick={() => {
                      setDraft(p);
                      const d = devices.find((x) => x.device_id === p.device_id);
                      if (d)
                        void api("/api/audio/monitor/start", {
                          json: { device_id: d.device_id, routing: p },
                        }).catch((e) => setError(e.message));
                    }}
                  >
                    Load
                  </Button>
                </div>
              );
            })}
          </Card>
        )}
      </div>

      <div className="flex flex-col gap-4 min-w-0">
        {error && (
          <div className="rounded-lg border border-danger/40 bg-danger/10 text-danger text-sm px-4 py-2.5">
            {error}
          </div>
        )}
        {live && (
          <div className="rounded-lg border border-warn/40 bg-warn/10 text-warn text-sm px-4 py-2.5">
            A live session is running. Channel and gain changes apply immediately; switching devices requires
            stopping it.
          </div>
        )}

        {!monitoring || !draft ? (
          <Card title="Channels & routing">
            <Empty icon={<AudioWaveform size={28} />} title="Choose a device and press Monitor">
              ChurchTranslate shows every input channel the device exposes, with live meters, so you can pick
              the speaker's microphone.
              {activeDevice && (
                <>
                  {" "}
                  Current live input: <b className="text-fg">{activeDevice.name}</b>.
                </>
              )}
            </Empty>
          </Card>
        ) : (
          <>
            <Card
              title={audio!.device!.name}
              subtitle={`${channelCount} input channel${channelCount === 1 ? "" : "s"} exposed · ${audio!.sample_rate} Hz · ${audio!.device!.host_api}`}
              actions={
                <div className="flex items-center gap-2">
                  {settings && (
                    <label
                      className="flex items-center gap-1.5 text-xs text-muted"
                      title="Raise a very quiet feed (a low mixer output) for the translator. Raises hiss and hum too: use the smallest step that brings speech to the green part of the meter. Saved for this device; works at once, also during a service."
                    >
                      Boost audio
                      <select
                        className={cx(inputCls, "h-7 py-0 text-xs w-auto")}
                        data-testid="boost-audio"
                        value={settings.audio_processing.device_boost_db?.[audio!.device!.device_id] ?? 0}
                        onChange={(e) => void setBoost(audio!.device!.device_id, Number(e.target.value))}
                      >
                        {boostSteps(
                          settings.audio_processing.device_boost_db?.[audio!.device!.device_id],
                        ).map((db) => (
                          <option key={db} value={db}>
                            {db ? `+${db} dB` : "Off"}
                          </option>
                        ))}
                      </select>
                    </label>
                  )}
                  <Button
                    size="sm"
                    icon={scanning ? <Loader2 size={13} className="animate-spin" /> : <Search size={13} />}
                    onClick={findSpeaking}
                    disabled={scanning || channelCount < 2}
                  >
                    {scanning ? "Listening for 4 s…" : "Find speaking channel"}
                  </Button>
                </div>
              }
            >
              <div className="flex flex-wrap gap-2 mb-4" role="radiogroup" aria-label="Routing mode">
                {MODES.map((m) => (
                  <button
                    key={m.id}
                    role="radio"
                    aria-checked={draft.mode === m.id}
                    disabled={m.id !== "single" && channelCount < 2}
                    onClick={() => setMode(m.id)}
                    title={m.hint}
                    className={cx(
                      "h-8 px-3 rounded-lg text-xs font-medium border transition-colors disabled:opacity-40",
                      draft.mode === m.id
                        ? "border-accent bg-accent-soft text-accent"
                        : "border-line text-muted hover:text-fg",
                    )}
                  >
                    {m.label}
                  </button>
                ))}
              </div>

              {channelCount <= 2 && (
                <div className="flex gap-2 text-xs text-muted bg-surface-2 border border-line rounded-lg px-3 py-2.5 mb-4 leading-relaxed">
                  <Info size={14} className="shrink-0 mt-0.5" />
                  This device exposes only {channelCount} channel{channelCount === 1 ? "" : "s"}. If it is a
                  USB mixer, individual microphones are not available separately — set the mixer's USB send
                  (on the console itself) to carry the speaker's mic, or use multitrack USB mode if the mixer
                  supports it.
                </div>
              )}

              {suggestions && (
                <div className="rounded-lg border border-accent/40 bg-accent-soft px-3 py-2.5 mb-4">
                  {suggestions.length === 0 ? (
                    <div className="text-sm">
                      No channel carried clear signal. Ask someone to speak into the microphone and try again.
                    </div>
                  ) : (
                    <>
                      <div className="text-sm font-medium mb-2">
                        Channels with signal activity (most active first)
                      </div>
                      <div className="flex flex-wrap gap-2">
                        {suggestions.slice(0, 4).map((s) => (
                          <Button
                            key={s.channel}
                            size="sm"
                            variant={s === suggestions[0] ? "primary" : "secondary"}
                            onClick={() => {
                              update({ mode: "single", selected_channels: [s.channel] });
                              setSuggestions(null);
                            }}
                          >
                            Use {s.label} · {Math.round(s.activity_score * 100)}% active
                          </Button>
                        ))}
                      </div>
                      <div className="text-[11px] text-muted mt-2">{suggestions[0]!.note}</div>
                    </>
                  )}
                </div>
              )}

              <div
                className="grid gap-2"
                style={{ gridTemplateColumns: "repeat(auto-fill, minmax(118px, 1fr))" }}
              >
                {Array.from({ length: channelCount }, (_, ch) => {
                  const lv = levels[ch];
                  const cfg = cfgFor(draft, ch);
                  const selected = draft.selected_channels.includes(ch);
                  return (
                    <div
                      key={ch}
                      className={cx(
                        "rounded-lg border p-2.5 flex flex-col gap-2 transition-colors",
                        selected ? "border-accent bg-accent-soft" : "border-line bg-surface-2",
                      )}
                    >
                      <div className="flex items-center justify-between">
                        <span className="text-[11px] font-semibold text-muted tabular">IN {ch + 1}</span>
                        <span
                          className={cx(
                            "size-2 rounded-full",
                            lv?.clipping ? "bg-danger" : lv?.active ? "bg-ok" : "bg-surface-3",
                          )}
                          title={lv?.clipping ? "Clipping" : lv?.active ? "Signal" : "No signal"}
                        />
                      </div>
                      <div className="flex gap-2 h-24 items-stretch">
                        <Meter
                          vertical
                          db={lv?.rms_dbfs ?? -120}
                          peakDb={lv?.peak_dbfs}
                          clipping={lv?.clipping}
                        />
                        <div className="flex flex-col justify-between text-[10px] text-faint tabular">
                          <span>{lv ? lv.peak_dbfs.toFixed(0) : "—"}</span>
                          <span>dB</span>
                        </div>
                      </div>
                      <input
                        className="h-7 rounded-md border border-line bg-surface px-2 text-xs outline-none focus:border-accent"
                        placeholder={`Input ${ch + 1}`}
                        value={cfg.label}
                        maxLength={40}
                        onChange={(e) => updateCfg(ch, { label: e.target.value })}
                        aria-label={`Label for input ${ch + 1}`}
                      />
                      {draft.mode === "custom_mix" && selected && (
                        <label className="text-[10px] text-muted flex flex-col gap-1">
                          Gain {cfg.gain_db > 0 ? "+" : ""}
                          {cfg.gain_db} dB
                          <input
                            type="range"
                            min={-24}
                            max={24}
                            step={1}
                            value={cfg.gain_db}
                            onChange={(e) => updateCfg(ch, { gain_db: Number(e.target.value) })}
                            aria-label={`Gain for input ${ch + 1}`}
                          />
                        </label>
                      )}
                      <Button
                        size="sm"
                        variant={listening?.channel === ch ? "primary" : "ghost"}
                        icon={<Headphones size={12} />}
                        onClick={() => listen(ch)}
                        aria-pressed={listening?.channel === ch}
                        aria-label={`Listen to input ${ch + 1} on headphones`}
                        title="Hear only this channel on this computer's headphones (solo). Use headphones, not the church speakers."
                      >
                        {listening?.channel === ch ? "Listening" : "Listen"}
                      </Button>
                      <Button
                        size="sm"
                        variant={selected ? "primary" : "secondary"}
                        onClick={() => toggleChannel(ch)}
                      >
                        {selected ? (
                          <>
                            <Check size={12} /> Selected
                          </>
                        ) : (
                          "Select"
                        )}
                      </Button>
                    </div>
                  );
                })}
              </div>
            </Card>

            <Card
              title="Use for live sessions"
              subtitle="Saves this device and channel routing as the live input"
            >
              <div className="flex flex-wrap items-center gap-3">
                <div className="text-sm">
                  Sending{" "}
                  <b>
                    {draft.selected_channels
                      .map((c) => cfgFor(draft, c).label || `Input ${c + 1}`)
                      .join(" + ") || "nothing"}
                  </b>{" "}
                  to speech recognition
                </div>
                <div className="flex items-center gap-2 w-40">
                  <Meter db={state.levels?.routed_peak_dbfs ?? -120} />
                </div>
                <Button
                  size="sm"
                  variant={listening && listening.channel === null ? "primary" : "secondary"}
                  icon={<Headphones size={13} />}
                  onClick={() => listen(null)}
                  aria-pressed={!!listening && listening.channel === null}
                  title="Hear exactly what speech recognition hears, on this computer's headphones."
                >
                  {listening && listening.channel === null ? "Listening" : "Listen to this"}
                </Button>
                <div className="flex-1" />
                {saved && <Badge tone="ok">Saved</Badge>}
                <Button
                  variant="primary"
                  icon={<Save size={14} />}
                  onClick={() => apply()}
                  disabled={!!routingError || busy === "save"}
                >
                  Save as live input
                </Button>
              </div>
              {routingError && <div className="text-xs text-danger mt-2">{routingError}</div>}
              {listening && (
                <div className="text-xs text-muted mt-2">
                  Listening on this computer's output. Use headphones: on the church speakers the microphone
                  would feed back.
                </div>
              )}
              <label className="flex flex-wrap items-center gap-3 mt-4 pt-4 border-t border-line text-sm">
                <span className="font-medium">If this input disconnects, switch to</span>
                <select
                  className={cx(inputCls, "w-72")}
                  value={draft.failover_device_id ?? ""}
                  onChange={(e) => update({ failover_device_id: e.target.value || null })}
                  aria-label="Backup input"
                >
                  <option value="">Nothing — wait for it to come back</option>
                  {devices
                    .filter((d) => d.device_id !== draft.device_id)
                    .map((d) => (
                      <option key={d.device_id} value={d.device_id}>
                        {d.name}
                      </option>
                    ))}
                </select>
                <span className="text-xs text-muted basis-full">
                  Backup microphone: used only if this input stops for 3 seconds during a live session. The
                  app goes back to this input by itself when it is back and steady. Then Save as live input.
                </span>
              </label>
              <div className="flex items-center gap-2 mt-4 pt-4 border-t border-line">
                <input
                  className={cx(inputCls, "w-64")}
                  placeholder="Profile name, e.g. Sunday Morning"
                  value={profileName}
                  maxLength={60}
                  onChange={(e) => setProfileName(e.target.value)}
                  aria-label="Profile name"
                />
                <Button onClick={saveProfile} disabled={!profileName.trim() || !!routingError}>
                  Save as profile
                </Button>
              </div>
            </Card>
          </>
        )}

        {settings && <AudioOutput settings={settings} onSettings={onSettings} live={live} epoch={devices} />}
      </div>
    </div>
  );
}
