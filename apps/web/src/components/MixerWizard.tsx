// Mixer setup wizard (step 15, A11 / P12 §12): twelve short steps from "plug it in" to a readiness check.
// It never claims to change settings on the mixer itself: only what this computer receives over USB.
import { useCallback, useEffect, useState, type ReactNode } from "react";
import { Check, ChevronLeft, ChevronRight, Headphones, Loader2, Search, Usb, X } from "lucide-react";
import { api } from "../lib/api";
import { useLive } from "../lib/live";
import type { AudioDevice, ChannelConfig, RoutingProfile, Settings } from "../lib/types";
import { Badge, Button, Meter, Switch, cx, inputCls } from "./ui";

interface Suggestion {
  channel: number;
  label: string;
  activity_score: number;
}

interface RecognitionCheck {
  language: "en" | "ru";
  text: string;
  words: number;
  in_expected_language: boolean;
  peak_dbfs: number;
  speech_share: number;
  clipping: boolean;
}

const STEPS = [
  "Detect audio hardware",
  "Select the mixer",
  "Device information",
  "Input channels",
  "Test audio levels",
  "Find the speaker's microphone",
  "Select the capture channel",
  "Software gain",
  "Test speech recognition",
  "Confirm the language",
  "Save the mixer profile",
  "Readiness check",
] as const;

export default function MixerWizard({
  settings,
  onSettings,
  onClose,
}: {
  settings: Settings;
  onSettings: (s: Settings) => void;
  onClose: () => void;
}) {
  const [state] = useLive();
  const [step, setStep] = useState(0);
  const [devices, setDevices] = useState<AudioDevice[]>([]);
  const [chosen, setChosen] = useState<AudioDevice | null>(null);
  const [channel, setChannel] = useState<number | null>(null);
  const [label, setLabel] = useState("Speaker");
  const [gain, setGain] = useState(0);
  const [suggestions, setSuggestions] = useState<Suggestion[] | null>(null);
  const [check, setCheck] = useState<RecognitionCheck | null>(null);
  const [confirmed, setConfirmed] = useState(false);
  const [profileName, setProfileName] = useState("Sunday Morning");
  const [failover, setFailover] = useState("");
  const [savedOk, setSavedOk] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const audio = state.audio;
  const running = audio?.state === "running" && audio.device?.device_id === chosen?.device_id;
  const channels = running ? (audio?.channels ?? 0) : 0;
  const levels = state.levels?.channels ?? [];
  const listening = audio?.listening ?? null;
  const ru = settings.languages.direction === "ru-en";

  const run = async (key: string, f: () => Promise<void>) => {
    setBusy(key);
    setError(null);
    try {
      await f();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  };

  const load = useCallback(async () => {
    const r = await api<{ devices: AudioDevice[] }>("/api/audio/devices");
    setDevices(r.devices);
  }, []);
  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- async fetch; state is set after the response
    load().catch((e) => setError(e.message));
  }, [load, state.deviceEpoch]);

  const routing = (ch: number | null, g = gain): RoutingProfile => {
    const cfg: ChannelConfig[] =
      ch === null ? [] : [{ channel: ch, label: label.trim(), gain_db: g, muted: false }];
    return {
      ...settings.audio_routing,
      name: profileName.trim() || "Mixer",
      device_id: chosen?.device_id ?? null,
      device_name: chosen?.name ?? null,
      host_api: chosen?.host_api ?? null,
      mode: "single",
      selected_channels: [ch ?? 0],
      channel_configs: cfg,
      failover_device_id: failover || null,
    };
  };
  const save = async (r: RoutingProfile, extra: Partial<Settings> = {}) => {
    const out = await api<{ settings: Settings }>("/api/settings", {
      method: "PATCH",
      json: { audio_routing: r, ...extra },
    });
    onSettings(out.settings);
  };

  const pick = (d: AudioDevice) =>
    run("pick", async () => {
      setChosen(d);
      setChannel(null);
      setSuggestions(null);
      setCheck(null);
      await api("/api/audio/monitor/start", {
        json: {
          device_id: d.device_id,
          routing: { ...routing(0), device_id: d.device_id, device_name: d.name },
        },
      });
    });

  const find = () =>
    run("find", async () => {
      await new Promise((r) => setTimeout(r, 4000));
      const r = await api<{ suggestions: Suggestion[] }>("/api/audio/activity");
      setSuggestions(r.suggestions);
    });

  const listen = (ch: number | null) =>
    run("listen", async () => {
      const same = listening && listening.channel === ch;
      await api(same ? "/api/audio/listen/stop" : "/api/audio/listen", { json: same ? {} : { channel: ch } });
    });

  const chooseChannel = (ch: number) =>
    run("channel", async () => {
      setChannel(ch);
      setCheck(null);
      await save(routing(ch));
    });

  const setGainSaved = (g: number) => {
    setGain(g);
    if (channel !== null) void run("gain", () => save(routing(channel, g)));
  };

  const testRecognition = () =>
    run("test", async () => {
      setCheck(null);
      setConfirmed(false);
      setCheck(await api<RecognitionCheck>("/api/audio/test-recognition", { json: { seconds: 8 } }));
    });

  const saveProfile = () =>
    run("save", async () => {
      const p = routing(channel);
      const others = settings.saved_profiles.filter((x) => x.name !== p.name);
      await save(p, { saved_profiles: [...others, p] } as Partial<Settings>);
      setSavedOk(true);
    });

  const close = async () => {
    if (listening) await api("/api/audio/listen/stop", { json: {} }).catch(() => undefined);
    onClose();
  };

  const mixers = devices.filter((d) => d.likely_mixer_or_interface);
  const lv = channel !== null ? levels[channel] : undefined;
  const routedDb = state.levels?.routed_peak_dbfs ?? -120;
  const levelOk = check ? !check.clipping && check.peak_dbfs > -30 && check.speech_share > 0.2 : false;
  const ready = [
    ["Mixer connected and sending audio", running],
    ["Speaker's channel selected", channel !== null],
    ["Speech level good (not too quiet, no clipping)", levelOk],
    [
      ru ? "Speech recognition understood Russian" : "Speech recognition understood English",
      !!check?.in_expected_language && confirmed,
    ],
    ["Mixer profile saved", savedOk],
  ] as const;

  const canNext = [
    true,
    running,
    running,
    running,
    running,
    running,
    channel !== null,
    channel !== null,
    !!check,
    confirmed,
    savedOk,
    true,
  ][step];

  const body: ReactNode[] = [
    <>
      <p>
        Plug the mixer&apos;s USB cable (the USB port on the back of the mixer) into this computer and switch
        the mixer on. New devices appear here within a few seconds.
      </p>
      <DeviceList devices={devices} chosen={chosen} onPick={null} />
      {mixers.length === 0 && (
        <p className="text-xs text-muted">
          No mixer or audio interface found yet. Check the cable, the mixer&apos;s power, and on Windows the
          mixer&apos;s USB driver.
        </p>
      )}
    </>,
    <>
      <p>Choose the mixer. The meters start as soon as you choose it.</p>
      <DeviceList devices={devices} chosen={chosen} onPick={pick} busy={busy === "pick"} />
    </>,
    chosen && (
      <dl className="grid grid-cols-[max-content_1fr] gap-x-4 gap-y-1.5 text-sm">
        <dt className="text-muted">Name</dt>
        <dd>{chosen.name}</dd>
        <dt className="text-muted">Maker</dt>
        <dd>
          {chosen.manufacturer ?? "Not reported"}{" "}
          {chosen.manufacturer_source === "inferred" && <Badge>guessed from the name</Badge>}
        </dd>
        <dt className="text-muted">Connection</dt>
        <dd>{chosen.transport === "unknown" ? "Not reported" : chosen.transport}</dd>
        <dt className="text-muted">Driver</dt>
        <dd>{chosen.host_api}</dd>
        <dt className="text-muted">Input channels</dt>
        <dd>{chosen.max_input_channels}</dd>
        <dt className="text-muted">Sample rate</dt>
        <dd>{audio?.sample_rate ?? chosen.default_sample_rate} Hz</dd>
      </dl>
    ),
    <>
      <p>{`Channels received from the mixer: ${channels}`}</p>
      {channels > 0 && channels <= 2 && (
        <p className="text-sm text-warn">
          Only a stereo feed comes over USB, so single microphones cannot be picked here. To send only the
          speaker&apos;s microphone, change the mixer&apos;s own USB routing (on the console), or use its
          multitrack USB mode if it has one.
        </p>
      )}
    </>,
    <>
      <p>Ask someone to speak into the speaker&apos;s microphone. Channels with sound move.</p>
      <Meters channels={channels} levels={levels} />
    </>,
    <>
      <p>
        Keep someone talking into the speaker&apos;s microphone, then press Find. Check by ear with Listen (use
        headphones). The loudest channel is not always the speaker.
      </p>
      <div className="flex flex-wrap gap-2">
        <Button
          icon={busy === "find" ? <Loader2 size={13} className="animate-spin" /> : <Search size={13} />}
          onClick={find}
          disabled={!!busy || channels < 1}
        >
          {busy === "find" ? "Listening for 4 s…" : "Find speaking channel"}
        </Button>
      </div>
      {suggestions && suggestions.length === 0 && (
        <p className="text-sm text-warn">
          No channel carried clear signal. Ask someone to speak and try again.
        </p>
      )}
      {suggestions && suggestions.length > 0 && (
        <div className="flex flex-col gap-1.5">
          {suggestions.slice(0, 4).map((s) => (
            <div key={s.channel} className="flex items-center gap-2 text-sm">
              <span className="w-24">Input {s.channel + 1}</span>
              <span className="text-muted w-28">{Math.round(s.activity_score * 100)}% active</span>
              <ListenButton ch={s.channel} listening={listening} onListen={listen} />
            </div>
          ))}
        </div>
      )}
    </>,
    <>
      <p>Choose the channel that carries the speaker&apos;s voice.</p>
      <div className="grid gap-1.5" style={{ gridTemplateColumns: "repeat(auto-fill, minmax(150px, 1fr))" }}>
        {Array.from({ length: channels }, (_, ch) => (
          <div
            key={ch}
            className={cx(
              "rounded-lg border p-2 flex flex-col gap-1.5",
              channel === ch ? "border-accent bg-accent-soft" : "border-line bg-surface-2",
            )}
          >
            <div className="flex items-center gap-2">
              <span className="text-xs font-semibold tabular">IN {ch + 1}</span>
              <Meter db={levels[ch]?.rms_dbfs ?? -120} className="flex-1" />
            </div>
            <div className="flex gap-1">
              <Button
                size="sm"
                variant={channel === ch ? "primary" : "secondary"}
                onClick={() => chooseChannel(ch)}
                aria-label={`Use input ${ch + 1}`}
              >
                {channel === ch ? (
                  <>
                    <Check size={12} /> Chosen
                  </>
                ) : (
                  "Use"
                )}
              </Button>
              <ListenButton ch={ch} listening={listening} onListen={listen} />
            </div>
          </div>
        ))}
      </div>
      <label className="flex items-center gap-2 text-sm">
        Channel name
        <input
          className={cx(inputCls, "w-48")}
          value={label}
          maxLength={40}
          onChange={(e) => setLabel(e.target.value)}
          onBlur={() => channel !== null && void run("label", () => save(routing(channel)))}
          aria-label="Channel name"
        />
      </label>
    </>,
    <>
      <p>
        The bar shows what speech recognition receives. While the speaker talks it should reach the middle,
        often the upper part, and never turn red. This changes only what this computer receives, not the
        mixer.
      </p>
      <div className="flex items-center gap-3">
        <span className="text-sm w-36">Received level</span>
        <Meter db={routedDb} clipping={lv?.clipping} className="w-64" />
      </div>
      <label className="flex items-center gap-3 text-sm">
        <span className="w-36">{`Gain ${gain > 0 ? "+" : ""}${gain} dB`}</span>
        <input
          type="range"
          min={-24}
          max={24}
          step={1}
          value={gain}
          onChange={(e) => setGainSaved(Number(e.target.value))}
          aria-label="Software gain"
          className="w-64"
        />
      </label>
      <div className="flex items-center gap-3 text-sm">
        <Switch
          checked={settings.audio_processing.auto_gain}
          onChange={(v) =>
            void run("agc", async () => {
              const out = await api<{ settings: Settings }>("/api/settings", {
                method: "PATCH",
                json: { audio_processing: { auto_gain: v } },
              });
              onSettings(out.settings);
            })
          }
          label="Automatic volume"
        />
        <span>
          Automatic volume (for a feed that is too quiet or uneven; applies when monitoring restarts)
        </span>
      </div>
    </>,
    <>
      <p>
        {ru
          ? "Ask the speaker (or someone) to say a few sentences in Russian, then press Test. The app records 8 seconds and shows what it understood."
          : "Ask the speaker (or someone) to say a few sentences in English, then press Test. The app records 8 seconds and shows what it understood."}
      </p>
      <Button
        variant="primary"
        icon={busy === "test" ? <Loader2 size={13} className="animate-spin" /> : undefined}
        onClick={testRecognition}
        disabled={!!busy}
      >
        {busy === "test" ? "Recording and recognizing…" : "Test speech recognition (8 s)"}
      </Button>
      {check && (
        <div className="rounded-lg border border-line bg-surface-2 p-3 text-sm flex flex-col gap-1">
          <div className="text-muted text-xs">Heard:</div>
          <div lang={check.language}>{check.text || "(nothing recognized)"}</div>
          <div className="text-xs text-muted">
            {`Peak ${check.peak_dbfs} dBFS · speech ${Math.round(check.speech_share * 100)}% of the time`}
            {check.clipping && <span className="text-danger"> Clipping: lower the gain.</span>}
          </div>
        </div>
      )}
    </>,
    <>
      {check ? (
        <>
          <p>
            {check.in_expected_language ? (
              <Badge tone="ok">{ru ? "The text is in Russian" : "The text is in English"}</Badge>
            ) : (
              <Badge tone="danger">{ru ? "The text is not in Russian" : "The text is not in English"}</Badge>
            )}
          </p>
          {!check.in_expected_language && (
            <p className="text-sm">
              Check the channel (step 7) and that the direction in Settings → Languages matches the language
              the speaker speaks.
            </p>
          )}
          <label className="flex items-center gap-2 text-sm">
            <input
              type="checkbox"
              checked={confirmed}
              disabled={!check.in_expected_language}
              onChange={(e) => setConfirmed(e.target.checked)}
            />
            Yes, this is what was said (small mistakes are fine)
          </label>
        </>
      ) : (
        <p>Run the speech recognition test first.</p>
      )}
    </>,
    <>
      <label className="flex items-center gap-3 text-sm">
        <span className="w-40">Profile name</span>
        <input
          className={cx(inputCls, "w-64")}
          value={profileName}
          maxLength={60}
          onChange={(e) => setProfileName(e.target.value)}
          aria-label="Profile name"
        />
      </label>
      <label className="flex items-center gap-3 text-sm">
        <span className="w-40">Backup input</span>
        <select
          className={cx(inputCls, "w-64")}
          value={failover}
          onChange={(e) => setFailover(e.target.value)}
          aria-label="Backup input"
        >
          <option value="">Nothing — wait for it to come back</option>
          {devices
            .filter((d) => d.device_id !== chosen?.device_id)
            .map((d) => (
              <option key={d.device_id} value={d.device_id}>
                {d.name}
              </option>
            ))}
        </select>
      </label>
      <div className="flex items-center gap-3">
        <Button variant="primary" onClick={saveProfile} disabled={!profileName.trim() || !!busy}>
          Save profile and use it for live sessions
        </Button>
        {savedOk && <Badge tone="ok">Saved</Badge>}
      </div>
    </>,
    <ul className="flex flex-col gap-2 text-sm">
      {ready.map(([text, ok]) => (
        <li key={text} className="flex items-center gap-2">
          {ok ? <Check size={15} className="text-ok" /> : <X size={15} className="text-danger" />}
          {text}
        </li>
      ))}
      <li className="mt-2 font-medium">
        {ready.every(([, ok]) => ok) ? (
          <Badge tone="ok">Ready for a service</Badge>
        ) : (
          <Badge tone="warn">Not ready yet: go back to the step marked with ✕</Badge>
        )}
      </li>
    </ul>,
  ];

  return (
    <div className="fixed inset-0 z-50 bg-black/50 flex items-center justify-center p-4" role="presentation">
      <div
        role="dialog"
        aria-label="Mixer setup"
        className="bg-surface border border-line rounded-xl shadow-2xl w-full max-w-3xl max-h-[90vh] flex flex-col"
      >
        <div className="flex items-center gap-3 px-5 py-3 border-b border-line">
          <Usb size={18} />
          <div className="font-semibold">Mixer setup</div>
          <div className="text-sm text-muted">{`Step ${step + 1} of ${STEPS.length}: ${STEPS[step]}`}</div>
          <div className="flex-1" />
          <button className="p-1.5 rounded hover:bg-surface-3" onClick={close} aria-label="Close">
            <X size={18} />
          </button>
        </div>
        <ol className="flex gap-1 px-5 pt-3" aria-label="Steps">
          {STEPS.map((s, i) => (
            <li
              key={s}
              title={s}
              className={cx(
                "h-1.5 flex-1 rounded-full",
                i < step ? "bg-ok" : i === step ? "bg-accent" : "bg-surface-3",
              )}
            />
          ))}
        </ol>
        <div className="px-5 py-4 overflow-y-auto flex flex-col gap-3 text-sm leading-relaxed">
          {body[step]}
          {error && <div className="text-xs text-danger">{error}</div>}
        </div>
        <div className="flex items-center gap-2 px-5 py-3 border-t border-line">
          <Button
            icon={<ChevronLeft size={14} />}
            onClick={() => setStep((s) => s - 1)}
            disabled={step === 0}
          >
            Back
          </Button>
          <div className="flex-1" />
          {step < STEPS.length - 1 ? (
            <Button variant="primary" onClick={() => setStep((s) => s + 1)} disabled={!canNext}>
              Next <ChevronRight size={14} />
            </Button>
          ) : (
            <Button variant="primary" onClick={close}>
              Finish
            </Button>
          )}
        </div>
      </div>
    </div>
  );
}

function DeviceList({
  devices,
  chosen,
  onPick,
  busy,
}: {
  devices: AudioDevice[];
  chosen: AudioDevice | null;
  onPick: ((d: AudioDevice) => void) | null;
  busy?: boolean;
}) {
  const sorted = [...devices].sort(
    (a, b) => Number(b.likely_mixer_or_interface) - Number(a.likely_mixer_or_interface),
  );
  return (
    <div className="flex flex-col gap-1.5">
      {sorted.map((d) => (
        <div
          key={d.device_id}
          className={cx(
            "flex items-center gap-3 rounded-lg border px-3 py-2",
            chosen?.device_id === d.device_id ? "border-accent bg-accent-soft" : "border-line bg-surface-2",
          )}
        >
          <div className="flex-1 min-w-0">
            <div className="font-medium truncate">{d.name}</div>
            <div className="text-xs text-muted">{`Channels: ${d.max_input_channels} · ${d.host_api}`}</div>
          </div>
          {d.likely_mixer_or_interface && <Badge tone="accent">Mixer / interface</Badge>}
          {onPick && (
            <Button
              size="sm"
              variant={chosen?.device_id === d.device_id ? "primary" : "secondary"}
              onClick={() => onPick(d)}
              disabled={busy}
            >
              {chosen?.device_id === d.device_id ? "Chosen" : "Choose"}
            </Button>
          )}
        </div>
      ))}
    </div>
  );
}

function Meters({
  channels,
  levels,
}: {
  channels: number;
  levels: { rms_dbfs: number; clipping: boolean }[];
}) {
  return (
    <div
      className="grid gap-x-4 gap-y-1"
      style={{ gridTemplateColumns: "repeat(auto-fill, minmax(200px, 1fr))" }}
    >
      {Array.from({ length: channels }, (_, ch) => (
        <div key={ch} className="flex items-center gap-2">
          <span className="text-xs tabular w-12">IN {ch + 1}</span>
          <Meter db={levels[ch]?.rms_dbfs ?? -120} clipping={levels[ch]?.clipping} className="flex-1" />
        </div>
      ))}
    </div>
  );
}

function ListenButton({
  ch,
  listening,
  onListen,
}: {
  ch: number;
  listening: { channel: number | null } | null;
  onListen: (ch: number) => void;
}) {
  const on = listening?.channel === ch;
  return (
    <Button
      size="sm"
      variant={on ? "primary" : "ghost"}
      icon={<Headphones size={12} />}
      onClick={() => onListen(ch)}
      aria-pressed={on}
      aria-label={`Listen to input ${ch + 1} on headphones`}
    >
      {on ? "Listening" : "Listen"}
    </Button>
  );
}
