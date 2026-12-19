// Voice list with in-browser preview (preview never plays on the church speakers).
import { useEffect, useRef, useState } from "react";
import { Loader2, Play } from "lucide-react";
import { api, ApiError, token } from "../lib/api";
import type { AudioOutput, VoiceInfo } from "../lib/types";
import { Badge, Button, cx, inputCls } from "./ui";
import { Dropdown, DropdownSummary } from "./Dropdown";

export function useVoices(language: "ru" | "en" = "ru") {
  const [voices, setVoices] = useState<{ voices: VoiceInfo[]; auto: string } | null>(null);
  useEffect(() => {
    api<{ voices: VoiceInfo[]; auto: string }>(
      language === "en" ? "/api/speech/voices?language=en" : "/api/speech/voices",
    )
      .then(setVoices)
      .catch(() => setVoices(null));
  }, [language]);
  return voices;
}

export function useOutputs(epoch: unknown = 0) {
  const [outs, setOuts] = useState<AudioOutput[]>([]);
  useEffect(() => {
    api<{ outputs: AudioOutput[] }>("/api/audio/outputs")
      .then((r) => setOuts(r.outputs))
      .catch(() => setOuts([]));
  }, [epoch]);
  return outs;
}

const ENGINE: Record<VoiceInfo["engine"], string> = {
  silero: "Silero",
  piper: "Piper",
  mlx: "Qwen3-TTS",
  macos: "macOS",
};

/** The engine shown under a voice: English voices (RE6) name it in the voice name, e.g. "Heart (Kokoro)". */
const engineName = (v: VoiceInfo) =>
  v.language === "en" ? (/\(([^)]+)\)$/.exec(v.name)?.[1] ?? ENGINE[v.engine]) : ENGINE[v.engine];

export function VoicePicker({
  value,
  onChange,
  language = "ru",
}: {
  value: string;
  onChange: (id: string) => void;
  language?: "ru" | "en";
}) {
  const data = useVoices(language);
  const [playing, setPlaying] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const audio = useRef<HTMLAudioElement | null>(null);

  const preview = async (id: string) => {
    setError(null);
    setPlaying(id);
    try {
      const res = await fetch("/api/speech/preview", {
        method: "POST",
        headers: { "x-operator-token": token(), "content-type": "application/json" },
        body: JSON.stringify({ voice: id }),
      });
      if (!res.ok) throw new ApiError(res.status, (await res.json()).detail ?? res.statusText);
      const url = URL.createObjectURL(await res.blob());
      audio.current?.pause();
      audio.current = new Audio(url);
      audio.current.onended = () => URL.revokeObjectURL(url);
      await audio.current.play();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setPlaying(null);
    }
  };

  if (!data) return <span className="text-sm text-muted">Loading voices…</span>;
  const selected = value === "auto" ? data.auto : value;
  const label = language === "en" ? "English voice" : "Russian voice";
  const current = data.voices.find((v) => v.id === selected);
  const previewButton = (id: string, name: string) => (
    <Button
      size="sm"
      variant="ghost"
      icon={playing === id ? <Loader2 size={13} className="animate-spin" /> : <Play size={13} />}
      onClick={() => preview(id)}
      disabled={playing !== null}
      aria-label={name}
    >
      Preview
    </Button>
  );
  return (
    <div className="flex flex-col gap-1.5 w-full max-w-2xl">
      <div className="flex items-center gap-2">
        <Dropdown
          label={label}
          className="flex-1"
          summary={
            current ? (
              <DropdownSummary
                title={current.name}
                badges={
                  <>
                    <Badge>{current.gender === "male" ? "Male" : "Female"}</Badge>
                    {current.id === data.auto && <Badge tone="ok">Recommended</Badge>}
                    {value === "auto" && <Badge tone="accent">Auto</Badge>}
                  </>
                }
                note={current.summary}
              />
            ) : (
              <DropdownSummary title={value} />
            )
          }
        >
          {(close) => (
            <div className="flex flex-col gap-1.5" role="radiogroup" aria-label={label}>
              {data.voices
                .filter((v) => v.available)
                .map((v) => (
                  <div
                    key={v.id}
                    className={cx(
                      "flex items-start gap-3 rounded-lg border px-3 py-2",
                      selected === v.id ? "border-accent bg-accent-soft" : "border-line",
                    )}
                  >
                    <input
                      type="radio"
                      className="mt-1"
                      name={language === "en" ? "english-voice" : "voice"}
                      checked={selected === v.id}
                      onChange={() => onChange(v.id)}
                      onClick={close} // also when the chosen voice is clicked again
                      aria-label={v.name}
                    />
                    <div className="flex-1 min-w-0">
                      <div className="flex items-center gap-2 flex-wrap">
                        <span className="font-medium">{v.name}</span>
                        <Badge>{v.gender === "male" ? "Male" : "Female"}</Badge>
                        <Badge>{v.device === "GPU" ? "Mac graphics chip" : "CPU"}</Badge>
                        {v.id === data.auto && <Badge tone="ok">Recommended</Badge>}
                        {value === "auto" && v.id === data.auto && <Badge tone="accent">Auto</Badge>}
                      </div>
                      <div className="text-xs text-muted mt-0.5">{v.summary}</div>
                      <div className="text-[11px] text-faint mt-0.5">
                        {engineName(v)} · License: {v.license}
                        {v.measured.wer != null &&
                          ` · Measured on ${v.measured.on}: ${(v.measured.wer * 100).toFixed(1)}% word errors heard by Whisper, ${Math.round(1 / (v.measured.rtf ?? 1))}× faster than real time`}
                        {v.measured.cer != null &&
                          ` · Measured on ${v.measured.on}: ${(v.measured.cer * 100).toFixed(1)}% word errors heard by Whisper, ${Math.round(1 / (v.measured.rtf ?? 1))}× faster than real time`}
                        {v.download_mb > 0 &&
                          ` · ${v.download_mb >= 1000 ? `${(v.download_mb / 1000).toFixed(1)} GB` : `${v.download_mb} MB`} download`}
                      </div>
                      {v.accent_note && <div className="text-[11px] text-warn mt-0.5">{v.accent_note}</div>}
                    </div>
                    {previewButton(v.id, `Preview ${v.name}`)}
                  </div>
                ))}
            </div>
          )}
        </Dropdown>
        {current && previewButton(current.id, "Preview the chosen voice")}
      </div>
      {error && <div className="text-sm text-danger">{error}</div>}
      <p className="text-[11px] text-faint">
        Preview plays in this browser only, never on the church speakers. The first preview of a voice
        downloads it.
      </p>
    </div>
  );
}

export function OutputSelect({
  value,
  onChange,
  epoch,
  disabled,
}: {
  value: string | null;
  onChange: (id: string | null) => void;
  epoch?: unknown;
  disabled?: boolean;
}) {
  const outs = useOutputs(epoch);
  return (
    <select
      className={cx(inputCls, "w-80")}
      value={value ?? ""}
      onChange={(e) => onChange(e.target.value || null)}
      aria-label="Voice output"
      disabled={disabled}
    >
      <option value="">System default output</option>
      {value && !outs.some((d) => d.device_id === value) && (
        <option value={value}>The chosen output is not connected</option>
      )}
      {outs.map((d) => (
        <option key={d.device_id} value={d.device_id}>
          {d.name}
        </option>
      ))}
    </select>
  );
}
