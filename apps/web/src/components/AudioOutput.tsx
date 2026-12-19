// Audio Studio > Audio output: where the translated voice plays (an interface or transmitter), how loud, and a test.
import { useState } from "react";
import { Loader2, Volume2 } from "lucide-react";
import { api } from "../lib/api";
import type { Settings } from "../lib/types";
import { Button, Card } from "./ui";
import { OutputSelect, useOutputs } from "./VoicePicker";

export default function AudioOutput({
  settings,
  onSettings,
  live,
  epoch,
}: {
  settings: Settings;
  onSettings: (s: Settings) => void;
  live: boolean;
  epoch: unknown;
}) {
  const sp = settings.speech;
  const outs = useOutputs(epoch);
  const [dragged, setDragged] = useState<number | null>(null); // the slider while it moves; saved on release
  const [busy, setBusy] = useState<"save" | "test" | null>(null);
  const [error, setError] = useState<string | null>(null);
  const volume = dragged ?? sp.volume;
  const current = outs.find((o) =>
    sp.output_device_id ? o.device_id === sp.output_device_id : o.is_default,
  );

  const run = async (what: "save" | "test", job: () => Promise<void>) => {
    setBusy(what);
    setError(null);
    try {
      await job();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(null);
    }
  };
  const save = (patch: Partial<Settings["speech"]>) =>
    run("save", async () => {
      const r = await api<{ settings: Settings }>("/api/settings", {
        method: "PATCH",
        json: { speech: patch },
      });
      onSettings(r.settings);
    });
  const saveVolume = async () => {
    if (dragged === null) return;
    if (dragged !== sp.volume) await save({ volume: dragged });
    setDragged(null);
  };
  const test = () =>
    run("test", async () => {
      await api("/api/audio/outputs/test", { json: { device_id: sp.output_device_id } });
    });

  return (
    <Card
      title="Audio output"
      subtitle="Where the translated voice plays: an audio interface, a mixer or a transmitter"
      bodyClass="flex flex-col gap-3 p-4"
    >
      <div className="flex flex-wrap items-center gap-3">
        <OutputSelect
          value={sp.output_device_id}
          onChange={(id) => void save({ output_device_id: id })}
          epoch={epoch}
          disabled={live || busy !== null}
        />
        <Button
          icon={busy === "test" ? <Loader2 size={14} className="animate-spin" /> : <Volume2 size={14} />}
          onClick={test}
          disabled={live || busy !== null}
          title="Plays three soft notes on this output. Not possible during a live session."
        >
          Play test sound
        </Button>
        {busy === "save" && <Loader2 size={14} className="animate-spin text-muted" />}
      </div>
      <label className="flex items-center gap-3 text-sm">
        <span className="w-28">Voice volume</span>
        <input
          type="range"
          min={0}
          max={1}
          step={0.05}
          value={volume}
          onChange={(e) => setDragged(Number(e.target.value))}
          onPointerUp={() => void saveVolume()}
          onKeyUp={() => void saveVolume()}
          onBlur={() => void saveVolume()}
          className="w-64"
          aria-label="Voice volume"
        />
        <span className="tabular w-12">{Math.round(volume * 100)}%</span>
      </label>
      {!sp.enabled && (
        <div className="text-xs text-warn">The voice is off. Turn it on in Settings, Voice.</div>
      )}
      {sp.enabled && volume === 0 && (
        <div className="text-xs text-warn">The voice volume is 0: nobody will hear the translation here.</div>
      )}
      {current?.this_computer && (
        <div className="text-xs text-warn">
          This is the computer’s own sound. It stays silent in a live session unless you press Hear on this
          computer.
        </div>
      )}
      {error && <div className="text-xs text-danger">{error}</div>}
      <div className="text-xs text-muted">
        {sp.output_device_id === null && current ? (
          <>
            <span>The system default is now:</span> <span>{current.name}</span>
          </>
        ) : (
          "The test sound always plays at the same level; the voice follows the volume above."
        )}
      </div>
    </Card>
  );
}
