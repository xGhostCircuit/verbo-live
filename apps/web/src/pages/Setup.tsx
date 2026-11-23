// Setup wizard (step 14): a checklist built from the real state (GET /api/setup). Reopen it any time.
import { useCallback, useEffect, useState } from "react";
import { CheckCircle2, Circle, CircleDashed, ListChecks } from "lucide-react";
import { api } from "../lib/api";
import type { ModelListing, Settings, SetupReport, SetupStep } from "../lib/types";
import { Badge, Button, Card, Empty, Switch, cx, inputCls } from "../components/ui";
import type { Page } from "../App";
import { startDownload } from "./Models";

const WHY: Record<string, string> = {
  audio: "The sermon audio: a mixer channel, an audio interface or a microphone.",
  models:
    "Speech recognition and translation run on this computer. Download them once; then no internet is needed.",
  translation: "English speech becomes Russian text.",
  voice: "Optional: a Russian voice reads the translation aloud on the phones and the speakers.",
  phones:
    "Listeners open a web page on their phone over the church Wi-Fi (QR code button at the top of the screen).",
  internet: "Optional: listeners at home, through your own Cloudflare tunnel.",
};
/** Russian → English (RE10): the same checklist, explained for a Russian sermon interpreted into English. */
const WHY_RU_EN: Record<string, string> = {
  ...WHY,
  translation: "Russian speech becomes English text.",
  voice: "Optional: an English voice reads the interpretation aloud on the phones and the speakers.",
  phones:
    "Listeners open an English web page on their phone over the church Wi-Fi (QR code button at the top of the screen).",
  bible: "Quoted verses use the church's English Bible (ESV when imported on this computer, otherwise KJV).",
};

function Icon({ s }: { s: SetupStep }) {
  if (s.state === "ok") return <CheckCircle2 size={18} className="text-ok shrink-0" />;
  if (s.state === "optional") return <CircleDashed size={18} className="text-faint shrink-0" />;
  return <Circle size={18} className="text-warn shrink-0" />;
}

export default function Setup({
  settings,
  onSettings,
  go,
}: {
  settings: Settings;
  onSettings: (s: Settings) => void;
  go: (p: Page) => void;
}) {
  const [report, setReport] = useState<SetupReport | null>(null);
  const ruEn = settings.languages.direction === "ru-en";
  const why = ruEn ? WHY_RU_EN : WHY;
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const load = useCallback(
    () =>
      api<SetupReport>("/api/setup")
        .then(setReport)
        .catch((e: Error) => setError(e.message)),
    [],
  );
  useEffect(() => {
    load();
    const t = setInterval(load, 3000);
    return () => clearInterval(t);
  }, [load]);

  const patch = async (body: Partial<Record<keyof Settings, unknown>>) => {
    setBusy(true);
    setError(null);
    try {
      const r = await api<{ settings: Settings }>("/api/settings", { method: "PATCH", json: body });
      onSettings(r.settings);
      await load();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  const downloadNeeded = async () => {
    setBusy(true);
    setError(null);
    try {
      const m = await api<ModelListing>("/api/models/manager");
      const ids = new Set(m.readiness.parts.filter((p) => !p.ready && p.item).map((p) => p.item));
      for (const it of m.items.filter((i) => ids.has(i.id) && !i.job)) {
        await startDownload(it, m.free_bytes, m.confirm_above_bytes);
      }
      go("models");
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  if (!report)
    return error ? (
      <div className="p-5 text-danger text-sm">{error}</div>
    ) : (
      <Empty icon={<ListChecks size={26} />} title="Checking this computer…" />
    );

  const action = (s: SetupStep) => {
    switch (s.id) {
      case "audio":
        return (
          <Button size="sm" variant={s.state === "ok" ? "ghost" : "primary"} onClick={() => go("audio")}>
            {s.state === "ok" ? "Change" : "Choose input"}
          </Button>
        );
      case "models":
        return s.state === "ok" ? (
          <Button size="sm" variant="ghost" onClick={() => go("models")}>
            Models
          </Button>
        ) : (
          <Button size="sm" variant="primary" disabled={busy} onClick={downloadNeeded}>
            Download
          </Button>
        );
      case "translation":
        return (
          <Switch
            checked={settings.translation.enabled}
            disabled={busy}
            label="Translation"
            onChange={(v) => patch({ translation: { ...settings.translation, enabled: v } })}
          />
        );
      case "voice":
        return (
          <Switch
            checked={settings.speech.enabled}
            disabled={busy}
            label={ruEn ? "English voice" : "Russian voice"}
            onChange={(v) => patch({ speech: { ...settings.speech, enabled: v } })}
          />
        );
      case "phones":
        return (
          <Switch
            checked={settings.listener.enabled}
            disabled={busy}
            label="Phone page"
            onChange={(v) => patch({ listener: { ...settings.listener, enabled: v } })}
          />
        );
      case "bible":
        return (
          <Button size="sm" variant="ghost" onClick={() => go("settings")}>
            Settings
          </Button>
        );
      case "internet":
        return (
          <Button size="sm" variant="ghost" onClick={() => go("settings")}>
            Settings
          </Button>
        );
    }
  };

  const done = report.steps.filter((s) => s.state === "ok").length;
  return (
    <div className="p-5 grid gap-4 max-w-3xl">
      <Card
        title="Set up ChurchTranslate"
        subtitle={`${done} of ${report.steps.length} ready · this page checks the real state and can be reopened any time`}
        actions={
          <div className="flex items-center gap-2">
            <select
              className={cx(inputCls, "w-32 text-xs")}
              aria-label="Interface language"
              value={settings.general.interface_language ?? "en"}
              disabled={busy}
              onChange={(e) =>
                patch({ general: { ...settings.general, interface_language: e.target.value as "en" | "ru" } })
              }
            >
              <option value="en">English</option>
              <option value="ru">Русский</option>
            </select>
            {report.ready ? (
              <Badge tone="ok">Ready for Sunday</Badge>
            ) : (
              <Badge tone="warn">Not ready yet</Badge>
            )}
          </div>
        }
      >
        <ol className="-my-2">
          {report.steps.map((s, i) => (
            <li key={s.id} className="py-3 border-b border-line last:border-0 flex gap-3 items-start">
              <Icon s={s} />
              <div className="flex-1 min-w-0">
                <div className="text-sm font-semibold">
                  {i + 1}. {s.title}
                  {!s.required && <span className="ml-2 text-xs font-normal text-faint">optional</span>}
                </div>
                <div className="text-xs text-muted mt-0.5">{why[s.id]}</div>
                <div className={s.state === "todo" ? "text-xs text-warn mt-1" : "text-xs text-faint mt-1"}>
                  {s.detail}
                </div>
              </div>
              <div className="shrink-0">{action(s)}</div>
            </li>
          ))}
        </ol>
        {error && <div className="text-xs text-danger mt-2">{error}</div>}
        <div className="flex justify-end gap-2 mt-4">
          {report.completed ? (
            <Button variant="primary" onClick={() => go("live")}>
              Go to Live Studio
            </Button>
          ) : (
            <>
              <Button variant="ghost" onClick={() => go("live")}>
                Finish later
              </Button>
              <Button
                variant="primary"
                disabled={busy || !report.ready}
                title={report.ready ? undefined : "Finish the required steps first"}
                onClick={async () => {
                  await patch({ general: { ...settings.general, setup_completed: true } });
                  go("live");
                }}
              >
                Finish setup
              </Button>
            </>
          )}
        </div>
      </Card>
    </div>
  );
}
