import { useCallback, useEffect, useState } from "react";
import {
  AudioLines,
  BookOpen,
  BookText,
  ClipboardCheck,
  Cpu,
  Globe,
  History,
  ListChecks,
  Mic2,
  MicOff,
  Music,
  Package,
  QrCode,
  Radio,
  Settings as SettingsIcon,
  Smartphone,
  VolumeX,
  X,
  Wifi,
  WifiOff,
} from "lucide-react";
import { LiveContext, useLiveConnection, type Notice } from "./lib/live";
import { setInterfaceLanguage } from "./lib/i18n";
import { api } from "./lib/api";
import type { Settings } from "./lib/types";
import { Badge, Button, cx } from "./components/ui";
import InputLostBanner from "./components/InputLostBanner";
import LiveStudio from "./pages/LiveStudio";
import AudioStudio from "./pages/AudioStudio";
import Sessions from "./pages/Sessions";
import Hardware from "./pages/Hardware";
import Models from "./pages/Models";
import Setup from "./pages/Setup";
import SettingsPage from "./pages/Settings";
import Review from "./pages/Review";
import Bible from "./pages/Bible";
import Glossary from "./pages/Glossary";
import { OPEN_BIBLE_EVENT } from "./components/Attention";
import { PhonesCard } from "./components/Phones";

export type Page =
  | "live"
  | "audio"
  | "sessions"
  | "bible"
  | "glossary"
  | "review"
  | "hardware"
  | "models"
  | "settings"
  | "setup";

const NAV: { id: Page; label: string; icon: typeof Radio; key: string }[] = [
  { id: "live", label: "Live Studio", icon: Radio, key: "1" },
  { id: "audio", label: "Audio Studio", icon: AudioLines, key: "2" },
  { id: "sessions", label: "Sessions", icon: History, key: "3" },
  { id: "bible", label: "Bible", icon: BookOpen, key: "4" },
  { id: "glossary", label: "Glossary", icon: BookText, key: "5" },
  { id: "review", label: "Translation Review", icon: ClipboardCheck, key: "6" },
  { id: "hardware", label: "Hardware", icon: Cpu, key: "7" },
  { id: "models", label: "Models", icon: Package, key: "8" },
  { id: "settings", label: "Settings", icon: SettingsIcon, key: "9" },
  { id: "setup", label: "Setup", icon: ListChecks, key: "0" },
];

function applyTheme(theme: Settings["general"]["theme"]) {
  const t =
    theme === "system" ? (matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark") : theme;
  document.documentElement.dataset.theme = t;
}

export default function App() {
  const live = useLiveConnection();
  const [state, dispatch] = live;
  const [page, setPage] = useState<Page>(() => (location.hash.slice(1) as Page) || "live");
  const [settings, setSettings] = useState<Settings | null>(null);
  const [pendingDevice, setPendingDevice] = useState<string | null>(null);
  const [bibleQuery, setBibleQuery] = useState<string | null>(null);
  const [qrOpen, setQrOpen] = useState(false);

  useEffect(() => {
    const open = (e: Event) => {
      setBibleQuery((e as CustomEvent<string>).detail);
      setPage("bible");
    };
    window.addEventListener(OPEN_BIBLE_EVENT, open);
    return () => window.removeEventListener(OPEN_BIBLE_EVENT, open);
  }, []);

  const uiLang = settings?.general.interface_language ?? "en";
  useEffect(() => setInterfaceLanguage(uiLang), [uiLang]); // operator screens in Russian (RE10)

  const reloadSettings = useCallback(async () => {
    const r = await api<{ settings: Settings }>("/api/settings");
    setSettings(r.settings);
    applyTheme(r.settings.general.theme);
  }, []);

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- async fetch; state is set after the response
    reloadSettings().catch(() => {});
  }, [reloadSettings, state.autoEpoch]); // the automatic input saves the device/channels it chose

  useEffect(() => {
    history.replaceState(null, "", `#${page}`);
  }, [page]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!(e.metaKey || e.ctrlKey) || e.shiftKey || e.altKey) return;
      const item = NAV.find((n) => n.key === e.key);
      if (item) {
        e.preventDefault();
        setPage(item.id);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  useEffect(() => {
    if (!qrOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setQrOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [qrOpen]);

  const onUseDevice = (n: Notice) => {
    if (n.device) setPendingDevice(n.device.device_id);
    setPage("audio");
    dispatch({ type: "_dismiss", data: n.id });
  };

  const isLive = !!state.session;
  const audioState = state.audio?.state ?? "idle";

  return (
    <LiveContext.Provider value={live}>
      <div className="flex h-full">
        <aside className="w-[220px] shrink-0 border-r border-line bg-surface flex flex-col">
          <div className="h-14 flex items-center gap-2.5 px-4 border-b border-line">
            <div className="size-7 rounded-lg bg-accent grid place-items-center text-white">
              <Mic2 size={15} strokeWidth={2.4} />
            </div>
            <div className="leading-tight">
              <div className="text-[13px] font-semibold">ChurchTranslate</div>
              <div className="text-[10px] uppercase tracking-[0.14em] text-faint font-semibold">
                Pro · Operator
              </div>
            </div>
          </div>
          <nav className="flex-1 p-2 flex flex-col gap-0.5" aria-label="Main">
            {NAV.map(({ id, label, icon: Icon, key }) => (
              <button
                key={id}
                onClick={() => setPage(id)}
                aria-current={page === id ? "page" : undefined}
                className={cx(
                  "group flex items-center gap-2.5 h-9 px-2.5 rounded-lg text-[13px] font-medium transition-colors",
                  page === id ? "bg-accent-soft text-accent" : "text-muted hover:text-fg hover:bg-surface-3",
                )}
              >
                <Icon size={16} />
                <span className="flex-1 text-left">{label}</span>
                <kbd className="text-[10px] text-faint opacity-0 group-hover:opacity-100 font-mono">
                  ⌘{key}
                </kbd>
              </button>
            ))}
          </nav>
          <div className="p-3 border-t border-line text-[11px] text-faint leading-relaxed">
            All speech processing runs on this computer. No cloud AI services are used.
          </div>
        </aside>

        <div className="flex-1 flex flex-col min-w-0">
          <header className="h-14 shrink-0 border-b border-line bg-surface flex items-center gap-3 px-5">
            <h1 className="text-[15px] font-semibold">{NAV.find((n) => n.id === page)?.label}</h1>
            <div className="flex-1" />
            {settings && (
              <button
                type="button"
                onClick={() => setPage("settings")}
                title="Interpretation direction — change it in Settings → Languages & direction"
              >
                <Badge tone={settings.languages.direction === "ru-en" ? "warn" : "accent"}>
                  {settings.languages.direction === "ru-en" ? "RU → EN" : "EN → RU"}
                </Badge>
              </button>
            )}
            {isLive ? (
              <Badge tone="live" dot>
                LIVE · {state.session?.name}
              </Badge>
            ) : (
              <Badge>Not live</Badge>
            )}
            <Badge
              tone={audioState === "running" ? "ok" : audioState === "device_lost" ? "danger" : "neutral"}
              dot
            >
              Audio {audioState === "running" ? "on" : audioState === "device_lost" ? "lost" : "off"}
            </Badge>
            <span
              title={
                state.internet?.state === "online"
                  ? `Internet reachable (${state.internet.latency_ms} ms to ${state.internet.target}). Needed only for remote listeners and downloads.`
                  : state.internet?.state === "offline"
                    ? "No internet. Everything on this computer keeps working; remote listeners and downloads need the internet."
                    : "Internet check is off or not yet run (Settings → Network)."
              }
            >
              <Badge
                tone={
                  state.internet?.state === "online"
                    ? "ok"
                    : state.internet?.state === "offline"
                      ? "warn"
                      : "neutral"
                }
              >
                <Globe size={12} />
                {state.internet?.state === "online"
                  ? "Internet"
                  : state.internet?.state === "offline"
                    ? "No internet"
                    : state.internet?.state === "disabled"
                      ? "Internet check off"
                      : "Checking internet…"}
              </Badge>
            </span>
            {state.speech?.muted_by_hand && (
              <span
                title="You pressed Mute all. It stays muted until you press Unmute all; it does not turn back on by itself."
                data-testid="muted-by-hand"
              >
                <Badge tone="warn">
                  <VolumeX size={12} />
                  Muted by you
                </Badge>
              </span>
            )}
            {(state.song || state.speech?.auto_muted) && (
              <span
                title={
                  state.speech?.auto_muted
                    ? "Muted by itself for a song. It turns back on when someone speaks, or press Unmute all."
                    : "The sound classifier hears singing or music. Suggest only: translation goes on as usual; use Mute all if you want silence."
                }
                data-testid="song-hint"
              >
                <Badge tone="warn">
                  <Music size={12} />
                  {state.speech?.auto_muted ? "Muted: song" : "Song?"}
                </Badge>
              </span>
            )}
            {state.stalled && (
              <span
                title="No sound is arriving from the input during the live session"
                data-testid="no-sound"
              >
                <Badge tone="danger">
                  <MicOff size={12} />
                  No sound from {state.stalled.device}
                </Badge>
              </span>
            )}
            <Badge tone={state.connected ? "ok" : "danger"}>
              {state.connected ? <Wifi size={12} /> : <WifiOff size={12} />}
              {state.connected ? "Engine connected" : "Reconnecting to engine…"}
            </Badge>
            <Button
              size="sm"
              variant="primary"
              icon={<QrCode size={14} />}
              onClick={() => setQrOpen(true)}
              title="Show the QR code phones scan to listen"
              data-testid="qr-open"
            >
              QR code
            </Button>
            {state.listener?.state === "running" &&
              (() => {
                const wifi = state.listener.listeners?.local ?? 0;
                const web = state.listener.listeners?.remote ?? 0;
                return (
                  <span
                    title={`Phones listening now: ${wifi} on the church Wi-Fi, ${web} over the internet`}
                    data-testid="phones-count"
                  >
                    <Badge tone={wifi + web > 0 ? "ok" : "neutral"}>
                      <Smartphone size={12} />
                      {wifi + web}
                    </Badge>
                  </span>
                );
              })()}
          </header>

          <InputLostBanner />

          <main className="flex-1 min-h-0 overflow-auto">
            {settings && !settings.general.setup_completed && page !== "setup" && (
              <div className="mx-5 mt-4 px-4 py-2.5 rounded-lg border border-warn/40 bg-warn/10 text-sm flex items-center gap-3">
                <ListChecks size={16} className="text-warn" />
                <span>Setup is not finished yet.</span>
                <Button size="sm" variant="ghost" className="ml-auto" onClick={() => setPage("setup")}>
                  Open setup
                </Button>
              </div>
            )}
            {page === "live" && (
              <LiveStudio
                settings={settings}
                goAudio={() => setPage("audio")}
                goSettings={() => setPage("settings")}
              />
            )}
            {page === "audio" && (
              <AudioStudio
                settings={settings}
                onSettings={setSettings}
                pendingDevice={pendingDevice}
                clearPending={() => setPendingDevice(null)}
              />
            )}
            {page === "sessions" && <Sessions />}
            {page === "bible" && <Bible key={bibleQuery ?? ""} initialQuery={bibleQuery} />}
            {page === "glossary" && <Glossary />}
            {page === "review" && <Review />}
            {page === "hardware" && <Hardware goSettings={() => setPage("settings")} />}
            {page === "models" && <Models />}
            {page === "setup" && settings && (
              <Setup settings={settings} onSettings={setSettings} go={setPage} />
            )}
            {page === "settings" && settings && (
              <SettingsPage
                settings={settings}
                onSaved={(s) => {
                  setSettings(s);
                  applyTheme(s.general.theme);
                }}
              />
            )}
          </main>
        </div>
      </div>

      {qrOpen && (
        <div
          className="fixed inset-0 z-40 bg-black/60 flex items-start justify-center p-6 overflow-auto"
          onClick={(e) => e.target === e.currentTarget && setQrOpen(false)}
        >
          <div
            className="w-full max-w-[560px] mt-10"
            role="dialog"
            aria-label="Phones QR code"
            aria-modal="true"
          >
            <div className="flex justify-end mb-2">
              <Button size="sm" icon={<X size={14} />} onClick={() => setQrOpen(false)}>
                Close
              </Button>
            </div>
            <PhonesCard
              goSettings={() => {
                setQrOpen(false);
                setPage("settings");
              }}
              english={settings?.languages.direction === "ru-en"}
            />
          </div>
        </div>
      )}

      <div className="fixed top-16 right-4 z-50 flex flex-col gap-2 w-[360px]" aria-live="polite">
        {state.notices.slice(0, 4).map((n) => (
          <div
            key={n.id}
            className={cx(
              "rounded-xl border bg-surface shadow-xl shadow-black/30 p-3.5 flex gap-3",
              n.kind === "error" ? "border-danger/50" : n.kind === "warn" ? "border-warn/50" : "border-line",
            )}
          >
            <div className="flex-1 min-w-0">
              <div className="text-sm font-semibold">{n.title}</div>
              {n.body && <div className="text-xs text-muted mt-0.5 break-words">{n.body}</div>}
              {n.routing && (
                <div className="flex gap-2 mt-2.5">
                  <Button
                    size="sm"
                    variant="primary"
                    onClick={async () => {
                      await api("/api/settings", { method: "PATCH", json: { audio_routing: n.routing } });
                      dispatch({ type: "_dismiss", data: n.id });
                      reloadSettings().catch(() => {});
                    }}
                  >
                    Use channel {(n.routing.selected_channels[0] ?? 0) + 1}
                  </Button>
                  <Button
                    size="sm"
                    variant="ghost"
                    onClick={() => dispatch({ type: "_dismiss", data: n.id })}
                  >
                    Keep current
                  </Button>
                </div>
              )}
              {n.device && (
                <div className="flex gap-2 mt-2.5">
                  <Button size="sm" variant="primary" onClick={() => onUseDevice(n)} disabled={isLive}>
                    Open in Audio Studio
                  </Button>
                  <Button
                    size="sm"
                    variant="ghost"
                    onClick={() => dispatch({ type: "_dismiss", data: n.id })}
                  >
                    Ignore
                  </Button>
                </div>
              )}
            </div>
            <button
              aria-label="Dismiss"
              className="text-faint hover:text-fg self-start"
              onClick={() => dispatch({ type: "_dismiss", data: n.id })}
            >
              <X size={15} />
            </button>
          </div>
        ))}
      </div>
    </LiveContext.Provider>
  );
}
