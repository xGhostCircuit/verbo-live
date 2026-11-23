// Phones (steps 10-11): QR codes for the church Wi-Fi and the internet (Cloudflare), listener counts and the
// measured path comparison. QR images come from the operator API (token required) and only ever encode this
// computer's own listener address or its tunnel address. No credentials are ever in a QR.
import { useEffect, useState } from "react";
import { Copy, Download, Maximize2, X } from "lucide-react";
import { token } from "../lib/api";
import { useLive } from "../lib/live";
import { Badge, Button, Card, Stat, cx, inputCls } from "./ui";

function useQr(query: string | null, key: string) {
  const [url, setUrl] = useState<string | null>(null);
  useEffect(() => {
    let live = true;
    let made: string | null = null;
    if (!query) return;
    fetch(`/api/listener/qr.svg?${query}`, { headers: { "x-operator-token": token() } })
      .then((r) => (r.ok ? r.blob() : null))
      .then((b) => {
        if (!live || !b) return;
        made = URL.createObjectURL(b);
        setUrl(made);
      })
      .catch(() => setUrl(null));
    return () => {
      live = false;
      if (made) URL.revokeObjectURL(made);
    };
  }, [query, key]);
  return query ? url : null;
}

type Full = { qr: string; url: string; internet: boolean } | null;

function QrPanel({
  title,
  qr,
  url,
  testid,
  file,
  onFull,
  children,
}: {
  title: string;
  qr: string | null;
  url: string;
  testid: string;
  file: string;
  onFull: () => void;
  children?: React.ReactNode;
}) {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    await navigator.clipboard.writeText(url);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };
  return (
    <div className="flex flex-col gap-2">
      <div className="text-xs font-medium text-muted uppercase tracking-wide">{title}</div>
      <div className="flex gap-3 items-start">
        {qr ? (
          <img src={qr} alt={`QR code for ${url}`} className="w-28 h-28 rounded bg-white p-1 shrink-0" />
        ) : (
          <div className="w-28 h-28 rounded bg-surface-2 shrink-0" />
        )}
        <div className="flex flex-col gap-2 min-w-0">
          <div className="font-mono text-sm break-all" data-testid={testid}>
            {url}
          </div>
          <div className="flex flex-wrap gap-1.5">
            <Button size="sm" icon={<Maximize2 size={13} />} onClick={onFull} disabled={!qr}>
              Full screen
            </Button>
            <Button size="sm" variant="ghost" icon={<Copy size={13} />} onClick={copy}>
              {copied ? "Copied" : "Copy link"}
            </Button>
            {qr && (
              <a href={qr} download={file}>
                <Button size="sm" variant="ghost" icon={<Download size={13} />}>
                  QR file
                </Button>
              </a>
            )}
          </div>
          {children}
        </div>
      </div>
    </div>
  );
}

const REMOTE_STATE: Record<string, { tone: "ok" | "warn" | "danger" | "neutral"; text: string }> = {
  connected: { tone: "ok", text: "Online" },
  starting: { tone: "warn", text: "Connecting…" },
  reconnecting: { tone: "warn", text: "Reconnecting…" },
  unreachable: { tone: "danger", text: "Not reachable" },
  unverified: { tone: "warn", text: "Can't check from here" },
  error: { tone: "danger", text: "Problem" },
  not_installed: { tone: "danger", text: "Not installed" },
  off: { tone: "neutral", text: "Off" },
};

export function PhonesCard({ goSettings, english = false }: { goSettings: () => void; english?: boolean }) {
  const [state] = useLive();
  const ls = state.listener;
  const rm = ls?.remote;
  const [pick, setPick] = useState(0);
  const [full, setFull] = useState<Full>(null);
  const urls = ls?.urls ?? [];
  const index = pick < urls.length ? pick : 0;
  const current = urls[index];
  const localOn = !!ls?.enabled && ls.state === "running" && !ls.no_network && !!current;
  const remoteOn = !!rm?.enabled && !!rm.url;
  const qrLocal = useQr(localOn ? `i=${index}` : null, current?.url ?? "");
  const qrRemote = useQr(remoteOn ? "remote=1" : null, rm?.url ?? "");
  const st = ls?.listeners;
  const total = (st?.local ?? 0) + (st?.remote ?? 0);
  const rs = REMOTE_STATE[rm?.state ?? "off"] ?? { tone: "neutral" as const, text: "Off" };

  return (
    <Card
      title="Phones"
      subtitle={ls?.state === "running" ? `${total} listening` : "Off"}
      actions={
        ls?.state === "running" ? (
          <Badge tone="ok" dot>
            On
          </Badge>
        ) : ls?.state === "error" ? (
          <Badge tone="danger">Problem</Badge>
        ) : null
      }
    >
      {!ls?.enabled && !rm?.enabled ? (
        <div className="text-sm text-muted">
          Phones can't listen yet.{" "}
          <button className="text-accent underline" onClick={goSettings}>
            Let phones listen
          </button>
        </div>
      ) : (
        <div className="flex flex-col gap-4">
          {ls?.state === "error" && <div className="text-sm text-danger">{ls.error}</div>}

          {rm?.enabled && (
            <div className="flex flex-col gap-2">
              {remoteOn ? (
                <QrPanel
                  title="Internet — works on any network"
                  qr={qrRemote}
                  url={rm.url!}
                  testid="remote-url"
                  file="listen-internet-qr.svg"
                  onFull={() => qrRemote && setFull({ qr: qrRemote, url: rm.url!, internet: true })}
                >
                  <span>
                    <Badge tone={rs.tone} dot>
                      {rs.text}
                    </Badge>
                  </span>
                </QrPanel>
              ) : (
                <div className="text-sm">
                  <span className="text-xs font-medium text-muted uppercase tracking-wide">Internet</span>{" "}
                  <Badge tone={rs.tone}>{rs.text}</Badge>
                </div>
              )}
              {rm.error && rm.state !== "connected" && <div className="text-xs text-warn">{rm.error}</div>}
              {rm.mode === "quick" && rm.previous_url && (
                <div className="text-xs text-danger" role="alert">
                  The temporary internet address changed. Old QR codes and links no longer work — show the new
                  one.
                </div>
              )}
              {rm.mode === "quick" && (
                <div className="text-[11px] text-faint">
                  Quick tunnel: free, for testing. The address changes every time it starts and Cloudflare
                  allows about 200 phones at once.
                </div>
              )}
            </div>
          )}

          {ls?.enabled && ls.no_network && (
            <div className="text-sm text-warn">
              This computer is not connected to a network, so phones on the Wi-Fi can't reach it.
            </div>
          )}
          {localOn && (
            <div className="flex flex-col gap-2">
              <QrPanel
                title="Church Wi-Fi — direct, no internet needed"
                qr={qrLocal}
                url={current.url}
                testid="listener-url"
                file="listen-wifi-qr.svg"
                onFull={() => qrLocal && setFull({ qr: qrLocal, url: current.url, internet: false })}
              />
              {urls.length > 1 && (
                <select
                  className={cx(inputCls, "w-full")}
                  value={index}
                  onChange={(e) => setPick(Number(e.target.value))}
                  aria-label="Listener address"
                >
                  {urls.map((u, i) => (
                    <option key={u.url} value={i}>
                      {u.url} {u.kind === "mdns" ? "(name — may not work on Android)" : `(${u.interface})`}
                      {u.primary ? " — recommended" : ""}
                    </option>
                  ))}
                </select>
              )}
            </div>
          )}

          <div className="flex flex-col gap-1.5 text-xs" aria-label="Listening paths">
            {ls?.enabled && (
              <PathRow
                label="Local Wi-Fi — Phone → Church computer (preferred)"
                n={st?.local ?? 0}
                rtt={st?.local_rtt_ms ?? null}
              />
            )}
            {rm?.enabled && (
              <PathRow
                label="Cloudflare — Phone → Internet → Tunnel → Church computer"
                n={st?.remote ?? 0}
                rtt={st?.remote_rtt_ms ?? null}
              />
            )}
          </div>
          <div className="grid grid-cols-2 gap-4">
            <Stat label="Phones listening" value={total} />
            <Stat label="Audio sent" value={`${st?.served_mb ?? 0} MB`} />
          </div>
          <p className="text-[11px] text-faint leading-relaxed">
            {rm?.enabled
              ? "The internet code works everywhere. Phones that open it on the church Wi-Fi are offered a direct connection. "
              : ""}
            A guest Wi-Fi that keeps devices apart ("client isolation") blocks the direct path — test with one
            phone before the service.
          </p>
        </div>
      )}
      {full && (
        <div
          className="fixed inset-0 z-50 bg-white text-black flex flex-col items-center justify-center gap-6 p-6"
          role="dialog"
          aria-label="Listener QR code"
        >
          <button
            className="absolute top-4 right-4 p-2 rounded hover:bg-black/10"
            onClick={() => setFull(null)}
            aria-label="Close"
          >
            <X size={28} />
          </button>
          <div className="text-3xl font-semibold text-center" lang={english ? "en" : "ru"}>
            {english ? "English interpretation" : "Перевод на русский язык"}
          </div>
          <img src={full.qr} alt="" className="w-[min(70vh,80vw)] h-[min(70vh,80vw)]" />
          <div className="text-xl text-center" lang={english ? "en" : "ru"}>
            {english
              ? full.internet
                ? "Point your phone camera at the code. Works on Wi‑Fi and mobile data. Bring headphones."
                : "Join the church Wi‑Fi and point your phone camera at the code. Bring headphones."
              : full.internet
                ? "Наведите камеру телефона на код. Работает через Wi‑Fi и мобильный интернет. Возьмите наушники."
                : "Подключитесь к Wi‑Fi церкви и наведите камеру телефона на код. Возьмите наушники."}
          </div>
          <div className="font-mono text-2xl">{full.url.replace(/^https:\/\//, "").replace(/\/$/, "")}</div>
        </div>
      )}
    </Card>
  );
}

function PathRow({ label, n, rtt }: { label: string; n: number; rtt: number | null }) {
  return (
    <div className="flex items-center justify-between gap-3 rounded bg-surface-2 px-2 py-1.5">
      <span className="text-muted">{label}</span>
      <span className="tabular whitespace-nowrap">
        {n} {n === 1 ? "phone" : "phones"}
        {rtt != null && ` · ${rtt} ms round trip`}
      </span>
    </div>
  );
}
