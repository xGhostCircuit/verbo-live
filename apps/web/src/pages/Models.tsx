// Model manager (step 14): every AI model download, its status here, explicit download / pause / remove.
import { useCallback, useEffect, useState } from "react";
import {
  CheckCircle2,
  Download,
  HardDrive,
  Package,
  Pause,
  ShieldCheck,
  Trash2,
  TriangleAlert,
} from "lucide-react";
import { api } from "../lib/api";
import type { ModelItem, ModelListing } from "../lib/types";
import { Badge, Button, Card, Empty, Stat, cx } from "../components/ui";

const KIND: Record<ModelItem["kind"], string> = {
  asr: "Speech recognition (English)",
  translation: "Translation (English → Russian)",
  voice: "Russian voices",
};

export function fmtBytes(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(n >= 1e10 ? 0 : 1)} GB`;
  if (n >= 1e6) return `${Math.round(n / 1e6)} MB`;
  return `${Math.round(n / 1e3)} KB`;
}

export function useModels() {
  const [data, setData] = useState<ModelListing | null>(null);
  const [error, setError] = useState<string | null>(null);
  const load = useCallback(
    () =>
      api<ModelListing>("/api/models/manager")
        .then((d) => {
          setData(d);
          setError(null);
        })
        .catch((e: Error) => setError(e.message)),
    [],
  );
  const active = data?.items.some(
    (i) => i.job && ["starting", "downloading", "verifying"].includes(i.job.state),
  );
  useEffect(() => {
    load();
    const t = setInterval(load, active ? 1000 : 10000);
    return () => clearInterval(t);
  }, [load, active]);
  return { data, error, reload: load };
}

export async function startDownload(item: ModelItem, free: number, confirmAbove: number): Promise<boolean> {
  const need = item.remaining_bytes || item.size_bytes;
  if (need > confirmAbove) {
    const ok = window.confirm(
      `Download ${item.name}?\n\n${fmtBytes(need)} to download · ${fmtBytes(free)} free on this disk.\n` +
        `License: ${item.license}\n\nYou can pause and resume.`,
    );
    if (!ok) return false;
  }
  await api("/api/models/download", { method: "POST", json: { id: item.id } });
  return true;
}

function StateBadge({ item }: { item: ModelItem }) {
  const j = item.job;
  if (j?.state === "downloading" || j?.state === "starting") return <Badge tone="accent">Downloading</Badge>;
  if (j?.state === "verifying") return <Badge tone="accent">Checking files</Badge>;
  if (j?.state === "paused") return <Badge tone="warn">Paused</Badge>;
  if (j?.state === "error") return <Badge tone="danger">Download failed</Badge>;
  if (item.state === "built_in") return <Badge tone="ok">Built in</Badge>;
  if (item.state === "installed")
    return <Badge tone="ok">{item.verified ? "Installed · verified" : "Installed"}</Badge>;
  if (item.state === "partial") return <Badge tone="warn">Partly downloaded</Badge>;
  return <Badge>Not downloaded</Badge>;
}

function Row({ item, listing, reload }: { item: ModelItem; listing: ModelListing; reload: () => void }) {
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const j = item.job;
  const running = j && ["starting", "downloading", "verifying"].includes(j.state);
  const act = async (fn: () => Promise<unknown>) => {
    setBusy(true);
    setErr(null);
    try {
      await fn();
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(false);
      reload();
    }
  };
  const pct = j && j.total_bytes ? Math.min(100, Math.round((100 * j.done_bytes) / j.total_bytes)) : 0;
  return (
    <div className="py-3 border-b border-line last:border-0">
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-xs text-faint w-6 tabular-nums">#{item.rank}</span>
        <span className="font-semibold text-sm">{item.name}</span>
        <StateBadge item={item} />
        {item.in_use && <Badge tone="accent">In use</Badge>}
        {item.recommended && !item.in_use && <Badge>Recommended here</Badge>}
        {!item.tested_here && <Badge tone="warn">Not yet tested on this system</Badge>}
        <span className="ml-auto flex gap-2">
          {item.state !== "installed" && item.state !== "built_in" && !running && (
            <Button
              size="sm"
              variant="primary"
              icon={<Download size={14} />}
              disabled={busy}
              onClick={() => act(() => startDownload(item, listing.free_bytes, listing.confirm_above_bytes))}
            >
              {item.state === "partial" || j?.state === "paused" ? "Resume" : "Download"}
            </Button>
          )}
          {item.state === "installed" && !item.verified && !running && (
            <Button
              size="sm"
              variant="ghost"
              icon={<ShieldCheck size={14} />}
              disabled={busy}
              title="Compare every large file with its published SHA-256 (needs internet once; downloads nothing that is already here)"
              onClick={() =>
                act(() => api("/api/models/download", { method: "POST", json: { id: item.id } }))
              }
            >
              Check files
            </Button>
          )}
          {running && (
            <Button
              size="sm"
              icon={<Pause size={14} />}
              disabled={busy}
              onClick={() => act(() => api("/api/models/pause", { method: "POST", json: { id: item.id } }))}
            >
              Pause
            </Button>
          )}
          {(item.state === "installed" || item.state === "partial") && !running && (
            <Button
              size="sm"
              variant="ghost"
              icon={<Trash2 size={14} />}
              disabled={busy || item.in_use}
              title={
                item.in_use ? "In use — choose another model in Settings first" : "Delete from this computer"
              }
              onClick={() =>
                window.confirm(`Delete ${item.name} (${fmtBytes(item.on_disk_bytes)}) from this computer?`) &&
                act(() => api("/api/models/remove", { method: "POST", json: { id: item.id } }))
              }
            >
              Remove
            </Button>
          )}
        </span>
      </div>
      <div className="text-xs text-muted mt-1 ml-8">
        {item.summary}
        {item.provides_names.length > 1 && <> · Voices: {item.provides_names.join(", ")}</>}
      </div>
      <div className="text-xs text-faint mt-1 ml-8 flex flex-wrap gap-x-4">
        <span>Download {fmtBytes(item.size_bytes)}</span>
        {item.on_disk_bytes > 0 && <span>On disk {fmtBytes(item.on_disk_bytes)}</span>}
        {item.memory_gb != null && <span>Needs ~{item.memory_gb} GB memory</span>}
        <span>License: {item.license}</span>
        {item.verified && <span title={item.verified.method}>Checked {item.verified.at}</span>}
      </div>
      {item.caution && <div className="text-xs text-warn mt-1 ml-8">{item.caution}</div>}
      {running && j && (
        <div className="ml-8 mt-2">
          <div className="h-1.5 rounded bg-surface-2 overflow-hidden">
            <div className="h-full bg-accent transition-all" style={{ width: `${pct}%` }} />
          </div>
          <div className="text-[11px] text-muted mt-1 tabular-nums">
            {j.state === "verifying"
              ? `Checking files against their published SHA-256… ${j.verified_files} done`
              : `${fmtBytes(j.done_bytes)} of ${fmtBytes(j.total_bytes)} · ${pct}%` +
                (j.bytes_per_s > 0 ? ` · ${fmtBytes(j.bytes_per_s)}/s` : "")}
          </div>
        </div>
      )}
      {(err || j?.error) && <div className="text-xs text-danger mt-1 ml-8">{err || j?.error}</div>}
    </div>
  );
}

export default function Models() {
  const { data, error, reload } = useModels();
  if (error) return <div className="p-5 text-danger text-sm">{error}</div>;
  if (!data) return <Empty icon={<Package size={26} />} title="Checking models…" />;
  const r = data.readiness;
  return (
    <div className="p-5 grid gap-4 max-w-5xl">
      <Card
        title="Ready without internet?"
        subtitle="What the current settings need, and whether it is on this computer"
        actions={
          r.ready_offline ? (
            <Badge tone="ok">
              <CheckCircle2 size={12} className="inline mr-1" />
              Ready offline
            </Badge>
          ) : (
            <Badge tone="warn">
              <TriangleAlert size={12} className="inline mr-1" />
              Downloads needed
            </Badge>
          )
        }
      >
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          {r.parts.map((p) => (
            <Stat key={p.role} label={p.role} value={p.name} tone={p.ready ? "ok" : "warn"} />
          ))}
        </div>
        <div className="text-xs text-muted mt-3 flex items-center gap-1.5">
          <HardDrive size={13} /> {fmtBytes(data.free_bytes)} free · models are kept in{" "}
          <span className="font-mono text-[11px]">{data.cache_dir}</span>
        </div>
      </Card>
      {(["asr", "translation", "voice"] as const).map((k) => (
        <Card key={k} title={KIND[k]} subtitle="Best first. Nothing downloads unless you press Download.">
          <div className={cx("-my-2")}>
            {data.items
              .filter((i) => i.kind === k)
              .sort((a, b) => a.rank - b.rank)
              .map((i) => (
                <Row key={i.id} item={i} listing={data} reload={reload} />
              ))}
          </div>
        </Card>
      ))}
    </div>
  );
}
