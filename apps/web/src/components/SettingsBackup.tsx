// Settings backup / restore / import / export (step 14). Every import, restore and full reset first saves a backup.
import { useCallback, useEffect, useRef, useState } from "react";
import { Download, History, Save, Upload } from "lucide-react";
import { api, token } from "../lib/api";
import type { Settings } from "../lib/types";
import { Button, Card, Field } from "./ui";

interface Backup {
  name: string;
  bytes: number;
  at: string;
}

const REASON: Record<string, string> = {
  manual: "Saved by hand",
  "before-import": "Before an import",
  "before-restore": "Before a restore",
  "before-reset": "Before reset to defaults",
};

function reason(name: string): string {
  const m = name.match(/^\d{8}-\d{6}-(.+?)(-\d+)?\.json$/);
  return (m?.[1] && REASON[m[1]]) || name;
}

export function BackupPanel({ onSaved }: { onSaved: (s: Settings) => void }) {
  const [backups, setBackups] = useState<Backup[]>([]);
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const [busy, setBusy] = useState(false);
  const file = useRef<HTMLInputElement>(null);
  const load = useCallback(
    () =>
      api<{ backups: Backup[] }>("/api/settings/backups")
        .then((r) => setBackups(r.backups))
        .catch(() => {}),
    [],
  );
  useEffect(() => {
    load();
  }, [load]);

  const run = async (fn: () => Promise<string>) => {
    setBusy(true);
    setMsg(null);
    try {
      setMsg({ ok: true, text: await fn() });
    } catch (e) {
      setMsg({ ok: false, text: (e as Error).message });
    } finally {
      setBusy(false);
      load();
    }
  };
  const exportFile = async () => {
    const r = await fetch("/api/settings/export", { headers: { "x-operator-token": token() } });
    if (!r.ok) throw new Error(`Export failed (${r.status})`);
    const blob = await r.blob();
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download =
      /filename="([^"]+)"/.exec(r.headers.get("content-disposition") ?? "")?.[1] ?? "settings.json";
    a.click();
    URL.revokeObjectURL(a.href);
    return "Settings file saved to your Downloads.";
  };
  const importFile = async (f: File) => {
    let doc: unknown;
    try {
      doc = JSON.parse(await f.text());
    } catch {
      throw new Error("This file is not a settings file (not JSON).");
    }
    const r = await api<{ settings: Settings; backup_of_previous: string }>("/api/settings/import", {
      method: "POST",
      json: doc,
    });
    onSaved(r.settings);
    return `Imported ${f.name}. The previous settings were backed up first.`;
  };
  const restore = async (b: Backup) => {
    const r = await api<{ settings: Settings }>("/api/settings/restore", {
      method: "POST",
      json: { name: b.name },
    });
    onSaved(r.settings);
    return `Restored the settings from ${b.at}. The settings before that were backed up first.`;
  };

  return (
    <Card
      title="Backup & restore"
      subtitle="Move settings to another computer or go back to earlier settings. The Cloudflare token is never included."
      bodyClass="py-0"
    >
      <Field label="Export" hint="A .json file with all settings (audio input, models, voice, phones…).">
        <Button
          icon={<Download size={14} />}
          disabled={busy}
          onClick={() => run(exportFile)}
          className="self-start"
        >
          Export settings
        </Button>
      </Field>
      <Field
        label="Import"
        hint="Replaces all settings with the file’s. It is checked first: an invalid file changes nothing."
      >
        <input
          ref={file}
          type="file"
          accept="application/json,.json"
          className="hidden"
          aria-label="Settings file to import"
          onChange={(e) => {
            const f = e.target.files?.[0];
            e.target.value = "";
            if (
              f &&
              confirm(`Replace all settings with ${f.name}? The current settings are backed up first.`)
            )
              run(() => importFile(f));
          }}
        />
        <Button
          icon={<Upload size={14} />}
          disabled={busy}
          onClick={() => file.current?.click()}
          className="self-start"
        >
          Import settings…
        </Button>
      </Field>
      <Field
        label="Backups on this computer"
        hint="Kept automatically before every import, restore and full reset (last 30)."
      >
        <div className="flex flex-col gap-2">
          <Button
            icon={<Save size={14} />}
            disabled={busy}
            className="self-start"
            onClick={() =>
              run(async () => {
                await api("/api/settings/backups", { method: "POST", json: {} });
                return "Backup saved.";
              })
            }
          >
            Back up now
          </Button>
          {backups.length === 0 && <div className="text-xs text-faint">No backups yet.</div>}
          {backups.map((b) => (
            <div key={b.name} className="flex items-center gap-3 text-sm">
              <History size={13} className="text-faint" />
              <span className="tabular-nums">{b.at}</span>
              <span className="text-muted text-xs">{reason(b.name)}</span>
              <Button
                size="sm"
                variant="ghost"
                className="ml-auto"
                disabled={busy}
                onClick={() => confirm(`Restore the settings from ${b.at}?`) && run(() => restore(b))}
              >
                Restore
              </Button>
            </div>
          ))}
        </div>
      </Field>
      {msg && <div className={msg.ok ? "text-sm text-ok py-3" : "text-sm text-danger py-3"}>{msg.text}</div>}
    </Card>
  );
}
