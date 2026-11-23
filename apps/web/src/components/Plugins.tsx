// Plugins (step 14): checked and listed; no plugin code ever runs. Glossary packs can be imported by the operator.
import { useCallback, useEffect, useState } from "react";
import { Puzzle, ShieldAlert } from "lucide-react";
import { api } from "../lib/api";
import { Badge, Button, Card, Field } from "./ui";

interface Plugin {
  folder: string;
  id?: string;
  name?: string;
  version?: string;
  kind?: string;
  author?: string;
  description?: string;
  permission_text?: string[];
  problems: string[];
  usable: boolean;
  runs_code: boolean;
}
interface LogLine {
  at: string;
  plugin: string;
  action: string;
  detail: string;
}

export function PluginsPanel() {
  const [d, setD] = useState<{ plugins: Plugin[]; folder: string; log: LogLine[] } | null>(null);
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const [busy, setBusy] = useState(false);
  const load = useCallback(
    () =>
      api<{ plugins: Plugin[]; folder: string; log: LogLine[] }>("/api/plugins")
        .then(setD)
        .catch((e: Error) => setMsg({ ok: false, text: e.message })),
    [],
  );
  useEffect(() => {
    load();
  }, [load]);
  const use = async (p: Plugin) => {
    const perms = (p.permission_text ?? []).map((x) => `• ${x}`).join("\n");
    if (
      !confirm(
        `Import the glossary terms from “${p.name}”?\n\nThis plugin may:\n${perms}\n\nYou can undo it in Glossary → History.`,
      )
    )
      return;
    setBusy(true);
    setMsg(null);
    try {
      const r = await api<{ glossary: { added?: number; updated?: number } }>("/api/plugins/use", {
        method: "POST",
        json: { id: p.id },
      });
      setMsg({
        ok: true,
        text: `Imported: ${r.glossary.added ?? 0} added, ${r.glossary.updated ?? 0} updated.`,
      });
    } catch (e) {
      setMsg({ ok: false, text: (e as Error).message });
    } finally {
      setBusy(false);
      load();
    }
  };

  return (
    <div className="grid gap-4">
      <Card
        title="Plugins"
        subtitle="Add-ons are checked (manifest, file fingerprints, permissions) and listed. This version never runs plugin code."
        bodyClass="py-0"
      >
        {d && d.plugins.length === 0 && (
          <div className="py-4 text-sm text-muted">
            No plugins. To add one, put its folder in <span className="font-mono text-xs">{d.folder}</span>{" "}
            and reopen this page.
          </div>
        )}
        {d?.plugins.map((p) => (
          <Field
            key={p.folder}
            label={p.name ?? p.folder}
            hint={[p.kind, p.version && `v${p.version}`, p.author].filter(Boolean).join(" · ")}
          >
            <div className="flex flex-col gap-1 text-sm">
              <div className="flex gap-2 items-center">
                {p.usable ? <Badge tone="ok">Checked</Badge> : <Badge tone="warn">Cannot be used</Badge>}
                {p.runs_code && <Badge tone="danger">Code — not run</Badge>}
                {p.usable && p.kind === "glossary" && (
                  <Button size="sm" variant="primary" disabled={busy} onClick={() => use(p)}>
                    Import into glossary
                  </Button>
                )}
              </div>
              {p.description && <div className="text-xs text-muted">{p.description}</div>}
              {p.permission_text && p.permission_text.length > 0 && (
                <div className="text-xs text-muted">Asks to: {p.permission_text.join("; ")}</div>
              )}
              {p.problems.map((x) => (
                <div key={x} className="text-xs text-warn flex gap-1 items-start">
                  <ShieldAlert size={12} className="mt-0.5 shrink-0" />
                  {x}
                </div>
              ))}
            </div>
          </Field>
        ))}
        {msg && (
          <div className={msg.ok ? "text-sm text-ok py-3" : "text-sm text-danger py-3"}>{msg.text}</div>
        )}
      </Card>
      {d && d.log.length > 0 && (
        <Card title="Plugin log" subtitle="Every plugin action, newest first" bodyClass="py-2">
          {d.log.map((l, i) => (
            <div key={i} className="text-xs flex gap-3 py-0.5">
              <Puzzle size={12} className="text-faint mt-0.5" />
              <span className="tabular-nums text-faint">{l.at}</span>
              <span className="font-medium">{l.plugin}</span>
              <span>{l.action}</span>
              <span className="text-muted truncate">{l.detail}</span>
            </div>
          ))}
        </Card>
      )}
    </div>
  );
}
