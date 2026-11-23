import { useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2, Cpu, Sparkles } from "lucide-react";
import { api } from "../lib/api";
import type { HardwareInfo } from "../lib/types";
import { Badge, Button, Card, Empty, Stat } from "../components/ui";
import { useCatalog } from "../components/ModelPicker";

const PROFILE_LABEL: Record<string, string> = {
  lightweight: "Lightweight",
  balanced: "Balanced",
  high_performance: "High Performance",
};

export default function Hardware({ goSettings }: { goSettings?: () => void }) {
  const [hw, setHw] = useState<HardwareInfo | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [refresh, setRefresh] = useState(0);
  const [applied, setApplied] = useState(false);
  const catalog = useCatalog(refresh);
  const useRecommended = async () => {
    await api("/api/settings", { method: "PATCH", json: { asr: { provider: "auto", model: "auto" }, translation: { model: "auto" } } });
    setApplied(true);
    setRefresh((x) => x + 1);
  };
  useEffect(() => {
    api<HardwareInfo>("/api/hardware").then(setHw).catch((e) => setError(e.message));
  }, []);
  if (error) return <div className="p-5 text-danger text-sm">{error}</div>;
  if (!hw) return <Empty icon={<Cpu size={26} />} title="Detecting hardware…" />;
  const h = hw.hardware;
  const gb = (mb: number) => `${(mb / 1024).toFixed(mb > 10240 ? 0 : 1)} GB`;

  return (
    <div className="p-5 grid gap-4 grid-cols-1 lg:grid-cols-2 max-w-6xl">
      <Card title="This computer" subtitle={`${h.os} ${h.os_version} · ${h.machine}`}>
        <div className="grid grid-cols-2 gap-5">
          <Stat label="Processor" value={h.cpu} />
          <Stat label="Cores" value={`${h.cpu_cores_physical ?? "?"} physical / ${h.cpu_cores_logical ?? "?"} logical`} />
          <Stat label={h.unified_memory ? "Unified memory" : "System RAM"} value={gb(h.ram_total_mb)} />
          <Stat label="Available now" value={gb(h.ram_available_mb)} />
          <Stat label="Free disk" value={gb(h.disk_free_mb)} />
          <Stat label="Acceleration" value={h.acceleration.length ? h.acceleration.join(", ").toUpperCase() : "None"} tone={h.acceleration.length ? "ok" : "warn"} />
        </div>
        {h.gpus.length > 0 && (
          <div className="mt-5 pt-4 border-t border-line flex flex-col gap-2">
            {h.gpus.map((g, i) => (
              <div key={i} className="flex items-center gap-2 text-sm">
                <Badge tone="accent">{g.backend.toUpperCase()}</Badge>
                <span className="font-medium">{g.name}</span>
                {g.memory_mb && <span className="text-muted">{gb(g.memory_mb)} VRAM</span>}
                {g.driver && <span className="text-faint text-xs">driver {g.driver}</span>}
              </div>
            ))}
          </div>
        )}
      </Card>

      {catalog && (
        <Card
          title="Recommended AI models for this computer"
          subtitle={`Detected automatically · ${catalog.recommendation.budget_basis}: ${catalog.memory_budget_gb} GB for AI`}
          className="lg:col-span-2"
          actions={
            <>
              {applied && <Badge tone="ok">Using recommended</Badge>}
              <Button size="sm" variant="primary" icon={<Sparkles size={13} />} onClick={useRecommended}>
                Use recommended
              </Button>
              {goSettings && (
                <Button size="sm" onClick={goSettings}>
                  Choose models…
                </Button>
              )}
            </>
          }
        >
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {([
              ["Speech recognition", catalog.recommendation.asr, catalog.selected.asr],
              ["Translation", catalog.recommendation.translation, catalog.selected.translation],
            ] as const).map(([label, rec, selected]) => {
              const same = rec?.repo === selected;
              const chosen = [...catalog.asr, ...catalog.translation].find((m) => m.variant?.repo === selected);
              return (
                <div key={label} className="rounded-lg border border-line bg-surface-2 p-3">
                  <div className="text-[11px] uppercase tracking-wider text-faint font-medium">{label}</div>
                  <div className="text-base font-semibold mt-1">{rec ? `${rec.rank}. ${rec.name}` : "Nothing fits"}</div>
                  <div className="text-xs mt-1.5 flex items-center gap-1.5">
                    {same ? (
                      <><CheckCircle2 size={13} className="text-ok" /> <span className="text-muted">In use</span></>
                    ) : (
                      <span className="text-warn">In use instead: {chosen?.name ?? selected} (changed in Settings)</span>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
          <ul className="mt-4 text-xs text-muted flex flex-col gap-1">
            {catalog.recommendation.reasons.map((r) => (
              <li key={r}>• {r}</li>
            ))}
          </ul>
          {catalog.recommendation.warnings.map((w) => (
            <div key={w} className="flex gap-2 text-sm text-warn mt-2">
              <AlertTriangle size={15} className="shrink-0 mt-0.5" /> {w}
            </div>
          ))}
        </Card>
      )}

      <Card title="Recommended profile" subtitle={h.recommendation_basis}>
        <div className="text-2xl font-semibold">{PROFILE_LABEL[h.recommended_profile]}</div>
        <p className="text-xs text-muted mt-4 leading-relaxed">
          This recommendation is based on memory and accelerator detection. Whether a model keeps up with live speech is
          decided by measurement: run <code className="font-mono text-fg">churchtranslate transcribe &lt;recording&gt;</code>{" "}
          and check that <i>streaming_rtf</i> stays well below 1.0.
        </p>
        {h.warnings.map((w) => (
          <div key={w} className="flex gap-2 text-sm text-warn mt-3">
            <AlertTriangle size={15} className="shrink-0 mt-0.5" /> {w}
          </div>
        ))}
      </Card>
    </div>
  );
}
