import { useEffect, useRef, useState } from "react";
import { BookOpen, Loader2, Trash2, Upload } from "lucide-react";
import { api } from "../lib/api";
import { Badge, Button, cx } from "./ui";

export interface EnglishBibleStatus {
  editions: Record<string, { name: string; short: string; license: string }>;
  esv_imported: boolean;
  esv_verses: number;
  esv_source_file: string;
  esv_notice: string;
}

/** Russian → English (step RE4): which English Bible quoted verses use, and importing the church's own ESV. */
export function EnglishBiblePicker({
  value,
  onChange,
}: {
  value: "esv" | "kjv";
  onChange: (v: "esv" | "kjv") => void;
}) {
  const [st, setSt] = useState<EnglishBibleStatus | null>(null);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const file = useRef<HTMLInputElement>(null);
  useEffect(() => {
    api<EnglishBibleStatus>("/api/bible/english").then(setSt, () => setSt(null));
  }, []);

  const upload = async (f: File) => {
    setBusy(true);
    setMsg(null);
    try {
      const r = await api<EnglishBibleStatus & { imported_verses: number; imported_books: number }>(
        `/api/bible/english/import?filename=${encodeURIComponent(f.name)}`,
        { method: "POST", body: f, headers: { "content-type": "application/octet-stream" } },
      );
      setSt(r);
      setMsg({
        ok: true,
        text: `Imported ${r.imported_verses.toLocaleString()} verses from ${r.imported_books} books.`,
      });
    } catch (e) {
      setMsg({ ok: false, text: (e as Error).message });
    } finally {
      setBusy(false);
      if (file.current) file.current.value = "";
    }
  };
  const remove = async () => {
    if (!confirm("Remove the imported ESV from this computer? KJV will be used until it is imported again."))
      return;
    setSt(await api<EnglishBibleStatus>("/api/bible/english/esv", { method: "DELETE" }));
  };

  const fallback = value === "esv" && st && !st.esv_imported;
  return (
    <div className="flex flex-col gap-2 max-w-xl">
      <div className="flex flex-col gap-1.5" role="radiogroup" aria-label="English Bible">
        {(
          [
            [
              "esv",
              "English Standard Version (ESV)",
              "Imported on this computer from your church’s own copy.",
            ],
            ["kjv", "King James Version (KJV, 1769)", "Public domain, built in, works offline."],
          ] as const
        ).map(([id, name, sub]) => (
          <label
            key={id}
            className={cx(
              "flex items-start gap-3 rounded-lg border px-3 py-2 cursor-pointer",
              value === id ? "border-accent bg-accent-soft" : "border-line hover:border-muted",
            )}
          >
            <input
              type="radio"
              name="english-bible"
              className="mt-1"
              checked={value === id}
              onChange={() => onChange(id)}
            />
            <span className="flex-1">
              <span className="text-sm font-medium flex items-center gap-2">
                {name}
                {id === "esv" && st && (
                  <Badge tone={st.esv_imported ? "ok" : "warn"}>
                    {st.esv_imported ? `imported · ${st.esv_verses.toLocaleString()} verses` : "not imported"}
                  </Badge>
                )}
              </span>
              <span className="block text-xs text-muted">{sub}</span>
            </span>
          </label>
        ))}
      </div>
      {fallback && (
        <div className="text-xs text-warn">
          ESV is chosen but not imported on this computer, so KJV is used until you import it.
        </div>
      )}
      <div className="flex items-center gap-2 flex-wrap">
        <input
          ref={file}
          type="file"
          accept=".pdf,.txt"
          className="hidden"
          aria-label="ESV Bible file"
          onChange={(e) => e.target.files?.[0] && upload(e.target.files[0])}
        />
        <Button onClick={() => file.current?.click()} disabled={busy}>
          {busy ? <Loader2 size={14} className="animate-spin" /> : <Upload size={14} />}
          {busy ? "Importing… (a few seconds)" : st?.esv_imported ? "Import ESV again" : "Import ESV (PDF)"}
        </Button>
        {st?.esv_imported && (
          <Button variant="ghost" onClick={remove} disabled={busy}>
            <Trash2 size={14} /> Remove
          </Button>
        )}
      </div>
      {msg && <div className={cx("text-xs", msg.ok ? "text-ok" : "text-danger")}>{msg.text}</div>}
      {st?.esv_imported && (
        <div className="text-[11px] text-faint flex gap-1.5">
          <BookOpen size={12} className="mt-0.5 shrink-0" />
          <span>
            From “{st.esv_source_file}”. Kept only on this computer, never in the app code or installers.{" "}
            {st.esv_notice}
          </span>
        </div>
      )}
    </div>
  );
}
