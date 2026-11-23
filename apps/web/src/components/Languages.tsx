// Language registry (step 14): read-only — only languages with a working, tested pipeline are listed.
import { useEffect, useState } from "react";
import { api } from "../lib/api";
import { Badge, Card, Field } from "./ui";

interface Lang {
  code: string;
  name: string;
  native: string;
  role: "source" | "target";
  notes: string[];
  ready: boolean;
  speech_recognition?: string[];
  translation?: string[];
  voices?: string[];
  bible?: string | null;
  bible_license?: string | null;
  bible_installed?: boolean;
  listeners_get?: "text" | "voice and text";
}

const list = (xs: string[] | undefined) => (xs && xs.length ? xs.join(", ") : "none installed — see Models");

export function LanguagesPanel() {
  const [d, setD] = useState<{ languages: Lang[]; note: string } | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    api<{ languages: Lang[]; note: string }>("/api/languages")
      .then(setD)
      .catch((e: Error) => setErr(e.message));
  }, []);
  return (
    <Card
      title="Languages"
      subtitle={d?.note ?? "What this computer can recognise, translate and speak"}
      bodyClass="py-0"
    >
      {err && <div className="py-4 text-sm text-danger">{err}</div>}
      {d?.languages.map((l) => (
        <Field
          key={l.code}
          label={`${l.native} (${l.code})`}
          hint={l.role === "source" ? "Spoken by the speaker" : "For listeners"}
        >
          <div className="text-sm flex flex-col gap-1">
            <div className="flex gap-2">
              {l.ready ? <Badge tone="ok">Ready</Badge> : <Badge tone="warn">Models needed</Badge>}
              {l.listeners_get && <Badge>Listeners get {l.listeners_get}</Badge>}
            </div>
            {l.role === "source" ? (
              <div className="text-xs text-muted">Speech recognition: {list(l.speech_recognition)}</div>
            ) : (
              <>
                <div className="text-xs text-muted">Translation: {list(l.translation)}</div>
                <div className="text-xs text-muted">Voices: {list(l.voices)}</div>
                {l.bible && (
                  <div className="text-xs text-muted">
                    Bible: {l.bible} ({l.bible_license}) {l.bible_installed ? "· installed" : "· missing"}
                  </div>
                )}
              </>
            )}
            {l.notes.map((n) => (
              <div key={n} className="text-xs text-faint">
                {n}
              </div>
            ))}
          </div>
        </Field>
      ))}
    </Card>
  );
}
