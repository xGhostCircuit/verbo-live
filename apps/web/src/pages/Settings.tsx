import { useEffect, useMemo, useState, type ReactNode } from "react";
import { RotateCcw, Search } from "lucide-react";
import { translateText } from "../lib/i18n";
import { api } from "../lib/api";
import type { Settings } from "../lib/types";
import { Badge, Button, Card, Field, Switch, cx, inputCls } from "../components/ui";
import { ModelPicker, useCatalog } from "../components/ModelPicker";
import { CardChoice } from "../components/Dropdown";
import { OutputSelect, VoicePicker } from "../components/VoicePicker";
import { BackupPanel } from "../components/SettingsBackup";
import { LanguagesPanel } from "../components/Languages";
import { AiAccountsPanel } from "../components/AiAccounts";
import { PluginsPanel } from "../components/Plugins";
import { UpdateBox, UpdatesPanel } from "../components/Updates";
import { DirectionPicker } from "../components/Direction";
import { EnglishBiblePicker } from "../components/EnglishBible";
import { useLive } from "../lib/live";

type SectionKey =
  | "languages"
  | "general"
  | "audio_processing"
  | "asr"
  | "translation"
  | "speech"
  | "listener"
  | "remote"
  | "recording"
  | "network"
  | "performance";

const SECTIONS: { key: SectionKey; title: string; subtitle: string }[] = [
  {
    key: "languages",
    title: "Languages & direction",
    subtitle: "Which way this computer interprets. Applies to the next session.",
  },
  { key: "general", title: "General", subtitle: "Appearance and defaults" },
  {
    key: "audio_processing",
    title: "Audio processing",
    subtitle: "Light clean-up before speech recognition",
  },
  {
    key: "asr",
    title: "Speech recognition",
    subtitle: "Local Whisper engine. Changes apply to the next session.",
  },
  {
    key: "translation",
    title: "Translation",
    subtitle: "English → Russian on this computer. Changes apply to the next session.",
  },
  { key: "speech", title: "Voice", subtitle: "Speak the Russian translation aloud." },
  {
    key: "listener",
    title: "Phones (Wi-Fi)",
    subtitle: "Listeners open a page on their phone over the church Wi-Fi. No app, no internet needed.",
  },
  {
    key: "remote",
    title: "Internet (Cloudflare)",
    subtitle: "Listeners anywhere, through Cloudflare Tunnel. Only the listener page is published.",
  },
  { key: "recording", title: "Recording & privacy", subtitle: "What is kept on this computer" },
  {
    key: "network",
    title: "Network",
    subtitle: "Internet status. Speech processing never needs the internet.",
  },
  {
    key: "performance",
    title: "Hardware & performance",
    subtitle: "Which AI models “Automatic” chooses. Changes apply to the next session.",
  },
];

export default function SettingsPage({
  settings,
  onSaved,
}: {
  settings: Settings;
  onSaved: (s: Settings) => void;
}) {
  const [section, setSection] = useState<SectionKey>("languages");
  const [liveState] = useLive();
  const isLive = !!liveState.session;
  const [panel, setPanel] = useState<"backup" | "languages" | "ai" | "plugins" | "updates" | null>(null);
  const [draft, setDraft] = useState<Settings>(settings);
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [q, setQ] = useState("");
  const [savedN, setSavedN] = useState(0);
  const catalog = useCatalog(savedN);

  const dirty = JSON.stringify(draft[section]) !== JSON.stringify(settings[section]);
  const set = <K extends SectionKey>(k: K, patch: Partial<Settings[K]>) =>
    setDraft((d) => ({ ...d, [k]: { ...d[k], ...patch } }));

  const save = async () => {
    setSaving(true);
    setError(null);
    try {
      const r = await api<{ settings: Settings }>("/api/settings", {
        method: "PATCH",
        json: { [section]: draft[section] },
      });
      onSaved(r.settings);
      setDraft((d) => ({ ...d, [section]: r.settings[section] }));
      setSavedN((n) => n + 1);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setSaving(false);
    }
  };
  const reset = async () => {
    if (!confirm(`Reset “${SECTIONS.find((s) => s.key === section)!.title}” to defaults?`)) return;
    const r = await api<{ settings: Settings }>(`/api/settings/reset?section=${section}`, { json: {} });
    onSaved(r.settings);
    setDraft(r.settings);
  };

  const ruEn = draft.languages.direction === "ru-en";
  const g = draft.general,
    p = draft.audio_processing,
    a = draft.asr,
    rec = draft.recording,
    net = draft.network,
    tr = draft.translation,
    sp = draft.speech,
    li = draft.listener,
    rm = draft.remote,
    pf = draft.performance;

  const fields: Record<SectionKey, { label: string; node: ReactNode; hint?: ReactNode }[]> = {
    languages: [
      {
        label: "Interpretation direction",
        hint: (
          <>
            Choose the language the speaker speaks. Speech recognition, translation, voice, Bible text and the
            phone page follow this choice. Only parts that are built and tested run: a part marked as not
            built yet is skipped, never faked.
          </>
        ),
        node: (
          <DirectionPicker
            value={draft.languages.direction}
            onChange={(v) => set("languages", { direction: v })}
            live={isLive}
          />
        ),
      },
      {
        label: "English Bible (Russian → English)",
        hint: (
          <>
            When the speaker quotes Scripture in Russian, the English translation uses this Bible’s wording
            and English verse numbers (Russian Псалом 22 is English Psalm 23). Import the ESV once on each
            computer from your church’s own copy.
          </>
        ),
        node: (
          <EnglishBiblePicker
            value={draft.languages.english_bible ?? "esv"}
            onChange={(v) => set("languages", { english_bible: v })}
          />
        ),
      },
    ],
    performance: [
      {
        label: "Performance profile",
        hint: (
          <>
            Automatic plans for this computer’s real memory. A smaller profile picks lighter, faster models
            (less accurate) — useful when other programs need memory. A profile can never use more memory than
            this computer has.
            {catalog && (
              <span className="block mt-1">
                Automatic now picks: {catalog.recommendation.asr?.name ?? "—"} +{" "}
                {catalog.recommendation.translation?.name ?? "no translation model fits"} ·{" "}
                {catalog.recommendation.budget_basis}
              </span>
            )}
            {catalog?.recommendation.warnings
              .filter((w) => w.includes("may not keep up"))
              .map((w) => (
                <span key={w} className="block mt-1 text-warn">
                  {w}
                </span>
              ))}
          </>
        ),
        node: (
          <CardChoice
            label="Performance profile"
            value={pf.profile}
            onChange={(k) => set("performance", { profile: k })}
            options={
              [
                ["auto", "Automatic (detected)", "Best models that fit this computer."],
                ["lightweight", "Lightweight", "Plans as for a 16 GB computer (at most 11 GB for AI)."],
                ["balanced", "Balanced", "Plans as for a 32 GB computer (at most 22 GB for AI)."],
                ["high_performance", "High Performance", "Uses all the memory this computer can give to AI."],
              ] as const
            }
          />
        ),
      },
    ],
    general: [
      {
        label: "Theme",
        node: (
          <select
            className={cx(inputCls, "w-48")}
            value={g.theme}
            onChange={(e) => set("general", { theme: e.target.value as Settings["general"]["theme"] })}
          >
            <option value="dark">Dark</option>
            <option value="light">Light</option>
            <option value="system">Match system</option>
          </select>
        ),
      },
      {
        label: "Interface language",
        hint: "The language of these operator screens. Phones and the voice follow the interpretation direction.",
        node: (
          <select
            className={cx(inputCls, "w-48")}
            aria-label="Interface language"
            value={g.interface_language ?? "en"}
            onChange={(e) => set("general", { interface_language: e.target.value as "en" | "ru" })}
          >
            <option value="en">English</option>
            <option value="ru">Русский</option>
          </select>
        ),
      },
      {
        label: "Default session name",
        node: (
          <input
            className={cx(inputCls, "w-72")}
            value={g.default_session_name}
            maxLength={120}
            onChange={(e) => set("general", { default_session_name: e.target.value })}
          />
        ),
      },
      {
        label: "Volunteer mode",
        hint: "Hide engineering details in Live Studio by default.",
        node: (
          <Switch
            checked={g.volunteer_mode}
            onChange={(v) => set("general", { volunteer_mode: v })}
            label="Volunteer mode"
          />
        ),
      },
    ],
    audio_processing: [
      {
        label: "Rumble filter",
        hint: "High-pass filter that removes low hum and handling noise. Takes effect when monitoring restarts.",
        node: (
          <div className="flex items-center gap-3">
            <Switch
              checked={p.high_pass_hz !== null}
              onChange={(v) => set("audio_processing", { high_pass_hz: v ? 80 : null })}
              label="Rumble filter"
            />
            {p.high_pass_hz !== null && (
              <label className="text-sm flex items-center gap-2">
                <input
                  type="number"
                  className={cx(inputCls, "w-24")}
                  min={20}
                  max={300}
                  value={p.high_pass_hz}
                  onChange={(e) => set("audio_processing", { high_pass_hz: Number(e.target.value) })}
                />
                Hz
              </label>
            )}
          </div>
        ),
      },
      {
        label: "Silence threshold",
        hint: "Audio quieter than this is treated as silence and not sent to recognition (prevents invented text during silence).",
        node: (
          <label className="flex items-center gap-3 text-sm">
            <input
              type="range"
              min={-80}
              max={-20}
              value={p.speech_gate_dbfs}
              onChange={(e) => set("audio_processing", { speech_gate_dbfs: Number(e.target.value) })}
              className="w-64"
            />
            <span className="tabular w-16">{p.speech_gate_dbfs} dBFS</span>
          </label>
        ),
      },
      {
        label: "Noise reduction",
        hint: "Turns down steady noise (hiss, hum, fans, air conditioning) before speech recognition. Off by default: use it only when the feed is noisy. Takes effect when monitoring restarts.",
        node: (
          <Switch
            checked={p.noise_suppression}
            onChange={(v) => set("audio_processing", { noise_suppression: v })}
            label="Noise reduction"
          />
        ),
      },
      {
        label: "Automatic volume",
        hint: "Brings the speaker's voice to a steady level when the mixer feed is too quiet or changes a lot. Off by default. Takes effect when monitoring restarts.",
        node: (
          <Switch
            checked={p.auto_gain}
            onChange={(v) => set("audio_processing", { auto_gain: v })}
            label="Automatic volume"
          />
        ),
      },
      {
        label: "Song hint",
        hint: "Mac only. Shows “Song?” at the top when singing or music is heard. Suggest only: nothing is muted or held.",
        node: (
          <Switch
            checked={p.song_hint}
            onChange={(v) => set("audio_processing", { song_hint: v })}
            label="Song hint"
          />
        ),
      },
      {
        label: "Mute songs by itself",
        hint: "Mac only. Turns Mute all on when a song is heard and off again when someone speaks. Your own Mute all or Unmute always wins. Needs Song hint.",
        node: (
          <Switch
            checked={p.song_auto_mute}
            onChange={(v) => set("audio_processing", { song_auto_mute: v })}
            label="Mute songs by itself"
          />
        ),
      },
      {
        label: "Raw audio bypass",
        hint: "Skip all processing except channel routing and resampling.",
        node: (
          <Switch
            checked={p.raw_bypass}
            onChange={(v) => set("audio_processing", { raw_bypass: v })}
            label="Raw bypass"
          />
        ),
      },
    ],
    asr: [
      {
        label: "Speech recognition model",
        hint: "Listed best first. Changes apply to the next session.",
        node: catalog ? (
          <ModelPicker
            label="Speech recognition model"
            models={catalog.asr}
            value={a.model === "auto" ? "auto" : a.model}
            platform={catalog.platform}
            budgetGb={catalog.memory_budget_gb}
            onChange={(repo, m) =>
              set(
                "asr",
                repo === "auto"
                  ? { provider: "auto", model: "auto" }
                  : { provider: m?.variant?.runtime ?? "auto", model: repo },
              )
            }
          />
        ) : (
          <span className="text-sm text-muted">Loading models…</span>
        ),
      },
      {
        label: "Update interval",
        hint: "How often the recent audio is re-recognized. Shorter = faster text, more compute.",
        node: (
          <Num
            value={a.step_s}
            min={0.3}
            max={5}
            step={0.1}
            unit="s"
            onChange={(v) => set("asr", { step_s: v })}
          />
        ),
      },
      {
        label: "Recognition window",
        hint: "Maximum audio kept for context before older committed speech is released.",
        node: (
          <Num
            value={a.max_window_s}
            min={6}
            max={30}
            step={1}
            unit="s"
            onChange={(v) => set("asr", { max_window_s: v })}
          />
        ),
      },
      {
        label: "Low-confidence marking",
        hint: "Words below this confidence are kept but underlined for the operator. Nothing is ever replaced.",
        node: (
          <Num
            value={a.low_confidence_threshold}
            min={0}
            max={1}
            step={0.05}
            onChange={(v) => set("asr", { low_confidence_threshold: v })}
          />
        ),
      },
      {
        label: "Sentence pause",
        hint: "Silence that completes an unpunctuated thought.",
        node: (
          <Num
            value={a.finalize_pause_s}
            min={0.2}
            max={5}
            step={0.1}
            unit="s"
            onChange={(v) => set("asr", { finalize_pause_s: v })}
          />
        ),
      },
      {
        label: "Paragraph pause",
        node: (
          <Num
            value={a.paragraph_pause_s}
            min={0.5}
            max={10}
            step={0.5}
            unit="s"
            onChange={(v) => set("asr", { paragraph_pause_s: v })}
          />
        ),
      },
      {
        label: ruEn ? "Vocabulary hints (Russian)" : "Vocabulary hints",
        hint: ruEn
          ? "Russian names and terms the preacher uses (книги, имена, места). Write them in Russian: English hints push the recognizer toward English. Helps spelling; never inserted into the transcript."
          : "Names and terms the preacher uses (books, people, places). Helps spelling; never inserted into the transcript.",
        node: ruEn ? (
          <textarea
            className={cx(inputCls, "h-24 py-2 w-full max-w-xl")}
            maxLength={800}
            lang="ru"
            value={a.vocabulary_prompt_ru}
            onChange={(e) => set("asr", { vocabulary_prompt_ru: e.target.value })}
          />
        ) : (
          <textarea
            className={cx(inputCls, "h-24 py-2 w-full max-w-xl")}
            maxLength={800}
            value={a.vocabulary_prompt}
            onChange={(e) => set("asr", { vocabulary_prompt: e.target.value })}
          />
        ),
      },
    ],
    translation: [
      {
        label: "Translate into Russian",
        node: (
          <Switch
            checked={tr.enabled}
            onChange={(v) => set("translation", { enabled: v })}
            label="Translate into Russian"
          />
        ),
      },
      {
        label: "Translation model",
        hint: "Every model runs on this computer and is free. Listed best first, from testing on real sermons.",
        node: catalog ? (
          <ModelPicker
            label="Translation model"
            models={catalog.translation}
            value={tr.model}
            platform={catalog.platform}
            budgetGb={catalog.memory_budget_gb}
            onChange={(repo) => set("translation", { model: repo })}
          />
        ) : (
          <span className="text-sm text-muted">Loading models…</span>
        ),
      },
      {
        label: "When to translate",
        hint: "Measured on 12 minutes of a sermon: adaptive started the Russian voice soonest (half of the words heard within 6.4 s, 95 % within 11.4 s) with a quarter fewer translations than one sentence at a time.",
        node: (
          <CardChoice
            label="When to translate"
            value={tr.timing}
            onChange={(k) => set("translation", { timing: k })}
            options={
              [
                [
                  "adaptive",
                  "Adaptive (recommended)",
                  "Translates a finished thought at once when the translator is free; groups sentences while it is busy; waits a moment when the meaning is not finished (a question and its answer, “not … but …”).",
                ],
                [
                  "thought",
                  "Fixed groups",
                  "Always groups sentences using Sentences per translation, Minimum words and Pause before translating below.",
                ],
              ] as const
            }
          />
        ),
      },
      {
        label: "Translation checking",
        hint: "Measured on 74 sermon sentences: together the checks caught all 14 known errors. The meaning review adds about 1 s to each sentence it checks (more while live speech recognition shares the computer).",
        node: (
          <CardChoice
            label="Translation checking"
            value={tr.verification_mode}
            onChange={(k) => set("translation", { verification_mode: k })}
            options={
              [
                [
                  "fast",
                  "Fast",
                  "Automatic checks only (negation, numbers, names, conditions, questions, loops). Lowest delay.",
                ],
                [
                  "balanced",
                  "Balanced (recommended)",
                  "Also a meaning review of important sentences: Scripture, negations, numbers, conditions, long sentences.",
                ],
                ["maximum", "Maximum accuracy", "Meaning review of every sentence. Slowest."],
              ] as const
            }
          />
        ),
      },
      {
        label: "Sermon topic",
        hint: "Optional. Helps the translator with context (e.g. “Caring for the fatherless — Psalm 68”).",
        node: (
          <input
            className={cx(inputCls, "w-full max-w-md")}
            maxLength={200}
            value={tr.topic}
            onChange={(e) => set("translation", { topic: e.target.value })}
          />
        ),
      },
      {
        label: "Sentences per translation",
        hint: "Most English sentences grouped into one translation. More context can read better but waits longer.",
        node: (
          <Num
            value={tr.max_sentences}
            min={1}
            max={6}
            step={1}
            onChange={(v) => set("translation", { max_sentences: v })}
          />
        ),
      },
      {
        label: "Minimum words",
        hint: "A complete sentence shorter than this waits to be joined with the next one (e.g. “Amen.”).",
        node: (
          <Num
            value={tr.min_words}
            min={1}
            max={60}
            step={1}
            unit="words"
            onChange={(v) => set("translation", { min_words: v })}
          />
        ),
      },
      {
        label: "Pause before translating",
        hint: "If the preacher pauses this long, waiting words are translated without waiting for more.",
        node: (
          <Num
            value={tr.hold_s}
            min={0.3}
            max={10}
            step={0.1}
            unit="s"
            onChange={(v) => set("translation", { hold_s: v })}
          />
        ),
      },
      {
        label: "Context",
        hint: "How many previous translations are given to the model so names, pronouns and tense stay consistent.",
        node: (
          <Num
            value={tr.context_segments}
            min={0}
            max={8}
            step={1}
            unit="segments"
            onChange={(v) => set("translation", { context_segments: v })}
          />
        ),
      },
    ],
    speech: [
      {
        label: ruEn ? "Speak English aloud" : "Speak Russian aloud",
        hint: "Off until you choose. Sends the voice to the output below — check it before connecting the church sound system.",
        node: (
          <Switch
            checked={sp.enabled}
            onChange={(v) => set("speech", { enabled: v })}
            label={ruEn ? "Speak English aloud" : "Speak Russian aloud"}
          />
        ),
      },
      ruEn
        ? {
            label: "English voice",
            hint: "Russian → English. Sorted best first; press Preview to listen. The Russian voice is kept for English → Russian.",
            node: (
              <VoicePicker
                language="en"
                value={sp.english_voice ?? "auto"}
                onChange={(v) => set("speech", { english_voice: v })}
              />
            ),
          }
        : {
            label: "Voice",
            hint: "Sorted best first. Press Preview to listen.",
            node: <VoicePicker value={sp.voice} onChange={(v) => set("speech", { voice: v })} />,
          },
      {
        label: ruEn ? "English speed" : "Speed",
        hint: ruEn
          ? "1.0 = natural. English is usually longer than the Russian it interprets (9–23% on the test sermon), so 1.10 helps the voice keep up. The Russian voice keeps its own speed."
          : "1.0 = natural. Russian is longer than English; a little faster can help keep up.",
        node: (
          <label className="flex items-center gap-3 text-sm">
            <input
              type="range"
              min={0.7}
              max={1.4}
              step={0.05}
              value={ruEn ? (sp.english_rate ?? 1.1) : sp.rate}
              onChange={(e) =>
                set(
                  "speech",
                  ruEn ? { english_rate: Number(e.target.value) } : { rate: Number(e.target.value) },
                )
              }
              className="w-64"
              aria-label="Speed"
            />
            <span className="tabular w-12">{(ruEn ? (sp.english_rate ?? 1.1) : sp.rate).toFixed(2)}×</span>
          </label>
        ),
      },
      ...(ruEn
        ? [
            {
              label: "English speed when nothing is waiting",
              hint: "Used while no other sentence is waiting to be spoken, so the voice fills the time instead of pausing while the speaker finishes a long sentence. With sentences waiting, the English speed above is used.",
              node: (
                <label className="flex items-center gap-3 text-sm">
                  <input
                    type="range"
                    min={0.7}
                    max={1.4}
                    step={0.05}
                    value={sp.english_rate_unhurried ?? 0.85}
                    onChange={(e) => set("speech", { english_rate_unhurried: Number(e.target.value) })}
                    className="w-64"
                    aria-label="English speed when nothing is waiting"
                  />
                  <span className="tabular w-12">{(sp.english_rate_unhurried ?? 0.85).toFixed(2)}×</span>
                </label>
              ),
            },
          ]
        : []),
      {
        label: "Output",
        hint: "Headphones, a mixer channel, or the speakers.",
        node: (
          <OutputSelect
            value={sp.output_device_id}
            onChange={(v) => set("speech", { output_device_id: v })}
          />
        ),
      },
      {
        label: "Volume",
        node: (
          <label className="flex items-center gap-3 text-sm">
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={sp.volume}
              onChange={(e) => set("speech", { volume: Number(e.target.value) })}
              className="w-64"
              aria-label="Volume"
            />
            <span className="tabular w-12">{Math.round(sp.volume * 100)}%</span>
          </label>
        ),
      },
      {
        label: "Speaking style",
        hint: "Measured on 30 sermon sentences: Expressive (Silero) was as clear and as long as Natural, and the stressed words came out clearly higher. Whether it sounds better needs a Russian listener: try the listening test first.",
        node: (
          <CardChoice
            label="Speaking style"
            value={sp.style}
            onChange={(k) => set("speech", { style: k })}
            options={
              [
                ["natural", "Natural", "The voice as it is. Steady and clear."],
                [
                  "expressive",
                  "Expressive",
                  ruEn
                    ? "Follows the Russian speaker: a little faster or slower with them, pauses where they pause, a little louder or softer with them. Kokoro and Piper cannot stress single words. Never theatrical, never changes the words."
                    : "Follows the speaker: a little faster or slower with them, pauses where they pause, and stresses a Russian word when they stressed its English meaning (for example «не», «только», «Бог»). Never theatrical, never changes the words.",
                ],
                [
                  "studio",
                  "Studio (experimental)",
                  "Expressive plus a style instruction to a Qwen3-TTS voice. Measured: the instruction made no audible difference, Qwen speech is about 48% longer than Silero (the voice falls behind), and it once looped. Not for live services yet; with other voices it works like Expressive.",
                ],
              ] as const
            }
          />
        ),
      },
      {
        label: "Catch up when behind",
        hint: "If the voice falls this far behind the speaker, it speaks up to 10% faster. It never skips anything.",
        node: (
          <div className="flex items-center gap-3">
            <Switch checked={sp.catch_up} onChange={(v) => set("speech", { catch_up: v })} label="Catch up" />
            {sp.catch_up && (
              <Num
                value={sp.catch_up_lag_s}
                min={2}
                max={60}
                step={1}
                unit="s behind"
                onChange={(v) => set("speech", { catch_up_lag_s: v })}
              />
            )}
          </div>
        ),
      },
    ],
    listener: [
      {
        label: "Let phones listen",
        hint: "Opens a read-only listener page on this computer's Wi-Fi address. Operator controls are never reachable from it. macOS may ask once to allow incoming connections — choose Allow.",
        node: (
          <Switch
            checked={li.enabled}
            onChange={(v) => set("listener", { enabled: v })}
            label="Let phones listen"
          />
        ),
      },
      {
        label: "Port",
        hint: "Change only if another program already uses it.",
        node: (
          <Num
            value={li.port}
            min={1024}
            max={65535}
            step={1}
            onChange={(v) => set("listener", { port: v })}
          />
        ),
      },
      {
        label: ruEn ? "Russian text on phones" : "English text on phones",
        hint: ruEn
          ? "Russian → English: phones show the English interpretation in an English page; listeners can show the speaker's Russian under it (they choose; off by default on their phone)."
          : "Listeners can show the English under the Russian (they choose; off by default on their phone).",
        node: (
          <Switch
            checked={li.show_english}
            onChange={(v) => set("listener", { show_english: v })}
            label={ruEn ? "Russian text on phones" : "English text on phones"}
          />
        ),
      },
    ],
    remote: [
      {
        label: "Let people listen over the internet",
        hint: "Publishes only the phone listener page through Cloudflare — never this console. Needs internet; Wi-Fi listening keeps working if the internet drops.",
        node: (
          <Switch
            checked={rm.enabled}
            onChange={(v) => set("remote", { enabled: v })}
            label="Let people listen over the internet"
          />
        ),
      },
      {
        label: "Tunnel type",
        node: (
          <div className="flex flex-col gap-1.5 text-sm" role="radiogroup" aria-label="Tunnel type">
            <label className="flex gap-2 items-start">
              <input
                type="radio"
                name="tunnel-mode"
                className="mt-1"
                checked={rm.mode === "named"}
                onChange={() => set("remote", { mode: "named" })}
              />
              <span>
                <b>Your domain</b> (stable address, e.g. listen.your-church.org). Needs a free Cloudflare
                account and a domain on it.
              </span>
            </label>
            <label className="flex gap-2 items-start">
              <input
                type="radio"
                name="tunnel-mode"
                className="mt-1"
                checked={rm.mode === "quick"}
                onChange={() => set("remote", { mode: "quick" })}
              />
              <span>
                <b>Quick test</b> — free, no account; temporary address that changes every start; about 200
                phones at most. For testing only.
              </span>
            </label>
          </div>
        ),
      },
      ...(rm.mode === "named"
        ? [
            {
              label: "Public hostname",
              hint: "Exactly as added in Cloudflare (Tunnels → your tunnel → Routes → Published application, service http://127.0.0.1:8780).",
              node: (
                <input
                  className={cx(inputCls, "w-80")}
                  value={rm.hostname}
                  placeholder="listen.your-church.org"
                  onChange={(e) => set("remote", { hostname: e.target.value.trim().toLowerCase() })}
                  aria-label="Public hostname"
                />
              ),
            },
            {
              label: "Tunnel token",
              hint: 'From Cloudflare: the long code after --token in the "cloudflared tunnel run" command. Kept in a private file on this computer, never shown again and never put in a QR code.',
              node: <TokenBox />,
            },
          ]
        : []),
    ],
    network: [
      {
        label: "Show internet status",
        hint: "Checks every few seconds by opening and closing a connection to a public address. No data is sent. Needed later for remote (Cloudflare) listeners.",
        node: (
          <Switch
            checked={net.internet_check_enabled}
            onChange={(v) => set("network", { internet_check_enabled: v })}
            label="Show internet status"
          />
        ),
      },
      {
        label: "Check interval",
        node: (
          <Num
            value={net.internet_check_interval_s}
            min={3}
            max={300}
            step={1}
            unit="s"
            onChange={(v) => set("network", { internet_check_interval_s: v })}
          />
        ),
      },
      {
        label: "Check addresses",
        hint: "host:port, one per line. The first reachable one counts.",
        node: (
          <textarea
            className={cx(inputCls, "h-20 py-2 w-72 font-mono text-xs")}
            value={net.internet_check_targets.join("\n")}
            onChange={(e) =>
              set("network", {
                internet_check_targets: e.target.value
                  .split("\n")
                  .map((x) => x.trim())
                  .filter(Boolean),
              })
            }
          />
        ),
      },
    ],
    recording: [
      {
        label: "Save transcripts",
        hint: "Keep English transcripts in session history on this computer.",
        node: (
          <Switch
            checked={rec.save_transcripts}
            onChange={(v) => set("recording", { save_transcripts: v })}
            label="Save transcripts"
          />
        ),
      },
      {
        label: "Record source audio",
        hint: "Saves what speech recognition heard (16 kHz WAV) for review. Off by default; tell your congregation if enabled.",
        node: (
          <Switch
            checked={rec.record_source_audio}
            onChange={(v) => set("recording", { record_source_audio: v })}
            label="Record audio"
          />
        ),
      },
    ],
  };

  const matches = useMemo(() => {
    if (!q.trim()) return null;
    const needle = q.toLowerCase();
    return SECTIONS.flatMap((s) =>
      fields[s.key]
        .filter((f) =>
          [f.label, typeof f.hint === "string" ? f.hint : ""]
            .flatMap((x) => [x, translateText(x) ?? ""]) // the Russian interface searches its own words (RE10)
            .join(" ")
            .toLowerCase()
            .includes(needle),
        )
        .map((f) => ({ s, f })),
    );
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [q, draft]);

  const meta = SECTIONS.find((s) => s.key === section)!;
  // Russian → English chosen: these sections still configure English → Russian (their RU→EN steps are not built yet)
  const enRuOnly: Partial<Record<SectionKey, string>> = ruEn
    ? {
        translation:
          "Model, grouping, context and checking apply to both directions. The English Bible is chosen under Languages & direction; the Russian → English glossary is on the Glossary page.",
        speech:
          "Russian → English speaks the English voice chosen below, with its own speed. Output, volume, catch-up and the speaking style apply to both directions. English voices follow the speaker's pace, pauses and loudness; single-word stress needs a Qwen3-TTS voice with Studio style.",
      }
    : {};

  return (
    <div className="p-5 grid gap-4 grid-cols-1 lg:grid-cols-[240px_minmax(0,1fr)] max-w-6xl">
      <div className="flex flex-col gap-3">
        <label className="relative">
          <Search size={14} className="absolute left-3 top-1/2 -translate-y-1/2 text-faint" />
          <input
            className={cx(inputCls, "w-full pl-8")}
            placeholder="Search settings"
            value={q}
            onChange={(e) => setQ(e.target.value)}
            aria-label="Search settings"
          />
        </label>
        <nav className="flex flex-col gap-0.5" aria-label="Settings sections">
          {SECTIONS.map((s) => (
            <button
              key={s.key}
              onClick={() => {
                setSection(s.key);
                setPanel(null);
                setQ("");
              }}
              className={cx(
                "text-left h-9 px-3 rounded-lg text-sm",
                section === s.key && !q && !panel
                  ? "bg-accent-soft text-accent font-medium"
                  : "text-muted hover:text-fg hover:bg-surface-3",
              )}
            >
              {s.title}
            </button>
          ))}
          {(
            [
              ["languages", "Installed languages"],
              ["ai", "Paid AI & accounts"],
              ["plugins", "Plugins"],
              ["backup", "Backup & restore"],
              ["updates", "About & updates"],
            ] as const
          ).map(([k, label]) => (
            <button
              key={k}
              onClick={() => {
                setPanel(k);
                setQ("");
              }}
              className={cx(
                "text-left h-9 px-3 rounded-lg text-sm",
                panel === k && !q
                  ? "bg-accent-soft text-accent font-medium"
                  : "text-muted hover:text-fg hover:bg-surface-3",
              )}
            >
              {label}
            </button>
          ))}
        </nav>
        <p className="text-[11px] text-faint leading-relaxed px-1">
          More sections appear as those features are built.
        </p>
        <UpdateBox
          onOpen={() => {
            setPanel("updates");
            setQ("");
          }}
        />
      </div>

      {panel === "updates" && !matches ? (
        <UpdatesPanel />
      ) : panel === "plugins" && !matches ? (
        <PluginsPanel />
      ) : panel === "ai" && !matches ? (
        <AiAccountsPanel />
      ) : panel === "languages" && !matches ? (
        <LanguagesPanel />
      ) : panel === "backup" && !matches ? (
        <BackupPanel
          onSaved={(s) => {
            onSaved(s);
            setDraft(s);
            setSavedN((n) => n + 1);
          }}
        />
      ) : matches ? (
        <Card title={`Results for “${q}”`} bodyClass="py-0">
          {matches.length === 0 && <div className="py-4 text-sm text-muted">No matching settings.</div>}
          {matches.map(({ s, f }) => (
            <Field
              key={s.key + f.label}
              label={f.label}
              hint={
                <>
                  <Badge>{s.title}</Badge> {f.hint}
                </>
              }
            >
              <Button
                size="sm"
                variant="ghost"
                className="self-start"
                onClick={() => {
                  setSection(s.key);
                  setQ("");
                }}
              >
                Open
              </Button>
            </Field>
          ))}
        </Card>
      ) : (
        <Card
          title={meta.title}
          subtitle={enRuOnly[section] ?? meta.subtitle}
          actions={
            <Button size="sm" variant="ghost" icon={<RotateCcw size={13} />} onClick={reset}>
              Reset to defaults
            </Button>
          }
          bodyClass="py-0"
        >
          {fields[section].map((f) => (
            <Field key={f.label} label={f.label} hint={f.hint}>
              {f.node}
            </Field>
          ))}
          <div className="flex items-center gap-3 py-4 sticky bottom-0 bg-surface">
            {error && <div className="text-sm text-danger flex-1">{error}</div>}
            <div className="flex-1" />
            {dirty && <Badge tone="warn">Unsaved changes</Badge>}
            <Button
              onClick={() => setDraft((d) => ({ ...d, [section]: settings[section] }))}
              disabled={!dirty}
            >
              Cancel
            </Button>
            <Button variant="primary" onClick={save} disabled={!dirty || saving}>
              Save
            </Button>
          </div>
        </Card>
      )}
    </div>
  );
}

function Num({
  value,
  onChange,
  min,
  max,
  step,
  unit,
}: {
  value: number;
  onChange: (v: number) => void;
  min: number;
  max: number;
  step: number;
  unit?: string;
}) {
  return (
    <label className="flex items-center gap-2 text-sm">
      <input
        type="number"
        className={cx(inputCls, "w-24 tabular")}
        value={value}
        min={min}
        max={max}
        step={step}
        onChange={(e) => onChange(Number(e.target.value))}
      />
      {unit && <span className="text-muted">{unit}</span>}
    </label>
  );
}

function TokenBox() {
  const [value, setValue] = useState("");
  const [saved, setSaved] = useState<boolean | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    api<{ remote: { has_token: boolean } }>("/api/listener/status")
      .then((r) => setSaved(r.remote.has_token))
      .catch(() => setSaved(null));
  }, []);
  const save = async () => {
    setError(null);
    const tok = (value.match(/eyJ[A-Za-z0-9_=+/-]+/) ?? [value.trim()])[0];
    try {
      await api("/api/remote/token", { method: "PUT", json: { token: tok } });
      setValue("");
      setSaved(true);
    } catch (e) {
      setError((e as Error).message);
    }
  };
  const remove = async () => {
    if (!confirm("Remove the saved tunnel token? Internet listening stops until a new one is saved.")) return;
    await api("/api/remote/token", { method: "DELETE" });
    setSaved(false);
  };
  return (
    <div className="flex flex-col gap-1.5">
      <div className="flex gap-2 items-center">
        <input
          type="password"
          autoComplete="off"
          className={cx(inputCls, "w-80")}
          value={value}
          placeholder={saved ? "Saved — paste a new one to replace" : "Paste the token or the whole command"}
          onChange={(e) => setValue(e.target.value)}
          aria-label="Tunnel token"
        />
        <Button size="sm" onClick={save} disabled={value.trim().length < 20}>
          Save token
        </Button>
        {saved && (
          <Button size="sm" variant="ghost" onClick={remove}>
            Remove
          </Button>
        )}
      </div>
      {saved && <span className="text-xs text-ok">A token is saved on this computer.</span>}
      {error && <span className="text-xs text-danger">{error}</span>}
    </div>
  );
}
