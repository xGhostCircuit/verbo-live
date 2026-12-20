"""Versioned, typed application settings.

Only settings that drive implemented behavior live here. New sections are added
together with the feature that consumes them (no dead controls in the UI).
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, Field, field_validator

from churchtranslate.contracts import AudioRoutingProfile

SETTINGS_SCHEMA_VERSION = 1


class Theme(StrEnum):
    DARK = "dark"
    LIGHT = "light"
    SYSTEM = "system"


class GeneralSettings(BaseModel):
    theme: Theme = Theme.DARK
    default_session_name: str = Field(default="Sunday Service", max_length=120)
    volunteer_mode: bool = Field(default=True, description="Simplified Live Studio view.")
    setup_completed: bool = Field(default=False, description="The setup wizard was finished (it can be reopened).")
    interface_language: Literal["en", "ru"] = Field(
        default="en", description="Operator screens: English (default) or Russian (P12 §2, step RE10)."
    )


class AudioProcessingSettings(BaseModel):
    high_pass_hz: float | None = Field(default=80.0, ge=20, le=300, description="None disables the filter.")
    speech_gate_dbfs: float = Field(
        default=-50.0, ge=-80, le=-10, description="Blocks quieter than this are treated as silence (ASR is skipped)."
    )
    raw_bypass: bool = Field(default=False, description="Skip all processing except channel routing and resampling.")
    noise_suppression: bool = Field(
        default=False,
        description="Turn down steady noise (hiss, hum, fans) before recognition (step 15; off by default).",
    )
    auto_gain: bool = Field(
        default=False, description="Bring speech to a steady level before recognition (too quiet or uneven feed)."
    )
    device_boost_db: dict[str, Annotated[float, Field(ge=0.0, le=60.0)]] = Field(
        default_factory=dict,
        description="Fixed boost (dB) per input device for a feed that is far too quiet (owner 2026-11-29, USB mixer).",
    )
    song_hint: bool = Field(
        default=True,
        description='Mac: show "Song?" in Live Studio when the built-in sound classifier hears singing or music. '
        "Suggest only: nothing is muted or held (owner 2026-12-06).",
    )
    song_auto_mute: bool = Field(
        default=False,
        description="Mac: when a song is heard, Mute all turns on by itself, and off again when someone speaks "
        "(owner 2026-12-20). The operator's own Mute all / Unmute always wins. Needs song_hint.",
    )
    quiet_boost: bool = Field(
        default=True,
        description="Raise a VERY quiet feed (speech ~40 dB too low, e.g. a recorder or a low mixer AUX) so the "
        "local and paid recognizers hear it (owner 2026-11-19). A normal feed is untouched.",
    )


class AsrProvider(StrEnum):
    MLX_WHISPER = "mlx_whisper"
    FASTER_WHISPER = "faster_whisper"


class AsrSettings(BaseModel):
    provider: AsrProvider | Literal["auto"] = "auto"
    language: Literal["en", "ru"] = Field(
        default="en",
        description="Recognition language. In the app it always follows Settings → Languages & direction (the "
        "session overrides it); set directly only by developer commands.",
    )
    model: str | Literal["auto"] = "auto"
    step_s: float = Field(default=1.0, ge=0.3, le=5.0, description="How often the rolling window is re-transcribed.")
    max_window_s: float = Field(default=15.0, ge=6.0, le=30.0)
    stall_grace_s: float = Field(
        default=5.0,
        ge=2.0,
        le=20.0,
        description="Extra window allowed when words stop agreeing before older words are force-committed.",
    )
    low_confidence_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    paragraph_pause_s: float = Field(default=2.0, ge=0.5, le=10.0)
    finalize_pause_s: float = Field(
        default=0.8, ge=0.2, le=5.0, description="Silence after sentence-final punctuation that finalizes a segment."
    )
    whole_sentences_en: bool = Field(
        default=True,
        description="English → Russian: a sentence end is confirmed by the next committed word (~1 s), like Russian → "
        "English (owner 2026-11-19). Fewer sentences split by a mid-sentence period; a little more delay.",
    )
    vocabulary_prompt: str = Field(
        default=(
            "Sermon. Scripture, grace, salvation, repentance, justification, sanctification, covenant, "
            "Holy Spirit, resurrection, Genesis, Exodus, Deuteronomy, Isaiah, Matthew, John, Romans, Corinthians."
        ),
        max_length=800,
        description="Biases Whisper toward biblical vocabulary. Not shown to listeners.",
    )
    vocabulary_prompt_ru: str = Field(
        default=(
            "Проповедь. Писание, благодать, спасение, покаяние, оправдание, освящение, завет, Святой Дух, "
            # live 2026-11-18: «Грех» heard «Крех», «Ефесянам» heard «Ифсианам» / "Exodus". Kept short on purpose:
            # a 12-word longer list made Whisper write one stretch of ru_5min twice (seeds 0 and 1); this one did not
            # and changed nothing else on two 5-min clips (.cache/scratch/hints_2026-11-19).
            "воскресение, Бытие, Исход, Второзаконие, Исаия, Матфей, Иоанн, Римлянам, Коринфянам, Евреям, "
            "Фессалоникийцам, Ефесянам. Грех, Евангелие, Голгофа."
        ),
        max_length=800,
        description="Russian sermons: biases Whisper toward biblical vocabulary (an English prompt would push "
        "Whisper toward English). Not shown to listeners.",
    )

    def prompt_for_language(self) -> str:
        return self.vocabulary_prompt_ru if self.language == "ru" else self.vocabulary_prompt


class TranslationSettings(BaseModel):
    enabled: bool = True
    model: str | Literal["auto"] = Field(default="auto", description="Local MLX model repo or folder.")
    max_sentences: int = Field(default=3, ge=1, le=6, description="Most sentences grouped into one translation.")
    min_words: int = Field(
        default=12, ge=1, le=60, description="A complete sentence shorter than this waits for the next one."
    )
    hold_s: float = Field(
        default=1.5, ge=0.3, le=10.0, description="Pause after which a waiting thought is translated anyway."
    )
    max_hold_s: float = Field(
        default=8.0,
        ge=2.0,
        le=30.0,
        description="Longest a short thought waits for the next sentence, even while speech continues.",
    )
    context_segments: int = Field(default=3, ge=0, le=8, description="Previous translations given as context.")
    timeout_s: float = Field(default=60.0, ge=5.0, le=300.0)
    topic: str = Field(default="", max_length=200, description="Optional sermon topic given to the translator.")
    review_backlog_limit: int = Field(
        default=1,
        ge=0,
        le=20,
        description="If more translations than this are waiting, new sentences get only the fast checks "
        "(plus a review if a check found something) so the translation never falls behind. 0 = always review.",
    )
    verification_mode: Literal["fast", "balanced", "maximum"] = Field(
        default="balanced",
        description="fast: automatic checks only; balanced: also a meaning review of risky sentences; "
        "maximum: meaning review of every sentence (slower).",
    )
    timing: Literal["adaptive", "thought"] = Field(
        default="adaptive",
        description="When English goes to the translator. adaptive: at once when the translator is free, grouped "
        "while it is busy, a short wait when the meaning is not finished. thought: fixed grouping of 1-3 sentences.",
    )


class NetworkSettings(BaseModel):
    internet_check_enabled: bool = Field(
        default=True,
        description="Show internet status. Each check opens and closes a TCP connection; no data is sent.",
    )
    internet_check_targets: list[str] = Field(
        default_factory=lambda: ["1.1.1.1:443", "8.8.8.8:443"], min_length=1, max_length=5
    )
    internet_check_interval_s: float = Field(default=10.0, ge=3.0, le=300.0)

    @field_validator("internet_check_targets")
    @classmethod
    def _host_port(cls, v: list[str]) -> list[str]:
        for t in v:
            host, sep, port = t.rpartition(":")
            if not sep or not host or not port.isdigit() or not 0 < int(port) < 65536:
                raise ValueError(f"{t!r} must look like host:port, e.g. 1.1.1.1:443")
        return v


class RecordingSettings(BaseModel):
    save_transcripts: bool = True
    record_source_audio: bool = Field(default=False, description="Off unless explicitly enabled.")
    retention_days: int = Field(default=90, ge=0, le=3650, description="0 keeps forever.")


class SpeechSettings(BaseModel):
    enabled: bool = Field(
        default=False,
        description="Speak the Russian translation aloud. Off until the operator "
        "chooses an output, so nothing reaches the church sound system by surprise.",
    )
    voice: str = Field(default="auto", description="Voice id from the voice catalog, or auto.")
    english_voice: str = Field(
        default="auto", description="English voice for Russian → English (step RE6): voice id, or auto."
    )
    english_rate: float = Field(
        default=1.1, ge=0.7, le=1.4,
        description="English voice speed (Russian → English, step RE8). English is usually longer than the Russian "
        "it interprets (measured 9-23% longer on the test sermon), so the default is a little faster than natural.",
    )  # fmt: skip
    english_rate_unhurried: float = Field(
        default=0.85, ge=0.7, le=1.4,
        description="English voice speed when no other sentence is waiting (Russian → English, owner 2026-11-18). A "
        "pastor with long Russian sentences left the voice silent ~35% of the time (English is ~2/3 the length of "
        "the Russian); speaking slower then fills the pauses. With sentences waiting, english_rate (+ catch-up).",
    )  # fmt: skip
    rate: float = Field(default=1.0, ge=0.7, le=1.4, description="Speaking speed (1.0 = natural).")
    output_device_id: str | None = Field(default=None, description="None = system default output.")
    volume: float = Field(default=1.0, ge=0.0, le=1.0)
    catch_up: bool = Field(
        default=True, description="When the voice falls behind, speak up to 10% faster. Never skips content."
    )
    catch_up_lag_s: float = Field(default=8.0, ge=2.0, le=60.0, description="Lag at which catch-up starts.")
    style: Literal["natural", "expressive", "studio"] = Field(
        default="natural",
        description="natural: plain voice. expressive: follows the speaker's pace, pauses and stressed words "
        "(meaning-aware, never theatrical). studio: expressive + a style instruction for Qwen3-TTS voices (slower).",
    )


class ListenerSettings(BaseModel):
    enabled: bool = Field(
        default=False,
        description="Let phones on the church Wi-Fi listen. Read-only listener pages "
        "on their own port; operator controls are never reachable there.",
    )
    port: int = Field(default=8780, ge=1024, le=65535)
    show_english: bool = Field(default=True, description="Offer English text on phones (listener can turn it off).")


class RemoteSettings(BaseModel):
    enabled: bool = Field(
        default=False,
        description="Let people listen over the internet through Cloudflare Tunnel. "
        "Only the listener page is published, never the operator console.",
    )
    mode: Literal["quick", "named"] = Field(
        default="quick",
        description="quick: free temporary address for testing; named: your own Cloudflare domain (stable).",
    )
    hostname: str = Field(
        default="",
        max_length=253,
        pattern=r"^$|^([a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$",
        description="Named tunnel public hostname, e.g. listen.example-church.org",
    )


class AudioAutoSettings(BaseModel):
    enabled: bool = Field(default=True, description="Use a plugged-in mixer / audio input automatically (never during "
                          "a live session) and pick the channel that carries speech.")  # fmt: skip
    remembered: dict[str, AudioRoutingProfile] = Field(
        default_factory=dict, description="Last channels used per device; reused when the device is plugged in again."
    )


class PerformanceSettings(BaseModel):
    profile: Literal["auto", "lightweight", "balanced", "high_performance"] = Field(
        default="auto", description='Which models "auto" picks: detected from this computer, or a chosen profile.'
    )


class LanguageSettings(BaseModel):
    direction: Literal["en-ru", "ru-en"] = Field(
        default="en-ru",
        description="Which way to interpret: en-ru (English sermon → Russian listeners) or ru-en (Russian sermon → "
        "English listeners). Applies to the next session; cannot change during a live session.",
    )
    english_bible: Literal["esv", "kjv"] = Field(
        default="esv",
        description="Russian → English: the English Bible for quoted verses. ESV must be imported on this computer "
        "from the church's own copy (Settings → Bible); until then KJV (public domain, built in) is used and shown.",
    )


class PaidAiSettings(BaseModel):
    """Paid AI (optional, owner 2026-11-19). The free local AI stays the default and the backup."""

    engine: Literal["local", "openai_voice", "cloud_chain"] = Field(
        default="local",
        description="local: free AI on this computer (default). openai_voice: OpenAI live voice translation "
        "(paid, needs internet; both directions); the local AI stays ready and speaks whenever the "
        "internet or OpenAI is not available. cloud_chain (option B): OpenAI hears with the church-word list, "
        "Claude translates with the glossary and exact Bible verses, our own voices speak (both directions).",
    )
    a_model: Literal["gpt-live", "translate"] = Field(
        default="gpt-live",
        description="Option A's OpenAI model. gpt-live (default, owner 2026-11-19): GPT-Live, the ChatGPT app's voice "
        "model, as an interpreter — fluent, one fixed voice, church words. translate: gpt-realtime-translate (spoke "
        "in sections and copied the speaker's voice; kept only as a fallback).",
    )
    b_translator: Literal["claude", "openai"] = Field(
        default="claude",
        description="Option B: who writes the translation — Claude Haiku 5.5 (default; owner: Claude 2nd) or OpenAI "
        "gpt-6-luna. Both use the glossary, exact Bible verses and checks.",
    )
    local_backup: bool = Field(
        default=True,
        description="Free local AI as backup (owner 2026-11-20). On (default): the local AI runs beside A or B and "
        "speaks at once if the internet, OpenAI or Claude stops. Off: paid AI only — no local speech recognition or "
        "translation is loaded or used, so a much smaller computer is enough; if the connection is lost nothing is "
        "translated until it is back (Live Studio warns and the session notes the missed time).",
    )
    monthly_limit_usd: float = Field(
        default=0.0, ge=0.0, le=1000.0,
        description="Most the app may spend per calendar month (its own estimate from minutes sent). 0 = paid AI "
        "never runs. At the limit the free local AI takes over.",
    )  # fmt: skip


class AppSettings(BaseModel):
    schema_version: int = SETTINGS_SCHEMA_VERSION
    general: GeneralSettings = Field(default_factory=GeneralSettings)
    languages: LanguageSettings = Field(default_factory=LanguageSettings)
    audio_routing: AudioRoutingProfile = Field(default_factory=AudioRoutingProfile)
    saved_profiles: list[AudioRoutingProfile] = Field(default_factory=list)
    audio_processing: AudioProcessingSettings = Field(default_factory=AudioProcessingSettings)
    asr: AsrSettings = Field(default_factory=AsrSettings)
    recording: RecordingSettings = Field(default_factory=RecordingSettings)
    network: NetworkSettings = Field(default_factory=NetworkSettings)
    translation: TranslationSettings = Field(default_factory=TranslationSettings)
    speech: SpeechSettings = Field(default_factory=SpeechSettings)
    listener: ListenerSettings = Field(default_factory=ListenerSettings)
    remote: RemoteSettings = Field(default_factory=RemoteSettings)
    performance: PerformanceSettings = Field(default_factory=PerformanceSettings)
    audio_auto: AudioAutoSettings = Field(default_factory=AudioAutoSettings)
    paid_ai: PaidAiSettings = Field(default_factory=PaidAiSettings)
