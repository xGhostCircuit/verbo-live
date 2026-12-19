"""Typed data contracts shared by every pipeline stage.

Contracts for stages that are not implemented yet (translation, TTS, delivery)
are defined here so the segment model is stable, but nothing in the codebase
produces them until the corresponding phase lands. See docs/architecture/STATUS.md.
"""

from __future__ import annotations

import time
import uuid
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def now_ms() -> int:
    return int(time.time() * 1000)


# --------------------------------------------------------------------------- audio


class MetadataSource(StrEnum):
    """Where a piece of device metadata came from. Never present a guess as fact."""

    VERIFIED = "verified"  # reported by the OS / audio backend
    INFERRED = "inferred"  # derived heuristically (e.g. manufacturer from the name)
    UNAVAILABLE = "unavailable"


class AudioDeviceInfo(BaseModel):
    device_id: str = Field(description="Stable id derived from backend + name (indices are not stable).")
    index: int = Field(description="Current PortAudio index. Valid only until the next device refresh.")
    name: str
    host_api: str
    max_input_channels: int
    max_output_channels: int
    default_sample_rate: float
    supported_sample_rates: list[int] = Field(default_factory=list)
    is_default_input: bool = False
    is_default_output: bool = False
    manufacturer: str | None = None
    manufacturer_source: MetadataSource = MetadataSource.UNAVAILABLE
    likely_mixer_or_interface: bool = False
    connected: bool = True
    transport: str = Field(default="unknown", description="How it is connected, as reported by the OS (macOS): usb, "
                           "builtin, bluetooth, virtual, aggregate, hdmi, thunderbolt, … or unknown.")  # fmt: skip


class AudioOutputInfo(BaseModel):
    """A place the voice can play (Audio Studio > Audio output): most Windows outputs have no inputs, so they are
    not in the input device list."""

    device_id: str
    index: int = Field(description="Current PortAudio index. Valid only until the next device refresh.")
    name: str
    host_api: str
    is_default: bool = False
    this_computer: bool = Field(default=False, description="This computer's own speakers/headphones: silent in a "
                                "service unless the operator turns on Hear on this computer.")  # fmt: skip


class AudioDeviceEvent(BaseModel):
    kind: Literal["added", "removed", "changed"]
    device: AudioDeviceInfo
    at_ms: int = Field(default_factory=now_ms)


class ChannelLevel(BaseModel):
    channel: int  # 0-based OS channel index
    peak_dbfs: float
    rms_dbfs: float
    clipping: bool
    active: bool


class AudioLevelMeasurement(BaseModel):
    device_id: str
    sample_rate: int
    channels: list[ChannelLevel]
    routed_peak_dbfs: float
    speech_detected: bool  # loud enough for recognition (same measure as the recognizer's speech gate)
    too_quiet: bool = False  # a signal is there, but recognition skips it as silence: raise the gain (2026-11-18)
    dropped_blocks: int
    at_ms: int = Field(default_factory=now_ms)


class RoutingMode(StrEnum):
    SINGLE = "single"
    STEREO_PAIR = "stereo_pair"
    CUSTOM_MIX = "custom_mix"


class ChannelConfig(BaseModel):
    channel: int
    label: str = ""
    gain_db: float = Field(default=0.0, ge=-24.0, le=24.0)
    muted: bool = False


class AudioRoutingProfile(BaseModel):
    """How device channels become the single mono signal sent to ASR."""

    name: str = "Default"
    device_id: str | None = None
    device_name: str | None = None
    host_api: str | None = None
    preferred_sample_rate: int | None = None
    mode: RoutingMode = RoutingMode.SINGLE
    selected_channels: list[int] = Field(default_factory=lambda: [0])
    channel_configs: list[ChannelConfig] = Field(default_factory=list)
    failover_device_id: str | None = None


class ChannelActivitySuggestion(BaseModel):
    channel: int
    label: str
    activity_score: float = Field(description="0..1 share of recent blocks with signal well above the noise floor.")
    rms_dbfs: float
    note: str = "Signal activity only. Confirm by ear or by watching the meter; this is not speaker identification."


# --------------------------------------------------------------------------- ASR


class TranscriptWord(BaseModel):
    text: str
    start_s: float  # session timeline seconds (monotonic sample clock)
    end_s: float
    probability: float | None = None
    low_confidence: bool = False


class TranscriptDelta(BaseModel):
    """Live update: newly committed words plus the current provisional tail."""

    session_id: str
    committed: list[TranscriptWord]
    provisional: list[TranscriptWord]
    at_ms: int = Field(default_factory=now_ms)


class Revision(BaseModel):
    at_ms: int = Field(default_factory=now_ms)
    author: str
    field: str
    old: str
    new: str
    reason: str = ""


class SegmentState(StrEnum):
    """Lifecycle of one source segment. See docs/architecture/ARCHITECTURE.md §State machine."""

    TRANSCRIBED = "transcribed"  # finalized English source
    SEGMENTED = "segmented"  # grouped into a thought segment
    PREPARED = "prepared"  # tentative translation exists (internal only)
    COMMITTED = "committed"  # translation approved for speech
    FLAGGED = "flagged"  # verification failed; operator attention required
    SYNTHESIZED = "synthesized"
    DELIVERED = "delivered"
    FAILED = "failed"  # stage failed; segment is retained and visible, never dropped


ALLOWED_TRANSITIONS: dict[SegmentState, set[SegmentState]] = {
    SegmentState.TRANSCRIBED: {SegmentState.SEGMENTED, SegmentState.FAILED},
    SegmentState.SEGMENTED: {SegmentState.PREPARED, SegmentState.FAILED},
    SegmentState.PREPARED: {SegmentState.PREPARED, SegmentState.COMMITTED, SegmentState.FLAGGED, SegmentState.FAILED},
    SegmentState.FLAGGED: {SegmentState.PREPARED, SegmentState.COMMITTED, SegmentState.FAILED},
    SegmentState.COMMITTED: {SegmentState.SYNTHESIZED, SegmentState.FAILED},
    SegmentState.SYNTHESIZED: {SegmentState.DELIVERED, SegmentState.FAILED},
    SegmentState.DELIVERED: set(),
    SegmentState.FAILED: {SegmentState.PREPARED},  # retry path
}


class InvalidTransition(ValueError):
    pass


class StateChange(BaseModel):
    from_state: SegmentState | None
    to_state: SegmentState
    at_ms: int = Field(default_factory=now_ms)
    note: str = ""


class PipelineError(BaseModel):
    error_id: str = Field(default_factory=lambda: new_id("err"))
    session_id: str | None = None
    segment_id: str | None = None
    stage: str
    message: str
    recoverable: bool = True
    at_ms: int = Field(default_factory=now_ms)


class FinalTranscriptSegment(BaseModel):
    segment_id: str = Field(default_factory=lambda: new_id("seg"))
    session_id: str
    sequence: int
    start_s: float
    end_s: float
    verbatim_text: str = Field(description="Words exactly as recognized. Never rewritten; corrections go in revisions.")
    readable_text: str = Field(description="Display form. Same words; paragraph break flag only.")
    paragraph_start: bool = False
    words: list[TranscriptWord]
    low_confidence_words: int = 0
    asr_provider: str
    asr_model: str
    state: SegmentState = SegmentState.TRANSCRIBED
    history: list[StateChange] = Field(default_factory=list)
    revisions: list[Revision] = Field(default_factory=list)
    errors: list[PipelineError] = Field(default_factory=list)
    latency_ms: dict[str, float] = Field(default_factory=dict)
    # Filled by later phases:
    russian_text: str | None = None
    bible_references: list[str] = Field(default_factory=list)

    @property
    def effective_text(self) -> str:
        """Readable text after operator corrections. verbatim_text is never changed."""
        for rev in reversed(self.revisions):
            if rev.field == "readable_text":
                return rev.new
        return self.readable_text

    def transition(self, to: SegmentState, note: str = "") -> None:
        if to not in ALLOWED_TRANSITIONS[self.state]:
            raise InvalidTransition(f"{self.segment_id}: {self.state} -> {to} is not allowed")
        self.history.append(StateChange(from_state=self.state, to_state=to, note=note))
        self.state = to


# --------------------------------------------------------------------------- translation


class TranslationStatus(StrEnum):
    PENDING = "pending"
    TRANSLATED = "translated"
    FAILED = "failed"  # visible to operator/listeners; English is shown instead, never skipped


class TranslationFlag(BaseModel):
    code: str
    message: str
    severity: str = "medium"  # high | medium | low
    source: str = "check"  # check | reviewer


class ScriptureInfo(BaseModel):
    """A Bible reference detected in a thought (B3): as spoken (English numbering) and in the Synodal Bible."""

    en_ref: str  # "Psalm 68:1"
    syn_ref: str  # «Псалом 67:2»
    renumbered: bool  # Synodal numbers differ from the English ones
    relative: bool = False  # resolved from an earlier reference ("verse 17")
    synodal_text: list[str] = Field(default_factory=list)  # verified Synodal verses given to the translator
    # Russian → English (RE4): en_ref is the English reference, syn_ref the Russian one as spoken
    english_text: list[str] = Field(default_factory=list)  # English verses given to the translator
    english_edition: str = ""  # "esv" | "kjv" ("" for English → Russian)
    read_aloud: bool = False  # the pastor read this verse aloud (bible/read_aloud.py): its Bible text was used


class ThoughtTranslation(BaseModel):
    """One translation unit: 1-3 finalized English sentences and their Russian translation.

    source_segment_ids is the coverage map: every finalized English segment
    belongs to exactly one ThoughtTranslation.
    """

    thought_id: str = Field(default_factory=lambda: new_id("thg"))
    session_id: str
    sequence: int
    source_segment_ids: list[str]
    start_s: float
    end_s: float
    en_text: str  # the SOURCE text (English for English → Russian; Russian for Russian → English)
    ru_text: str | None = None  # the TRANSLATION (field names kept so stored sessions keep loading)
    source_language: str = "en"
    target_language: str = "ru"
    status: TranslationStatus = TranslationStatus.PENDING
    model: str | None = None
    attempts: int = 0
    flags: list[TranslationFlag] = Field(default_factory=list)
    needs_attention: bool = False  # operator should look: unresolved high-severity problem or reviewer doubt
    verification: dict[str, Any] = Field(default_factory=dict)  # mode, reviewed, verdict, retried, kept, ms
    revisions: list[Revision] = Field(default_factory=list)  # operator corrections of the Russian text
    scripture: list[ScriptureInfo] = Field(default_factory=list)
    error: str | None = None
    latency_ms: dict[str, float] = Field(default_factory=dict)
    release: dict[str, Any] = Field(default_factory=dict)  # timing policy decision: policy, reason, waited_s
    created_at_ms: int = Field(default_factory=now_ms)

    @property
    def effective_ru(self) -> str | None:
        for rev in reversed(self.revisions):
            if rev.field == "ru_text":
                return rev.new
        return self.ru_text


# --------------------------------------------------------------------------- speech (TTS)


class SpeechStatus(StrEnum):
    QUEUED = "queued"  # approved translation waiting for the voice
    READY = "ready"  # audio synthesized, waiting for its turn
    PLAYING = "playing"
    SPOKEN = "spoken"
    INTERRUPTED = "interrupted"  # operator paused mid-sentence; replayed from the start on resume
    NOT_SPOKEN = "not_spoken"  # no approved Russian (translation failed) or the voice failed; always visible


class SpeechSegment(BaseModel):
    """One sentence group as spoken by the Russian voice. The subtitle is `text`, exactly what the
    voice was given (`spoken_text` is the same text with numbers written out for the voice)."""

    thought_id: str
    session_id: str
    sequence: int
    text: str
    spoken_text: str
    voice_id: str
    status: SpeechStatus = SpeechStatus.QUEUED
    duration_s: float | None = None
    synth_ms: float | None = None
    queued_at_ms: int = Field(default_factory=now_ms)
    started_at_ms: int | None = None  # wall clock when playback actually started (subtitle sync)
    ended_at_ms: int | None = None
    lag_s: float | None = None  # English sentence end -> Russian playback start
    rate: float = 1.0
    muted: bool = False
    reason: str | None = None  # why NOT_SPOKEN
    plan: dict[str, Any] | None = None  # expressive speech plan (profile, rate, pauses, stressed words, reasons)


# --------------------------------------------------------------------------- hardware


class PerformanceProfile(StrEnum):
    LIGHTWEIGHT = "lightweight"
    BALANCED = "balanced"
    HIGH_PERFORMANCE = "high_performance"


class GpuInfo(BaseModel):
    vendor: str
    name: str
    memory_mb: int | None = None
    driver: str | None = None
    backend: Literal["cuda", "metal", "none"]


class HardwareProfile(BaseModel):
    os: str
    os_version: str
    machine: str
    cpu: str
    cpu_cores_physical: int | None
    cpu_cores_logical: int | None
    ram_total_mb: int
    ram_available_mb: int
    unified_memory: bool
    disk_free_mb: int
    apple_chip: str | None = None
    gpus: list[GpuInfo] = Field(default_factory=list)
    acceleration: list[str] = Field(default_factory=list)
    recommended_profile: PerformanceProfile
    recommendation_basis: str
    warnings: list[str] = Field(default_factory=list)
