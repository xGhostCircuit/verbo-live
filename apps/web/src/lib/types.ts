// Mirrors backend/churchtranslate/contracts.py (keep in sync).

export interface AudioDevice {
  device_id: string;
  index: number;
  name: string;
  host_api: string;
  max_input_channels: number;
  max_output_channels: number;
  default_sample_rate: number;
  supported_sample_rates: number[];
  is_default_input: boolean;
  manufacturer: string | null;
  manufacturer_source: "verified" | "inferred" | "unavailable";
  likely_mixer_or_interface: boolean;
  connected: boolean;
  /** As reported by the OS (macOS); "unknown" elsewhere. */
  transport: string;
}

/** A place the voice can play (Audio Studio > Audio output). */
export interface AudioOutput {
  device_id: string;
  index: number;
  name: string;
  host_api: string;
  is_default: boolean;
  this_computer: boolean;
}

export interface ChannelLevel {
  channel: number;
  peak_dbfs: number;
  rms_dbfs: number;
  clipping: boolean;
  active: boolean;
}

export interface AudioLevels {
  device_id: string;
  sample_rate: number;
  channels: ChannelLevel[];
  routed_peak_dbfs: number;
  speech_detected: boolean;
  too_quiet?: boolean; // signal present but below the recognizer's speech gate: raise the gain
  dropped_blocks: number;
}

export type RoutingMode = "single" | "stereo_pair" | "custom_mix";

export interface ChannelConfig {
  channel: number;
  label: string;
  gain_db: number;
  muted: boolean;
}

export interface RoutingProfile {
  name: string;
  device_id: string | null;
  device_name: string | null;
  host_api: string | null;
  preferred_sample_rate: number | null;
  mode: RoutingMode;
  selected_channels: number[];
  channel_configs: ChannelConfig[];
  failover_device_id: string | null;
}

export interface AudioStatus {
  state: "idle" | "running" | "device_lost";
  device: AudioDevice | null;
  source: string | null;
  sample_rate: number | null;
  channels: number | null;
  routing: RoutingProfile | null;
  dropped_blocks: number;
  reconnects: number;
  /** The operator's input (device is the backup microphone while on_backup). */
  main_device_name?: string | null;
  on_backup?: boolean;
  backup_chosen?: boolean;
  lost_for_s?: number | null; // seconds since the operator's input stopped; null = it is fine
  stalled_for_s?: number | null; // live session: seconds without any sound arriving
  /** Solo/monitor on this computer's headphones: channel null = what goes to recognition. */
  listening?: { channel: number | null; volume: number } | null;
}

export interface Word {
  text: string;
  start_s: number;
  end_s: number;
  probability: number | null;
  low_confidence: boolean;
}

export interface InternetStatus {
  state: "unknown" | "online" | "offline" | "disabled";
  latency_ms: number | null;
  last_online_at: number | null;
  last_change_at: number | null;
  target: string;
  consecutive_failures: number;
}

export interface Revision {
  at_ms: number;
  author: string;
  field: string;
  old: string;
  new: string;
  reason: string;
}

export interface Segment {
  segment_id: string;
  session_id: string;
  sequence: number;
  start_s: number;
  end_s: number;
  verbatim_text: string;
  readable_text: string;
  paragraph_start: boolean;
  words: Word[];
  low_confidence_words: number;
  asr_provider: string;
  asr_model: string;
  state: string;
  latency_ms: Record<string, number>;
  revisions?: Revision[];
  effective_text?: string;
}

/** A Bible reference detected in a thought: as spoken (English numbering) and in the Synodal Bible. */
export interface ScriptureInfo {
  en_ref: string;
  syn_ref: string;
  renumbered: boolean;
  relative: boolean;
  synodal_text: string[];
  english_text?: string[]; // Russian → English (RE4): en_ref is the English reference, syn_ref the Russian one
  english_edition?: string; // "esv" | "kjv"
  read_aloud?: boolean; // the speaker read this verse aloud: its Bible text was used (bible/read_aloud.py)
}

export interface ThoughtTranslation {
  thought_id: string;
  session_id: string;
  sequence: number;
  source_segment_ids: string[];
  start_s: number;
  end_s: number;
  en_text: string; // source text (Russian when source_language is "ru")
  ru_text: string | null; // translation (English when target_language is "en")
  source_language?: string;
  target_language?: string;
  status: "pending" | "translated" | "failed";
  model: string | null;
  attempts: number;
  flags: {
    code: string;
    message: string;
    severity: "high" | "medium" | "low";
    source: "check" | "reviewer";
  }[];
  needs_attention: boolean;
  verification: {
    mode?: string;
    reviewed?: boolean;
    verdict?: string;
    retried?: boolean;
    kept?: string;
    operator_accepted?: boolean;
    review_skipped?: string;
  };
  /** Why the timing policy sent this text to the translator when it did. */
  release?: {
    policy?: string;
    reason?: string;
    sentences?: number;
    waited_s?: number | null;
    engine?: string;
  };
  revisions: Revision[];
  scripture?: ScriptureInfo[];
  effective_ru?: string | null;
  error: string | null;
  latency_ms: Record<string, number>;
}

export interface TranslationStatusInfo {
  state: "off" | "loading" | "ready" | "error";
  model: string | null;
  backlog: number;
  completed: number;
  failed: number;
  last_latency_ms: number | null;
  live?: boolean;
  mode?: string;
  reviewed?: number;
  retried?: number;
  fixed?: number;
  attention?: number;
  review_skipped?: number;
}

// ---- Russian voice (contracts.py SpeechSegment, tts/voices.py) ----
export type SpeechSegmentStatus = "queued" | "ready" | "playing" | "spoken" | "interrupted" | "not_spoken";
export interface SpeechSegment {
  thought_id: string;
  session_id: string;
  sequence: number;
  text: string;
  spoken_text: string;
  voice_id: string;
  status: SpeechSegmentStatus;
  duration_s: number | null;
  synth_ms: number | null;
  queued_at_ms: number;
  started_at_ms: number | null;
  ended_at_ms: number | null;
  lag_s: number | null;
  rate: number;
  muted: boolean;
  reason: string | null;
  /** Expressive speech plan (prosody/planner.py SpeechPlan.summary); null = spoken plainly. */
  plan?: SpeechPlanSummary | null;
}
export interface SpeechPlanSummary {
  profile: "natural" | "expressive" | "studio";
  rate: number;
  gain_db: number;
  breaks_s: number[];
  stress: string[];
  stress_from: string[];
  instruct: string | null;
  reasons: string[];
}
export interface ListenerUrl {
  url: string;
  kind: "ip" | "mdns";
  interface: string | null;
  primary: boolean;
}
export interface ListenerStatus {
  enabled: boolean;
  state: "off" | "running" | "error";
  error: string | null;
  port: number;
  urls: ListenerUrl[];
  listeners: {
    local: number;
    remote: number;
    served_mb: number;
    local_rtt_ms: number | null;
    remote_rtt_ms: number | null;
    local_reconnects: number;
    remote_reconnects: number;
  };
  show_english: boolean;
  no_network: boolean;
  remote: RemoteStatus;
}
export interface RemoteStatus {
  enabled: boolean;
  state:
    | "off"
    | "not_installed"
    | "starting"
    | "connected"
    | "unverified"
    | "unreachable"
    | "reconnecting"
    | "error";
  mode: "quick" | "named" | null;
  url: string | null;
  previous_url: string | null;
  error: string | null;
  restarts: number;
  probe_ms: number | null;
  installed: boolean;
  has_token: boolean;
}
export interface SpeechStatusInfo {
  state: "off" | "loading" | "ready" | "error";
  error: string | null;
  enabled: boolean;
  voice: string;
  paused: boolean;
  muted: boolean;
  auto_muted?: boolean; // Mute all was turned on by a song, not by the operator
  muted_by_hand?: boolean; // the operator pressed Mute all (muted is also true after Stop session)
  queued: number;
  spoken: number;
  not_spoken: number;
  lag_s: number | null;
  current: SpeechSegment | null;
  /** "Hear on this computer" (off at every Start session; owner 2026-11-18) */
  listen_here?: boolean;
  output_name?: string | null;
  computer_name?: string | null;
}
export interface VoiceInfo {
  id: string;
  name: string;
  gender: string;
  engine: "piper" | "silero" | "macos" | "mlx";
  license: string;
  summary: string;
  device: "CPU" | "GPU";
  platforms: string[];
  download_mb: number;
  measured: { rtf?: number; cer?: number; wer?: number; bad_of_23?: number; bad_of_12?: number; on?: string };
  rank: number;
  accent_note: string | null;
  available: boolean;
  language?: "ru" | "en";
}

export interface SessionInfo {
  session_id: string;
  name: string;
  source: string;
  started: number;
  asr_provider: string;
  asr_model: string;
  realtime: boolean;
  direction?: DirectionId; // sessions started before directions existed have none (English → Russian)
  source_language?: "en" | "ru";
  target_language?: "ru" | "en";
}

export interface AsrStats {
  passes: number;
  skipped_silent: number;
  last_inference_ms: number;
  avg_inference_ms: number;
  buffer_s: number;
  unrecognized_trimmed_s: number;
}

export interface PipelineError {
  error_id: string;
  stage: string;
  message: string;
  at_ms: number;
}

export interface Settings {
  schema_version: number;
  general: {
    theme: "dark" | "light" | "system";
    default_session_name: string;
    volunteer_mode: boolean;
    setup_completed: boolean;
    interface_language?: "en" | "ru"; // operator screens (RE10)
  };
  languages: { direction: DirectionId; english_bible?: "esv" | "kjv" };
  audio_routing: RoutingProfile;
  saved_profiles: RoutingProfile[];
  audio_processing: {
    high_pass_hz: number | null;
    speech_gate_dbfs: number;
    raw_bypass: boolean;
    noise_suppression: boolean;
    auto_gain: boolean;
    device_boost_db: Record<string, number>; // fixed boost per input device (very quiet mixer feed), 0-60 dB
    song_hint: boolean; // Mac: "Song?" in the top bar (suggest only)
    song_auto_mute: boolean; // Mac: a song turns Mute all on, speech turns it off again (the operator's button wins)
  };
  asr: {
    provider: string;
    model: string;
    step_s: number;
    max_window_s: number;
    low_confidence_threshold: number;
    paragraph_pause_s: number;
    finalize_pause_s: number;
    vocabulary_prompt: string;
    vocabulary_prompt_ru: string;
    language: "en" | "ru";
  };
  recording: { save_transcripts: boolean; record_source_audio: boolean; retention_days: number };
  network: {
    internet_check_enabled: boolean;
    internet_check_targets: string[];
    internet_check_interval_s: number;
  };
  translation: {
    enabled: boolean;
    model: string;
    max_sentences: number;
    min_words: number;
    hold_s: number;
    context_segments: number;
    timeout_s: number;
    topic: string;
    verification_mode: "fast" | "balanced" | "maximum";
    timing: "adaptive" | "thought";
  };
  speech: {
    enabled: boolean;
    voice: string;
    english_voice?: string; // Russian → English (RE6)
    english_rate?: number; // Russian → English (RE8)
    english_rate_unhurried?: number; // Russian → English: speed when no sentence is waiting (2026-11-18)
    rate: number;
    output_device_id: string | null;
    volume: number;
    catch_up: boolean;
    catch_up_lag_s: number;
    style: "natural" | "expressive" | "studio";
  };
  listener: {
    enabled: boolean;
    port: number;
    show_english: boolean;
  };
  remote: {
    enabled: boolean;
    mode: "quick" | "named";
    hostname: string;
  };
  performance: { profile: "auto" | "lightweight" | "balanced" | "high_performance" };
  audio_auto: { enabled: boolean; remembered: Record<string, RoutingProfile> };
}

export interface HardwareInfo {
  hardware: {
    os: string;
    os_version: string;
    machine: string;
    cpu: string;
    cpu_cores_physical: number | null;
    cpu_cores_logical: number | null;
    ram_total_mb: number;
    ram_available_mb: number;
    unified_memory: boolean;
    disk_free_mb: number;
    apple_chip: string | null;
    gpus: {
      vendor: string;
      name: string;
      memory_mb: number | null;
      driver: string | null;
      backend: string;
    }[];
    acceleration: string[];
    recommended_profile: string;
    recommendation_basis: string;
    warnings: string[];
  };
  asr_default: { provider: string; model: string };
}

// ---- Bible Library (api/library.py) ----
export interface BibleBook {
  code: string;
  en: string;
  ru: string;
  ru_short: string;
  chapters: number;
}
export interface BibleVerse {
  chapter: number;
  verse: number;
  text: string;
}
export interface BibleLookup {
  en_ref: string;
  syn_ref: string;
  renumbered: boolean;
  book: string;
  syn_chapter: number;
  verses: BibleVerse[];
}
export interface BibleSearchHit extends BibleVerse {
  book: string;
  ru: string;
}

// ---- Glossary (glossary/store.py) ----
export interface GlossaryAlternative {
  ru?: string; // English → Russian glossary: the Russian alternative
  en?: string; // Russian → English glossary (RE5): the English alternative
  when: string;
}
export interface GlossaryTerm {
  id: string;
  en: string;
  ru: string;
  category: string;
  notes: string;
  alternatives: GlossaryAlternative[];
}
export interface GlossaryVersion {
  version: number;
  created_ms: number;
  action: "seed" | "add" | "edit" | "delete" | "import" | "restore";
  summary: string;
  terms: number;
}

// ---- Model manager (models/manager.py, api/models.py) ----
export interface ModelJob {
  item_id: string;
  state: "starting" | "downloading" | "verifying" | "done" | "paused" | "error";
  done_bytes: number;
  total_bytes: number;
  bytes_per_s: number;
  error: string | null;
  verified_files: number;
}
export interface ModelItem {
  id: string;
  kind: "translation" | "asr" | "voice";
  name: string;
  rank: number;
  license: string;
  summary: string;
  size_bytes: number;
  memory_gb: number | null;
  provides: string[];
  provides_names: string[];
  caution: string | null;
  tested_here: boolean;
  state: "installed" | "partial" | "missing" | "built_in";
  on_disk_bytes: number;
  verified: { at: string; method: string; files_checked: number } | null;
  in_use: boolean;
  recommended: boolean;
  job: ModelJob | null;
  remaining_bytes: number;
}
export interface ModelListing {
  items: ModelItem[];
  cache_dir: string;
  free_bytes: number;
  confirm_above_bytes: number;
  readiness: {
    ready_offline: boolean;
    parts: { role: string; provides: string; item: string | null; name: string; ready: boolean }[];
  };
}

// ---- Setup wizard (api/setup.py) ----
export interface SetupStep {
  id: "audio" | "models" | "translation" | "voice" | "bible" | "phones" | "internet"; // bible: Russian → English (RE10)
  title: string;
  state: "ok" | "todo" | "optional";
  detail: string;
  required: boolean;
}
export interface SetupReport {
  steps: SetupStep[];
  ready: boolean;
  completed: boolean;
}

// Interpretation directions — mirrors backend/churchtranslate/languages/directions.py
export type DirectionId = "en-ru" | "ru-en";
export interface DirectionPart {
  id: string;
  label: string;
  built: boolean;
  note: string;
}
export interface DirectionInfo {
  id: DirectionId;
  source: "en" | "ru";
  target: "ru" | "en";
  title: string;
  summary: string;
  status: "ready" | "in_development";
  parts: DirectionPart[];
  built_parts: number;
  total_parts: number;
}

// Paid AI (optional, owner 2026-11-19) — mirrors churchtranslate/paid/bridge.py PaidBridge.status() and /api/paid
export interface PaidStatus {
  chosen: "local" | "openai_voice" | "cloud_chain";
  speaking: "local" | "openai_voice" | "cloud_chain"; // who the church hears now
  state: "off" | "connecting" | "live" | "offline" | "limit" | "stopped";
  error: string | null;
  note: string | null;
  reconnects: number;
  session_cost_usd: number;
  month: { month: string; usd: number; openai_minutes: number };
  limit_usd: number;
  waiting_s: number;
  paid_only: boolean; // "Free local AI as backup" off (owner 2026-11-20): nothing local runs
  gap_from_s: number | null; // paid AI only: connection lost since this session second (nothing translates)
}

export interface PaidInfo {
  keys: Record<"openai" | "anthropic", { saved: boolean; ends_with: string | null }>;
  status: PaidStatus;
}

/** In-app updates (owner 2026-11-20): mirrors churchtranslate/update Updater.status(). */
export interface UpdateAvailable {
  version: string;
  notes: string;
  notes_ru: string;
  published: string | null;
  needs_installer: boolean;
  installer: { mac?: string; windows?: string };
  expired: boolean;
}

export interface UpdateStatus {
  version: string;
  channel: string | null;
  edition_name: string | null;
  from_update: boolean;
  previous: string | null;
  can_go_back: boolean;
  rolled_back: string | null;
  available: UpdateAvailable | null;
  last_checked: number | null;
  auto_check: boolean;
  phase: "idle" | "checking" | "downloading" | "installing" | "ready" | "error";
  progress: number;
  error: string | null;
  busy: string | null;
  off: string | null;
}
