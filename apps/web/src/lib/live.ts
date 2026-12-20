// Live operator state built from the backend event stream. The reducer is pure
// (unit-tested); useLive() owns the WebSocket and reconnects with backoff.

import { createContext, useContext, useEffect, useReducer, useRef } from "react";
import { wsUrl } from "./api";
import type {
  AsrStats,
  AudioDevice,
  AudioLevels,
  AudioStatus,
  InternetStatus,
  PaidStatus,
  PipelineError,
  RoutingProfile,
  SessionInfo,
  Segment,
  SpeechSegment,
  ListenerStatus,
  SpeechStatusInfo,
  ThoughtTranslation,
  TranslationStatusInfo,
  Word,
} from "./types";

export interface Notice {
  id: string;
  kind: "info" | "warn" | "error";
  title: string;
  body?: string;
  device?: AudioDevice;
  /** "Use channel N": the routing to apply if the operator agrees (the app never switches during a service). */
  routing?: RoutingProfile;
  at: number;
}

export interface LiveState {
  connected: boolean;
  audio: AudioStatus | null;
  internet: InternetStatus | null;
  levels: AudioLevels | null;
  session: SessionInfo | null;
  asrStats: AsrStats | null;
  asrLoading: string | null;
  segments: Segment[];
  translations: ThoughtTranslation[];
  translation: TranslationStatusInfo | null;
  translationLoading: string | null;
  speech: SpeechStatusInfo | null;
  listener: ListenerStatus | null;
  paid: PaidStatus | null; // paid option A (owner 2026-11-19): who the church hears, cost
  spoken: Record<string, SpeechSegment>; // by thought_id: what the voice said and when
  pending: Word[]; // committed words not yet in a finalized segment
  provisional: Word[]; // may still change
  errors: PipelineError[];
  notices: Notice[];
  deviceEpoch: number; // bumps when the device list changes
  autoEpoch: number; // bumps when the automatic input changed the device or channels (settings changed)
  stalled: { device: string } | null; // live session: no sound arriving from the input (2026-12-06)
  song: boolean; // song hint, suggest only: the sound classifier hears singing/music (nothing is muted)
}

export const initialLive: LiveState = {
  connected: false,
  audio: null,
  internet: null,
  levels: null,
  session: null,
  asrStats: null,
  asrLoading: null,
  segments: [],
  translations: [],
  translation: null,
  translationLoading: null,
  speech: null,
  listener: null,
  paid: null,
  spoken: {},
  pending: [],
  provisional: [],
  errors: [],
  notices: [],
  deviceEpoch: 0,
  autoEpoch: 0,
  stalled: null,
  song: false,
};

export type LiveEvent =
  { type: "_connected"; data: boolean } | { type: "_dismiss"; data: string } | { type: string; data: any }; // eslint-disable-line @typescript-eslint/no-explicit-any

const MAX_SEGMENTS = 400;

function notice(state: LiveState, n: Omit<Notice, "id" | "at">): Notice[] {
  return [{ ...n, id: Math.random().toString(36).slice(2), at: Date.now() }, ...state.notices].slice(0, 8);
}

export function liveReducer(state: LiveState, ev: LiveEvent): LiveState {
  const d = ev.data;
  switch (ev.type) {
    case "_connected":
      return { ...state, connected: d };
    case "_dismiss":
      return { ...state, notices: state.notices.filter((n) => n.id !== d) };
    case "hello":
    case "status":
      return {
        ...state,
        audio: d.audio,
        internet: d.internet ?? state.internet,
        session: d.session,
        asrStats: d.asr?.stats ?? null,
        translation: d.translation ?? state.translation,
        speech: d.speech ?? state.speech,
        listener: d.listener ?? state.listener,
        paid: d.paid ?? state.paid,
        levels: d.audio?.state === "running" ? state.levels : null,
      };
    case "internet": {
      const prev = state.internet?.state;
      const next = d as InternetStatus;
      const wentOffline = prev === "online" && next.state === "offline";
      const cameBack = prev === "offline" && next.state === "online";
      return {
        ...state,
        internet: next,
        notices:
          wentOffline || cameBack
            ? notice(state, {
                kind: wentOffline ? "warn" : "info",
                title: wentOffline ? "Internet connection lost" : "Internet connection restored",
                body: wentOffline
                  ? "Transcription keeps working on this computer. Remote (Cloudflare) listeners and downloads need the internet."
                  : undefined,
              })
            : state.notices,
      };
    }
    case "audio.levels":
      return { ...state, levels: d };
    case "audio.started":
    case "audio.listening":
      return { ...state, audio: d };
    case "audio.stopped":
    case "audio.ended":
      return { ...state, levels: null, audio: state.audio ? { ...state.audio, state: "idle" } : null };
    case "audio.device_lost":
      return {
        ...state,
        audio: d,
        levels: null,
        notices: notice(state, {
          kind: "error",
          title: "Audio input lost",
          body: `${d.device?.name ?? "The input"} stopped sending audio. Waiting for it to reconnect — no other input will be used unless a backup microphone is chosen.`,
        }),
      };
    case "audio.reconnected":
    case "audio.failover":
      return {
        ...state,
        audio: d,
        notices: notice(state, {
          kind: ev.type === "audio.failover" ? "warn" : "info",
          title: ev.type === "audio.failover" ? "Backup microphone in use" : "Audio input reconnected",
          body: d.device?.name,
        }),
      };
    case "audio.stalled":
      return {
        ...state,
        stalled: { device: d.device },
        notices: notice(state, {
          kind: "error",
          title: "No sound is arriving",
          body: `Nothing has come from ${d.device} for ${Math.round(d.since_s)} s. The pastor is not being heard or translated. Check the mixer's USB cable and power.`,
        }),
      };
    case "audio.resumed":
      return {
        ...state,
        stalled: null,
        notices: notice(state, {
          kind: d.lost_s >= 1 ? "warn" : "info",
          title: "Sound is back",
          body:
            d.lost_s >= 1
              ? `${Math.round(d.lost_s)} s of sound never arrived; that part was not translated (kept in Problems).`
              : `After ${Math.round(d.stalled_s)} s; nothing was lost.`,
        }),
      };
    case "music.state":
      return { ...state, song: !!d.song };
    case "audio.channel_hint":
      return {
        ...state,
        notices: notice(state, {
          kind: "warn",
          title: `Use channel ${d.channel + 1}?`,
          body: d.message,
          routing: d.routing ?? undefined,
        }),
      };
    case "audio.auto":
      return {
        ...state,
        deviceEpoch: state.deviceEpoch + 1,
        autoEpoch: state.autoEpoch + 1,
        notices: notice(state, { kind: "info", title: "Automatic input", body: d.message }),
      };
    case "audio.device_added":
      return {
        ...state,
        deviceEpoch: state.deviceEpoch + 1,
        notices: notice(state, {
          kind: "info",
          title: "New audio device detected",
          body: d.device.name,
          device: d.device,
        }),
      };
    case "audio.device_removed":
    case "audio.device_changed":
      return {
        ...state,
        deviceEpoch: state.deviceEpoch + 1,
        notices: notice(state, {
          kind: ev.type === "audio.device_removed" ? "warn" : "info",
          title: ev.type === "audio.device_removed" ? "Audio device disconnected" : "Audio device changed",
          body: d.device.name,
        }),
      };
    case "asr.loading":
      return { ...state, asrLoading: `${d.model}` };
    case "asr.ready":
      return { ...state, asrLoading: null };
    case "session.started":
      return {
        ...state,
        session: d,
        segments: [],
        translations: [],
        spoken: {},
        pending: [],
        provisional: [],
        errors: [],
      };
    case "listener.state":
      return { ...state, listener: d };
    case "paid.state":
      return { ...state, paid: d };
    case "speech.state":
      return { ...state, speech: d };
    case "speech.segment": {
      const s = d as SpeechSegment;
      const current =
        s.status === "playing"
          ? s
          : state.speech?.current?.thought_id === s.thought_id
            ? null
            : (state.speech?.current ?? null);
      return {
        ...state,
        spoken: { ...state.spoken, [s.thought_id]: s },
        speech: state.speech ? { ...state.speech, current } : state.speech,
      };
    }
    case "translation.loading":
      return { ...state, translationLoading: d.model };
    case "translation.ready":
      return { ...state, translationLoading: null };
    case "translation.segment": {
      const t = d as ThoughtTranslation;
      const i = state.translations.findIndex((x) => x.thought_id === t.thought_id);
      if (i < 0 && state.speech?.muted) return state; // Mute all: new lines stay off this screen (saved; Sessions page)
      const translations =
        i >= 0
          ? state.translations.map((x, j) => (j === i ? t : x)) // pending -> translated/failed, in place
          : [...state.translations, t].sort((a, b) => a.sequence - b.sequence).slice(-MAX_SEGMENTS);
      return { ...state, translations };
    }
    case "session.stopped":
      return { ...state, session: null, provisional: [], pending: [], stalled: null, song: false };
    case "transcript.delta":
      // Mute all (owner 2026-12-06): while muted nothing new shows here; the app still hears, translates and saves it
      if (state.speech?.muted) return { ...state, pending: [], provisional: [] };
      return { ...state, pending: [...state.pending, ...d.committed], provisional: d.provisional };
    case "transcript.segment": {
      const seg = d as Segment;
      if (state.speech?.muted) return state;
      if (state.segments.some((s) => s.segment_id === seg.segment_id)) return state; // idempotent
      return {
        ...state,
        segments: [...state.segments, seg].slice(-MAX_SEGMENTS),
        pending: state.pending.slice(seg.words.length),
      };
    }
    case "error":
      return {
        ...state,
        errors: [d, ...state.errors].slice(0, 50),
        notices: notice(state, {
          kind: "error",
          title: `Problem in ${d.stage.replace("_", " ")}`,
          body: d.message,
        }),
      };
    default:
      return state;
  }
}

export interface InputWarning {
  name: string;
  seconds: number | null;
  backup: "in_use" | "starting" | "missing" | "none";
  backupName: string | null;
}

/** "MIXER DISCONNECTED": the chosen input is lost, or no sound arrives during a live session. null = all is well. */
export function inputWarning(s: LiveState): InputWarning | null {
  const a = s.audio;
  const lost = a?.state === "device_lost" || !!a?.on_backup;
  const stalled = !!s.session && (!!s.stalled || a?.stalled_for_s != null);
  if (!lost && !stalled) return null;
  const seconds = (lost ? a?.lost_for_s : a?.stalled_for_s) ?? null;
  return {
    name: a?.main_device_name ?? a?.device?.name ?? s.stalled?.device ?? "The input",
    seconds,
    backup: a?.on_backup
      ? "in_use"
      : !lost || !a?.backup_chosen || !s.session
        ? "none"
        : (seconds ?? 0) < 6
          ? "starting"
          : "missing",
    backupName: a?.on_backup ? (a.device?.name ?? null) : null,
  };
}

export function useLiveConnection(): [LiveState, (e: LiveEvent) => void] {
  const [state, dispatch] = useReducer(liveReducer, initialLive);
  const retry = useRef(0);
  useEffect(() => {
    let ws: WebSocket | null = null;
    let timer: number | undefined;
    let closed = false;
    const connect = () => {
      ws = new WebSocket(wsUrl());
      ws.onopen = () => {
        retry.current = 0;
        dispatch({ type: "_connected", data: true });
      };
      ws.onmessage = (m) => dispatch(JSON.parse(m.data));
      ws.onclose = () => {
        dispatch({ type: "_connected", data: false });
        if (closed) return;
        const delay = Math.min(5000, 300 * 2 ** retry.current++);
        timer = window.setTimeout(connect, delay);
      };
    };
    connect();
    return () => {
      closed = true;
      window.clearTimeout(timer);
      ws?.close();
    };
  }, []);
  return [state, dispatch];
}

export const LiveContext = createContext<[LiveState, (e: LiveEvent) => void]>([initialLive, () => {}]);
export const useLive = () => useContext(LiveContext);

export function dbToPct(db: number, floor = -60): number {
  if (!Number.isFinite(db) || db <= floor) return 0;
  return Math.min(100, ((db - floor) / -floor) * 100);
}

export function fmtDuration(s: number): string {
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = Math.floor(s % 60);
  return h
    ? `${h}:${String(m).padStart(2, "0")}:${String(sec).padStart(2, "0")}`
    : `${m}:${String(sec).padStart(2, "0")}`;
}
