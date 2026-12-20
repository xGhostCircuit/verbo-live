import { describe, expect, it } from "vitest";
import { dbToPct, fmtDuration, initialLive, inputWarning, liveReducer } from "./live";

const w = (text: string) => ({ text, start_s: 0, end_s: 0, probability: 0.9, low_confidence: false });

describe("liveReducer transcript handling", () => {
  it("moves committed words into finalized segments without loss or duplication", () => {
    let s = liveReducer(initialLive, {
      type: "transcript.delta",
      data: { committed: [w("Grace"), w("is")], provisional: [w("no")] },
    });
    s = liveReducer(s, {
      type: "transcript.delta",
      data: { committed: [w("not"), w("earned."), w("It")], provisional: [] },
    });
    expect(s.pending.map((x) => x.text)).toEqual(["Grace", "is", "not", "earned.", "It"]);
    const seg = { segment_id: "a", sequence: 0, words: [w("Grace"), w("is"), w("not"), w("earned.")] };
    s = liveReducer(s, { type: "transcript.segment", data: seg });
    expect(s.pending.map((x) => x.text)).toEqual(["It"]);
    // same segment delivered twice (e.g. after reconnect) is ignored
    s = liveReducer(s, { type: "transcript.segment", data: seg });
    expect(s.segments).toHaveLength(1);
    expect(s.pending).toHaveLength(1);
  });

  it("Mute all keeps new lines off the screen until unmute; a line already shown still completes", () => {
    const tr = (id: string, seq: number, status: string) => ({
      thought_id: id,
      sequence: seq,
      status,
      ru_text: "x",
    });
    let s = liveReducer(initialLive, { type: "translation.segment", data: tr("a", 0, "pending") });
    s = liveReducer(s, { type: "speech.state", data: { muted: true } });
    s = liveReducer(s, {
      type: "transcript.delta",
      data: { committed: [w("Holy.")], provisional: [w("You")] },
    });
    s = liveReducer(s, {
      type: "transcript.segment",
      data: { segment_id: "m", sequence: 1, words: [w("Holy.")] },
    });
    s = liveReducer(s, { type: "translation.segment", data: tr("b", 1, "translated") }); // said while muted
    s = liveReducer(s, { type: "translation.segment", data: tr("a", 0, "translated") }); // shown before: completes
    expect(s.segments).toHaveLength(0);
    expect(s.pending).toHaveLength(0);
    expect(s.provisional).toHaveLength(0);
    expect(s.translations.map((t) => [t.thought_id, t.status])).toEqual([["a", "translated"]]);
    s = liveReducer(s, { type: "speech.state", data: { muted: false } });
    s = liveReducer(s, { type: "translation.segment", data: tr("c", 2, "translated") });
    s = liveReducer(s, {
      type: "transcript.segment",
      data: { segment_id: "n", sequence: 2, words: [w("Amen.")] },
    });
    expect(s.translations.map((t) => t.thought_id)).toEqual(["a", "c"]);
    expect(s.segments).toHaveLength(1);
  });

  it("raises a visible notice for a lost device", () => {
    const s = liveReducer(initialLive, {
      type: "audio.device_lost",
      data: { state: "device_lost", device: { name: "X32" } },
    });
    expect(s.notices[0]?.kind).toBe("error");
    expect(s.notices[0]?.body).toContain("X32");
  });
});

describe("MIXER DISCONNECTED banner", () => {
  const audio = (x: object) => ({ state: "running", device: { name: "USB Audio CODEC" }, ...x });
  const session = { session_id: "s", name: "Sunday" };
  const status = (a: object, live = true) =>
    liveReducer(initialLive, { type: "status", data: { audio: audio(a), session: live ? session : null } });

  it("shows nothing while all is well", () => {
    expect(inputWarning(initialLive)).toBeNull();
    expect(inputWarning(status({ on_backup: false, lost_for_s: null, stalled_for_s: null }))).toBeNull();
  });
  it("names the lost mixer and the backup in use, and goes away when the mixer is back", () => {
    const lost = { state: "device_lost", main_device_name: "USB Audio CODEC", lost_for_s: 2 };
    expect(inputWarning(status(lost))).toMatchObject({ name: "USB Audio CODEC", seconds: 2, backup: "none" });
    expect(inputWarning(status({ ...lost, backup_chosen: true }))?.backup).toBe("starting");
    expect(inputWarning(status({ ...lost, backup_chosen: true, lost_for_s: 9 }))?.backup).toBe("missing");
    let s = status({
      device: { name: "MacBook Microphone" },
      main_device_name: "USB Audio CODEC",
      on_backup: true,
      lost_for_s: 40,
    });
    expect(inputWarning(s)).toEqual({
      name: "USB Audio CODEC",
      seconds: 40,
      backup: "in_use",
      backupName: "MacBook Microphone",
    });
    s = liveReducer(s, { type: "audio.reconnected", data: audio({ on_backup: false, lost_for_s: null }) });
    expect(inputWarning(s)).toBeNull();
  });
  it("shows for a live session without sound, also after the page was reloaded, until sound is back", () => {
    let s = status({});
    s = liveReducer(s, { type: "audio.stalled", data: { device: "USB Audio CODEC", since_s: 2 } });
    expect(inputWarning(s)?.name).toBe("USB Audio CODEC");
    s = liveReducer(s, { type: "audio.resumed", data: { stalled_s: 5, lost_s: 5 } });
    expect(inputWarning(s)).toBeNull();
    expect(inputWarning(status({ stalled_for_s: 4 }))?.seconds).toBe(4);
  });
});

describe("helpers", () => {
  it("maps dBFS to meter percent", () => {
    expect(dbToPct(-120)).toBe(0);
    expect(dbToPct(-30)).toBe(50);
    expect(dbToPct(3)).toBe(100);
  });
  it("formats durations", () => {
    expect(fmtDuration(65)).toBe("1:05");
    expect(fmtDuration(3725)).toBe("1:02:05");
  });
});

describe("translations", () => {
  const t = (seq: number, status: string, ru: string | null) => ({
    thought_id: `t${seq}`,
    session_id: "s",
    sequence: seq,
    source_segment_ids: [],
    start_s: 0,
    end_s: 0,
    en_text: "x",
    ru_text: ru,
    status,
    model: null,
    attempts: 0,
    flags: [],
    error: null,
    latency_ms: {},
  });
  it("updates a pending translation in place and keeps spoken order", () => {
    let s = liveReducer(initialLive, { type: "translation.segment", data: t(1, "pending", null) });
    s = liveReducer(s, { type: "translation.segment", data: t(0, "pending", null) });
    s = liveReducer(s, { type: "translation.segment", data: t(1, "translated", "Бог благ.") });
    expect(s.translations.map((x) => x.sequence)).toEqual([0, 1]);
    expect(s.translations[1]?.ru_text).toBe("Бог благ.");
    expect(s.translations).toHaveLength(2);
  });
});
