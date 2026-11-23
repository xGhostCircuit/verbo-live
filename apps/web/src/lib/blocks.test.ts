import { describe, expect, it } from "vitest";
import { groupByThought, sourceBlocks } from "./blocks";
import type { Segment, ThoughtTranslation } from "./types";

const seg = (id: string) => ({ segment_id: id, words: [], verbatim_text: id }) as unknown as Segment;
const th = (id: string, ids: string[]) =>
  ({ thought_id: id, source_segment_ids: ids }) as unknown as ThoughtTranslation;

describe("source transcript blocks", () => {
  it("splits the source exactly like the translation blocks, keeping every sentence in order", () => {
    const segs = ["a", "b", "c", "d", "e"].map(seg);
    const blocks = groupByThought(segs, [th("t1", ["a", "b"]), th("t2", ["c"])]);
    expect(blocks.map((b) => [b.thought, b.segments.map((s) => s.segment_id)])).toEqual([
      ["t1", ["a", "b"]],
      ["t2", ["c"]],
      [undefined, ["d", "e"]], // still waiting for their translation: one block at the end
    ]);
  });

  it("shows the source even before any translation", () => {
    expect(groupByThought([seg("a"), seg("b")], []).map((b) => b.segments.length)).toEqual([2]);
  });

  it("paid AI: every Russian block has its own English beside it, even inside one long local sentence", () => {
    // live 9SV 2026-11-19 (B): one 11 s local sentence covered two B sentences, the second had no English
    const long = { ...seg("L"), start_s: 11.8, end_s: 23.2 } as Segment;
    const next = { ...seg("N"), start_s: 23.9, end_s: 26.1 } as Segment;
    const paid = (id: string, ids: string[], en: string, sequence: number) =>
      ({
        thought_id: id,
        source_segment_ids: ids,
        en_text: en,
        sequence,
        release: { engine: "cloud-chain" },
      }) as unknown as ThoughtTranslation;
    const blocks = sourceBlocks(
      [long, next],
      [paid("q", ["L"], "The question we ought to ask.", 1), paid("k", [], "You know, we walk in.", 2)],
    );
    expect(blocks.map((b) => [b.thought, b.text ?? b.segments.map((s) => s.segment_id).join()])).toEqual([
      ["q", "The question we ought to ask."],
      ["k", "You know, we walk in."],
      [undefined, "N"], // not translated yet: this computer's transcript, at the end
    ]);
  });

  it("free AI keeps this computer's transcript blocks", () => {
    const segs = ["a", "b"].map(seg);
    expect(sourceBlocks(segs, [th("t1", ["a"])]).map((b) => b.thought)).toEqual(["t1", undefined]);
  });
});
