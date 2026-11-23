import type { Segment, ThoughtTranslation } from "./types";

/** One block of the source transcript: the sentences one translation block covers (owner 2026-11-14: the source
 * column is split exactly like the translation column). `thought` is undefined while those sentences wait for
 * their translation. The words themselves are never changed or merged. */
export interface SourceBlock {
  key: string;
  thought?: string;
  segments: Segment[];
  /** Paid AI (A or B): the speaker's words exactly as that sentence translated them (owner 2026-11-19: side by
   * side, highlighted on both sides; the local transcript splits sentences differently). */
  text?: string;
}

const PAID_ENGINES = new Set(["openai-voice", "cloud-chain"]);

function paidText(t: ThoughtTranslation): string | undefined {
  const engine = t.release?.engine;
  return engine && PAID_ENGINES.has(engine) && t.en_text.trim() ? t.en_text.trim() : undefined;
}

/** The source column, one block per translation block. With paid AI each block is that sentence's own source
 * text; this computer's transcript then only shows what is not translated yet. Without paid AI: groupByThought. */
export function sourceBlocks(segments: Segment[], translations: ThoughtTranslation[]): SourceBlock[] {
  if (!translations.some((t) => paidText(t) !== undefined)) return groupByThought(segments, translations);
  const byId = new Map(segments.map((s) => [s.segment_id, s]));
  const taken = new Set<string>();
  let covered = -Infinity; // source time up to which paid sentences cover the speaker
  const blocks: SourceBlock[] = [];
  for (const t of [...translations].sort((a, b) => a.sequence - b.sequence)) {
    const segs = t.source_segment_ids.map((id) => byId.get(id)).filter((s): s is Segment => s !== undefined);
    for (const s of segs) taken.add(s.segment_id);
    const text = paidText(t);
    if (text !== undefined) {
      for (const s of segs) covered = Math.max(covered, s.end_s);
      blocks.push({ key: t.thought_id, thought: t.thought_id, segments: [], text });
    } else if (segs.length > 0) {
      blocks.push({ key: t.thought_id, thought: t.thought_id, segments: segs });
    }
  }
  const rest = segments.filter((s) => !taken.has(s.segment_id) && s.end_s > covered);
  const first = rest[0];
  if (first) blocks.push({ key: first.segment_id, segments: rest });
  return blocks;
}

export function groupByThought(segments: Segment[], translations: ThoughtTranslation[]): SourceBlock[] {
  const thoughtOf = new Map<string, string>();
  for (const t of translations) for (const id of t.source_segment_ids) thoughtOf.set(id, t.thought_id);
  const blocks: SourceBlock[] = [];
  for (const s of segments) {
    const thought = thoughtOf.get(s.segment_id);
    const last = blocks.at(-1);
    if (last && last.thought === thought) last.segments.push(s);
    else blocks.push({ key: s.segment_id, thought, segments: [s] });
  }
  return blocks;
}
