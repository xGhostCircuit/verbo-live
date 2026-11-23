"""Transcript stabilization for rolling-window Whisper (LocalAgreement-2).

Whisper is not a streaming model: we re-transcribe a growing audio window.
A word is committed only when two consecutive passes agree on it (longest
common prefix of the uncommitted hypotheses). Committed words are append-only
and are never re-emitted, which prevents duplicates from overlapping windows.

Reference: Macháček, Dabre, Bojar (2023), "Turning Whisper into Real-Time
Transcription System" (whisper_streaming, LocalAgreement-n policy).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import Match, SequenceMatcher

from churchtranslate.asr.base import RecognizedWord

_NORM = re.compile(r"[^\w']+", re.UNICODE)


def norm(text: str) -> str:
    """Comparison key. Symbol-only tokens ("%", "&", "—") keep their symbol:
    stripping them to "" made agreement impossible (verified stall on "90 %")."""
    key = _NORM.sub("", text.lower())
    return key or text.strip()


@dataclass
class TimedWord:
    text: str
    start: float  # absolute session seconds
    end: float
    probability: float | None


@dataclass
class HypothesisStabilizer:
    align_tail_words: int = 200  # must cover every committed word still inside the window
    anchor_time_tolerance_s: float = 0.6
    new_speech_gap_s: float = 1.5  # a misrecognized re-hearing never ends this much after the committed word
    # Whisper sometimes revises the last committed words one pass later («он был бы сотворен, с которой» →
    # «он был сотворен, она…»). With this > 0, a long re-heard run ending within this many words of the
    # committed end still anchors. 0 = off; the live recognizer uses 4 for both languages (English since 2026-11-13).
    revised_tail_words: int = 0
    revised_anchor_min_words: int = 3
    revised_anchors: int = 0  # surfaced in stats
    unanchored_passes: int = 0  # passes with no exact text anchor (surfaced in stats)
    committed: list[TimedWord] = field(default_factory=list)
    _previous: list[TimedWord] = field(default_factory=list)

    @property
    def last_committed_end(self) -> float:
        return self.committed[-1].end if self.committed else 0.0

    def _strip_already_committed(self, words: list[TimedWord], offset_s: float) -> list[TimedWord]:
        """Remove words the window re-hears that are already committed.

        Text alignment only: Whisper word timestamps near window and prompt
        boundaries are unreliable (verified: a first word reported at
        0.00-0.72 s that was really spoken at ~1.0 s).
        """
        if not words or not self.committed:
            return words
        tail = [w for w in self.committed[-self.align_tail_words :] if w.end > offset_s - 1.0]
        if not tail:
            return words  # window starts after everything committed
        a, b = [norm(w.text) for w in tail], [norm(w.text) for w in words]
        blocks = [m for m in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks() if m.size]

        # Anchor: a match that (1) reaches the last committed word (or the
        # second-to-last with ≥2 words matched), and (2) is preceded in the
        # hypothesis only by words that are themselves re-hearings of committed
        # words (≤1 unmatched, for a misrecognition). Re-heard speech comes
        # first in the window; without (2) a single common word in NEW speech
        # ("her", "of", "in") made us drop every new word before it (verified
        # on a real sermon).
        def explained(m: Match) -> bool:
            matched_before = sum(x.size for x in blocks if x.b + x.size <= m.b)
            if m.b - matched_before == 0:
                return True
            # One unmatched word is allowed for a misrecognition ("we believe [in] God" re-heard as "[that]") — but
            # NEW speech can look the same: «we believe in God. We believe that God created…» lost "We believe that
            # God" (full-sermon soak, 2026-11-13). A re-hearing ends where the committed word ended; new speech
            # comes later, so the allowance needs the matched word to end within NEW_SPEECH_GAP_S of it.
            late = words[m.b + m.size - 1].end - tail[m.a + m.size - 1].end
            return m.b - matched_before == 1 and late <= self.new_speech_gap_s

        def same_moment(m: Match) -> bool:
            # The matched hypothesis word ends where the committed word ended.
            # Rough (Whisper jitter), but false anchors in new speech sit 1.5 s+
            # later, while re-hearings with extra/variant words ("I could I could
            # approach") line up in time (verified duplicates on a real sermon).
            return abs(words[m.b + m.size - 1].end - tail[m.a + m.size - 1].end) <= self.anchor_time_tolerance_s

        anchors = [
            m
            for m in blocks
            if (m.a + m.size == len(a) or (m.a + m.size == len(a) - 1 and m.size >= 2))
            and (explained(m) or same_moment(m))
        ]
        if anchors:
            m = anchors[-1]
            return words[m.b + m.size :]
        if self.revised_tail_words:
            revised = [
                m
                for m in blocks
                if m.a + m.size >= len(a) - self.revised_tail_words
                and sum(x.size for x in blocks if x.b <= m.b) >= self.revised_anchor_min_words  # re-heard run
                and explained(m)
            ]
            if revised:
                # Only hypothesis words up to the re-heard run are dropped (they are committed already);
                # every word after it is kept, so a revision can never lose new speech. The committed
                # words Whisper took back stay in the record (append-only, rule 1).
                self.revised_anchors += 1
                m = revised[-1]
                return words[m.b + m.size :]
        # No exact anchor. Timestamps are not trusted here (they caused omissions).
        # Strip only a fuzzy re-hearing of the committed suffix (spelling variants
        # like "Melchizedek"/"Melkizedek"); otherwise keep every word. Erring
        # toward keeping means a rare visible duplicate instead of silent loss.
        self.unanchored_passes += 1
        for n in range(min(3, len(a), len(b)), 0, -1):
            if SequenceMatcher(None, " ".join(a[-n:]), " ".join(b[:n])).ratio() >= 0.8:
                return words[n:]
        return words

    def insert(self, words: list[RecognizedWord], offset_s: float) -> list[TimedWord]:
        """Feed one pass over the window starting at offset_s. Returns newly committed words."""
        hyp = self._strip_already_committed(
            [TimedWord(w.text, w.start + offset_s, w.end + offset_s, w.probability) for w in words], offset_s
        )
        newly: list[TimedWord] = []
        for prev, cur in zip(self._previous, hyp, strict=False):
            if norm(prev.text) != norm(cur.text):
                break
            newly.append(cur)
        self.committed.extend(newly)
        self._previous = hyp[len(newly) :]
        return newly

    @property
    def provisional(self) -> list[TimedWord]:
        return list(self._previous)

    def flush(self) -> list[TimedWord]:
        """Commit the remaining hypothesis (end of stream). These words were heard
        by only one pass; they are still real recognized speech, never invented."""
        newly = self._previous
        self.committed.extend(newly)
        self._previous = []
        return newly

    def commit_before(self, t: float) -> list[TimedWord]:
        """Force-commit provisional words ending before t (window overflow safety)."""
        newly = [w for w in self._previous if w.end <= t]
        self.committed.extend(newly)
        self._previous = self._previous[len(newly) :]
        return newly
