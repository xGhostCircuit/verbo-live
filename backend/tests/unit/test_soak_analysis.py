"""The soak report's checks must catch real problems (step 17). Synthetic inputs, no app run."""

from __future__ import annotations

from churchtranslate.soak import Phone, analyse


def seg(i, text=None):
    return {"segment_id": f"s{i}", "sequence": i, "start_s": i * 5.0, "end_s": i * 5.0 + 4,
            "verbatim_text": text or f"sentence number {i} of the sermon today"}  # fmt: skip


def tr(i, segs, status="translated", ms=800):
    return {"thought_id": f"t{i}", "sequence": i, "source_segment_ids": segs, "status": status,
            "latency_ms": {"total": ms}}  # fmt: skip


def phone(ids, order=None, snapshots=1):
    p = Phone(0, "ws://x", "http://x")
    p.sentences = {i: {"id": i} for i in ids}
    p.order = order or list(range(len(ids)))
    p.snapshots = snapshots
    return p


def mem_samples(growth_mb_per_h):
    return [{"t_s": t, "api_ms": 5, "app": {"rss_mb": 900 + growth_mb_per_h * t / 3600, "fds": 40, "threads": 30}}
            for t in range(0, 7200, 60)]  # fmt: skip


def run(segs, trs, phones, growth=0.0, events=()):
    return analyse({"segments": segs}, {"translations": trs}, {"speech": []}, mem_samples(growth), phones,
                   list(events), 120)  # fmt: skip


def test_a_clean_run_passes():
    segs = [seg(i) for i in range(6)]
    trs = [tr(0, ["s0", "s1"]), tr(1, ["s2"]), tr(2, ["s3", "s4", "s5"])]
    r = run(segs, trs, [phone(["t0", "t1", "t2"])])
    assert r["passed"], r["checks"]


def test_each_kind_of_problem_is_caught():
    segs = [seg(i) for i in range(6)]
    c = run(segs, [tr(0, ["s0"]), tr(1, ["s2"])], [phone(["t0", "t1"])])["checks"]
    assert not c["every English segment is in a translation"]  # s1, s3.. never translated
    c = run(segs, [tr(0, ["s0", "s1", "s2"]), tr(1, ["s2", "s3", "s4", "s5"])], [phone(["t0", "t1"])])["checks"]
    assert not c["no English segment translated twice"]
    full = [tr(0, ["s0", "s1", "s2", "s3", "s4", "s5"])]
    assert not run(segs, full, [phone([])])["checks"]["phones without a forced reset got every sentence"]
    assert run(segs, full, [phone([], snapshots=3)])["checks"]["phones without a forced reset got every sentence"]
    two = [tr(0, ["s0", "s1", "s2"]), tr(1, ["s3", "s4", "s5"])]
    assert not run(segs, two, [phone(["t0", "t1"], order=[1, 0])])["checks"]["phones got sentences in order"]
    assert not run(segs, full, [phone(["t0"])], growth=120)["checks"]["app memory growth < 50 MB/h after warm-up"]
    again = {**seg(1, "and the lord said unto moses go"), "segment_id": "s2", "sequence": 2}  # same audio, again
    rep = [seg(0), seg(1, "and the lord said unto moses go"), again]
    assert not run(rep, [tr(0, ["s0", "s1", "s2"])], [phone(["t0"])])["checks"]["no repeated English segments"]
    assert not run(segs, full, [phone(["t0"])], events=[{"t_s": 1, "event": "APP EXITED"}])["checks"]["app stayed up"]


def test_voice_lag_comes_from_every_spoken_sentence():
    """RE8: the live status only shows a lag while a sentence plays, so sampling every 10 s found none; each spoken
    sentence records how far behind the pastor it started."""
    from churchtranslate.soak import voice_lag  # noqa: PLC0415

    spoken = [{"status": "spoken", "lag_s": x} for x in (2.0, 3.0, 10.0)] + [{"status": "skipped", "lag_s": 99.0}]
    r = voice_lag([], spoken)
    assert (r["samples"], r["max"]) == (3, 10.0)
    assert voice_lag([{"session": {"voice_lag_s": 4.0}}])["samples"] == 1  # older app versions: status samples


def test_a_sentence_the_pastor_said_twice_is_not_a_duplicate():
    """en-sermon-K: the pastor read a C.S. Lewis line twice (in the batch reference too); the second copy is LATER."""
    segs = [
        seg(0),
        seg(1, "it is since christians have largely ceased"),
        seg(2, "it is since christians have largely ceased"),
    ]
    r = run(segs, [tr(0, ["s0", "s1", "s2"])], [phone(["t0"])])
    assert r["checks"]["no repeated English segments"], r["checks"]
