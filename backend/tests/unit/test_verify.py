from churchtranslate.translation.checks import check_translation
from churchtranslate.translation.verify import _parse, is_high_risk


def test_minor_problems_do_not_make_a_problem_verdict():
    r = _parse('{"verdict":"problem","problems":[{"type":"meaning_changed","severity":"minor","explain":"nuance"}]}')
    assert r.verdict == "ok" and r.problems and all(f.severity == "low" for f in r.as_flags())


def test_major_problem_becomes_high_flag():
    r = _parse('noise {"verdict":"problem","problems":[{"type":"omission","severity":"major","russian":"x",'
               '"explain":"rides in the clouds missing"}]} trailing')  # fmt: skip
    assert r.verdict == "problem"
    f = r.as_flags()[0]
    assert f.code == "verifier_omission" and f.severity == "high" and "clouds" in f.message


def test_unusable_reviewer_output_is_unknown_not_ok():
    for raw in ["", "looks fine to me", '{"verdict":"maybe"}', '{"verdict":"problem","problems":[]}',
                '{"verdict":"problem","problems":[{"type":"style"}]}', "<think>x</think>{bad json"]:  # fmt: skip
        assert _parse(raw).verdict == "unknown", raw


def test_balanced_mode_reviews_scripture_long_and_risky_sentences_only():
    assert is_high_risk("Let God arise, let His enemies be scattered.", [])
    assert is_high_risk("God did not abandon you.", [])
    assert is_high_risk(" ".join(["word"] * 25), [])
    assert not is_high_risk("We gathered for worship this morning.", [])
    assert is_high_risk("We gathered here.", check_translation("We gathered here.", "Мы не собрались."))
