from churchtranslate.evaluate import compare

REF = "and at that banquet in erie county there was an older girl who stood up and shared her story with everyone"


def test_identical_text_has_no_issues():
    r = compare(REF, REF)
    assert r.matched_ratio == 1.0 and not r.passages and r.omitted_words == 0


def test_detects_omitted_passage():
    r = compare(REF, REF.replace("there was an older girl who ", ""))
    assert [p.kind for p in r.passages] == ["omitted"] and r.omitted_words == 6


def test_detects_duplicated_passage():
    dup = REF.replace("in erie county", "in erie county and at that banquet in erie county")
    r = compare(REF, dup)
    assert [p.kind for p in r.passages] == ["inserted"] and r.inserted_words == 7
