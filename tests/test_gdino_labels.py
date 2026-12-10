from visionmodels.models import grounding_dino as gd


def test_match_label_exact_before_substring():
    prompts = ["table", "dining table", "table lamp"]
    assert gd.GroundingDinoModel._match_label("table", prompts) == 0
    assert gd.GroundingDinoModel._match_label(" Dining Table ", prompts) == 1


def test_match_label_substring_fallback_prefers_longest():
    prompts = ["cat", "black cat"]
    assert gd.GroundingDinoModel._match_label("a black cat sitting", prompts) == 1
    assert gd.GroundingDinoModel._match_label("zzz", prompts) == -1


def test_text_threshold_at_least_025():
    assert gd._text_threshold(0.01) >= 0.25
    assert gd._text_threshold(0.5) == 0.5
