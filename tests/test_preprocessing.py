import pandas as pd

from bookcls.context import Context
from bookcls.preprocessing import ddc_matching as dm
from bookcls.preprocessing import manifest as mf
from bookcls.preprocessing import text_cleaning as tc


def test_tone_placement_and_duplicate_boxes():
    assert tc.clean_box("ho\u00e0", "keep") == "h\u00f2a"
    assert tc.build_text(["ABC", "abc", "###"]) == "abc"


def test_dictionary_uses_same_tone_placement_as_ocr_text():
    fixer = tc.SyllableFixer(tc.build_freq(["HOÀ bình"] * 10 + ["hoa hồng"] * 50))
    text = tc.clean_box("hoà bình")
    assert fixer.fix_text(text) == text == "hòa bình"


def test_ddc_match_requires_author_when_known():
    rows = [["Nha gia kim", "Coelho, Paulo", "", "", "869.3"]]
    assert dm.choose("Nha gia kim", "Paulo Coelho", rows)[-1] == "869.3"
    assert dm.choose("Nha gia kim", "Somebody Else", rows) is None


def test_manifest_is_deterministic_and_unique(tmp_path):
    ctx = Context("local", work_dir=tmp_path, input_roots=[tmp_path], splits_dir=None)
    raw = pd.DataFrame({"sku": [str(i) for i in range(200)] + ["1", None],
                        "ddc": ["895.6", "617"] * 101})
    books = mf.clean_books(raw, ctx.taxonomy)
    cfg = ctx.config["preprocessing"]["manifest"]
    a, b = mf.make_manifest(books, cfg), mf.make_manifest(books, cfg)
    assert a.equals(b) and a.sku.is_unique and len(a) == 200
    assert set(a.label) == {6, 8}
