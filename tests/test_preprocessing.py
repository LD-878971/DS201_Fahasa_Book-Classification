import pandas as pd
from PIL import Image

from bookcls import pipeline
from bookcls.context import Context
from bookcls.preprocessing import ddc_matching as dm
from bookcls.preprocessing import manifest as mf
from bookcls.preprocessing import text_cleaning as tc
from bookcls.preprocessing.crop import content_box
from bookcls.preprocessing.grouping import group_books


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
                        "label": ["8", "6"] * 101})
    books = mf.clean_books(raw, ctx.taxonomy)
    cfg = dict(ctx.config["preprocessing"]["manifest"], split_strategy="random")
    a, b = mf.make_manifest(books, cfg), mf.make_manifest(books, cfg)
    assert a.equals(b) and a.sku.is_unique and len(a) == 200
    assert set(a.label) == {5, 7}      # codes 6, 8 -> ids 5, 7


def test_related_books_share_a_group():
    books = pd.DataFrame({
        "sku": ["8935000000001", "8935000000001-khongqua", "A1", "A2", "A3", "A4", "A5", "A6"],
        "title": ["Mot", "Hai", "Doraemon - T\u1eadp 1", "Doraemon - T\u1eadp 2 (T\u00e1i B\u1ea3n)",
                  "Ba", "B\u1ed1n", "V\u1edf B\u00e0i T\u1eadp N\u00e2ng Cao To\u00e1n 1",
                  "V\u1edf B\u00e0i T\u1eadp To\u00e1n N\u00e2ng Cao 2"]})
    g = group_books(books, {"A3": "same", "A4": "same"}).tolist()
    assert g[0] == g[1] and g[2] == g[3] and g[4] == g[5] and g[6] == g[7]
    assert len(set(g)) == 4


def test_grouped_split_never_separates_a_group(tmp_path):
    ctx = Context("local", work_dir=tmp_path, input_roots=[tmp_path], splits_dir=None)
    cfg = ctx.config["preprocessing"]["manifest"]
    names = ["".join(chr(97 + (i // 26 ** k) % 26) for k in range(3)) for i in range(150)]
    books = pd.DataFrame({"sku": [f"S{i:03d}" for i in range(300)], "label": [i // 2 % 2 for i in range(300)],
                          "title": [f"{names[i // 2]} - T\u1eadp {i % 2 + 1}" for i in range(300)]})
    previous = pd.DataFrame({"sku": ["S000"], "shard": [1]})
    out = mf.make_manifest(books, cfg, {}, previous)
    assert out.groupby("group").split.nunique().max() == 1
    sizes = out.split.value_counts()
    assert out.group.nunique() == 150
    assert abs(sizes["train"] - 240) <= 4 and abs(sizes["val"] - 30) <= 4 and abs(sizes["test"] - 30) <= 4
    assert out.set_index("sku").shard["S000"] == 1
    assert out.equals(mf.make_manifest(books, cfg, {}, previous))



def test_white_margins_are_cut_but_inner_white_stays():
    image = Image.new("RGB", (100, 100), "white")
    image.paste((200, 30, 30), (20, 5, 80, 95))
    image.paste((255, 255, 255), (40, 40, 60, 60))      # white area inside the cover
    assert content_box(image) == (20, 5, 80, 95)
    assert content_box(Image.new("RGB", (60, 40), "white")) == (0, 0, 60, 40)      # blank: kept whole


def test_crop_stage_writes_one_box_per_cover(tmp_path):
    (tmp_path / "in").mkdir()
    image = Image.new("RGB", (100, 100), "white")
    image.paste((0, 0, 0), (25, 0, 75, 100))
    image.save(tmp_path / "in" / "A1.png")
    pd.DataFrame({"sku": ["A1"], "label": [0], "split": ["train"], "shard": [0]}
                 ).to_csv(tmp_path / "in" / "manifest.csv", index=False)
    ctx = Context("local", work_dir=tmp_path / "w", input_roots=[tmp_path / "in"], splits_dir=None)
    assert pipeline.run(ctx, ["crop"])
    boxes = pd.read_csv(tmp_path / "w" / "image_boxes.csv")
    assert boxes.values.tolist() == [["A1", 100, 100, 25, 0, 75, 100]]
