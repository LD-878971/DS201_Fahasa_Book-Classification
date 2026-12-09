import pandas as pd
import pytest

from bookcls import pipeline
from bookcls.context import Context

RANDOM = "preprocessing.manifest.split_strategy=random"   # the tiny fixtures have no images


def make_inputs(root):
    root.mkdir()
    n = 80
    pd.DataFrame({"sku": [f"S{i}" for i in range(n)], "label": ["8", "6"] * (n // 2),
                  "title": "Nha gia kim", "author": "A", "publisher": "B"}
                 ).to_csv(root / "final_labeled.csv", index=False)


def make_ocr(ctx, shards):
    man = pd.read_csv(ctx.artifact("manifest"), dtype={"sku": str})
    for s in shards:
        part = man[man.shard == s]
        pd.DataFrame({"sku": part.sku, "status": "ok"}).to_csv(ctx.out(f"ocr_shard{s}.csv"), index=False)
        pd.DataFrame({"sku": part.sku, "box_id": 0, "order": 0, "text": "NHA GIA KIM"}
                     ).to_csv(ctx.out(f"ocr_shard{s}_boxes.csv"), index=False)


def test_outputs_flow_between_sessions(tmp_path):
    make_inputs(tmp_path / "in")
    first = Context("local", [RANDOM], work_dir=tmp_path / "s1", input_roots=[tmp_path / "in"], splits_dir=None)
    assert pipeline.run(first, ["build_manifest"])
    make_ocr(first, [0])
    # next session: the previous work dir is just another input
    second = Context("local", [RANDOM], work_dir=tmp_path / "s2", input_roots=[tmp_path / "in", tmp_path / "s1"], splits_dir=None)
    assert not pipeline.run(second, ["build_manifest", "normalize"])   # shards 1, 2 missing
    make_ocr(second, [1, 2])
    assert pipeline.run(second, ["build_manifest", "normalize"])
    assert not (tmp_path / "s2" / "manifest.csv").exists()             # reused, not rebuilt
    assert len(pd.read_csv(tmp_path / "s2" / "ocr_text_norm.csv")) == 80


def test_provided_artifacts_skip_slow_stages(tmp_path):
    make_inputs(tmp_path / "in")
    ctx = Context("local", work_dir=tmp_path / "w", input_roots=[tmp_path / "in"], splits_dir=None)
    assert pipeline.run(ctx, ["match_ddc"])          # a sample exists: no web lookup
    assert not (tmp_path / "w" / "ddc_shard0.csv").exists()


def test_changed_config_is_not_silently_reused(tmp_path):
    make_inputs(tmp_path / "in")
    kw = dict(work_dir=tmp_path / "w", input_roots=[tmp_path / "in"], splits_dir=None)
    assert pipeline.run(Context("local", [RANDOM], **kw), ["build_manifest"])
    changed = Context("local", [RANDOM, "preprocessing.manifest.seed=7"], **kw)
    with pytest.raises(SystemExit):
        pipeline.run(changed, ["build_manifest"])
    assert pipeline.run(changed, ["build_manifest"], force=True)


def test_results_from_another_split_are_not_reused(tmp_path):
    make_inputs(tmp_path / "in")
    kw = dict(work_dir=tmp_path / "w", input_roots=[tmp_path / "in"], splits_dir=None)
    ctx = Context("local", [RANDOM], **kw)
    assert pipeline.run(ctx, ["build_manifest"])
    make_ocr(ctx, [0, 1, 2])
    assert pipeline.run(ctx, ["normalize"])
    man = pd.read_csv(tmp_path / "w" / "manifest.csv", dtype={"sku": str})
    man["split"] = man["split"].sample(frac=1, random_state=1).to_numpy()
    man.to_csv(tmp_path / "w" / "manifest.csv", index=False)
    with pytest.raises(SystemExit):
        pipeline.run(Context("local", [RANDOM], **kw), ["normalize"])

