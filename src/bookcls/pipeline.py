"""Stage registry and runner: skip finished stages, resume unfinished ones."""
import hashlib
import importlib
import json
import platform
import subprocess
import sys
import time
from dataclasses import dataclass

from .context import REPO


@dataclass
class Stage:
    name: str
    group: str
    target: str            # "module:function"; the function returns True when complete
    config: str            # dotted path of the config section it depends on
    outputs: tuple         # templates, formatted with the config section
    resumable: bool = False
    unless: tuple = ()      # artifacts that make this stage unnecessary when already available
    uses_split: bool = False  # results are invalid under another train/val/test split


STAGES = [
    Stage("scrape_listing", "collection", "collection.listing:run", "collection.listing", ("urls.csv",), True,
          ("full_data",)),
    Stage("scrape_details", "collection", "collection.details:run", "collection.details",
          ("details_shard{shard_id}.csv",), True, ("full_data",)),
    Stage("merge_details", "collection", "collection.details:merge", "collection.details",
          ("fahasa_full_data.csv",)),
    Stage("download_images", "collection", "collection.images:run", "collection.images",
          ("images_shard{shard_id}.zip",), True),
    Stage("match_ddc", "preprocessing", "preprocessing.ddc_lookup:run", "preprocessing.ddc",
          ("ddc_shard{shard_id}.csv",), True, ("matched_ddc", "sample", "labeled")),
    Stage("merge_ddc", "preprocessing", "preprocessing.ddc_lookup:merge", "preprocessing.ddc",
          ("fahasa_matched_ddc.csv",), unless=("labeled",)),
    Stage("build_manifest", "preprocessing", "preprocessing.manifest:run", "preprocessing.manifest",
          ("manifest.csv", "fahasa_sample.csv")),
    Stage("crop", "preprocessing", "preprocessing.crop:run", "preprocessing.crop", ("image_boxes.csv",)),
    Stage("ocr", "preprocessing", "preprocessing.ocr:run", "preprocessing.ocr",
          ("ocr_shard{shard_id}.csv", "ocr_shard{shard_id}_boxes.csv"), True),
    Stage("normalize", "preprocessing", "preprocessing.normalize:run", "preprocessing.normalize",
          ("ocr_text_norm.csv",), uses_split=True),
    Stage("train", "training", "training.train:run", "training", ("runs/{run_name}/best.pt",), True,
          uses_split=True),
    Stage("evaluate", "training", "training.evaluate:run", "training",
          ("runs/{run_name}/logits_val.npz", "runs/{run_name}/logits_test.npz"), uses_split=True),
    Stage("gate", "training", "training.gate:run", "training", ("runs/{run_name}/gate_results.csv",),
          uses_split=True),
]
GROUPS = ("collection", "preprocessing", "training")


def select(names):
    chosen = []
    for n in names:
        hits = [s for s in STAGES if n in (s.name, s.group, "all")]
        if not hits:
            raise SystemExit(f"Unknown stage '{n}'. Use: all, {', '.join(GROUPS)}, "
                             + ", ".join(s.name for s in STAGES))
        chosen += [s for s in hits if s not in chosen]
    return sorted(chosen, key=STAGES.index)


def section(ctx, dotted):
    node = ctx.config
    for k in dotted.split("."):
        node = node[k]
    return node


def marker_name(stage, cfg):
    suffix = ""
    if "shard_id" in cfg and any("{shard_id}" in o for o in stage.outputs):
        suffix = f".shard{cfg['shard_id']}"
    if "run_name" in cfg:
        suffix = f".{cfg['run_name']}"
    return f"markers/{stage.name}{suffix}.json"


# keys that change how a run is executed but not what it produces
_RUNTIME_KEYS = {"limit", "debug_n", "workers", "max_hours", "flush_every", "gpu", "shard_id",
                 "delay", "delay_min", "delay_max", "timeout", "request_delay"}


def fingerprint(cfg, split=None):
    stable = {k: v for k, v in cfg.items() if k not in _RUNTIME_KEYS}
    if split:
        stable["__split__"] = split
    return hashlib.sha256(json.dumps(stable, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def stage_fingerprint(ctx, stage, cfg):
    return fingerprint(cfg, ctx.split_digest() if stage.uses_split else None)


def is_done(ctx, stage, cfg, outputs):
    marker = ctx.find(marker_name(stage, cfg))
    if marker:
        old = json.loads(marker.read_text(encoding="utf-8"))["fingerprint"]
        if old != stage_fingerprint(ctx, stage, cfg):
            raise SystemExit(f"[{stage.name}] config or split changed since the stored result ({marker}). "
                             "Re-run with --force, or detach the old input / use a new run_name.")
        missing = [o for o in outputs if not ctx.find(o)]
        if not missing:
            return f"marker {marker}"
        return None
    # files supplied by hand (no marker) are trusted only for stages that write them in one go
    if not stage.resumable:
        found = [ctx.find(o) or _alias(ctx, o) for o in outputs]
        if all(found):
            return "provided file(s): " + ", ".join(map(str, found))
    for key in stage.unless:
        # only when this stage has no partial output of its own to resume
        found = ctx.artifact(key, required=False)
        if found and not any(ctx.find(o) for o in outputs):
            return f"not needed, {found} is available"
    return None


def _alias(ctx, output):
    for names in ctx.artifacts.values():
        if output == names[0]:
            return next((p for p in map(ctx.find, names) if p), None)
    return None


def run(ctx, names, force=False):
    for stage in select(names):
        cfg = section(ctx, stage.config)
        outputs = [o.format(**cfg) if "{" in o else o for o in stage.outputs]
        marker = ctx.work_dir / marker_name(stage, cfg)
        if force:
            for o in [*outputs, marker_name(stage, cfg)]:
                (ctx.work_dir / o).unlink(missing_ok=True)
            if stage.name == "train":
                (ctx.work_dir / f"runs/{cfg['run_name']}/last.pt").unlink(missing_ok=True)
        else:
            reason = is_done(ctx, stage, cfg, outputs)
            if reason:
                print(f"[{stage.name}] skip - {reason}")
                continue
        print(f"[{stage.name}] start")
        started = time.time()
        module, function = stage.target.split(":")
        func = getattr(importlib.import_module(f"bookcls.{module}"), function)
        ctx.force = force
        complete = func(ctx)
        if not complete:
            print(f"[{stage.name}] INCOMPLETE - pipeline stops here. Run the same command again to resume.")
            return False
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps({
            "stage": stage.name, "fingerprint": stage_fingerprint(ctx, stage, cfg), "config": cfg,
            "outputs": outputs, "split": ctx.split_digest(),
            "git_commit": git_commit(), "python": platform.python_version(),
            "packages": _freeze(), "seconds": round(time.time() - started, 1),
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        ctx._index = None
        print(f"[{stage.name}] done")
    return True


def _freeze():
    try:
        return subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True,
                                       stderr=subprocess.DEVNULL).splitlines()
    except Exception:
        return []
