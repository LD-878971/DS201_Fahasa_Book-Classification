"""Configuration loading and artifact discovery. No other module knows about environments."""
import hashlib
import os
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]


def detect_env():
    if os.environ.get("BOOKCLS_ENV"):
        return os.environ["BOOKCLS_ENV"]
    if Path("/kaggle/working").exists():
        return "kaggle"
    if Path("/content/drive").exists():
        return "colab"
    return "local"


def _read(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


class Context:
    def __init__(self, env=None, overrides=(), work_dir=None, input_roots=None, splits_dir=REPO / "splits"):
        paths = _read(REPO / "configs" / "paths.yaml")
        self.env = env or detect_env()
        spec = paths["environments"][self.env]
        resolve = lambda p: Path(p) if Path(p).is_absolute() else REPO / p
        self.work_dir = resolve(work_dir or spec["work_dir"])
        self.input_roots = [resolve(p) for p in (input_roots or spec["input_roots"])]
        self.splits_dir = Path(splits_dir) if splits_dir else None
        if splits_dir:      # the train/val/test split versioned with the code
            self.input_roots.append(Path(splits_dir))
        self.artifacts = paths["artifacts"]
        self.config = {n: _read(REPO / "configs" / f"{n}.yaml")
                       for n in ("collection", "preprocessing", "training")}
        self.taxonomy = _read(REPO / "taxonomy" / "books_v2.yaml")
        for item in overrides:
            self._override(item)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self._index = None
        self.force = False      # set by the runner: do not restore earlier partial outputs

    def _override(self, item):
        """--set preprocessing.ocr.shard_id=2"""
        key, value = item.split("=", 1)
        *parents, last = key.split(".")
        node = self.config
        for k in parents:
            node = node[k]
        if last not in node:
            raise KeyError(f"Unknown config key: {key}")
        node[last] = yaml.safe_load(value)

    # ---------- artifact discovery ----------
    def _files(self):
        if self._index is None:
            self._index = []
            for root in self.input_roots:
                for folder, _, names in os.walk(root):
                    self._index += [Path(folder) / n for n in names
                                    if not n.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".gif"))]
        return self._index

    def out(self, relative):
        p = self.work_dir / relative
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def find_all(self, name):
        """Every file called `name` (may contain a folder, e.g. runs/x/last.pt) in the inputs."""
        want = Path(name).parts
        return sorted(p for p in self._files() if p.parts[-len(want):] == want)

    def find(self, name):
        """Work dir first, then input roots. Among several input copies the largest wins."""
        local = self.work_dir / name
        if local.is_file():
            return local
        hits = self.find_all(name)
        if len(hits) > 1:
            print(f"WARNING: {len(hits)} copies of {name}; using the largest/newest. Detach old inputs.")
        return max(hits, key=lambda p: (p.stat().st_size, p.stat().st_mtime)) if hits else None

    def artifact(self, key, required=True):
        # the split versioned with the code beats any manifest.csv found in the inputs
        if key == "manifest" and self.splits_dir and not (self.work_dir / "manifest.csv").is_file():
            pinned = self.splits_dir / "manifest.csv"
            if pinned.is_file():
                return pinned
        for name in self.artifacts[key]:
            p = self.find(name)
            if p:
                return p
        if required:
            roots = ", ".join(map(str, [self.work_dir, *self.input_roots]))
            raise FileNotFoundError(f"Artifact '{key}' {self.artifacts[key]} not found in: {roots}")
        return None

    def split_digest(self):
        """Fingerprint of who is in train/val/test; results from another split must not be reused."""
        path = self.artifact("manifest", required=False)
        if not path:
            return None
        import pandas as pd
        m = pd.read_csv(path, dtype=str, usecols=["sku", "label", "split"]).sort_values("sku")
        text = m[["sku", "label", "split"]].to_csv(index=False, lineterminator=chr(10))
        return hashlib.sha256(text.encode()).hexdigest()[:12]

    def artifact_out(self, key):
        return self.out(self.artifacts[key][0])

    def shards(self, pattern):
        """One path per file name matching `pattern` (regex), from work dir and inputs."""
        import re
        rx = re.compile(pattern)
        names = {p.name for p in [*self._files(), *self.work_dir.glob("*")] if rx.fullmatch(p.name)}
        return [self.find(n) for n in sorted(names)]

    def restore(self, relative):
        """Copy a partial output of an earlier session into the work dir so the stage can resume."""
        import shutil
        target = self.out(relative)
        if not target.exists() and not self.force:
            source = self.find(relative)
            if source:
                shutil.copy(source, target)
                print(f"resume: restored {relative} from {source}")
        return target

    def image_index(self):
        """{SKU: path} over every image in the work dir and input roots."""
        index = {}
        for root in [*self.input_roots, self.work_dir]:
            for folder, _, names in os.walk(root):
                for n in names:
                    stem, ext = os.path.splitext(n)
                    if ext.lower() in (".jpg", ".jpeg", ".png", ".webp", ".gif"):
                        index[stem.strip().upper()] = os.path.join(folder, n)
        return index
