"""Single entry point.  Examples:
    python run_pipeline.py preprocessing
    python run_pipeline.py ocr --set preprocessing.ocr.shard_id=2
    python run_pipeline.py normalize train evaluate gate
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from bookcls import pipeline  # noqa: E402
from bookcls.context import Context  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stages", nargs="*", help="stage names, group names, or 'all'")
    p.add_argument("--env", help="kaggle | colab | local (auto-detected)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--work-dir")
    p.add_argument("--input-root", action="append")
    p.add_argument("--force", action="store_true", help="redo the selected stages from scratch")
    p.add_argument("--list", action="store_true")
    a = p.parse_args()
    if a.list or not a.stages:
        for s in pipeline.STAGES:
            print(f"{s.group:14s} {s.name:16s} -> {', '.join(s.outputs)}")
        return
    ctx = Context(a.env, a.set, a.work_dir, a.input_root)
    print(f"env={ctx.env} work_dir={ctx.work_dir}")
    pipeline.run(ctx, a.stages, a.force)


if __name__ == "__main__":
    main()
