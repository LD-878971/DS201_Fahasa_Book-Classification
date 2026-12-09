# fahasa-cover-cls

Classify Vietnamese books into 10 classes (DDC main classes, class 0 merged into 3 and 6, plus children's books) from their cover (image + OCR text).
Code lives on GitHub; Kaggle (or Colab, or a local machine) only runs it.

## Layout

```
configs/        all parameters; paths.yaml is the only environment-specific file
taxonomy/       label code -> class id (books_v2.yaml; ddc_v1.yaml is the old DDC-only version)
splits/         train/val/test split and OCR shards (versioned)
src/bookcls/
  collection/      stage 1: listing, details, images
  preprocessing/   stage 2: DDC labels, manifest/split, OCR, text normalisation
  training/        stage 3: train, evaluate, gate
  context.py       paths and artifact discovery
  pipeline.py      stage registry, skip / resume logic
run_pipeline.py    single entry point
notebooks/         thin Kaggle runners
tests/
```

## Stages

| Group | Stage | Needs | Produces |
|---|---|---|---|
| collection | scrape_listing | - | urls.csv |
| collection | scrape_details | urls.csv | details_shard{i}.csv |
| collection | merge_details | all detail shards | fahasa_full_data.csv |
| collection | download_images | fahasa_full_data.csv | images_shard{i}.zip |
| preprocessing | match_ddc | fahasa_full_data.csv | ddc_shard{i}.csv |
| preprocessing | merge_ddc | all DDC shards | fahasa_matched_ddc.csv |
| preprocessing | build_manifest | final_labeled.csv (relabel_pipeline) | manifest.csv, fahasa_sample.csv |
| preprocessing | crop | manifest, images | image_boxes.csv |
| preprocessing | ocr | manifest, images | ocr_shard{i}.csv, ocr_shard{i}_boxes.csv |
| preprocessing | normalize | manifest, sample, all OCR shards | ocr_text_norm.csv |
| training | train | manifest, text, images, image_boxes.csv | runs/{name}/best.pt, last.pt |
| training | evaluate | best.pt | logits, test tables, confusion matrix |
| training | gate | logits | gate_results.csv |

## How outputs become inputs

1. Every stage looks for its inputs by **file name**: first in the work dir, then in all input roots.
   No dataset or user name appears in the code.
2. A finished stage writes `markers/<stage>.json` (config fingerprint, config, git commit, packages).
   Later runs skip it. A changed config stops the run instead of reusing stale results.
3. Unfinished stages (time limit, errors, missing shards) write no marker. Run the same command
   again with the previous output attached and they resume.

## Kaggle

1. Push this folder to GitHub; set `REPO_URL` in the notebooks. Turn Internet on.
   For a private repository, use a token stored in Kaggle Secrets.
2. Upload raw data and images as Kaggle Datasets.
3. OCR: run `02_preprocessing_ocr` once per shard (SHARD = 0..1) with "Save & Run All".
4. Training: in `03_training`, Add Input -> the data datasets and the two OCR notebook outputs.
5. If training stops at the time limit, add that notebook's own previous output as input and run again.

## White margins

Most covers are square pictures with the book in the middle and white bands left and right. The
`crop` stage records where the cover actually is (`image_boxes.csv`); training and evaluation cut to
that box and stretch the result to a square. Images on disk are not modified and OCR is not affected.
Only outer margins are removed, but on a white cover the cut can reach the first printed element.

Training without cropping, for comparison:

```bash
python run_pipeline.py normalize train evaluate gate --set training.crop_borders=false --set training.run_name=grouped
```

## Splits

| File | Description |
|---|---|
| `splits/manifest.csv` | **In use.** Grouped split: related books are never separated. |
| `splits/manifest_random_v1.csv` | The original book-by-book split (used by commit `54282d9`, run `baseline`). |

Books are in the same group when they share any of: series name (title without volume, edition and
gift notes), a series prefix such as "Name - Story" used by at least 5 books, an almost identical
series name, the leading 13-digit code of the SKU, or a byte-identical cover file. Groups larger than
50 books always go to train. Rules and thresholds are in `configs/preprocessing.yaml`
(`manifest:`), code in `preprocessing/grouping.py`. Series are inferred from titles, so related books
with clearly different titles can still be separated.

Rebuild it (needs the cover images; OCR shard numbers are kept):

```bash
python run_pipeline.py build_manifest --force     # writes <work_dir>/manifest.csv
```

Changing the split keeps OCR results valid, but `normalize` (its dictionary is built from train),
`train`, `evaluate` and `gate` must run again. Markers and checkpoints record the split, and results
from another split are refused. Do not attach outputs of earlier training notebooks.

Attaching inputs is still a manual step in the Kaggle UI. To automate it, list upstream notebooks
under `kernel_sources` in a `kernel-metadata.json` and use `kaggle kernels push`.

## Local

```bash
pip install -r requirements-dev.txt
python -m pytest -q
python run_pipeline.py --list
python run_pipeline.py build_manifest crop normalize # data/ is searched, outputs/ is written
```

## Reusing results from the old notebooks

- `splits/manifest.csv` is the books_v2 split (33,625 labelled books, 3 OCR shards, nothing reused). The old DDC-only split is `splits/manifest_v1_ddc.csv`; `relabel_pipeline/02_assign_labels.py` reads it for the old labels.
- Old OCR files and `fahasa_sample_25k.csv` belong to the old split/shards: do not attach them.
- Training checkpoints are resumed only if they were made on the current split.

## Reproducibility checklist

- Run notebooks with `REF` set to a commit or tag.
- `requirements*.txt` are mostly unpinned. After the first good run, pin the versions recorded in
  the marker files.
- Seeds are fixed, but GPU training is not bit-for-bit deterministic, and a resumed run does not
  restore random-number state. Scraping and OPAC lookups depend on live websites: keep their outputs
  as versioned datasets.
- Secrets (`OPAC_TOKEN`, `OPAC_COOKIE`) come from environment variables.

## Changes from the original notebooks

- Exploratory cells (detection-count comparison, tokenizer diagnostics, sample printing) are not ported.
- DDC lookup now writes `sku`/`product_id` with each result, so no separate join is needed.
- Code that creates the manifest is new (grouped, stratified 80/10/10, 2 OCR shards).

## Rebuilding the labelled dataset (books_v2)

```bash
python relabel_pipeline/01_clean_noise.py                  # drop noise  -> out/clean_kept.csv
python relabel_pipeline/02_assign_labels.py --copy-images  # labels      -> out/final_labeled.csv, image_final/
python run_pipeline.py build_manifest --force --input-root relabel_pipeline/out --input-root relabel_pipeline/image_final
```

Copy the resulting `manifest.csv` to `splits/manifest.csv`. Upload `final_labeled.csv` and `image_final/`
as Kaggle datasets, then run crop, OCR (shards 0..2), normalize, train, evaluate, gate.