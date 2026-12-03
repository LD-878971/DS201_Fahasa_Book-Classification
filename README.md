# fahasa-cover-cls

Classify Vietnamese books into the 10 DDC main classes from their cover (image + OCR text).
Code lives on GitHub; Kaggle (or Colab, or a local machine) only runs it.

## Layout

```
configs/        all parameters; paths.yaml is the only environment-specific file
taxonomy/       DDC digit -> label id (versioned)
splits/         the fixed train/val/test split and OCR shards (versioned)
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
| preprocessing | build_manifest | sample or matched_ddc | manifest.csv, fahasa_sample.csv |
| preprocessing | ocr | manifest, images | ocr_shard{i}.csv, ocr_shard{i}_boxes.csv |
| preprocessing | normalize | manifest, sample, all OCR shards | ocr_text_norm.csv |
| training | train | manifest, text, images | runs/{name}/best.pt, last.pt |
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

Attaching inputs is still a manual step in the Kaggle UI. To automate it, list upstream notebooks
under `kernel_sources` in a `kernel-metadata.json` and use `kaggle kernels push`.

## Local

```bash
pip install -r requirements-dev.txt
python -m pytest -q
python run_pipeline.py --list
python run_pipeline.py build_manifest normalize      # data/ is searched, outputs/ is written
```

## Reusing results from the old notebooks

- `splits/manifest.csv` is your original split (24,768 books, 80/10/10; OCR shards merged from 4 into 2) and is used
  automatically. `build_manifest --force` creates a new split instead.
- `fahasa_sample_25k.csv` is accepted as it is.
- Old `ocr_shard*.csv` files are picked up by `normalize` directly.
- An old training checkpoint is resumed if placed at `runs/<run_name>/last.pt` (with `best.pt`).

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
- Code that creates a NEW manifest is new (stratified 80/10/10, 2 OCR shards); it does not
  reproduce the original row assignment.
