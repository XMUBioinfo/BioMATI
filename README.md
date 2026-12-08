# BioMATI

Code for **BioMATI: query-wise multi-positive learning for compound-cold target fishing in a fixed target catalog** (*Bioinformatics* submission).

BioMATI treats each compound and the fixed protein catalog as a query-balanced training unit over frozen MolFormer and ESM2 representations. It combines global categorical/continuous target addressing with attachment-closed BRICS fragment to multi-scale protein region addressing, refines frozen dual-encoder reference scores, and blends cross-fitted nearest-neighbour profiles across ten leave-two-fold-out estimators.

## Installation

Python 3.10 or 3.11 with PyTorch 2.1.0 is recommended:

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
pip install -e .
```

The hashed split manifests in `splits/` were canonicalized with `rdkit==2026.03.2` (original model training and evaluation ran under `torch==2.1.0+cu118` and `rdkit==2023.09.6`; using `rdkit==2026.3.2` ensures exact split-hash recovery across all five benchmarks while preserving identical Morgan fingerprints and BRICS/physicochemical features).

## Quick Start (1-Minute Synthetic Example)

Run the self-contained synthetic example on CPU without downloading external datasets or pretrained encoders:

```bash
python examples/demo.py --output demo_output
```

This script generates synthetic compound and target arrays (15 training compounds across 5 folds, 13 catalog targets, and 2 unlabelled query compounds), trains all 10 reference + BioMATI estimators for 2 optimization steps each, verifies saved `.safetensors` checkpoint reload inference, and writes `demo_output/rankings.csv`.

## Reproducing Paper Benchmarks

To reproduce the five published benchmarks (`splits/biosnap_random.json`, `splits/biosnap_scaffold.json`, `splits/biosnap_low_similarity.json`, `splits/evidti_kiba_binary.json`, `splits/bindingdb_temporal_kd.json`):

### 1. Obtain Datasets and Frozen Encoders

- **BioSNAP**: `biosnap.csv` from the BioCG repository (`https://github.com/amitaysicherman/BioCG`)
- **KIBA**: `KIBA_total_cid_unid.csv` from EviDTI (`https://github.com/zhaoyanpeng208/EviDTI`, Zenodo record `14056305`)
- **BindingDB**: April 2026 full TSV release (records curated through March 2026; TSV SHA256 `9d1e12ed15ffea23950a42266a4913c1c1ca42f2963711412a15c341f9df244a`; `https://www.bindingdb.org/`)
- **MolFormer**: `https://huggingface.co/ibm/MoLFormer-XL-both-10pct` (pinned commit `7b12d946c181a37f6012b9dc3b002275de070314`)
- **ESM2**: `https://huggingface.co/facebook/esm2_t33_650M_UR50D` (pinned commit `08e4846e537177426273712802403f7ba8261b6c`)

By default, `scripts/prepare_inputs.py` downloads these exact pinned Hugging Face commits automatically into your Hugging Face cache. For offline environments, pre-download snapshots locally and pass `--molformer models/molformer --esm2 models/esm2_t33_650M_UR50D`:

```python
from huggingface_hub import snapshot_download
snapshot_download("ibm/MoLFormer-XL-both-10pct", revision="7b12d946c181a37f6012b9dc3b002275de070314", local_dir="models/molformer")
snapshot_download("facebook/esm2_t33_650M_UR50D", revision="08e4846e537177426273712802403f7ba8261b6c", local_dir="models/esm2_t33_650M_UR50D")
```

### 2. Recover Cold-Start Splits

```bash
python scripts/prepare_splits.py \
  --input data/biosnap.csv \
  --format biosnap \
  --protocol splits/biosnap_random.json \
  --output work/biosnap_splits
```

Use `--format kiba` with `splits/evidti_kiba_binary.json` or `--format bindingdb` with `splits/bindingdb_temporal_kd.json`. Exact SHA256 row digests verify that the recovered splits match the paper.

### 3. Prepare Multi-Modal Feature Bundle

```bash
python scripts/prepare_inputs.py \
  --train work/biosnap_splits/inputs/train.csv \
  --queries work/biosnap_splits/inputs/queries.csv \
  --targets work/biosnap_splits/inputs/targets.csv \
  --positives work/biosnap_splits/inputs/positives.csv \
  --molformer ibm/MoLFormer-XL-both-10pct \
  --esm2 facebook/esm2_t33_650M_UR50D \
  --device cuda:0 \
  --output work/biosnap_bundle
```

Pass local snapshot directories (e.g., `--molformer models/molformer --esm2 models/esm2_t33_650M_UR50D`) to run strictly offline (`local_files_only=True`).

### 4. Train and Evaluate 10-Estimator Ensemble

```bash
python scripts/train.py \
  --bundle work/biosnap_bundle \
  --train-smiles work/biosnap_splits/inputs/train_smiles.csv \
  --query-smiles work/biosnap_splits/inputs/query_smiles.csv \
  --seed 43 \
  --steps 6000 \
  --devices cuda:0 \
  --output work/run_seed43

python scripts/evaluate.py \
  --run-dir work/run_seed43 \
  --test-pairs work/biosnap_splits/evaluation/test_pairs.csv \
  --test-labels work/biosnap_splits/evaluation/test_labels.csv
```

Pass multiple GPUs (e.g., `--devices cuda:0 cuda:1 cuda:2 cuda:3`) to run the 10 estimators in parallel. To score new query compounds from an existing `run-dir`, prepare new query features with `--fixed-target-bundle work/biosnap_bundle` and run `scripts/predict.py`.

## Repository Structure

- `biomati/`: Core model (`model.py`, `global_index.py`), dual-encoder reference (`anchor.py`), vectorized neighbour recovery (`neighbors.py`), preprocessing (`preprocess.py`), loss/ranking utilities (`utility.py`), and training loop (`trainer.py`).
- `scripts/`: End-to-end CLIs for split recovery (`prepare_splits.py`), feature preparation (`prepare_inputs.py`), multi-GPU training (`train.py`), catalog evaluation (`evaluate.py`), and new-query inference (`predict.py`).
- `examples/`: Minimal synthetic end-to-end demonstration (`demo.py`).
- `splits/`: Hashed split manifests recovering all five compound-cold protocols without redistributing third-party sequences or labels.

## License & Citation

Source code in this repository is released under the [MIT License](LICENSE). Third-party datasets and pretrained encoders remain subject to their original providers' licenses.

If you find this repository useful, please cite:

```bibtex
@article{zhang2026biomati,
  title   = {BioMATI: query-wise multi-positive learning for compound-cold target fishing in a fixed target catalog},
  author  = {Zhang, Yunhao and Bo, Xiaochen and He, Song and Zhang, Zhongnan},
  journal = {Bioinformatics},
  year    = {2026},
  note    = {Submitted manuscript; code at https://github.com/XMUBioinfo/BioMATI}
}
```
