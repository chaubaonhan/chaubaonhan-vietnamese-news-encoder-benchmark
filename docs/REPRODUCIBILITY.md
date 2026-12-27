# Reproducing the benchmark

[← README](../README.md)

## 1. Fine-tuning

`scripts/finetune.py` trains one model with one seed and writes `metrics.json`, `predictions.csv` and the trainer logs to
`<out>/<model>_seed<seed>/`. It reads two private Hugging Face datasets, for which access is given on request:

| Dataset | Used by |
|---|---|
| `BaoNhan/Vietnamese_News_Cleaned_3_Sources_Split` | eight models |
| `BaoNhan/Vietnamese_News_PhoBERT_Segmented` | PhoBERT-base (segmented with VnCoreNLP) |

The learning rate and batch size of every released run are recorded in the `trainer_state.json` of its checkpoint. Pass
them with `--lr` and `--batch` to repeat that run.

The benchmark ran on one NVIDIA A100 (80 GB) with Python 3.12.13, PyTorch 2.11.0, Transformers 5.13.1, Datasets 4.0.0 and
py_vncorenlp 0.1.4, in BF16.

## 2. Additional analyses

The scripts in `analysis/` read the released predictions. Each notebook embeds the scripts that it needs, so the repository
does not have to be cloned on Colab. Add a Hugging Face token as the Colab secret `HF_TOKEN` and choose *Run all*.

| Script | Notebook | Output |
|---|---|---|
| `collect_predictions.py` | 01 to 04 | downloads and checks the released predictions |
| `index_corpus.py` | 01, 02, 04 | links each article to its publisher and year |
| `benchmark_stats.py` | 01 | scores by publisher, year and category |
| `truncation_audit.py` | 01 | token lengths and truncated articles per tokenizer |
| `duplicate_audit.py` | 02 | exact and near duplicates, scores without them |
| `gpu_experiments.py` | 03, 04 | `G1` CafeBERT predictions and paired tests, `G2` truncation, `G3` temporal hold-out |
| `teaser_check.py` | 05 | article endings that repeat the opening of another article |
| `cafebert_subsets.py` | 06 | CafeBERT by publisher and year, and without duplicates |
| `upload_cafebert.py` | 07 | upload of the CafeBERT runs to Hugging Face |

Run notebooks 01 to 04 before 06. The GPU experiments ran on an NVIDIA RTX PRO 6000, so their times are not comparable with
those of the benchmark.

## 3. Known gaps

- The timing of the individual PhoBERT-base runs was not kept; only the mean and standard deviation are available.
- Article-level CafeBERT predictions exist for seeds 42 and 22. They were regenerated from the saved checkpoints and differ
  from the original runs by at most six correct articles.
