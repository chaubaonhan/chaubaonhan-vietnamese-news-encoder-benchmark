# Results

All scores come from the 94,670 test articles of BN-VN3S unless stated otherwise.

| file in `tables/` | content |
|---|---|
| `summary.csv` | mean and standard deviation over three seeds (percent), time per run in seconds |
| `per_run_metrics.csv` | the metrics of each of the 27 runs (fractions) |
| `confusion_matrices.json` | confusion matrix of every run, `"<model>\|<seed>"`; rows are true labels |
| `per_class_f1_per_run.csv` | F1 by category; the rows `__macro_F1` and `__weighted_F1` are averages |
| `tcc_per_run.csv` | fine-tuning and inference time; for PhoBERT-base only the mean was kept |
| `paired_tests_cafebert_vs_phobert.csv` | paired bootstrap and McNemar test on the same articles |
| `per_source_year.csv` | scores by publisher and by publication year |
| `truncation_stats_test.csv`, `truncation_performance_test.csv` | article lengths per tokenizer; scores on truncated and untruncated articles |
| `duplicates_summary.csv`, `duplicates_rescored.csv` | duplicates across splits; scores without them |
| `sensitivity_experiments_phobert.json` | temporal hold-out and truncation experiments |
| `tail_teaser_check.txt` | how often an article ends with the opening of another one |

Label order of the confusion matrices: Education, Entertainment, Business, Law, Health, World, Sports, Politics,
Automotive, Lifestyle. The matrix of PhoBERT-base with seed 22 has one correct article less than its metrics file.

`figures/` holds the summary figure of the README and Figs 4 and 5 of the paper.
