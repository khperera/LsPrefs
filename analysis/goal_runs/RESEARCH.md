# LsPrefs modeling research

## Target

Mean absolute error at or below 0.25 stars on held-out personal book ratings. All 49 observed book ratings remain in evaluation. Outlier exclusion affects only map heat.

## Study 1: nested rating heads

The original 12 encoder/text combinations and two equal-weight embedding ensembles provided 14 semantic feature spaces. We tested 968 encoder/head settings. Each of 49 outer folds hid one book. Four fixed inner folds selected the encoder, head, and hyperparameters using the other 48 books.

| Model family | Nested MAE |
|---|---:|
| Weighted nearest-neighbor median | 0.643 |
| Calibrated screen-neighbor blend | 0.734 |
| Author and neighbor blend | 0.791 |
| Kernel ridge | 0.811 |
| Constant mean or median | 0.821 |
| Support-vector regression | 0.864 |

The complete selection procedure scored 0.643 stars. Its per-book bootstrap 95% interval was 0.474–0.837. Against the prior BGE Small mean-neighbor model, the paired difference was −0.074 stars with a 95% interval of −0.178 to +0.030.

The full-data inner folds selected Nomic original profiles, nine neighbors, temperature 0.5, and a weighted median. That fixed configuration had 0.663 leave-one-out MAE. Candidate estimates use this fitted head; semantic map coordinates do not change.

## Study 2: larger encoders

Qwen3 Embedding 0.6B (quantized ONNX) and Snowflake Arctic Embed M were tested on all 124 books. Summary and reception formats were encoded independently. Text inputs exclude personal ratings, titles, authors, and shelf labels.

| Encoder | Summaries: fixed 5NN MAE | Reception: fixed 5NN MAE |
|---|---:|---:|
| Qwen3 0.6B | 0.820 | 0.807 |
| Arctic M | 0.758 | 0.775 |

Adding these four spaces to nested model selection raised overall MAE to 0.706. Restricting that expanded study to nearest neighbors gave 0.653. Larger encoders did not improve this dataset.

## Error audit

The current nested model was within 0.25 stars on 16 of 49 books, and within 0.5 stars on 33. Largest errors included The Black Company (1.0 predicted 4.0), Sabriel (2.0 predicted 4.0), Project Hail Mary (5.0 predicted 3.0), and Tender Is the Flesh (2.5 predicted 4.5).

## Validation record

The 0.643 figure evaluates nested selection within this study. The same 49-book benchmark has been inspected across research rounds. Final certification of the 0.25 target should use new ratings reserved before further model development. No training error is reported as held-out performance.

## Reproduction

Run from the project root:

```sh
python analysis/goal_runs/nested_heads.py
python analysis/goal_runs/strong_encoders.py
python analysis/goal_runs/nested_heads.py --include-strong
python analysis/goal_runs/aspect_heads.py
```

Set LSPREFS_MODEL_CACHE to reuse downloaded model weights. Exact embeddings, configurations, inner-fold losses, and outer predictions are included. Package requirements are in analysis/requirements.txt.

Primary method references: https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html ; https://scikit-learn.org/stable/modules/kernel_ridge.html ; https://huggingface.co/Qwen/Qwen3-Embedding-0.6B ; https://huggingface.co/Snowflake/snowflake-arctic-embed-m

## Study 3: semantic aspect axes

We defined 24 neutral story contrasts, including pace, warmth, humor, character focus, narrative structure, and prose complexity. BGE Small and Nomic encoded the anchors. Frozen story embeddings were projected onto these directions. Ridge, SVR, and extra-trees models used fold-fitted scaling and nested selection. The nested MAE was 0.908; this representation did not improve the model.

## Study 4: learned screen transfer

Ridge heads trained on all 290 screen ratings predicted book ratings. Offsets, affine calibration, residual neighbors, and blend weights were selected only within book training folds. Nested MAE was 0.746. This did not beat the book-only neighbor median.

## Current decision

Keep Nomic original semantic coordinates and the tuned book-neighbor median as defaults. Current nested selection MAE remains 0.643 stars. The 0.25 target is not reached. The atlas starts with candidate books and screen points hidden, books-only heat, 6% radius, and the outlier heat filter on.
