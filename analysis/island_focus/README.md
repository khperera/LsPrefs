# Forty new books for islands 1 and 2

The sourced selection in `research/islands_1_2_40.json` contains 20 literary
books and 20 memoirs absent from the existing catalog. Selection and neutral
summaries preceded embedding. `target` records the selection brief, not a
training label or an input to the encoder.

`analyze.py` encodes `genre + '. ' + summary` with FastEmbed 0.9.1,
`nomic-ai/nomic-embed-text-v1.5-Q`, `clustering: ` prefix, and L2 normalization.
Sixteen baseline texts check compatibility: minimum cosine 0.99999988.
`new40_nomic_original.npz` retains the exact texts and forty 768-dimensional
vectors. No title, author, rating, or target-island name is embedded.

The original 664 vectors and published coordinates are fixed. A UMAP object
recovers the baseline search graph using the original parameters (12 neighbors,
cosine, min_dist .025, spread 1, repulsion 1.5, seed 42, 600 epochs). Its
reference embedding is set to the published coordinates before transforming
the forty new vectors. This step is necessary because a fit on another runtime
can produce a different map. New books never enter the reference fit. New
positions are approximate out-of-sample placements, not a fresh UMAP fit.

Geographic assignment uses the nearest original DBSCAN core point within the
original radius. It reproduces the original stored memberships first; new
points cannot move or merge old islands. Semantic assignment separately uses
cosine similarity to the eight original normalized island centroids.

`results.json` and `dist/data/islands-1-2-40.json` retain every placement, source,
neighbor, cosine, heat statistic, and prediction. Baseline input hashes are
included. The original atlas JSON remains byte-for-byte unchanged.

Observed geographic results: literary 20/20 on island 1; memoir 18/20 on
island 2. Family Lexicon and Fun Home map to island 1 while their semantic
centroid match is island 2. Strange Weather in Tokyo maps to island 1 while
its semantic match is island 6. All other semantic matches equal the target.
Target-island matches are descriptive results from a deliberately targeted
selection, not an unbiased classifier-accuracy benchmark.

Heat uses the fixed original 49 book ratings, 6% radius, original group gating,
and outlier filter, at a 769 x 446 reference plot. UI heat retains this fixed
normalization when zooming. Predictions use the existing nine-neighbor
temperature-.5 weighted median. This experiment has no new personal ratings
and does not demonstrate lower prediction error or retrain the rating head.

Run from an environment with the project dependencies and `umap-learn`:

```powershell
$env:LSPREFS_MODEL_CACHE = 'absolute-path-to-local-model-cache'
# Optional trusted local cache; never load a pickle from an unknown source.
$env:LSPREFS_UMAP_CACHE = 'absolute-path-to-local-umap-cache.pkl'
python analysis/island_focus/analyze.py
```

View `dist/focus.html` through a static server, or use the link on the original
atlas. The two sets have independent visibility controls; every title remains
accessible through the comparison table when markers overlap.
