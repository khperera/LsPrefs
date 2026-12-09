# Island map and genre extension

The corpus adds the prior 50-genre tour and 200 further books to the original 414 stories. New books have no personal ratings. Sources travel with each record. Empty reception fields mean no sourced note was included.

`build.py` uses frozen encoders and text templates. It appends vectors without changing the original 414 vectors. New books do not enter rating training. Legacy learned transforms remain fixed. Layouts are rebuilt on all mapped stories.

Nine label-free UMAP fits compare original, +50, and +250 reference books with gentle, tight, and extra-ocean settings. Seed 42; 12 neighbors; cosine metric; minimum distances .15, .025, 0; repulsion 1, 1.5, 2.2. All shared coordinates are kept consistent when candidate/screen points are hidden. Recommendation distances stay in the original high-dimensional embedding.

Trustworthiness is reported for the full fit and the same original 74 books. Original-74 nearest-five recall provides a second matched comparison. Shape changes are not evidence of rating accuracy.

HDBSCAN finds groups in label-free PCA dimensions of the Nomic embedding, separately for books and screen. The grid tests 8, 12, and 20 dimensions, cluster sizes 6/8/10, minimum samples 2/3/4, and eom/leaf selection. Its score combines cosine silhouette, coverage, and a penalty for one dominant group. Personal ratings never choose the settings. It does not use ratings or the decorative two-dimensional map. Name candidates and extracted phrases are embedded and compared to each cluster centroid. Noise stories keep their points, without a forced island assignment.

`evaluate.py` compares reference-only metric changes with identical nested splits. PCA and centering fit only unrated book vectors. Forty-nine outer leave-one-book-out folds use four inner folds to select encoder, transform, k and temperature. All labels remain in evaluation. The existing production head stays fixed unless independent evidence justifies a later change.

Run with LSPREFS_MODEL_CACHE set and the pinned project requirements plus umap-learn==0.5.9.post2. Execute build.py, name_islands.py, then evaluate.py, sequentially because each writes the deployed JSON.

Observed background-metric nested MAE: original 0.7602, +50 0.6837, +250 0.6939 stars. These results do not beat the existing 0.6429-star nested model. The original collection remains the default UMAP fit because it better preserves the original 74 books’ neighborhoods. Additional reference books remain selectable.
