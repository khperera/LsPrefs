# Book taste and screen-history embedding experiment

## Current data

There are 124 books: 49 read and scored, 25 wishlist entries, and 50 exploratory candidates. **All Systems Red is 3.0/5, supplied directly by the user.** The original screenshot cropped that score; the correction is recorded in user_corrections.json. Anxious People and The Marriage Portrait remain tentative wishlist title identifications from a low resolution screenshot.

There are 303 distinct screen titles extracted from 20 supplied screenshots. Four Luna agents extracted titles, personal ratings and neutral descriptions; the main agent resolved duplicated entries and reviewed title and half-star errors against enlarged screenshot strips. 290 titles have usable descriptions and scores and are mapped; 13 retain catalog records and scores but are not embedded because a reliable description was unavailable. The screen catalog includes films, limited series, documentaries and recorded performances. The map therefore contains 414 items in total.

Descriptions are model-authored summaries, not full texts or independently verified publisher metadata for every title. Description writers had seen the personal scores. Excluding numeric ratings from the embedding text prevents direct label insertion but cannot eliminate subjective wording bias. The candidate pool is curated rather than exhaustive or randomly sampled. Independent descriptions and a genuinely unseen test set would strengthen the experiment.

## Embeddings and display

The original vectors are real normalized 384-dimensional sentence-transformers/all-MiniLM-L6-v2 embeddings generated with FastEmbed/ONNX. Input is genre plus neutral description; titles, author names, rating and status are excluded. The encoder is never fine-tuned. Book and screen descriptions use the same encoder and input format.

PCA axes in each view are fitted to the 124 books, then screen titles are projected onto those axes. t-SNE uses all 414 mapped items, Euclidean distance in the selected representation, perplexity 24, seed 42, Barnes-Hut optimization and 1500 iterations. Apparent 2D distances and cluster gaps are not substitutes for full-space similarity. Neighbor lists and candidate distances always use the full selected representation. The original semantic space remains 384D; supervised spaces include an additional low-rank feature block.

The learned geometries displayed on the map are fitted using all observed ratings and therefore show IN-SAMPLE separation. The test table uses separately held-out book predictions. A visually cleaner map is not independent evidence of better recommendations.

## Observed-rating heatmap and outlier filter

Heat is a Gaussian distance-weighted average of observed personal ratings in the current 2D view, not a model prediction. Coordinates are normalized to the displayed axis ranges. The smoothing radius defaults to 0.12, adjustable from 0.06 to 0.24. Contributions beyond three radii are omitted; areas with total Gaussian support below 0.6 are hidden. Opacity increases with support and is capped at 0.6. Color runs from blue at 0.5 stars through neutral at 3 to orange at 5. Users can choose book scores, screen scores or both. The combined display averages raw scores and is not media-balanced or rating-offset-calibrated.

The optional local-outlier filter is enabled by default and affects the heatmap ONLY. For each scored point, it examines its seven nearest other scored points of the same medium in the current normalized 2D view. All seven must lie within twice the smoothing radius. A point is flagged only if at least six neighbors are within 0.5 stars of their median, its own score differs from that median by at least 1.5 stars, and its deviation is at least 3 times max(0.5, 1.4826 * neighbor MAD).

Flagged scores do not contribute to the Gaussian heat average, but their original points remain visible with dashed outlines. Their scores remain in the source dataset, nearest-title explanations, model fitting and held-out evaluation. The filter can be disabled to restore the unfiltered surface. A flagged score may be a real personal disagreement, not a data error. Flags depend on projection and smoothing radius and must not be treated as intrinsic facts about a book or movie. Candidate and wishlist titles never contribute ratings.

## Validation and model variants

All variants use the same 49 outer leave-one-book-out cases. The mean comparator predicts the remaining books' mean. Neighbor regressors use five nearest scored training books, with weights proportional to exp(-squared_distance / 0.16). For normalized original vectors this is equivalent to cosine-softmax temperature 0.08. Fitted settings are selected inside each outer training fold using four-fold inner book validation. The earlier ridge comparison uses inner leave-one-out alpha selection instead.

### Pull and push metric

A fixed, seeded orthogonal random projection maps 384 dimensions to 32 without inspecting labels. For every pair in the training set, delta is the absolute score difference and v is the projected vector difference. Close scatter C averages vv-transpose with weights exp(-(delta / 0.5)^2). Far scatter F uses weights delta-squared. Top generalized eigenvectors solve Fw = eigenvalue * (C + regularizer * I)w. Regularizer is alpha * trace(C) / 32. Learned features are scaled to match the original training pairwise variance, then mixed with original semantic squared distance.

Inner settings are alpha {1,10}, learned dimension {2,8}, and learned-distance mixture {0.5,0.9}. The screen-assisted version mixes separately normalized book and screen scatter matrices at 0.75 and 0.25, preventing the larger screen catalog from dominating through pair count. There are no cross-media equal-score constraints, and book predictions still use book neighbors only.

### Repulsion only

This ablation omits the close scatter. It selects bounded orthonormal directions maximizing far scatter. Its distance is additive: d_new-squared = d_original-squared + gamma * norm(T * vector_difference)-squared. No mapped pair ever becomes absolutely closer. Equal-score pairs have zero objective weight, although similarly rated items can also move apart because the same transformation acts on all items.

Dimension {2,8} and gamma {0.25,1,3} are selected in inner book validation. Neighbor temperature is multiplied by (1 + gamma) to compensate for overall expected expansion. The screen-assisted version again mixes within-medium far scatter at 75% books and 25% screen. This is a custom bounded scatter-expansion method, not a claimed reproduction of a named published algorithm.

### Semantic-only cross-media neighbors

All original embeddings and distances stay unchanged. The pooled version finds the five nearest neighbors among training books and all 290 screen titles, using their raw ratings with no media balancing.

The balanced version forms separate book and screen five-neighbor estimates, adjusts the screen estimate by current training book mean minus screen mean, and blends them. Screen weight is selected from {0,0.1,0.25,0.5,0.75,1} in inner book validation. Every held-out book is excluded from neighbor lookup, book-mean calibration and weight selection. The final full-data screen weight is 0.25. This mean offset is not a guarantee of calibrated predictions.

## Current held-out results

| Variant | MAE (stars) | RMSE | Spearman |
|---|---:|---:|---:|
| Mean-rating baseline | 0.907526 | 1.061657 | Not informative |
| Semantic, books only | 0.802537 | 1.015281 | 0.325088 |
| Semantic, books + screen pooled | 0.793097 | 1.012427 | 0.228901 |
| Semantic, balanced book + screen | 0.805201 | 1.020117 | 0.236042 |
| Pull + push, books | 0.890928 | 1.095562 | 0.148651 |
| Pull + push, books + screen | 0.896799 | 1.126221 | 0.113933 |
| Repulsion only, books | 0.786367 | 1.003703 | 0.343663 |
| Repulsion only, books + screen | 0.779680 | 1.009663 | 0.350337 |

These values supersede the earlier 48-book results. Adding the user's All Systems Red score also changes the inner split sizes and can alter selected settings across folds. The changed ordering illustrates sensitivity to a small sample; the lowest measured error is not proof of a robust winner. Related authors and franchises are not grouped in folds, descriptions were not blinded, and several ideas have been compared using the same reader history. No statistical significance or independent confirmation is claimed.

## Strangeness and candidate ranking

The literary target is the normalized mean of six personally highly rated literary books: Yesteryear, The Wedding People, Blindness, Tomorrow and Tomorrow and Tomorrow, Geek Love, and Lakewood. This is an editorial choice to keep the gift in the requested genre, not the entire set of liked books.

Six matched text pairs contrast ordinary realistic narratives with eccentric, surreal or absurd versions. Their average embedding difference defines a provisional strangeness direction. Query(lambda) = normalize(target + lambda * direction), for lambda from 0 to 0.60. Each query is transformed through the selected distance metric; candidates remain fixed and are ordered by increasing full-space distance to the query. This direction can also capture supernatural content or wording differences; it is not an independently validated semantic axis.

The candidate table can show separate semantic-only rating estimates. Those estimates do not move points, change observed-rating heat or reorder the distance-ranked candidates. Read-book estimates would be in-sample; evaluation uses the held-out predictions in the validation CSVs.

Only nine public candidate ratings have been checked, with links and check date in public_ratings.json. Eight meet the default Goodreads >=4.20 filter. The remaining 41 are unverified, not necessarily poorly rated. All 50 exploratory candidates remain on the map. Public ratings are never embedded and never used in personal-rating fitting.

## Reproduction and outputs

Install requirements.txt. First-time embedding generation downloads the public MiniLM model. Cached .npy arrays retain the exact vectors used here. If descriptions change, regenerate the corresponding vector caches; changing personal scores alone does not require new embeddings.

Run the scripts in this order: build_book_map.py, analyze_candidates.py, merge_movies.py, supervised_metric.py, repulsion_only.py, semantic_screen.py, prepare_supervised_view.py, build_view.py, refresh_docs.py. The initial source CSVs and screenshot corrections are included; screenshots themselves are not bundled.

Key inputs: book_profiles.tsv, candidate_profiles.tsv, six movies extraction CSVs, public_ratings.json, user_corrections.json. movies_catalog.csv contains all extracted screen titles; movies_merged.csv contains the usable subset. Key vectors: book_embeddings.npy, all_book_embeddings.npy, movie_embeddings.npy, both metric transform arrays and both repulsion transform arrays. Query vectors are in wackiness_direction.npy and literary_target.npy.

Results: validation.csv (earlier ridge analysis), supervised_validation.csv, repulsion_validation.csv and semantic_screen_validation.csv; their associated JSON files retain predictions and settings. all_book_map_data.json is the book-only metadata/geometry; supervised_map_data.json contains the combined interactive data. book-embedding-map.html is the standalone view and requires internet access to load its D3 CDN resource.

Background: https://sbert.net/docs/sentence_transformer/usage/semantic_textual_similarity.html ; https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html ; https://proceedings.neurips.cc/paper/2002/hash/c3e4035af2a1cde9f21e1ae1951ac80b-Abstract.html ; https://www.ijcai.org/proceedings/2018/450
