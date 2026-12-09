# LsPrefs

Leandra’s books, screen stories, and next reads.

A bright, buildless website with a semantic atlas, local rating heatmap, searchable collection, and 300 book candidates.

Live website: https://khperera.github.io/LsPrefs/

GitHub Pages automatically publishes `dist/` when changes are pushed to `main`.

## Run

Serve `dist/` with any static web server. There is no build step. D3 is included locally.

## Data and methods

`dist/data/leandra.json` contains 49 rated books, 25 wishlist books, 300 candidates, and 290 mapped screen titles. All Systems Red is rated 3.0.

`analysis/` holds the extracted catalog, descriptions, original embeddings, transforms, validation results, and scripts. The semantic map uses description embeddings only. Model experiments remain selectable.

The heat layer uses Gaussian weighted ratings. Optional outlier filtering affects heat only. Candidate ordering uses full-dimensional distance, not distance on the screen.

## Privacy

This project contains personal taste data. The owner has made the repository and hosted website public. The source screenshots shown on the page are cropped to book and film listings.

## Encoder comparison

Four frozen encoders are tested: MiniLM, BGE Small v1.5, BGE Base v1.5, and Nomic Embed Text v1.5 (quantized ONNX). Each uses three inputs: original story profile, short STE-style summary, and summary with review praise and criticism. Personal ratings never enter the text.

The same 49 leave-one-book-out splits evaluate every trial. Neighbors use normalized vectors, 5 nearest titles, and a fixed distance temperature of 0.16. Pooled and fixed 75/25 book-screen estimates are also reported. Encoder choice uses book-only MAE. All trial results and exact embedding inputs are retained.

The original 414-story comparison is preserved at commit `584c03b9caaaaf1510410af61840022c74ecec10`. Its original vectors stay unchanged in this release. The current default is Nomic original descriptions with the tuned median neighbor head, selected through nested book-level validation.

To rebuild the expanded atlas, install `analysis/requirements.txt`, then run:

```sh
python analysis/island_expansion/build.py
python analysis/island_expansion/find_groups.py
python analysis/island_expansion/name_islands.py
python analysis/island_expansion/evaluate.py
python analysis/island_expansion/validate.py
```

The scripts use the frozen baseline and sourced genre lists in this repository. See `analysis/island_expansion/README.md` for the layout and nested validation protocols.

Set `LSPREFS_MODEL_CACHE` to reuse an existing FastEmbed cache. The first run otherwise downloads models into `.cache/models`. Nomic uses the `clustering:` task prefix. BGE uses unprefixed text for symmetric similarity.

Research files contain review source URLs. Missing review fields remain empty. Short sentences follow STE-100 writing principles; this project has not undergone a formal STE vocabulary audit.

## Open on a PC

The release package includes `LsPrefs.html`. Open it directly in a browser. It contains its scripts, data, and source pictures, so no local server or sign-in is needed. The source project remains in `LsPrefs/`.

## Story islands

Island mode uses UMAP and offers gentle, tight, and extra-ocean layouts. Compare the original collection, 50 additional books, or all 250 genre additions. Candidates and screen titles stay hidden by default. HDBSCAN groups and embedding-aligned names add coastlines and a clickable island guide. Ratings never define island positions; prediction distances use the original vectors.

## Explore the 250 genre books

The Atlas has a one-click `Explore 250 books` mode. It shows exactly the two added genre cohorts, using island colors and gray for books outside named groups. It selects the expanded UMAP fit. Returning to `My shelf` restores the previous selection, map, candidate visibility and rating heat settings.

Island cards include a description, a three-phrase word group, frequencies from the member profiles, representative titles, and a highlight action. Highlighting keeps all points on the map. `analysis/island_expansion/describe_islands.py` reproduces the word analysis: normalized word forms, contrastive TF-IDF, Nomic phrase/combination alignment, and coverage weighting. Descriptions are written from actual member summaries. The word report is retained as `island_word_report.json`. Personal ratings never choose these words.

## Density islands and L's book overlay

The expanded book explorer now uses DBSCAN on the displayed UMAP geometry. Its previous gray labels came from strict HDBSCAN leaf groups in 12 PCA dimensions; they did not mean a book was isolated on the visible map. The three UMAP layouts now each have their own DBSCAN memberships. Selection compares radii based on neighbor distances and min_samples 2–5, requires at least 90% coverage and no cluster above 35% of the corpus, and balances map silhouette with semantic coherence. All trial results are saved. No rating values are used. Default tight layout: 8 groups, 5 unassigned books across the combined 324-book map; only 2 of the 250 reference books are unassigned.

`Show L’s books` adds her 49 rated books as outlined stars and 25 wishlist books as hollow diamonds. Reference books remain circles. The toggle is on by default in the explorer; `My shelf` still restores the earlier personal view. Island coastlines follow unions of local point neighborhoods instead of a convex hull across empty gaps. Descriptions and contrastive phrase groups are refreshed for the actual density memberships.

Reproduce with `density_islands.py`, `describe_islands.py --density-only`, and `validate_density.py` from `analysis/island_expansion/`. Recommendation vectors, map coordinates and rating heads stay unchanged.

## Foreground books and readable island labels

The 250-book explorer starts with references blended into passive density clouds. Only L's 49 rated and 25 wishlist books are individually drawn and hit-tested. Her stars and hollow diamonds render above the coastlines. `Unblend discovery books` restores the 250 reference points, map hit testing, reference choices in the story selector, and reference example buttons. Reblending returns focus to L's books. Hiding L's books while blended leaves only the passive background.

Island labels use white callout boxes, connector lines and matching numbered anchor badges. Description cards carry the same numbers. Labels avoid other labels and foreground points, use 14px names, and support pointer and keyboard highlighting. Clustering, vectors, ratings and predictions are unchanged.

## Default favorites atlas

The page now opens the 250-book island explorer with L's book-rating heatmap on. Her 49 book ratings supply the local averages; candidate and wishlist books supply no ratings. L's foreground markers, blended references, numbered DBSCAN regions, book-only source, 6% radius, and heat outlier filtering are retained. Reference clouds become faint neutral context while heat is on so their genre colors do not compete with warm/cool ratings. Heat cells are softly blurred within the map frame for a smooth overlay. The heat and Unblend controls remain independent.

## Exact-name embedding search

`analysis/island_expansion/name_islands.py` refines the actual displayed names in three rounds. It embeds the name text itself using the same Nomic encoder and `clustering: ` prefix as the frozen book vectors. Candidates start as readable themes. Later rounds test variants of the leading names and words extracted from the island members. Names have at most five words; geographic words can appear only at the end. Candidate selection prioritizes its own centroid as the nearest one, then maximizes own cosine minus 0.2 times the strongest competing centroid cosine. It does not move the stories to fit a label.

`island_name_report.json` records the previous name, improvements, and round winners. `island_name_vectors.npz` keeps the tested exact-name vectors. Each card exposes its name cosine and nearest books under “How this name fits.” All 40 names across the personal and three density layouts pass the own-centroid check. Book records, recommendations, coordinates, memberships and heat values are unchanged.

After rebuilding memberships/word groups, run `name_islands.py`, `validate_names.py`, and `validate_density.py`. Set `LSPREFS_MODEL_CACHE` to the local model cache. ONNX runtime telemetry is disabled before inference; the encoder can use the cache with `HF_HUB_OFFLINE=1`.
