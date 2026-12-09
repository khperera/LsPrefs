import json
from pathlib import Path
root=Path(__file__).resolve().parent
p=json.loads((root/'supervised_map_data.json').read_text())
names={'mean':'Mean-rating baseline','semantic_knn':'Semantic, books only','semantic_pooled':'Semantic, books + screen pooled','semantic_balanced':'Semantic, balanced book + screen','metric_books':'Pull + push, books','metric_with_movies':'Pull + push, books + screen','repulsion_books':'Repulsion only, books','repulsion_with_movies':'Repulsion only, books + screen'}
rows=['| Variant | MAE (stars) | RMSE | Spearman |','|---|---:|---:|---:|']
for key,name in names.items():
    s=p['validation']['scores'][key]
    corr='Not informative' if key=='mean' else f"{s['spearman']:.6f}"
    rows.append(f"| {name} | {s['mae']:.6f} | {s['rmse']:.6f} | {corr} |")
s=(root/'README-current.template.md').read_text().replace('{{RATED_COUNT}}',str(p['validation']['outer_folds'])).replace('{{SCREEN_WEIGHT}}',str(p['semantic_screen']['final_blend_weight'])).replace('{{RESULTS_TABLE}}','\n'.join(rows))
(root/'README-book-map.md').write_text(s)
