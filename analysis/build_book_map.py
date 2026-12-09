"""Build semantic vectors from model-authored book profiles, never from ratings.

Usage: pip install fastembed numpy pandas scikit-learn; python build_book_map.py
The first run downloads the named, publicly available embedding model.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from fastembed import TextEmbedding
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness

ROOT = Path(__file__).resolve().parent
MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
df = pd.read_csv(ROOT/'book_profiles.tsv', sep='\t')
assert len(df) == 74 and df.title.is_unique
texts = (df.genre + '. ' + df.profile).tolist()
path = ROOT/'book_embeddings.npy'
if path.exists():
    vectors = np.load(path)
else:
    model = TextEmbedding(model_name=MODEL, cache_dir=str(ROOT/'model_cache'), threads=2)
    vectors = np.array(list(model.embed(texts, batch_size=32)))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    np.save(path, vectors)
assert vectors.shape == (74, 384)
assert np.isfinite(vectors).all()
sim = vectors @ vectors.T
pca = PCA(n_components=2, random_state=42)
xy_pca = pca.fit_transform(vectors)
xy_tsne = TSNE(n_components=2, perplexity=12, metric='cosine',
               init='pca', learning_rate='auto', random_state=42,
               max_iter=1500, method='exact').fit_transform(vectors)
records = []
for i,row in df.iterrows():
    item = {k: (None if pd.isna(v) else v) for k,v in row.items()}
    item['id'] = i
    item['source_note'] = ('Tentative title: low resolution screenshot.'
                           if row.title in ['Anxious People','The Marriage Portrait'] else '')
    item['pca'] = xy_pca[i].round(5).tolist()
    item['tsne'] = xy_tsne[i].round(5).tolist()
    item['neighbors'] = [dict(id=int(j), cosine=round(float(sim[i,j]),4))
                         for j in np.argsort(-sim[i]) if j != i]
    records.append(item)
metrics = dict(model=MODEL, dimensions=384, total=74, read=49, wishlist=25,
               visible_ratings=int(df.rating.notna().sum()), embedding_input='genre + model-authored profile; title, author, status and rating excluded',
               pca_variance_explained=pca.explained_variance_ratio_.tolist(),
               tsne_perplexity=12, seed=42,
               tsne_trustworthiness_k5=float(trustworthiness(vectors,xy_tsne,n_neighbors=5,metric='cosine')),
               pca_trustworthiness_k5=float(trustworthiness(vectors,xy_pca,n_neighbors=5,metric='cosine')))
(ROOT/'book_map_data.json').write_text(json.dumps(dict(books=records,metrics=metrics),ensure_ascii=False,indent=2))
pd.DataFrame(sim,index=df.title,columns=df.title).to_csv(ROOT/'book_cosine_similarity.csv')
print(json.dumps(metrics,indent=2),flush=True)
for name in ['Ella Minnow Pea','Geek Love','Lakewood','The Correspondent','Anxious People']:
    i=df.index[df.title.eq(name)][0]
    print(name,[(df.iloc[j].title,round(float(sim[i,j]),3)) for j in np.argsort(-sim[i])[1:5]],flush=True)
