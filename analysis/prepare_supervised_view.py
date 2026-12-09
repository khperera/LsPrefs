import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE,trustworthiness
from threadpoolctl import threadpool_limits
from supervised_metric import distances

root=Path(__file__).resolve().parent
base=json.loads((root/'all_book_map_data.json').read_text())
results=json.loads((root/'supervised_results.json').read_text())
repulsion=json.loads((root/'repulsion_results.json').read_text())
for key in ['scores','predictions','final_configs','outer_choices']:
    results[key].update(repulsion[key])
results['repulsion_settings']=dict(grid=repulsion['grid'],note=repulsion['note'])
semantic_screen=json.loads((root/'semantic_screen_results.json').read_text())
for key in ['scores','predictions']:results[key].update(semantic_screen[key])
results['semantic_screen_settings']=dict(final_blend_weight=semantic_screen['final_blend_weight'],note=semantic_screen['note'])
catalog=pd.read_csv(root/'movies_catalog.csv')
movies=pd.read_csv(root/'movies_merged.csv').fillna('')
X=np.vstack([np.load(root/'all_book_embeddings.npy'),np.load(root/'movie_embeddings.npy')]).astype(float)
books=base['books']
for book in books:
    book['kind']='Book';book.pop('neighbors',None);book['spaces']={};book['neighbors_by_space']={}
for j,row in movies.iterrows():
    year=row.year
    if year!='':year=str(int(float(year)))
    books.append(dict(id=124+j,title=row.title,author='Film / TV'+(' · '+year if year else ''),kind='Film / TV',status='Screen',
                      rating=float(row.rating) if row.rating!='' else None,genre=row.genre,profile=row.description,
                      source=row.source,notes=row.notes,title_tentative=False,public_rating=None,
                      spaces={},neighbors_by_space={}))
assert len(books)==len(X)
rated=np.array([b['id'] for b in books if b['rating'] is not None])
original_targets=[]
seed=base['metrics']['target_seed_titles']
target=np.load(root/'literary_target.npy');direction=np.load(root/'wackiness_direction.npy')
for lam in np.arange(0,.601,.05):
    q=target+lam*direction;q/=np.linalg.norm(q);original_targets.append(q)
Q=np.array(original_targets)
queries=[dict(strength=round(float(i*.05),2),spaces={}) for i in range(13)]
view_metrics={}
for name in ['semantic','metric_books','metric_with_movies','repulsion_books','repulsion_with_movies']:
    if name=='semantic':Z=X;ZQ=Q
    else:
        transform=np.load(root/(name+'_transform.npy'))
        beta=results['final_configs'][name]['parameters'][2]
        if name.startswith('repulsion'):
            Z=np.hstack([X,np.sqrt(beta)*(X@transform)])
            ZQ=np.hstack([Q,np.sqrt(beta)*(Q@transform)])
        else:
            Z=np.hstack([np.sqrt(1-beta)*X,np.sqrt(beta)*(X@transform)])
            ZQ=np.hstack([np.sqrt(1-beta)*Q,np.sqrt(beta)*(Q@transform)])
    with threadpool_limits(limits=2):
        # Fit the display axes to books, keeping the movie majority from defining them.
        pca=PCA(2,random_state=42).fit(Z[:124]);pca_xy=pca.transform(Z);qxy=pca.transform(ZQ)
        tsne=TSNE(2,perplexity=24,init='pca',learning_rate='auto',metric='euclidean',random_state=42,max_iter=1500,method='barnes_hut').fit_transform(Z)
        distance=distances(Z,Z)
    for i,b in enumerate(books):
        b['spaces'][name]=dict(pca=pca_xy[i].round(5).tolist(),tsne=tsne[i].round(5).tolist())
        order=sorted([j for j in rated if j!=i],key=lambda j:distance[i,j])[:5]
        b['neighbors_by_space'][name]=[dict(id=int(j),distance=round(float(np.sqrt(distance[i,j])),4)) for j in order]
    qdistance=np.sqrt(distances(ZQ,Z))
    candidate_ids=[b['id'] for b in books if b['status']=='Candidate']
    for i,q in enumerate(queries):q['spaces'][name]=dict(pca=qxy[i].round(5).tolist(),distances={str(j):round(float(qdistance[i,j]),5) for j in candidate_ids})
    book_ids=np.array(results['rated_book_ids']);yr=np.array(results['actual']);a,b=np.triu_indices(len(book_ids),1)
    d=distance[book_ids[a],book_ids[b]];delta=np.abs(yr[a]-yr[b]);close=delta<=.5;far=delta>=1.5
    ratio=float(d[far].mean()/d[close].mean())
    view_metrics[name]=dict(pca_variance_explained=pca.explained_variance_ratio_.tolist(),
                            in_sample_far_close_squared_distance_ratio=ratio,
                            tsne_trustworthiness_k5=float(trustworthiness(Z,tsne,n_neighbors=5)))
    print(name,view_metrics[name],flush=True)
metric_names=['semantic_knn','metric_books','metric_with_movies','repulsion_books','repulsion_with_movies']
best=min(metric_names,key=lambda n:results['scores'][n]['mae'])
default='semantic' if best=='semantic_knn' else best
payload=dict(books=books,queries=queries,metrics=base['metrics'],view_metrics=view_metrics,validation=results,
             catalog_count=len(catalog),mapped_screen_count=len(movies),unmapped_screen_count=len(catalog)-len(movies),default_space=default,
             semantic_screen=semantic_screen)
payload['metrics']['total']=len(books)
(root/'supervised_map_data.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2))
print('Default by held-out book MAE:',default,flush=True)
