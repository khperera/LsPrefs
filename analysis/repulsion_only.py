"""Ablation: no close-pair term, additive positive distance expansion only."""
import json,itertools
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
from supervised_metric import PROJECTION,scatters,distances

PARAMETERS=list(itertools.product([2,8],[.25,1.,3.]))

def fit(x,y,params,movie_scatter=None):
    components,strength=params
    far=scatters(x@PROJECTION,y)[1]
    if movie_scatter is not None:far=.75*far+.25*movie_scatter
    # Fixed orthonormal directions maximize far scatter at a bounded scale.
    # No close-pair scatter and no attraction objective appear here.
    values,vectors=eigh(far)
    transform=PROJECTION@vectors[:,-components:]
    mapped=x@transform
    transform*=np.sqrt(np.var(x,axis=0).sum()/max(np.var(mapped,axis=0).sum(),1e-12))
    return transform,strength

def predict(x,y,q,model):
    transform,strength=model
    # The additive term is nonnegative: no pair becomes absolutely closer.
    dist=distances(q,x)+strength*distances(q@transform,x@transform)
    order=np.argsort(dist,axis=1)[:,:5]
    near=np.take_along_axis(dist,order,axis=1)
    # Compensate for the overall expected expansion, so kernel sharpness is fair.
    weights=np.exp(-(near-near.min(axis=1,keepdims=True))/(.16*(1+strength)))
    return (weights*y[order]).sum(1)/weights.sum(1)

def select(x,y,aux=None):
    splits=list(KFold(4,shuffle=True,random_state=31415).split(x));losses=[]
    for params in PARAMETERS:
        errors=[]
        for tr,te in splits:
            model=fit(x[tr],y[tr],params,aux)
            errors.extend(np.abs(predict(x[tr],y[tr],x[te],model)-y[te]))
        losses.append(float(np.mean(errors)))
    return PARAMETERS[int(np.argmin(losses))],min(losses)

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    old=json.loads((root/'supervised_results.json').read_text())
    ids=np.array(old['rated_book_ids']);X=np.load(root/'all_book_embeddings.npy').astype(float);x=X[ids];y=np.array(old['actual'])
    movies=pd.read_csv(root/'movies_merged.csv');movie_x=np.load(root/'movie_embeddings.npy').astype(float)
    keep=movies.rating.notna().to_numpy()
    aux=scatters(movie_x[keep]@PROJECTION,movies.loc[keep,'rating'].to_numpy(float))[1]
    predictions={k:[] for k in ['repulsion_books','repulsion_with_movies']};choices={k:[] for k in predictions}
    with threadpool_limits(limits=2):
        for i in range(len(y)):
            tr=np.arange(len(y))!=i
            for name,task in [('repulsion_books',None),('repulsion_with_movies',aux)]:
                params,_=select(x[tr],y[tr],task);choices[name].append(list(params))
                predictions[name].append(float(predict(x[tr],y[tr],x[i:i+1],fit(x[tr],y[tr],params,task))[0]))
        results=dict(predictions=predictions,actual=y.tolist(),rated_book_ids=ids.tolist(),scores={},final_configs={},outer_choices=choices,
                     grid=[list(p) for p in PARAMETERS],outer_folds=len(y),inner_folds=4,
                     note='Repulsion-only additive squared-distance expansion. Equal-rating pairs have zero objective weight. No close-pair attraction is fitted. Original distances are a strict lower bound; temperature is scaled to compensate for expected expansion.')
        for name,task in [('repulsion_books',None),('repulsion_with_movies',aux)]:
            p=np.array(predictions[name]);results['scores'][name]=dict(mae=float(np.abs(p-y).mean()),rmse=float(np.sqrt(((p-y)**2).mean())),spearman=float(spearmanr(y,p).statistic))
            params,inner=select(x,y,task);model=fit(x,y,params,task)
            results['final_configs'][name]=dict(parameters=[0,params[0],params[1]],components=params[0],strength=params[1],inner_mae=inner,distance_mode='additive_repulsion')
            np.save(root/(name+'_transform.npy'),model[0])
        (root/'repulsion_results.json').write_text(json.dumps(results,indent=2))
        pd.DataFrame(dict(title=[json.loads((root/'all_book_map_data.json').read_text())['books'][i]['title'] for i in ids],actual=y,**predictions)).to_csv(root/'repulsion_validation.csv',index=False)
    print(json.dumps(results['scores'],indent=2))
