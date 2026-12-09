"""Rating-guided near/far Mahalanobis metric, with nested book-only evaluation.

All pair formation is restricted to training labels. Movies are a separately
normalized auxiliary task; cross-media score equality is never imposed.
"""
import json
import itertools
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

DIM=32
RNG=np.random.default_rng(20261207)
PROJECTION=np.linalg.qr(RNG.normal(size=(384,DIM)))[0]*np.sqrt(384/DIM)
PARAMETERS=list(itertools.product([1.,10.],[2,8],[.5,.9]))

def scatters(z,y):
    """Continuous pair weights: near exp(-(delta/.5)^2), far delta^2."""
    a,b=np.triu_indices(len(y),1)
    differences=z[a]-z[b]
    delta=np.abs(y[a]-y[b])
    near=np.exp(-(delta/.5)**2)
    far=delta**2
    def matrix(weights):
        return (differences.T*weights)@differences/max(float(weights.sum()),1e-12)
    return matrix(near),matrix(far)

def fit_metric(x,y,params,movie_scatter=None):
    alpha,components,beta=params
    z=x@PROJECTION
    close,far=scatters(z,y)
    if movie_scatter is not None:
        close=.75*close+.25*movie_scatter[0]
        far=.75*far+.25*movie_scatter[1]
    regularizer=alpha*max(float(np.trace(close))/DIM,1e-10)
    eigenvalues,vectors=eigh(far,close+regularizer*np.eye(DIM))
    transform=PROJECTION@vectors[:,-components:]
    mapped=x@transform
    # Match mean pairwise scale so beta has a meaningful mixture interpretation.
    semantic_spread=np.var(x,axis=0).sum()
    learned_spread=np.var(mapped,axis=0).sum()
    transform*=np.sqrt(semantic_spread/max(learned_spread,1e-12))
    return transform,beta,eigenvalues[-components:]

def distances(a,b):
    return np.maximum((a*a).sum(1)[:,None]+(b*b).sum(1)[None,:]-2*a@b.T,0.)

def predict(x,y,q,metric=None):
    dist=distances(q,x)
    if metric is not None:
        transform,beta,_=metric
        dist=(1-beta)*dist+beta*distances(q@transform,x@transform)
    order=np.argsort(dist,axis=1)[:,:5]
    near=np.take_along_axis(dist,order,axis=1)
    weights=np.exp(-(near-near.min(axis=1,keepdims=True))/.16)
    return (weights*y[order]).sum(1)/weights.sum(1)

def select_parameters(x,y,movie_scatter=None):
    splits=list(KFold(4,shuffle=True,random_state=31415).split(x))
    losses=[]
    for params in PARAMETERS:
        errors=[]
        for tr,te in splits:
            metric=fit_metric(x[tr],y[tr],params,movie_scatter)
            errors.extend(np.abs(predict(x[tr],y[tr],x[te],metric)-y[te]))
        losses.append(float(np.mean(errors)))
    return PARAMETERS[int(np.argmin(losses))],losses

def evaluate(x,y,movie_x,movie_y):
    movie_scatter=scatters(movie_x@PROJECTION,movie_y)
    predictions={name:[] for name in ['mean','semantic_knn','metric_books','metric_with_movies']}
    choices={name:[] for name in ['metric_books','metric_with_movies']}
    for i in range(len(y)):
        keep=np.arange(len(y))!=i;train=x[keep];scores=y[keep];query=x[i:i+1]
        predictions['mean'].append(float(scores.mean()))
        predictions['semantic_knn'].append(float(predict(train,scores,query)[0]))
        for name,aux in [('metric_books',None),('metric_with_movies',movie_scatter)]:
            params,_=select_parameters(train,scores,aux)
            choices[name].append(list(params))
            model=fit_metric(train,scores,params,aux)
            predictions[name].append(float(predict(train,scores,query,model)[0]))
        print('Held-out book',i+1,'/',len(y),flush=True)
    metrics={}
    for name,values in predictions.items():
        p=np.array(values)
        metrics[name]=dict(mae=float(np.abs(p-y).mean()),rmse=float(np.sqrt(((p-y)**2).mean())),spearman=float(spearmanr(y,p).statistic))
    return metrics,predictions,choices,movie_scatter

def fit_final(x,y,movie_scatter=None):
    params,losses=select_parameters(x,y,movie_scatter)
    metric=fit_metric(x,y,params,movie_scatter)
    return metric,dict(parameters=list(params),inner_mae=min(losses))

if __name__=='__main__':
    import pandas as pd
    root=Path(__file__).resolve().parent
    data=json.loads((root/'all_book_map_data.json').read_text())
    books=data['books'];ids=np.array([b['id'] for b in books if b['rating'] is not None])
    x_all=np.load(root/'all_book_embeddings.npy').astype(float)
    y=np.array([books[i]['rating'] for i in ids],float)
    movies=pd.read_csv(root/'movies_merged.csv')
    movie_x=np.load(root/'movie_embeddings.npy').astype(float)
    valid=movies.rating.notna().to_numpy()
    with threadpool_limits(limits=2):
        scores,predictions,choices,aux=evaluate(x_all[ids],y,movie_x[valid],movies.loc[valid,'rating'].to_numpy(float))
        finals={};configs={}
        for name,task in [('metric_books',None),('metric_with_movies',aux)]:
            metric,config=fit_final(x_all[ids],y,task)
            finals[name]=metric;configs[name]=config
            np.save(root/(name+'_transform.npy'),metric[0])
        results=dict(scores=scores,outer_folds=len(y),inner_folds=4,grid=[list(p) for p in PARAMETERS],
                     predictions=predictions,actual=y.tolist(),rated_book_ids=ids.tolist(),outer_choices=choices,
                     final_configs=configs,movie_count=len(movies),rated_movie_count=int(valid.sum()),
                     metric='Generalized eigenvector far/near scatter ratio with semantic distance mixture',
                     random_projection_dimension=DIM,movie_scatter_weight=.25,
                     note='Same-rating similarity is an imposed training objective, not independently discovered structure. Report book-level held-out predictions; related franchises/authors are not grouped in folds.')
        (root/'supervised_results.json').write_text(json.dumps(results,indent=2))
        frame=pd.DataFrame(dict(title=[books[i]['title'] for i in ids],actual=y,**predictions))
        frame.to_csv(root/'supervised_validation.csv',index=False)
    print(json.dumps(scores,indent=2),flush=True)
