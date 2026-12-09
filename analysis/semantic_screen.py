"""Semantic-only cross-media neighbor regression; no metric or encoder fitting."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from scipy.stats import spearmanr
from supervised_metric import predict
from threadpoolctl import threadpool_limits

root=Path(__file__).resolve().parent
old=json.loads((root/'supervised_results.json').read_text());ids=np.array(old['rated_book_ids'])
X=np.load(root/'all_book_embeddings.npy').astype(float);x=X[ids];y=np.array(old['actual'])
movies=pd.read_csv(root/'movies_merged.csv');screenX=np.load(root/'movie_embeddings.npy').astype(float)
keep=movies.rating.notna().to_numpy();screenX=screenX[keep];screenY=movies.loc[keep,'rating'].to_numpy(float)
weights=[0.,.1,.25,.5,.75,1.]
predictions={name:[] for name in ['semantic_knn','semantic_pooled','semantic_balanced']};choices=[]

def blend_predict(train,scores,query,w):
    b=predict(train,scores,query)
    s=predict(screenX,screenY,query)
    # Only global rating-scale offset is calibrated; no test score is used.
    s=s+scores.mean()-screenY.mean()
    return (1-w)*b+w*s

def choose(train,scores):
    splits=list(KFold(4,shuffle=True,random_state=31415).split(train));errors=[]
    for w in weights:
        diffs=[]
        for tr,te in splits:diffs.extend(np.abs(blend_predict(train[tr],scores[tr],train[te],w)-scores[te]))
        errors.append(float(np.mean(diffs)))
    return weights[int(np.argmin(errors))],min(errors)

with threadpool_limits(limits=2):
    for i in range(len(y)):
        tr=np.arange(len(y))!=i;train=x[tr];scores=y[tr];query=x[i:i+1]
        predictions['semantic_knn'].append(float(predict(train,scores,query)[0]))
        predictions['semantic_pooled'].append(float(predict(np.vstack([train,screenX]),np.r_[scores,screenY],query)[0]))
        w,_=choose(train,scores);choices.append(w)
        predictions['semantic_balanced'].append(float(blend_predict(train,scores,query,w)[0]))
    final_w,inner_mae=choose(x,y)
    candidate_scores=dict(book_only=predict(x,y,X).round(4).tolist(),
                          pooled=predict(np.vstack([x,screenX]),np.r_[y,screenY],X).round(4).tolist(),
                          balanced=blend_predict(x,y,X,final_w).round(4).tolist())
scores={}
for name,values in predictions.items():
    p=np.array(values);scores[name]=dict(mae=float(np.abs(p-y).mean()),rmse=float(np.sqrt(((p-y)**2).mean())),spearman=float(spearmanr(y,p).statistic))
out=dict(scores=scores,predictions=predictions,actual=y.tolist(),rated_book_ids=ids.tolist(),weights=weights,outer_blend_weights=choices,
         final_blend_weight=final_w,inner_mae=inner_mae,candidate_scores=candidate_scores,book_count=len(y),screen_count=len(screenY),
         note='All vectors and distances unchanged. Same outer leave-one-book-out folds for all scored books. Raw pooled 5NN has no media balancing or score calibration. Balanced blend uses separate 5NN regressors, book training mean minus screen mean as an offset, and movie weight selected in inner four-fold book validation. No LLM/metric fitting.')
(root/'semantic_screen_results.json').write_text(json.dumps(out,indent=2))
pd.DataFrame(dict(title=[json.loads((root/'all_book_map_data.json').read_text())['books'][i]['title'] for i in ids],actual=y,**predictions)).to_csv(root/'semantic_screen_validation.csv',index=False)
print(json.dumps(scores,indent=2));print('Final screen blend weight',final_w);print('Outer weights',dict(zip(*np.unique(choices,return_counts=True))))
