"""Compare frozen encoders and text formats on the same held-out ratings.
No personal ratings, titles, creators, or shelf labels enter the encoder.
Run from the project root after research/*_output.json is complete.
"""
import json,hashlib,time,argparse,re,os
from pathlib import Path
import numpy as np
from fastembed import TextEmbedding
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE,trustworthiness
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]; CACHE=Path(os.environ.get('LSPREFS_MODEL_CACHE',ROOT/'.cache/models'))
payload=json.loads((ROOT/'dist/data/leandra.json').read_text());books=payload['books'];n=len(books)
MODELS={'minilm':'sentence-transformers/all-MiniLM-L6-v2','bge_small':'BAAI/bge-small-en-v1.5','bge_base':'BAAI/bge-base-en-v1.5','nomic':'nomic-ai/nomic-embed-text-v1.5-Q'}
def normalize(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
def predict(x,y,q):
 dist=np.maximum(2-2*q@x.T,0);order=np.argsort(dist,axis=1)[:,:5];near=np.take_along_axis(dist,order,axis=1);w=np.exp(-(near-near.min(1,keepdims=True))/.16);return np.sum(w*y[order],1)/w.sum(1)
ids=np.array([b['id'] for b in books if b['kind']=='Book' and b['rating'] is not None]);screen=np.array([b['id'] for b in books if b['kind']!='Book' and b['rating'] is not None]);y=np.array([books[i]['rating'] for i in ids]);sy=np.array([books[i]['rating'] for i in screen])
def evaluate(X):
 preds={'book_only':[],'pooled':[],'balanced':[]};mean=[]
 for i in range(len(ids)):
  keep=np.arange(len(ids))!=i;x=X[ids[keep]];yy=y[keep];q=X[ids[i:i+1]]
  bp=predict(x,yy,q)[0];sp=predict(X[screen],sy,q)[0]+yy.mean()-sy.mean()
  preds['book_only'].append(float(bp));preds['pooled'].append(float(predict(np.vstack([x,X[screen]]),np.r_[yy,sy],q)[0]));preds['balanced'].append(float(.75*bp+.25*sp));mean.append(float(yy.mean()))
 metrics={k:dict(mae=float(np.mean(np.abs(np.array(p)-y))),rmse=float(np.sqrt(np.mean((np.array(p)-y)**2))),spearman=float(spearmanr(y,p).statistic)) for k,p in preds.items()}
 screen_preds=[]
 for i in range(len(screen)):
  keep=np.arange(len(screen))!=i;screen_preds.append(float(predict(X[screen[keep]],sy[keep],X[screen[i:i+1]])[0]))
 return dict(scores=metrics,predictions=preds,actual=y.tolist(),rated_book_ids=ids.tolist(),screen_mae=float(np.mean(np.abs(sy-screen_preds))),screen_predictions=screen_preds,baseline_mae=float(np.mean(np.abs(y-mean))))
def load_notes():
 notes={}
 for p in (ROOT/'research').glob('*_output.json'):
  for row in json.loads(p.read_text()):notes[row['id']]=row
 assert len(notes)==n,(len(notes),n)
 return notes
def formats(notes):
 return {'original':[b['genre']+'. '+b['profile'] for b in books],
 'summary':[b['genre']+'. Summary: '+notes[b['id']]['summary'] for b in books],
 'reception':[b['genre']+'. Summary: '+notes[b['id']]['summary']+((' Common praises: '+notes[b['id']]['praises']) if notes[b['id']].get('praises') else '')+((' Common criticisms: '+notes[b['id']]['criticisms']) if notes[b['id']].get('criticisms') else '') for b in books]}
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--formats',nargs='+',default=['original','summary','reception']);args=parser.parse_args();notes=load_notes();texts=formats(notes);results=[]
 for fmt,rows in texts.items():(ROOT/'analysis'/f'embedding_inputs_{fmt}.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
 for key,name in MODELS.items():
  model=None
  for fmt in args.formats:
   txt=texts[fmt];digest=hashlib.sha256(json.dumps(txt,ensure_ascii=False).encode()).hexdigest();file=ROOT/'analysis'/f'embeddings_{key}_{fmt}.npz'
   if file.exists() and str(np.load(file)['input_sha'])==digest:X=np.load(file)['vectors'];elapsed=None
   else:
    if model is None:model=TextEmbedding(model_name=name,cache_dir=str(CACHE),threads=2)
    inp=['clustering: '+t for t in txt] if key=='nomic' else txt
    started=time.time();hashes=np.array([hashlib.sha256(t.encode()).hexdigest() for t in txt]);old=np.load(file) if file.exists() else None
    if old is not None and 'row_hashes' in old and len(old['vectors'])==len(txt):
     changed=np.flatnonzero(hashes!=old['row_hashes']);X=old['vectors'].copy()
     if len(changed):X[changed]=normalize(np.array(list(model.embed([inp[i] for i in changed],batch_size=16)),dtype=np.float32))
    else:X=normalize(np.array(list(model.embed(inp,batch_size=16)),dtype=np.float32))
    elapsed=time.time()-started
    np.savez_compressed(file,vectors=X,input_sha=digest,row_hashes=np.array([hashlib.sha256(t.encode()).hexdigest() for t in txt]))
   assert X.shape[0]==n and np.isfinite(X).all()
   with threadpool_limits(limits=2):ev=evaluate(X)
   result=dict(key=key,model=name,format=fmt,dimensions=X.shape[1],input_sha256=digest,seconds=elapsed,**ev);results.append(result)
   print(key,fmt,{k:round(v['mae'],4) for k,v in ev['scores'].items()},'screen',round(ev['screen_mae'],4),flush=True)
  del model
 (ROOT/'analysis/embedding_comparison.json').write_text(json.dumps(dict(results=results,book_count=len(ids),screen_count=len(screen),k=5,temperature=.16,screen_blend=.25,protocol='Leave one rated book out. Fixed 5-neighbor regressor and fixed 75/25 balanced blend. Identical splits for all encoders and input formats. Encoder and semantic coordinates are never fitted to personal ratings. Model comparison is exploratory selection; all trial scores are retained.'),indent=2))
if __name__=='__main__':main()
