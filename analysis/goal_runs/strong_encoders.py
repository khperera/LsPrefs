"""Screen stronger frozen encoders on held-out books before cross-media work."""
import os,sys,json,time,hashlib
from pathlib import Path
import numpy as np
from fastembed import TextEmbedding
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'analysis'))
from compare_embeddings import normalize,predict,ids,y
models={'qwen3':'Qwen/Qwen3-Embedding-0.6B-Q','arctic_m':'snowflake/snowflake-arctic-embed-m'}
results=[]
for key,name in models.items():
 try:
  print('Loading',name,flush=True);m=TextEmbedding(model_name=name,cache_dir=os.environ['LSPREFS_MODEL_CACHE'],threads=2)
  for fmt in ['summary','reception']:
   texts=json.loads((ROOT/'analysis'/f'embedding_inputs_{fmt}.json').read_text())[:124];digest=hashlib.sha256(json.dumps(texts,ensure_ascii=False).encode()).hexdigest();path=ROOT/'analysis/goal_runs'/f'{key}_{fmt}_books.npz'
   if path.exists():X=np.load(path)['vectors']
   else:
    started=time.time();X=normalize(np.array(list(m.embed(texts,batch_size=4)),dtype=np.float32));np.savez_compressed(path,vectors=X,input_sha=digest);print('Embedded',key,fmt,round(time.time()-started,1),'seconds',flush=True)
   preds=[]
   for i,j in enumerate(ids):
    keep=np.arange(len(ids))!=i;preds.append(float(predict(X[ids[keep]],y[keep],X[j:j+1])[0]))
   result=dict(model=name,key=key,format=fmt,input_sha=digest,predictions=preds,actual=y.tolist(),mae=float(np.mean(np.abs(np.array(preds)-y))));results.append(result);print(key,fmt,result['mae'],flush=True)
   (ROOT/'analysis/goal_runs/strong_encoder_results.json').write_text(json.dumps(results,indent=2))
  del m
 except Exception as e:
  print('MODEL FAILURE',key,type(e).__name__,str(e)[:500],flush=True)
