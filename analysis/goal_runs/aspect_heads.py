"""Test label-free story aspect axes with nested supervised rating heads."""
import sys,json,os,itertools
from pathlib import Path
import numpy as np
from fastembed import TextEmbedding
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'analysis'))
from compare_embeddings import ids,y,normalize
axes=[('pace','A fast-paced story with urgent action and rapid plot developments.','A slow-paced story with quiet reflection and gradual developments.'),('hope','A hopeful, optimistic story with emotional warmth and human connection.','A bleak, pessimistic story with despair and alienation.'),('characters','A character-driven story with complex relationships and psychological development.','A plot-driven story focused on events rather than character development.'),('prose','Clear, accessible prose and straightforward storytelling.','Dense, difficult prose with complex language and literary experimentation.'),('emotion','An emotionally moving story about love, grief, family, and belonging.','An intellectually detached story focused on concepts and abstract ideas.'),('twists','An intricate mystery full of surprises, revelations, and plot twists.','An ordinary slice-of-life story with few surprises or dramatic events.'),('logic','A carefully constructed plot with plausible motivations and a satisfying resolution.','An implausible plot with contrived twists, plot holes, and a weak ending.'),('science','Hard science fiction focused on technical problems, engineering, and scientific accuracy.','Speculative fiction with little interest in technical or scientific details.'),('surreal','A bizarre, surreal story full of impossible events and uncanny transformations.','A realistic story grounded in ordinary everyday life.'),('humor','A funny story with sharp wit, absurd situations, and dark comedy.','A solemn story with a serious tone and little humor.'),('family','A warm story about found family, friendship, teamwork, and mutual support.','A story about isolation, betrayal, selfishness, and fractured relationships.'),('satire','A socially critical satire about power, institutions, class, and injustice.','An escapist adventure focused on entertainment rather than social criticism.'),('violence','A brutal, graphic story with cruelty, gore, and disturbing violence.','A gentle story with little violence or disturbing content.'),('likability','An engaging story with lovable, sympathetic characters to root for.','A story centered on abrasive, unpleasant, unsympathetic characters.'),('ending','A story with a clear, complete, satisfying ending.','A deliberately ambiguous story with an unresolved, open ending.'),('scope','A sprawling epic with many characters, long timelines, and detailed world-building.','A focused, intimate story with a small cast and a limited setting.'),('structure','A nonlinear narrative with multiple perspectives, timelines, and nested stories.','A linear narrative told in chronological order from one perspective.'),('dialogue','A story driven by lively dialogue, banter, and conversation.','A story driven by descriptive passages and external action.'),('message','A heavy-handed story that repeatedly explains its moral message.','A subtle story that lets readers form their own interpretations.'),('trauma','A dark story about abuse, trauma, mental illness, and recovery.','A lighthearted story about joy, pleasure, and ordinary everyday concerns.'),('romance','A romantic story about attraction, desire, and a developing love relationship.','A story with little romance and no central love relationship.'),('horror','An unsettling horror story designed to create fear, dread, and tension.','A comforting story designed to entertain without frightening the audience.'),('magic','A fantasy story about magic, supernatural beings, and invented worlds.','A realistic story without magic or supernatural elements.'),('quality','An original, inventive story praised for memorable characters and strong execution.','A derivative, predictable story criticized for weak characters and poor execution.')]
features={}
for key,name in [('bge_small','BAAI/bge-small-en-v1.5'),('nomic','nomic-ai/nomic-embed-text-v1.5-Q')]:
 m=TextEmbedding(model_name=name,cache_dir=os.environ['LSPREFS_MODEL_CACHE'],threads=2);texts=[t for _,a,b in axes for t in [a,b]];texts=['clustering: '+t for t in texts] if key=='nomic' else texts;A=normalize(np.array(list(m.embed(texts,batch_size=16))));directions=normalize(A[::2]-A[1::2]);del m
 for fmt in ['original','summary','reception']:
  X=np.load(ROOT/'analysis'/f'embeddings_{key}_{fmt}.npz')['vectors'];features[key+'_'+fmt]=X@directions.T
features['all']=np.concatenate(list(features.values()),axis=1)
np.savez_compressed(ROOT/'analysis/goal_runs/aspect_features.npz',**features);(ROOT/'analysis/goal_runs/aspect_axes.json').write_text(json.dumps(axes,indent=2))
configs=[]
for space in features:
 for alpha in [.01,.1,1,10,100,1000]:configs.append(dict(family='ridge',space=space,alpha=alpha))
 for C,epsilon in itertools.product([.1,1,10],[.1,.4]):configs.append(dict(family='svr',space=space,C=C,epsilon=epsilon))
 for depth,leaf in itertools.product([2,4,None],[3,6]):configs.append(dict(family='trees',space=space,depth=depth,leaf=leaf))
def pred(c,tr,te):
 X=features[c['space']][ids];scale=StandardScaler().fit(X[tr]);a=scale.transform(X[tr]);b=scale.transform(X[te]);yy=y[tr]
 if c['family']=='ridge':model=Ridge(alpha=c['alpha'])
 elif c['family']=='svr':model=SVR(C=c['C'],epsilon=c['epsilon'],kernel='rbf')
 else:model=ExtraTreesRegressor(n_estimators=64,max_depth=c['depth'],min_samples_leaf=c['leaf'],random_state=42,n_jobs=1)
 return np.clip(model.fit(a,yy).predict(b),.5,5)
preds=np.zeros((len(configs),len(y)));losses=np.zeros_like(preds)
with threadpool_limits(limits=2):
 for i in range(len(y)):
  tr=np.flatnonzero(np.arange(len(y))!=i);splits=[(tr[a],tr[b]) for a,b in KFold(4,shuffle=True,random_state=31415).split(tr)]
  for k,c in enumerate(configs):
   loss=sum(np.abs(pred(c,a,b)-y[b]).sum() for a,b in splits)/len(tr);losses[k,i]=loss;preds[k,i]=pred(c,tr,np.array([i]))[0]
  if i%5==0:print('Aspect outer',i+1,'/',len(y),flush=True)
choice=losses.argmin(0);p=preds[choice,np.arange(len(y))];out=dict(protocol='49 outer leave-one-book-out folds; all scaling and model/feature selection inside four inner training folds. Aspect axes are predefined semantic contrasts; no labels entered their embeddings.',configs=configs,actual=y.tolist(),predictions=p.tolist(),choices=choice.tolist(),nested_mae=float(np.abs(p-y).mean()),all_predictions=preds.tolist(),inner_mae=losses.tolist())
(ROOT/'analysis/goal_runs/aspect_head_results.json').write_text(json.dumps(out,indent=2));print('ASPECT NESTED',out['nested_mae'],flush=True)
