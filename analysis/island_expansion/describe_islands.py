"""Contrastive phrase groups from actual member descriptions, checked in Nomic space."""
import os,json,itertools,re,sys
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer,ENGLISH_STOP_WORDS
from sklearn.preprocessing import normalize
from fastembed import TextEmbedding
ROOT=Path(__file__).resolve().parents[2];p=json.loads((ROOT/'dist/data/leandra.json').read_text());bs=p['books'];X=np.load(Path(__file__).parent/'nomic_original.npz')['vectors'];groups=p['islands']['groups']
group_sets=([('semantic',groups)] if '--density-only' not in sys.argv else [])+[(view,data['groups']) for view,data in p.get('density_islands',{}).get('views',{}).items()]
model=TextEmbedding(model_name='nomic-ai/nomic-embed-text-v1.5-Q',cache_dir=os.environ['LSPREFS_MODEL_CACHE'],threads=2)
stop=set(ENGLISH_STOP_WORDS)|{'story','stories','novel','book','books','characters','character','follows','follows','new','young','man','woman','people','fiction','literary','film','drama','century','set','account','narrative','world','lives','life','becomes','become','explores','traces','work','time','years','finds','find','writer','writes','author','named','combines','examines','way','takes','comes','must','turns','reveals','moves','tells','series','forms','sees','discovers','asks','emerges','long','known','tale','focuses','shapes','unfolds','returns','begins','takes','day','days','dark','human'}
stop.update({'recalls','recounts','growing','presence','encounter','uncovers','hastings','sherlock','poirot','hercule','philip','marlowe','bella','edward','willy','wonka','mexico','angeles','leaves','artificial','religious','personalities','program','group','events','age','darkly','unsettling','dangerous','faces','seeks','falls','describes','holmes','beetlejuice','arctic','public'})
aliases={'intimate':'intimacy','wealthy':'wealth','magical':'magic','kingdoms':'kingdom','dragons':'dragon','detectives':'detective','investigates':'investigation','investigate':'investigation','investigating':'investigation','memories':'memory','relationships':'relationship','families':'family','criminals':'criminal','monsters':'monster','societies':'society','communities':'community','scientific':'science','ecological':'ecology','evolutionary':'evolution','animated':'animation','comedies':'comedy','political':'politics','comic':'humor'}
def normalize_text(text):
 return re.sub(r'\b[a-zA-Z]+\b',lambda m:aliases.get(m.group(0).lower(),m.group(0).lower()),text)
descriptions={
0:'People face uncanny forces, haunted places, and threats they cannot fully explain. Fear grows through isolation, violence, and loss of control.',
1:'Magic and political power shape kingdoms and communities. Characters choose their loyalties while facing war, duty, and questions of identity.',
2:'Writers look back on childhood, family, identity, and loss. Personal memories show how they survive hardship and define their own lives.',
3:'Love crosses differences in class, work, health, or time. Secrets and past wounds complicate the relationships.',
4:'A hidden crime leaves clues, suspects, and conflicting accounts. Investigators reconstruct events to uncover who acted and why.',
5:'Science and history explain how living systems and human institutions change. These books trace discoveries, resources, conflict, and the effects of power.',
6:'Unfamiliar worlds test human societies. Alien contact, new technology, climate threats, and political control shape struggles over survival and freedom.',
7:'Families, outsiders, and communities face loss, social pressure, and the need to belong. The stories mix private lives with wider social change.',
8:'Detectives and criminals move through murder, corruption, and blackmail. Money and divided loyalties make trust dangerous.',
9:'Fantasy worlds connect magic with family, identity, and growing up. Animation, music, and odd humor often lighten the adventure.',
10:'Romance, friendship, and social pressure drive stories about relationships. Comedy mixes with loss, class, and difficult choices.',
11:'Threats range from killers and monsters to traps, disasters, and hostile systems. Survival, suspense, and sudden reversals connect this broad group.',
12:'People seek success or belonging while family, ambition, and public life create pressure. Drama and satire expose personal and social conflict.'}
for set_name,groups in group_sets:
 for kind in ['Book','Film / TV']:
  kindgroups=[g for g in groups if g['kind']==kind]
  if not kindgroups:continue
  corpus=np.array([b['id'] for b in bs if b['kind']==kind]);kindgroups=[g for g in groups if g['kind']==kind];centers=normalize(np.array([X[g['member_ids']].mean(0) for g in kindgroups]));tf=TfidfVectorizer(stop_words=sorted(stop),ngram_range=(1,2),min_df=1,max_df=.75,token_pattern=r'(?u)\b[a-zA-Z][a-zA-Z\-]{2,}\b');M=tf.fit_transform([normalize_text(bs[i]['profile']) for i in corpus]);terms=tf.get_feature_names_out();present=M>0
  for gi,g in enumerate(kindgroups):
   inside=np.isin(corpus,g['member_ids']);count=np.asarray(present[inside].sum(0)).ravel();rest=np.asarray(present[~inside].mean(0)).ravel();freq=count/inside.sum();contrast=np.asarray(M[inside].mean(0)).ravel()-.65*np.asarray(M[~inside].mean(0)).ravel();eligible=(count>=(1 if inside.sum()<4 else 2))&(freq>=.10);rank=np.argsort(-np.where(eligible,contrast,-np.inf));candidates=[int(i) for i in rank[:60] if eligible[i] and contrast[i]>0][:36];phrases=[terms[i] for i in candidates]
   V=normalize(np.array(list(model.embed(['clustering: A story about '+t+'.' for t in phrases],batch_size=16))));alignment=V@centers[gi];other=np.max(V@np.delete(centers,gi,axis=0).T,axis=1);sc=alignment-.55*other+.35*freq[candidates]+.05*np.log1p(freq[candidates]/np.maximum(rest[candidates],.01));order=np.argsort(-sc);chosen=[]
   for j in order:
    word=phrases[j]
    if any(set(word.split())&set(phrases[k].split()) for k in chosen):continue
    chosen.append(int(j))
    if len(chosen)==9:break
   # Score whole combinations, rather than assembling only the individually closest words.
   sets=list(itertools.combinations(chosen[:8],min(3,len(chosen))));texts=['Stories about '+', '.join(phrases[j] for j in row)+'.' for row in sets];CV=normalize(np.array(list(model.embed(['clustering: '+t for t in texts],batch_size=16))));cs=CV@centers[gi]-.55*np.max(CV@np.delete(centers,gi,axis=0).T,axis=1);cs+=np.array([.22*np.mean([freq[candidates[j]] for j in row])+.12*np.min([freq[candidates[j]] for j in row]) for row in sets]);best=int(np.argmax(cs));bestset=list(sets[best]);ordered=bestset+[j for j in chosen if j not in bestset]
   words=[dict(phrase=phrases[j],book_count=int(count[candidates[j]]),member_count=int(inside.sum()),coverage=round(float(freq[candidates[j]]),4),alignment=round(float(alignment[j]),5),contrast=round(float(sc[j]),5)) for j in ordered[:7]]
   g.update(description=g.get('description') or descriptions.get(g.get('semantic_template',g['id']),g.get('tagline','')),word_group=[phrases[j] for j in bestset],word_evidence=words,word_group_alignment=float(cs[best]),word_group_phrase=texts[best],description_basis='Written from member summaries and representative books; shared word groups are extracted from the profiles and checked against the cluster centroid.')
   print(g['name'],kind,g['word_group'],[(w['phrase'],w['book_count']) for w in words],flush=True)
p['islands']['word_method']='Unigrams and bigrams from actual member profiles, with inflected word forms grouped. TF-IDF contrasts each island against other stories of the same format. Nomic checks each phrase and three-phrase combination against the island centroid and other island centroids. Personal ratings excluded.'
(ROOT/'dist/data/leandra.json').write_text(json.dumps(p,ensure_ascii=False,separators=(',',':')));(Path(__file__).parent/'island_word_report.json').write_text(json.dumps({'semantic':p['islands'],'density':p.get('density_islands')},ensure_ascii=False,indent=2))
