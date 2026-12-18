#!/usr/bin/env python3
"""Fresh publication benchmark of the exported MP-HDC V20 inference distribution.
No private archive/checkpoint/training modules. Run outside the release directory.
Quality: pinned MTEB 1.36.22, full BEIR exact rankings, frozen task profiles.
Speed: independent fresh CPU processes, native API, no heavyweight evaluator imports.
Results and embedding caches are outside the release. No automatic installs.
"""
from __future__ import annotations
import os, sys
# Must precede NumPy, tokenizers, Model2Vec and the evaluator.
os.environ.update({'TOKENIZERS_PARALLELISM':'false','RAYON_NUM_THREADS':'1',
 'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
 'BLIS_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1','VECLIB_MAXIMUM_THREADS':'1',
 'USE_TORCH':'1','USE_TF':'0','USE_FLAX':'0','FORCE_TF_AVAILABLE':'0',
 'HF_HUB_DISABLE_TELEMETRY':'1'})
sys.dont_write_bytecode=True
import argparse, csv, gc, hashlib, importlib.util, importlib.metadata as md, inspect
import json, math, platform, random, re, subprocess, tempfile, time, traceback
from pathlib import Path
from collections import defaultdict
from types import SimpleNamespace
from datetime import datetime, timezone
import numpy as np
from threadpoolctl import threadpool_limits, threadpool_info

VERSION='mphdc-public-inference-benchmark-1.0.0'
PIN='1.36.22'
MODELS=('mphdc','potion8m','potion32m')
REPOS={'potion8m':'minishlab/potion-base-8M','potion32m':'minishlab/potion-base-32M'}
# Known revisions from the verified V15 run. Resolve full commits locally or on Hub.
PREFIX={'potion8m':'bf8b056651a2','potion32m':'1e5a03f8eeb2'}
REPORT=('STS14','STS13','STS16','STS15','BIOSSES','STSBenchmark','STS12','SCIDOCS',
 'AskUbuntuDupQuestions','SICK-R','SprintDuplicateQuestions','EmotionClassification',
 'NFCorpus','QuoraRetrieval','ImdbClassification','SciFact','TwentyNewsgroupsClustering',
 'FiQA2018','SummEval','Banking77Classification','ArguAna')
FRESH=('AmazonCounterfactualClassification','ToxicConversationsClassification','TwitterURLCorpus','TRECCOVID')
RETRIEVAL={'SCIDOCS':'scidocs','NFCorpus':'nfcorpus','QuoraRetrieval':'quora','SciFact':'scifact',
 'FiQA2018':'fiqa','ArguAna':'arguana','TRECCOVID':'trec-covid'}
TYPES={**{x:'Retrieval' for x in RETRIEVAL},
 **{x:'STS' for x in ('STS12','STS13','STS14','STS15','STS16','STSBenchmark','BIOSSES','SICK-R')},
 **{x:'Classification' for x in ('Banking77Classification','EmotionClassification','ImdbClassification','AmazonCounterfactualClassification','ToxicConversationsClassification')},
 'AskUbuntuDupQuestions':'Reranking','SprintDuplicateQuestions':'PairClassification','TwitterURLCorpus':'PairClassification',
 'TwentyNewsgroupsClustering':'Clustering','SummEval':'Summarization'}
QUICK=('FiQA2018','SciFact','ArguAna','STSBenchmark','SICK-R','Banking77Classification',
 'EmotionClassification','ImdbClassification','SprintDuplicateQuestions','TwentyNewsgroupsClustering')
EXPECTED={t:('retrieval' if TYPES[t] in ('Retrieval','Reranking') else 'affect' if t in ('EmotionClassification','ImdbClassification') else 'duplicate' if t=='SprintDuplicateQuestions' else 'semantic') for t in REPORT}
FRESH_PROFILE={'AmazonCounterfactualClassification':'semantic','ToxicConversationsClassification':'semantic',
 'TwitterURLCorpus':'duplicate','TRECCOVID':'retrieval'}
HEAVY={'torch','tensorflow','keras','transformers','mteb','datasets','sentence_transformers','sklearn','scipy','pandas','pyarrow'}

def say(s): print(s,flush=True)
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def canonical(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def clean(x):
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,float):return x if math.isfinite(x) else None
    if x is None or isinstance(x,(str,int,bool)):return x
    if isinstance(x,Path):return str(x)
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(tuple,list,np.ndarray)):return [clean(v) for v in x]
    return {'unserialized_type':type(x).__name__,'value':str(x)}
def atomic(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=p.parent,prefix=p.name+'.',suffix='.tmp');os.close(fd)
    try:
        Path(tmp).write_text(json.dumps(clean(x),indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
        os.replace(tmp,p)
    finally:Path(tmp).unlink(missing_ok=True)
def now():return datetime.now(timezone.utc).isoformat()
def text_hash(texts):
    h=hashlib.sha256()
    for t in texts:
        b=t.encode('utf-8');h.update(len(b).to_bytes(8,'little'));h.update(b)
    return h.hexdigest()
def versions():
    out={}
    for name in ('numpy','tokenizers','threadpoolctl','vaderSentiment','model2vec','huggingface-hub','mteb','datasets','torch','transformers','sentence-transformers','scikit-learn','scipy','psutil','filelock'):
        try:out[name]=md.version(name)
        except md.PackageNotFoundError:out[name]=None
    return out

def rss():
    try:
        import psutil
        return int(psutil.Process().memory_info().rss)
    except ImportError:return None

def peak_rss():
    try:
        import psutil
        v=getattr(psutil.Process().memory_info(),'peak_wset',None)
        if v is not None:return int(v)
        if os.name!='nt':
            import resource
            return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*(1 if sys.platform=='darwin' else 1024)
    except (ImportError,AttributeError):pass
    return None

def latency(ns):
    a=np.asarray(ns,np.float64)/1000
    require(a.size>0 and np.isfinite(a).all(),'Empty/nonfinite timing')
    return {'samples':len(a),'p50_us':float(np.median(a)),'p95_us':float(np.percentile(a,95)),
      'p99_us':float(np.percentile(a,99)),'mean_us':float(a.mean()),'min_us':float(a.min())}

def manifest(root):
    root=Path(root).resolve();cfg=read(root/'release.json');m=read(root/'manifest.json');done=read(root/'INFERENCE_COMPLETE.json')
    require(cfg['format']=='mphdc-final-v20-typed-p5-v1' and cfg['embedding_bytes']==640,'Expected final typed V20 inference distribution')
    require(cfg['model_id']==done['model_id'] and done['smoke']['reference_parity']=='pass','Inference export not verified')
    require(cfg['task_profiles']==EXPECTED,'Published task profiles differ from the validated V20 suite')
    required={'mphdc.py','release.json','parity_probes.json','INFERENCE_COMPLETE.json',*cfg['critical_sha256']}
    require(required<=set(m['files']),'Manifest missing critical files')
    total=0
    for rel,item in m['files'].items():
        p=(root/rel).resolve();require(p.is_relative_to(root),'Manifest path escapes release')
        require(p.is_file() and p.stat().st_size==item['bytes'] and sha(p)==item['sha256'],'Distribution integrity failure: '+rel);total+=item['bytes']
    for rel,digest in cfg['critical_sha256'].items():require(m['files'][rel]['sha256']==digest,'Critical hash mismatch: '+rel)
    return cfg,{'model_id':cfg['model_id'],'manifest_sha256':sha(root/'manifest.json'),'files':len(m['files']),'manifested_bytes':total,'manifest_plus_files_bytes':total+(root/'manifest.json').stat().st_size,'weights_file_bytes':(root/cfg['paths']['weights']).stat().st_size,'weight_array_bytes':cfg['weights_array_bytes'],'model_parameters':cfg['model_parameters']}

def profile(task):return EXPECTED[task] if task in EXPECTED else FRESH_PROFILE[task]

def import_release(root):
    # Runtime sets HF_HUB_OFFLINE for standalone inference. Restore benchmark
    # environment immediately; only evaluator downloads are allowed later.
    prev=os.environ.get('HF_HUB_OFFLINE');p=Path(root).resolve()/'mphdc.py'
    spec=importlib.util.spec_from_file_location('mphdc_public_release',p)
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod
    try:spec.loader.exec_module(mod)
    finally:
        if prev is None:os.environ.pop('HF_HUB_OFFLINE',None)
        else:os.environ['HF_HUB_OFFLINE']=prev
    require(Path(mod.__file__).resolve()==p,'Wrong inference source loaded')
    return mod

def normalize(a,n):
    a=np.ascontiguousarray(a,dtype=np.float32)
    require(a.ndim==2 and a.shape[0]==n and a.shape[1]>0 and np.isfinite(a).all(),'Invalid dense vectors')
    a=a.copy();a/=np.maximum(np.linalg.norm(a,axis=1,keepdims=True),np.float32(1e-12));return a

def resolve_potion(name,a):
    from huggingface_hub import HfApi,snapshot_download
    repo=REPOS[name];want=getattr(a,name+'_revision') or PREFIX[name]
    require(re.fullmatch('[0-9a-fA-F]{12,40}',want) is not None,'Provide a pinned commit hash or prefix, not a branch')
    # Reuse the prior exact revisions without importing any old scores/codes.
    full=set()
    if len(want)==40:full.add(want)
    for p in (Path.cwd()/'mphdc_v15_results').glob('frozen_*/competitor_revisions.json'):
        try:
            v=read(p).get(name,'')
            if re.fullmatch('[0-9a-fA-F]{40}',v) and v.startswith(want):full.add(v)
        except (OSError,ValueError,TypeError):pass
    for p in (a.model_cache/('models--'+repo.replace('/','--'))/'snapshots').glob('*'):
        if re.fullmatch('[0-9a-fA-F]{40}',p.name) and p.name.startswith(want):full.add(p.name)
    require(len(full)<=1,'Ambiguous model revision prefix')
    if full:rev=next(iter(full))
    else:
        require(not a.offline,'Cannot resolve exact local revision for '+repo)
        rev=HfApi().model_info(repo,revision=want).sha
        require(isinstance(rev,str) and re.fullmatch('[0-9a-fA-F]{40}',rev) and rev.startswith(want),'Unexpected Hub revision')
    kw={'revision':rev,'cache_dir':str(a.model_cache),'allow_patterns':['*.json','*.txt','*.safetensors','*.model'],'max_workers':1}
    def valid(p):return all((p/f).is_file() and (p/f).stat().st_size>0 for f in ('config.json','tokenizer.json','model.safetensors'))
    p=None
    try:
        q=Path(snapshot_download(repo,local_files_only=True,**kw));p=q if valid(q) else None
    except Exception:
        if a.offline:raise
    if p is None:
        require(not a.offline,'Missing local snapshot '+repo);p=Path(snapshot_download(repo,local_files_only=False,**kw))
    require(valid(p),'Missing required safetensors/tokenizer files')
    files={f.relative_to(p).as_posix():{'bytes':f.stat().st_size,'sha256':sha(f)} for f in sorted(p.rglob('*')) if f.is_file() and f.suffix in ('.json','.txt','.safetensors','.model')}
    say(f'  {name}: {repo} @ {rev[:12]}')
    return {'repo':repo,'revision':rev,'snapshot':str(p.resolve()),'files':files,'snapshot_bytes':sum(v['bytes'] for v in files.values()),'weights_file_bytes':files['model.safetensors']['bytes']}

class Encoder:
    def __init__(self,name,root,info=None):
        self.name=name;self.info=info;self.mod=None;self.model=None
        self.before=rss();st=time.perf_counter()
        if name=='mphdc':
            self.mod=import_release(root);self.model=self.mod.Runtime()
            self.metadata={'model_id':self.model.model_id,'bytes_per_embedding':640,'weights_array_bytes':self.model.cfg['weights_array_bytes'],
             'native_dictionary_payload_bytes':int(self.model.lex.dictionary_payload_bytes),'settings':self.model.cfg['settings'],'model_parameters':self.model.cfg['model_parameters']}
        else:
            from model2vec import StaticModel
            self.model=StaticModel.from_pretrained(info['snapshot'])
            emb=getattr(self.model,'embedding',None)
            if not isinstance(emb,np.ndarray):emb=getattr(self.model,'embeddings',None)
            params=inspect.signature(self.model.encode).parameters
            self.kw={}
            if 'use_multiprocessing' in params:self.kw['use_multiprocessing']=False
            if 'show_progress_bar' in params:self.kw['show_progress_bar']=False
            # Fail rather than label a multiprocess run single-threaded.
            require('use_multiprocessing' in params,'Expected Model2Vec encode API with multiprocessing switch')
            d=params.get('max_length');limit=d.default if d is not None else None
            if limit is inspect.Parameter.empty or type(limit).__name__ in ('_UnsetType','UnsetType'):limit=getattr(self.model,'max_length',None)
            self.batch_kw='batch_size' in params
            self.metadata={'revision':info['revision'],'weights_file_bytes':info['weights_file_bytes'],
              'snapshot_bytes':info['snapshot_bytes'],'parameter_count':int(emb.size) if isinstance(emb,np.ndarray) else None,
              'parameter_array_bytes':int(emb.nbytes) if isinstance(emb,np.ndarray) else None,
              'native_max_length':int(limit) if isinstance(limit,(int,np.integer)) else None,
              'native_max_length_note':'Default from model API; null means unlimited or unspecified.',
              'multiprocessing':False}
        self.load_seconds=time.perf_counter()-st;self.after=rss()
    def raw(self,texts,role='symmetric',complete=False,batch=64):
        if self.name=='mphdc':return (self.model.encode(texts,role=role) if complete else self.model.encode_retrieval(texts,role=role)).packed
        kw=dict(self.kw)
        if self.batch_kw:kw['batch_size']=batch
        out=np.asarray(self.model.encode(list(texts),**kw))
        require(out.ndim==2 and len(out)==len(texts) and out.shape[1]>0,'Unexpected Model2Vec output')
        return out
    def codes(self,x,role,complete):return self.mod.EncodedBatch(x,self.model.model_id,complete,role)
    def close(self):
        if self.name=='mphdc' and self.model is not None:self.model.close()
        self.model=None

# Authored, fixed, varied workload; no benchmark texts, no random embedding reuse.
TOPICS=('credit card payment','retirement account','medical study','cellular metabolism','solar energy','public transport','database index','software release','film review','garden plants','school curriculum','market report','ocean temperature','robotics project','historical archive','language learning')
ACTIONS=('How does this affect','What evidence supports','Can you explain','What should I know about','What is the difference in','Where can I find information about')
DETAILS=('The report presents recent observations and discusses the implications for the wider community.',
 'Researchers compared the available evidence with earlier work and found several important limitations.',
 'The authors explain the main findings, describe alternative interpretations, and identify unresolved questions.',
 'A practical example illustrates the method and explains why the result depends on the original conditions.',
 'The conclusion summarizes the benefits and costs, including uncertainty about future performance.',
 'Several participants expressed concerns, while others welcomed the changes and hoped for a better outcome.')
def speed_texts(seed,n=128):
    rng=random.Random(seed);out={k:[] for k in ('short','medium','long')}
    for i in range(n):
        topic=TOPICS[i%len(TOPICS)];q=f'{ACTIONS[(i//len(TOPICS))%len(ACTIONS)]} {topic} in case {i+1}?'
        out['short'].append(q)
        for label,count in (('medium',4),('long',20)):
            clauses=[DETAILS[rng.randrange(len(DETAILS))].replace('The report',f'The report on {topic}') for _ in range(count)]
            out[label].append(q+' '+' '.join(clauses))
    return out

def speed_worker(a):
    """No MTEB/datasets/torch import; fresh process per model."""
    info=read(a.worker_info);name=info['name'];before=rss()
    if name=='verify_release':
        mod=import_release(a.model_dir);result=mod.smoke();require(result['reference_parity']=='pass' and result['packed_bytes']==640 and result['heavy_imports']==0,'Released-model parity smoke failed');atomic(a.worker_output,result);say('  Published package reference parity passed');return
    e=Encoder(name,a.model_dir,info.get('potion'))
    try:
        reports={};work=speed_texts(a.seed,max(128,a.speed_samples))
        modes=('fast_retrieval','full_typed') if name=='mphdc' else ('native',)
        for mode in modes:
            complete=mode=='full_typed';sections={}
            for label,ts in work.items():
                lat=[];fn=lambda batch,role,bs:e.raw(batch,role,complete,bs)
                for t in ts[:8]:fn([t],'query',1)
                for t in ts[:a.speed_samples]:
                    st=time.perf_counter_ns();v=fn([t],'query',1);lat.append(time.perf_counter_ns()-st)
                throughput={}
                for bs in (1,32,128):
                    selected=ts[:128];fn(selected[:bs],'document',bs);times=[]
                    for _ in range(a.batch_repeats):
                        st=time.perf_counter_ns()
                        for lo in range(0,len(selected),bs):v=fn(selected[lo:lo+bs],'document',bs)
                        times.append(time.perf_counter_ns()-st)
                    stat=latency(times);stat['texts_per_trial']=len(selected);stat['median_texts_per_second']=len(selected)*1e6/stat['p50_us'];stat['bytes_per_embedding']=int(v.nbytes/len(v));throughput[str(bs)]=stat
                sections[label]={'single_query':latency(lat),'document_batches':throughput,'words_mean':float(np.mean([len(x.split()) for x in ts])),'characters_mean':float(np.mean([len(x) for x in ts]))}
                say(f'  {name} {mode} {label}: p50 {sections[label]["single_query"]["p50_us"]:.1f} us | batch128 {throughput["128"]["median_texts_per_second"]:.1f} texts/s')
            reports[mode]=sections
        heavy=sorted({n.split('.')[0] for n in sys.modules}&HEAVY)
        # Model2Vec may import optional helpers; disclose actual imports. MP-HDC
        # must remain genuinely inference-only during the speed worker.
        if name=='mphdc':require(not heavy,'Heavy inference imports detected: '+repr(heavy))
        pools=threadpool_info();require(all(int(x.get('num_threads',1))<=1 for x in pools),'A native thread pool exceeds the single-thread budget')
        result={'name':name,'model':e.metadata,'process_rss_before_load_bytes':before,'rss_after_model_load_bytes':e.after,
          'rss_after_workload_bytes':rss(),'process_peak_rss_bytes':peak_rss(),'model_load_seconds':e.load_seconds,'modes':reports,
          'threadpools':pools,'heavy_imports':heavy,'workload_sha256':canonical({k:text_hash(v) for k,v in work.items()}),
          'note':'Isolated process, CPU, warm single input and batch wall time. Native default caps. MP-HDC fast omits P5, full includes P5. Potion native output; retrieval timing separately includes normalization. Includes tokenizer and returned output; excludes load/download.'}
        atomic(a.worker_output,result)
    finally:e.close()

class Cache:
    def __init__(self,root,enabled=True):self.root=Path(root);self.enabled=enabled
    def get(self,key,n,producer,dtype,width=None):
        name=canonical(key);f=self.root/(name+'.npy');j=self.root/(name+'.json')
        def check(x):return x.ndim==2 and len(x)==n and x.dtype==np.dtype(dtype) and (width is None or x.shape[1]==width)
        if self.enabled and f.is_file() and j.is_file():
            try:
                m=read(j);require(m['key']==name and m['sha256']==sha(f),'cache checksum');x=np.load(f,allow_pickle=False,mmap_mode='r');require(check(x),'cache shape');return x,{**m['stats'],'cache_hit':True}
            except (OSError,ValueError,KeyError,RuntimeError):say('  Invalid cache '+name[:12]+'; regenerating')
        st=time.perf_counter();x=np.ascontiguousarray(producer());require(check(x),'Encoder output dtype/shape mismatch')
        elapsed=time.perf_counter()-st;stats={'rows':n,'bytes':int(x.nbytes),'encode_seconds':elapsed,'texts_per_second':n/max(elapsed,1e-12),'cache_hit':False}
        if self.enabled:
            self.root.mkdir(parents=True,exist_ok=True);fd,tmp=tempfile.mkstemp(dir=self.root,suffix='.part');os.close(fd)
            try:
                with open(tmp,'wb') as h:np.save(h,x,allow_pickle=False)
                os.replace(tmp,f);atomic(j,{'key':name,'sha256':sha(f),'stats':stats})
            finally:Path(tmp).unlink(missing_ok=True)
        return x,stats

class Arena:
    def __init__(self,a,root,identities,snapshots):
        self.a=a;self.root=root;self.identities=identities;self.snapshots=snapshots;self.loaded={};self.cache=Cache(root/'arrays',not a.no_cache)
    def encoder(self,name):
        if name not in self.loaded:self.loaded[name]=Encoder(name,self.a.model_dir,self.snapshots.get(name))
        return self.loaded[name]
    def packed(self,name,texts,role,complete=False):
        texts=list(texts);require(texts and all(isinstance(t,str) for t in texts),'Expected nonempty string inputs')
        e=self.encoder(name);native=name=='mphdc';key={'model':self.identities[name],'texts':text_hash(texts),'role':role if native else 'all','complete':complete if native else False,'dense_batch':self.a.dense_batch}
        def produce():
            if native:return e.raw(texts,role,complete)
            n=len(texts);chunk=4096;out=None
            for i in range(0,n,chunk):
                part=normalize(e.raw(texts[i:i+chunk],role,batch=self.a.dense_batch),min(chunk,n-i))
                if out is None:out=np.empty((n,part.shape[1]),np.float32)
                out[i:i+len(part)]=part
                if n>=10000 and (i//chunk)%3==0:say(f'  {name} encoded {i+len(part):,}/{n:,}')
            return out
        return self.cache.get(key,len(texts),produce,np.uint8 if native else np.float32,640 if native else None)
    def close(self):
        for e in self.loaded.values():e.close()
        self.loaded.clear()

class Adapter:
    def __init__(self,arena,name,task):self.arena=arena;self.name=name;self.task=task;self.family=profile(task);self.calls=[];self.device='cpu'
    def encode(self,sentences,task_name=None,prompt_type=None,**kwargs):
        texts=list(sentences);p=str(getattr(prompt_type,'value',prompt_type) or '').lower()
        role='query' if p in ('query','prompttype.query') else 'document' if p in ('passage','document','corpus','prompttype.passage') else 'symmetric'
        if TYPES[self.task] not in ('Retrieval','Reranking'):role='symmetric'
        complete=self.family in ('affect','duplicate')
        x,stats=self.arena.packed(self.name,texts,role,complete)
        if self.name=='mphdc':
            e=self.arena.encoder(self.name);x=e.model.vectors(e.codes(x,role,complete),family=self.family)
        self.calls.append({'rows':len(texts),'role':role,'family':self.family if self.name=='mphdc' else 'native_cosine','dimension':x.shape[1],'cache_hit':stats['cache_hit']})
        return x
    def encode_queries(self,queries,**kwargs):
        kwargs.pop('prompt_type',None);return self.encode(queries,prompt_type='query',**kwargs)
    def encode_corpus(self,corpus,**kwargs):
        kwargs.pop('prompt_type',None)
        if isinstance(corpus,dict):texts=[((t or '')+' '+v).strip() for t,v in zip(corpus.get('title',['']*len(corpus['text'])),corpus['text'])]
        else:texts=[((x.get('title') or '')+' '+x['text']).strip() if isinstance(x,dict) else x for x in corpus]
        return self.encode(texts,prompt_type='passage',**kwargs)

def result_dict(x):
    if isinstance(x,dict):return x
    if hasattr(x,'model_dump'):return x.model_dump(mode='json')
    if hasattr(x,'dict'):return x.dict()
    raise TypeError('Unknown evaluator result type')
def main_score(raw):
    scores=raw.get('scores',{});items=scores.get('test') if isinstance(scores,dict) else None
    if items is None:items=raw.get('test')
    if isinstance(items,dict):items=[items] if 'main_score' in items else list(items.values())
    require(isinstance(items,list) and items,'No test score rows');values=[]
    for row in items:
        v=float(row['main_score']);require(math.isfinite(v) and -1<=v<=1.000001,'Invalid official main_score');values.append(v)
    return float(np.mean(values)),len(values)

def official(arena,name,task):
    import mteb,torch
    require(md.version('mteb')==PIN,'Use pinned MTEB '+PIN)
    tasks=mteb.get_tasks(tasks=[task],languages=['eng']);require(len(tasks)==1,'Missing/ambiguous English task '+task)
    obj=tasks[0];adapter=Adapter(arena,name,task);folder=arena.root/'official_raw'/task/name;folder.mkdir(parents=True,exist_ok=True)
    random.seed(arena.a.seed);np.random.seed(arena.a.seed);torch.manual_seed(arena.a.seed);torch.set_num_threads(1)
    ev=mteb.MTEB(tasks=tasks);kw={'output_folder':str(folder),'eval_splits':['test'],'encode_kwargs':{'batch_size':128},'overwrite_results':True}
    if 'raise_error' in inspect.signature(ev.run).parameters:kw['raise_error']=True
    st=time.perf_counter();results=ev.run(adapter,**kw)
    require(results is not None and len(results)==1 and adapter.calls,'No fresh evaluator encoding/result')
    raw=result_dict(results[0]);val,n=main_score(raw);atomic(folder/'result.json',raw)
    dataset=getattr(obj.metadata,'dataset',{})
    rev=raw.get('dataset_revision') or (dataset.get('revision') if isinstance(dataset,dict) else getattr(dataset,'revision',None))
    return {'score_x100':100*val,'engine':'MTEB '+PIN,'split':'test','metric':str(getattr(obj.metadata,'main_score','main_score')),
      'dataset_revision':clean(rev),'subset_rows':n,'family':adapter.family if name=='mphdc' else 'native_cosine',
      'encode_calls':adapter.calls,'elapsed_seconds':time.perf_counter()-st,'raw_result':str(folder/'result.json')}

# Common full-corpus BEIR protocol used in V15, not an official full MTEB run.
def load_public(repo,config,split,a):
    from datasets import load_dataset
    say(f'  Loading {repo} / {config or "default"} / {split}')
    try:return load_dataset(repo,config,split=split,cache_dir=str(a.beir_cache))
    except Exception as original:
        if a.offline:raise
        import requests
        say('  Standard dataset loader failed; trying official converted parquet')
        try:
            r=requests.get('https://datasets-server.huggingface.co/parquet',params={'dataset':repo},timeout=90);r.raise_for_status()
            entries=[x['url'] for x in r.json()['parquet_files'] if x['split']==split and (config is None or x['config']==config)]
            require(entries,'No matching converted parquet files')
            return load_dataset('parquet',data_files={'train':entries},split='train',cache_dir=str(a.beir_cache))
        except Exception as second:raise RuntimeError(f'Cannot load {repo}: {original}; fallback: {second}') from second

def beir_data(task,a):
    name=RETRIEVAL[task];corpus=load_public('BeIR/'+name,'corpus','corpus',a);queries=load_public('BeIR/'+name,'queries','queries',a);qrels=load_public('BeIR/'+name+'-qrels',None,'test',a)
    ids=[str(r['_id']) for r in corpus];docs=[((r.get('title') or '')+' '+r['text']).strip() for r in corpus];idx={d:i for i,d in enumerate(ids)}
    require(ids and len(idx)==len(ids),'Invalid corpus IDs');rel=defaultdict(dict);missing={};ignored=0
    for row in qrels:
        q,d,g=str(row['query-id']),str(row['corpus-id']),int(row['score'])
        if g<=0:continue
        if q==d:ignored+=1;continue
        if d not in idx:
            require(name=='arguana',f'Missing positive document {d}');i=missing.setdefault(d,-1-len(missing))
        else:i=idx[d]
        rel[q][i]=max(rel[q].get(i,0),g)
    qs=[(str(r['_id']),r['text']) for r in queries if str(r['_id']) in rel];require(qs and len(qs)==len(rel)==len({q for q,_ in qs}),'Missing or duplicate judged queries')
    if missing:say(f'  ArguAna: {len(missing)} missing positive document IDs retained in ideal gain, no query dropped')
    digest=canonical({'ids':text_hash(ids),'docs':text_hash(docs),'query_ids':text_hash([q for q,_ in qs]),'queries':text_hash([s for _,s in qs]),'qrels':[(q,sorted(rel[q].items())) for q,_ in qs]})
    return SimpleNamespace(ids=ids,docs=docs,qs=qs,rel=rel,idx=idx,digest=digest,scope={'missing_positive_documents':missing,'ignored_self_positive_rows':ignored,'all_judged_queries':len(qs),'queries_without_retrievable_positive':sum(not any(i>=0 for i in rel[q]) for q,_ in qs)})

def topk(s,k=10,exclude=None):
    s=np.asarray(s);k=min(k,len(s)-int(exclude is not None))
    if k<=0:return np.empty(0,np.int64)
    if exclude is not None:s=s.copy();s[exclude]=-np.inf
    cut=np.partition(s,len(s)-k)[len(s)-k];good=np.flatnonzero(s>cut);ties=np.flatnonzero(s==cut)[:k-len(good)];ix=np.r_[good,ties]
    return ix[np.lexsort((ix,-s[ix]))]
def dense_ranks(d,q,ex,k=10,block=16384,qblock=16):
    for st in range(0,len(q),qblock):
        v=q[st:st+qblock];best=[np.empty(0,np.int64) for _ in v];vals=[np.empty(0,np.float32) for _ in v]
        for lo in range(0,len(d),block):
            s=d[lo:lo+block]@v.T
            for j in range(len(v)):
                e=ex[st+j];local=None if e is None or not lo<=e<lo+len(s) else e-lo
                ix=topk(s[:,j],k,local);i=np.r_[best[j],ix+lo];z=np.r_[vals[j],s[ix,j]];order=np.lexsort((i,-z))[:k];best[j]=i[order];vals[j]=z[order]
        yield from best

def metric(rank,gains):
    hit=np.asarray([gains.get(int(i),0) for i in rank],np.float64);ideal=np.asarray(sorted(gains.values(),reverse=True)[:10],np.float64)
    denom=float(np.sum(ideal/np.log2(np.arange(2,len(ideal)+2))));dcg=float(np.sum(hit/np.log2(np.arange(2,len(hit)+2))));nz=np.flatnonzero(hit>0)
    return (dcg/denom if denom else 0.,1./(1+nz[0]) if len(nz) else 0.,len(nz)/max(1,len(gains)))
def metrics(rows):
    v=np.asarray(rows,np.float64).mean(axis=0);return {'score_x100':float(v[0]*100),'ndcg@10':float(v[0]),'mrr@10':float(v[1]),'recall@10':float(v[2])}
def ci(delta,seed,reps=500):
    x=np.asarray(delta,np.float64);r=np.random.default_rng(seed);means=[float(x[r.integers(0,len(x),len(x))].mean()*100) for _ in range(reps)]
    return {'delta_x100':float(x.mean()*100),'ci95_x100':np.percentile(means,[2.5,97.5]).tolist(),'queries':len(x)}

def real_search_timings(arena,name,data,d,idx):
    e=arena.encoder(name);a=arena.a;native=name=='mphdc';ix=np.sort(np.random.default_rng(a.seed).choice(len(data.qs),min(a.search_samples,len(data.qs)),replace=False));series=defaultdict(list)
    def encode(t):
        v=e.raw([t],'query',False,1);return v[0] if native else normalize(v,1)[0]
    def exact(q,ex):return idx.index.topk(q,'signed_char',10,ex) if native else topk(d@q,10,ex)
    for i in ix[:3]:q,t=data.qs[i];exact(encode(t),data.idx.get(q))
    for i in ix:
        qid,t=data.qs[i];ex=data.idx.get(qid);st=time.perf_counter_ns();q=encode(t);m=time.perf_counter_ns();exact(q,ex);end=time.perf_counter_ns()
        series['query_encode'].append(m-st);series['exact_search_only'].append(end-m);series['exact_query_to_top10'].append(end-st)
        if native:
            st=time.perf_counter_ns();idx.index.progressive(q,10,a.candidates,ex);series['progressive_search_only'].append(time.perf_counter_ns()-st)
            st=time.perf_counter_ns();e.model.search(t,idx,k=10,candidates=a.candidates,exclude=ex);series['progressive_query_to_top10'].append(time.perf_counter_ns()-st)
    return {**{k:latency(v) for k,v in series.items()},'note':'Warm single queries, same corpus and sampled IDs. Dense exact BLAS matrix-vector plus deterministic top-k; native exact split-layout Hamming. Progressive approximate, reported separately. Includes encoding/normalization in end-to-end; excludes index construction.'}

def retrieval(arena,name,task,data):
    st=time.perf_counter();a=arena.a;e=arena.encoder(name);native=name=='mphdc';qt=[t for _,t in data.qs];ex=[data.idx.get(q) for q,_ in data.qs]
    d,ds=arena.packed(name,data.docs,'document');q,qs=arena.packed(name,qt,'query');idx=None
    t0=time.perf_counter()
    if native:idx=e.model.build_index(e.codes(d,'document',False));storage=idx.nbytes;ranker=(idx.index.topk(v,'signed_char',10,x) for v,x in zip(q,ex))
    else:storage=int(d.nbytes);ranker=dense_ranks(d,q,ex,10,a.dense_chunk,a.query_block)
    index_seconds=time.perf_counter()-t0;t0=time.perf_counter();rows=[];progressive=[];candidate_recall=[]
    for j,rank in enumerate(ranker):
        gains=data.rel[data.qs[j][0]];rows.append(metric(rank,gains))
        if native:
            rr,pool=idx.index.progressive(q[j],10,a.candidates,ex[j]);progressive.append(metric(rr,gains));candidate_recall.append(float(np.isin(rank,pool).mean()))
        if (j+1)%500==0 or j+1==len(qt):say(f'    {name}: {j+1:,}/{len(qt):,} queries')
    require(len(rows)==len(qt),'Incomplete ranking');rank_seconds=time.perf_counter()-t0
    r={**metrics(rows),'engine':'BEIR common full corpus, linear gain, exact '+('weighted Hamming' if native else 'FP32 cosine'),
      'split':'test','family':'retrieval' if native else 'native_cosine','dataset_sha256':data.digest,'scope':data.scope,'documents':len(d),'queries':len(q),
      'document_encoding':ds,'query_encoding':qs,'index_build_seconds':index_seconds,'index_payload_bytes':int(storage),'bytes_per_document':float(storage/len(d)),
      'ranking_seconds':rank_seconds,'ranking_seconds_note':'Includes progressive ranking for MP-HDC; not a comparative latency metric.',
      'per_query_ndcg':[float(v[0]) for v in rows],'query_ids':[qid for qid,_ in data.qs],
      'timing':real_search_timings(arena,name,data,d,idx),'elapsed_seconds':time.perf_counter()-st}
    if native:r['progressive']={**metrics(progressive),'candidates':a.candidates,'mean_exact_top10_candidate_recall':float(np.mean(candidate_recall)),'delta_vs_exact':ci(np.asarray(progressive)[:,0]-np.asarray(rows)[:,0],a.seed)}
    return r

# Preserve every successful task/model result; do not silently average incomplete suites.
def aggregates(report,tasks):
    out={}
    for label,ts in [('requested',tasks),('report21',REPORT),('additional4',FRESH)]:
        common=[t for t in ts if all(m in report['results'].get(t,{}) for m in MODELS)]
        means={m:float(np.mean([report['results'][t][m]['score_x100'] for t in common])) for m in MODELS} if common else {}
        out[label]={'completed_common':len(common),'expected':len(ts),'complete':len(common)==len(ts),'common_tasks':common,'means_x100':means,
            'wins_mphdc':{m:sum(report['results'][t]['mphdc']['score_x100']>report['results'][t][m]['score_x100'] for t in common) for m in MODELS[1:]},'lead_x100':{m:means['mphdc']-means[m] for m in MODELS[1:]} if means else {}}
    cats={}
    for kind in sorted(set(TYPES.values())):
        ts=[t for t in tasks if TYPES[t]==kind];common=[t for t in ts if all(m in report['results'].get(t,{}) for m in MODELS)]
        if ts:cats[kind]={'completed_common':len(common),'expected':len(ts),'means_x100':{m:float(np.mean([report['results'][t][m]['score_x100'] for t in common])) for m in MODELS} if common else {}}
    out['categories_requested']=cats;return out

def write_report(root,r,tasks):
    r['updated_utc']=now();r['aggregates']=aggregates(r,tasks)
    # Per-query paired intervals only on the identical corpus/query ordering.
    pairs={}
    for t,by in r['results'].items():
        if t not in RETRIEVAL or 'mphdc' not in by:continue
        h=by['mphdc'];p={}
        for m in MODELS[1:]:
            b=by.get(m)
            if b and h['dataset_sha256']==b['dataset_sha256'] and h['query_ids']==b['query_ids']:
                p[m]=ci(np.asarray(h['per_query_ndcg'])-np.asarray(b['per_query_ndcg']),r['protocol']['seed'])
        if p:pairs[t]=p
    r['retrieval_paired_intervals']=pairs;atomic(root/'inference_benchmark_report.json',r)
    with (root/'quality_scores.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(['suite','task','category','mphdc_profile','mphdc','potion8m','potion32m','delta_vs_8m','delta_vs_32m','mphdc_progressive','archived_v20_reference','delta_vs_archived_reference'])
        for t in (*REPORT,*FRESH):
            b=r['results'].get(t,{})
            if not b:continue
            s=[b.get(m,{}).get('score_x100') for m in MODELS];ref=r.get('archived_reference_only',{}).get(t);w.writerow(['report21' if t in REPORT else 'additional4',t,TYPES[t],profile(t),*s,*[s[0]-v if s[0] is not None and v is not None else '' for v in s[1:]],b.get('mphdc',{}).get('progressive',{}).get('score_x100',''),ref,s[0]-ref if s[0] is not None and ref is not None else ''])
    with (root/'cpu_speed.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(['model','mode','input_length','p50_us','p95_us','p99_us','batch1_texts_s','batch32_texts_s','batch128_texts_s','bytes_per_embedding','rss_after_load_bytes','peak_rss_bytes'])
        for m,info in r['speed'].items():
            for mode,sections in info['modes'].items():
                for label,s in sections.items():
                    z=s['single_query'];bs=s['document_batches'];w.writerow([m,mode,label,z['p50_us'],z['p95_us'],z['p99_us'],*[bs[str(k)]['median_texts_per_second'] for k in (1,32,128)],bs['128']['bytes_per_embedding'],info['rss_after_model_load_bytes'],info['process_peak_rss_bytes']])
    with (root/'retrieval_speed.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(['task','model','documents','bytes_per_document','operation','p50_us','p95_us','p99_us'])
        for t,by in r['results'].items():
            if t not in RETRIEVAL:continue
            for m,b in by.items():
                for op,s in b['timing'].items():
                    if isinstance(s,dict):w.writerow([t,m,b['documents'],b['bytes_per_document'],op,s['p50_us'],s['p95_us'],s['p99_us']])

def self_test():
    rng=np.random.default_rng(2);d=normalize(rng.normal(size=(53,8)),53);q=normalize(rng.normal(size=(7,8)),7);ex=[None,1,2,3,4,5,6];d[7]=d[8]
    for i,r in enumerate(dense_ranks(d,q,ex,10,11,3)):assert np.array_equal(r,topk(d@q[i],10,ex[i]))
    assert np.array_equal(topk(np.array([1.,2.,2.,2.]),2,1),[2,3]);assert len(topk(np.array([1.]),10,0))==0
    assert metric([2],{2:1,-1:1})[0]<1 and metric([1],{2:1})==(0.,0.,0.)
    assert main_score({'scores':{'test':[{'main_score':.5},{'main_score':.7}]}})==(.6,2)
    assert profile('EmotionClassification')=='affect' and profile('SprintDuplicateQuestions')=='duplicate'
    with tempfile.TemporaryDirectory() as tmp:
        c=Cache(tmp);key={'fixture':1};a,s=c.get(key,3,lambda:np.zeros((3,640),np.uint8),np.uint8,640);assert not s['cache_hit'];a,s=c.get(key,3,lambda:None,np.uint8,640);assert s['cache_hit'];del a
        p=next(Path(tmp).glob('*.npy'));p.write_bytes(b'corrupted');a,s=c.get(key,3,lambda:np.ones((3,640),np.uint8),np.uint8,640);assert not s['cache_hit'] and a.sum()==1920
    r={'results':{'STS14':{m:{'score_x100':float(i)} for i,m in enumerate(MODELS)}}};assert aggregates(r,REPORT)['report21']['completed_common']==1 and not aggregates(r,REPORT)['report21']['complete']
    say('Self-test passed: deterministic ranking, missing-positive gain, score extraction, frozen profile routing, cache recovery and incomplete aggregate handling.')

def parse(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model-dir',type=Path,default=Path.cwd()/'MPHDC_INFERENCE');p.add_argument('--output-dir',type=Path,default=Path.cwd()/'mphdc_inference_benchmark_results')
    p.add_argument('--model-cache',type=Path,default=Path.cwd()/'.knowledge_cache'/'v15_models');p.add_argument('--beir-cache',type=Path,default=Path.cwd()/'.knowledge_cache'/'beir'/'hf')
    p.add_argument('--potion8m-revision');p.add_argument('--potion32m-revision');p.add_argument('--suite',choices=['all','report','fresh'],default='all');p.add_argument('--quick',action='store_true');p.add_argument('--tasks',nargs='+',choices=(*REPORT,*FRESH))
    p.add_argument('--speed-only',action='store_true');p.add_argument('--skip-speed',action='store_true');p.add_argument('--force',action='store_true');p.add_argument('--no-cache',action='store_true');p.add_argument('--offline',action='store_true');p.add_argument('--self-test',action='store_true')
    p.add_argument('--speed-samples',type=int,default=128);p.add_argument('--batch-repeats',type=int,default=3);p.add_argument('--search-samples',type=int,default=48);p.add_argument('--dense-batch',type=int,default=64);p.add_argument('--dense-chunk',type=int,default=16384);p.add_argument('--query-block',type=int,default=16);p.add_argument('--candidates',type=int,default=500);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--worker-info',type=Path,help=argparse.SUPPRESS);p.add_argument('--worker-output',type=Path,help=argparse.SUPPRESS)
    a=p.parse_args(argv);a.model_dir=a.model_dir.resolve();a.output_dir=a.output_dir.resolve();a.model_cache=a.model_cache.resolve();a.beir_cache=a.beir_cache.resolve()
    require(min(a.speed_samples,a.batch_repeats,a.search_samples,a.dense_batch,a.dense_chunk,a.query_block)>0 and a.candidates>=10 and a.seed>=0,'Invalid counts')
    require(not (a.speed_only and a.skip_speed),'Cannot skip speed in speed-only mode')
    if a.offline:os.environ.update({'HF_HUB_OFFLINE':'1','HF_DATASETS_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'})
    return a

def run_worker(a,root,name,snapshot=None):
    info=root/('worker_input_'+name+'.json');out=root/('worker_output_'+name+'.json');atomic(info,{'name':name,'potion':snapshot});out.unlink(missing_ok=True)
    cmd=[sys.executable,'-B',str(Path(__file__).resolve()),'--model-dir',str(a.model_dir),'--worker-info',str(info),'--worker-output',str(out),'--seed',str(a.seed),'--speed-samples',str(a.speed_samples),'--batch-repeats',str(a.batch_repeats)]
    if a.offline:cmd+=['--offline']
    subprocess.run(cmd,check=True);return read(out)

def main(argv=None):
    a=parse(argv)
    with threadpool_limits(limits=1):
        if a.worker_info:speed_worker(a);return
        self_test()
        if a.self_test:return
        for path in (a.output_dir,a.model_cache,a.beir_cache):require(not path.is_relative_to(a.model_dir),'Benchmark output/cache cannot be written inside published distribution')
        cfg,identity=manifest(a.model_dir);vs=versions()
        require(vs['model2vec'] is not None,'Model2Vec required; use your existing .mphdc_v15_env')
        if not a.speed_only:
            require(vs['mteb']==PIN,'MTEB '+PIN+' required; use existing compatible V15 environment')
            # Avoid TensorFlow/Keras inheritance and validate imports before work.
            import transformers
            require(transformers.utils.is_torch_available() and not transformers.utils.is_tf_available(),'Expected PyTorch-only evaluator environment')
            import mteb,datasets
        # Fail on drift in direct released inference dependencies, rather than
        # silently compare a different numerical implementation.
        for n in ('numpy','tokenizers','threadpoolctl','vaderSentiment'):
            pinned=next((v for k,v in cfg['dependency_versions'].items() if k.lower().replace('-','')==n.lower().replace('-','')),None)
            require(pinned is not None and pinned==vs[n],f'Published dependency {n} requires {pinned}; installed {vs[n]}')
        snapshots={m:resolve_potion(m,a) for m in MODELS[1:]}
        ids={'mphdc':identity,**{m:{k:v for k,v in s.items() if k!='snapshot'} for m,s in snapshots.items()}}
        # Selection of tasks and skip-speed excluded so quick/full can resume.
        protocol={'version':VERSION,'script_sha256':sha(__file__),'models':ids,'versions':vs,'platform':platform.platform(),'processor':platform.processor(),'machine':platform.machine(),'python':sys.version,'seed':a.seed,'threads':1,'quality_profiles':{**EXPECTED,**FRESH_PROFILE},'dense_batch':a.dense_batch,'dense_chunk':a.dense_chunk,'query_block':a.query_block,'candidates':a.candidates,'speed_samples':a.speed_samples,'batch_repeats':a.batch_repeats,'search_samples':a.search_samples,'workload_version':1,'normalization':'native MP-HDC geometry; normalize dense to unit FP32 for quality/search'}
        digest=canonical(protocol);root=a.output_dir/('published_'+digest[:20]);root.mkdir(parents=True,exist_ok=True);dest=root/'inference_benchmark_report.json';tasks=list(dict.fromkeys(a.tasks or (QUICK if a.quick else REPORT if a.suite=='report' else FRESH if a.suite=='fresh' else (*REPORT,*FRESH))))
        r=read(dest) if dest.exists() else {'protocol_sha256':digest,'protocol':protocol,'created_utc':now(),'results':{},'speed':{},'errors':{},'notes':['Fresh inference distribution benchmark; no private checkpoint or historical embeddings/scores used.','21 selected report tasks and 4 additional tasks are separate from an official aggregate MTEB leaderboard score. Additional tasks are not proven independent of training.','Frozen report profiles; extra task policy fixed before evaluation. No task weights tuned.','MTEB uses temporary weighted sign vectors; stored MP-HDC code remains 640 B. Classification probes are evaluator training only.','BEIR identical corpus and qrels; linear gain nDCG@10; exclude self-ID; ArguAna missing positives remain in ideal gain.','Speed is measured separately in clean processes, and on real retrieval corpora. Native input limits differ. RSS includes interpreter and allocations; index payload excludes temporary evaluator/cached arrays.','Quality and speed compare the pinned historical Potion revisions and installed Model2Vec implementation; no claims about all future versions.']}
        require(r['protocol_sha256']==digest,'Resume protocol mismatch');r['requested_tasks']=tasks;r['distribution_unchanged']=None
        scorefile=a.model_dir/'final_scorecard.csv'
        if scorefile.is_file():
            with scorefile.open(encoding='utf-8-sig',newline='') as f:r['archived_reference_only']={row['task']:float(row['final']) for row in csv.DictReader(f)}
        write_report(root,r,tasks)
        say(f'Published model {cfg["model_id"][:16]} | {identity["manifested_bytes"]/1e6:.2f} MB | results {root}')
        arena=None
        try:
            say('Verifying the exact published inference package in a fresh process...')
            r['distribution_smoke']=run_worker(a,root,'verify_release');write_report(root,r,tasks)
            if not a.skip_speed:
                for m in MODELS:
                    if m in r['speed'] and not a.force:continue
                    key='speed:'+m;r['speed'].pop(m,None)
                    try:
                        # Fresh process; the parent's evaluator imports cannot inflate worker RSS.
                        r['speed'][m]=run_worker(a,root,m,snapshots.get(m));r['errors'].pop(key,None)
                    except Exception as exc:r['errors'][key]=f'{type(exc).__name__}: {exc}';traceback.print_exc()
                    write_report(root,r,tasks)
            if not a.speed_only:
                arena=Arena(a,root,ids,snapshots)
                for task in tasks:
                    by=r['results'].setdefault(task,{});pending=[m for m in MODELS if m not in by or a.force]
                    if not pending:say(f'{task}: all three models complete; resuming');continue
                    say(f'\n{task} | {TYPES[task]} | test');data=None
                    if task in RETRIEVAL:
                        try:
                            data=beir_data(task,a);say(f'  {len(data.docs):,} documents | {len(data.qs):,} judged queries')
                            for m in list(by):
                                if by[m].get('dataset_sha256')!=data.digest:by.pop(m)
                            pending=[m for m in MODELS if m not in by or a.force];r['errors'].pop(task+':data',None)
                        except Exception as exc:
                            r['errors'][task+':data']=f'{type(exc).__name__}: {exc}';traceback.print_exc();write_report(root,r,tasks);continue
                    for m in pending:
                        key=task+':'+m;by.pop(m,None)
                        try:
                            res=retrieval(arena,m,task,data) if data else official(arena,m,task)
                            # Don't combine mismatched MTEB dataset revisions.
                            for other in by.values():
                                if task not in RETRIEVAL:require(other.get('dataset_revision')==res.get('dataset_revision'),'Dataset revision mismatch across live models')
                            by[m]=res;r['errors'].pop(key,None);say(f'  {m:10s} {res["score_x100"]:.3f} | {res["elapsed_seconds"]:.1f}s')
                        except Exception as exc:r['errors'][key]=f'{type(exc).__name__}: {exc}';traceback.print_exc()
                        write_report(root,r,tasks);gc.collect()
                    del data
        finally:
            if arena:arena.close()
            _,after=manifest(a.model_dir);r['distribution_unchanged']=after==identity;write_report(root,r,tasks)
        for label in ('requested','report21','additional4'):
            z=r['aggregates'][label];say(f'{label}: {z["completed_common"]}/{z["expected"]} common tasks | '+str({m:round(v,3) for m,v in z['means_x100'].items()}))
        relevant={k:v for k,v in r['errors'].items() if k.startswith('speed:') and not a.skip_speed or not a.speed_only and k.split(':')[0] in tasks}
        say(f'Saved {dest} | {len(relevant)} relevant errors | distribution unchanged: {r["distribution_unchanged"]}')
        require(r['distribution_unchanged'],'Distribution changed during benchmark')
        if relevant:raise SystemExit(1)

if __name__=='__main__':main()
