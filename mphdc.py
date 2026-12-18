"""MP-HDC V20 inference-only runtime. No training, torch, MTEB, or downloads.
Original V20 numerical paths and typed P5 geometry preserved.
"""
from __future__ import annotations
import os, sys, json, hashlib, argparse, time, threading, math, re, unicodedata, html, ctypes as C
from pathlib import Path
from dataclasses import dataclass
from types import SimpleNamespace
from collections import Counter, defaultdict
from functools import lru_cache
import importlib.metadata as imetadata
ROOT=Path(__file__).resolve().parent
# Configure the same single-threaded CPU policy as the verified release.
os.environ.update({'TOKENIZERS_PARALLELISM':'false','RAYON_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','HF_HUB_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1'})
sys.dont_write_bytecode=True
_DLL_HANDLES=[]
if os.name=='nt' and hasattr(os,'add_dll_directory'):
    for p in (ROOT/'native', ROOT/'native'/'msvc_redist', ROOT/'python',ROOT/'python'/'DLLs'):
        if p.is_dir():_DLL_HANDLES.append(os.add_dll_directory(str(p)))
import numpy as np
FORMAT='mphdc-final-v20-typed-p5-v1'

POPCOUNT = np.array([i.bit_count() for i in range(256)], np.uint8)



def say(s): print(s, flush=True)



def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()



def checked_codes(x, n, planes):
    x = np.asarray(x)
    if x.dtype != np.uint8 or x.shape not in ((n, planes*128),(n,planes,128)):
        raise ValueError(f'Expected {n} rows of {planes} packed 128-byte planes; got {x.shape}, {x.dtype}')
    return np.ascontiguousarray(x.reshape(n,planes,128))



WORD_RE=re.compile(r"[^\W_]+(?:['’][^\W_]+)*",re.UNICODE)



def words9(text):return WORD_RE.findall(unicodedata.normalize('NFKC',text).casefold())



MASK64 = (1 << 64) - 1



def ptr12(a):return a.ctypes.data



SEM15 = (1,2,0,0,0)



RET15 = (1,2,2,1,0)



def jsonhash15(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode('utf-8')).hexdigest()



def dense_codes15(codes,weights):
    """Exact weighted Hamming -> unit cosine, not float-vector deployment storage."""
    c=checked_codes(codes,len(codes),5);w=np.asarray(weights,dtype=np.float64)
    if w.shape!=(5,) or not np.all(np.isfinite(w)) or np.any(w<0) or not np.any(w):raise ValueError('Invalid weights')
    active=np.flatnonzero(w);n=len(c);d=np.empty((n,len(active)*1024),np.float32)
    for j,i in enumerate(active):
        a=np.unpackbits(c[:,i,:],axis=1,bitorder='little').astype(np.float32)
        a*=2.;a-=1.;a*=np.float32(math.sqrt(w[i]/(1024*w.sum())))
        d[:,j*1024:(j+1)*1024]=a
    return d



def inject17(codes,plane):
    c=checked_codes(codes,len(codes),5);p=np.asarray(plane)
    if p.dtype!=np.uint8 or p.shape!=(len(c),128):raise ValueError('Invalid P5 plane')
    out=c.copy();out[:,4]=p
    return out



VADER_PIN18 = '3.3.2'



AFFECT_CAP18 = 16000



AFFECT_CHUNKS18 = 32



CANDIDATES18 = {
    'polarity': (1., 2., 0., 0., 2.),
    'affect': (1., 2., 0., 0., 2.),
}



POLARITY_NAMES18 = (
    'weighted_compound', 'mean_compound', 'positive_mass', 'negative_mass',
    'subjectivity', 'positive_segment_fraction', 'negative_segment_fraction',
    'peak_positive', 'peak_negative', 'compound_std', 'opening_compound',
    'closing_compound', 'late_weighted_compound', 'absolute_compound',
    'positive_balance', 'closing_minus_opening',
)



EMOTION_TERMS18 = {
    'joy': 'happy happiness cheerful cheerfulness joyful joy joyous delighted delight delightful ecstatic ecstasy elated elation euphoric euphoria glad glee gleeful thrilled thrill enjoyment enjoy enjoyed enjoying fun funny amused amusement laughter laughing laugh smiling smiled smile contentment contented pleased pleasure pleasurable bliss blissful jubilant jubilation',
    'sadness': 'sad sadness sorrow sorrowful unhappy unhappiness miserable misery grief grieving grieve grieved mourn mournful mourning depressed depression depressive dejected dejection despondent despondency downcast gloomy gloom melancholy melancholic lonely loneliness heartbroken heartbreak heartache despair hopeless hopelessness disappointment disappointed disappointing regret regretful regretted weep weeping crying cried tearful tears bereaved bereavement',
    'anger': 'anger angry angrily mad furious fury infuriated infuriating rage raging enraged wrath wrathful outraged outrage irritated irritate irritating irritation annoyed annoying annoyance frustrated frustration frustrating resent resentful resentment hostile hostility hatred hate hated hateful bitterness bitter livid indignant indignation exasperated exasperation aggravated aggravation offended offense offensive',
    'fear': 'fear fears feared fearful fearing afraid frightened fright frighten frightening scared scary scare terrified terror terrifying horror horrified horrifying panic panicked panicking anxious anxiety anxiously worried worry worrying worries nervous nervousness uneasy unease dread dreadful dreading apprehensive apprehension alarm alarmed alarming insecure insecurity vulnerable vulnerability threatened threatening threat timid timidity phobia phobic',
    'disgust': 'disgust disgusted disgusting repulsive repulsed repulsion revolting revolted revolt nauseating nauseated nausea sickening loathe loathed loathing detest detested detestable abhorrent abhor abhorred contempt contemptuous disdain disdainful vile filthy filth gross obnoxious repugnant offensive distaste distasteful aversion',
    'surprise': 'surprise surprises surprised surprising astonish astonished astonishing astonishment amazed amazing amazement amaze shocked shock shocking startled startle startling astounded astounding unexpected unexpectedly bewildered bewildering bewilderment dumbfounded stunned stunning marvel marveled wonder wondrous flabbergasted stupefied',
    'affection': 'love loves loved loving lovable lovely affection affectionate adore adored adoring adoration fond fondness beloved cherished cherish cherishing caring compassion compassionate tenderness tender endearment dear sweetheart devoted devotion romantic romance intimacy intimate enamored infatuated infatuation attraction attracted attachment attached warmth warm cuddle cuddling hug hugging hugged kiss kissing kissed friendship friends friendly kindness kindhearted empathy empathetic sympathy sympathetic',
    'trust': 'trust trusting trusted trustworthy trustworthiness faith faithful confidence confident reliance reliable reliability dependable dependability honest honesty sincere sincerity loyal loyalty respect respectful respected secure safety safe assured assurance reassured reassurance credible credibility belief believe believing',
    'shame_guilt': 'shame ashamed shameful shamefully guilt guilty guiltiness remorse remorseful repent repentance repentant apology apologetic apologize apologised apologized embarrassed embarrassment embarrassing humiliated humiliation humiliating mortified mortification disgrace disgraced disgraceful dishonor dishonour selfreproach blame blamed blameworthy regret regretted regretful',
    'pride': 'pride proud proudly accomplishment accomplished achievement achievements achieve achieved triumphant triumph victory victorious success successful succeeded honor honoured honored honour glory glorious dignity dignified selfesteem admiration admire admired admirable excellence excellent mastery masterful',
    'relief': 'relief relieved relieve relieving comfort comforted comforting comforted consolation consoled soothing soothed soothe calm calmer calming peaceful peace serenity serene tranquil tranquility relaxed relax relaxation restful ease eased reassured reassuring reassurance',
    'anticipation': 'anticipation anticipate anticipated anticipating expect expected expecting expectation expectations hopeful hope hoping hoped optimism optimistic eager eagerly eagerness excited excitement exciting excite await awaited awaiting prospect prospective curiosity curious interest interested intriguing enthusiasm enthusiastic enthused',
}



EMOTION_NAMES18 = tuple(EMOTION_TERMS18) + ('coverage', 'negated_fraction', 'intensified_fraction', 'mixed_categories')



EMO_MAP18 = {}
for _i18, _terms18 in enumerate(EMOTION_TERMS18.values()):
    for _w18 in set(_terms18.split()): EMO_MAP18.setdefault(_w18, []).append(_i18)
EMO_MAP18 = {w: tuple(v) for w,v in EMO_MAP18.items()}
NEG18 = frozenset('not no never neither nor cannot hardly scarcely barely without isnt wasnt arent werent dont doesnt didnt cant couldnt wont wouldnt shouldnt havent hasnt hadnt ain\'t'.split())
INTENS18 = frozenset('very really extremely incredibly absolutely utterly totally deeply intensely enormously tremendously highly especially so too quite strongly desperately exceptionally'.split())
DIMIN18 = frozenset('slightly somewhat rather little mildly barely hardly almost partially'.split())
SCOPE_RESET18 = frozenset('but however although though yet nevertheless nonetheless instead whereas'.split())
WORDS18 = re.compile(r"[^\W_]+(?:['\u2019][^\W_]+)*", re.UNICODE)
BREAK18 = re.compile(r'(?<=[.!?;])\s+|[\r\n]+')
HTML18 = re.compile(r'<\s*/?\s*(?:br|p|div|li)\b[^>]*>', re.I)



def affect_chunks18(text):
    """Bounded contiguous sentence-like chunks, in order, without sampling labels.
    HTML breaks are normalized, not arbitrary markup or the original learned input.
    A fixed character cap matches the original input cap. Long segments are split
    at whitespace; if necessary merge consecutive groups to bound VADER calls.
    """
    raw = html.unescape(HTML18.sub('\n', text[:AFFECT_CAP18])).strip()
    pieces = []
    for part in BREAK18.split(raw):
        part = part.strip()
        if not part: continue
        spans = list(re.finditer(r'\S+', part))
        if len(spans) <= 128: pieces.append(part)
        else:
            for i in range(0,len(spans),128):
                pieces.append(part[spans[i].start():spans[min(i+127,len(spans)-1)].end()])
    if len(pieces) > AFFECT_CHUNKS18:
        n = len(pieces)
        pieces = [' '.join(pieces[i*n//AFFECT_CHUNKS18:(i+1)*n//AFFECT_CHUNKS18]) for i in range(AFFECT_CHUNKS18)]
    return pieces or ['']



def signed01_18(x):
    return .5 + .5*np.clip(x,-1.,1.)



def polarity18(chunks, analyzer):
    """Use actual VADER rule-based scoring (not a home-made VADER imitation)."""
    scores = [analyzer.polarity_scores(t) for t in chunks]
    s = np.asarray([[r[k] for k in ('compound','pos','neg')] for r in scores],dtype=np.float64)
    if s.shape != (len(chunks),3) or not np.isfinite(s).all(): raise ValueError('Invalid VADER scores')
    c,p,n = s.T; c=np.clip(c,-1,1);p=np.clip(p,0,1);n=np.clip(n,0,1)
    w = np.asarray([max(1,len(t.split())) for t in chunks],np.float64);w /= w.sum()
    late = w*np.linspace(.5,1.5,len(w));late /= late.sum()
    pm,nm = float(p@w),float(n@w)
    values = [signed01_18(c@w),signed01_18(c.mean()),2.5*pm,2.5*nm,
              2*(pm+nm),np.mean(c>=.05),np.mean(c<=-.05),max(0.,float(c.max())),max(0.,float(-c.min())),
              c.std(),signed01_18(c[0]),signed01_18(c[-1]),signed01_18(c@late),np.abs(c)@w,
              pm/(pm+nm) if pm+nm>0 else .5,signed01_18((c[-1]-c[0])/2)]
    return np.clip(np.asarray(values,np.float32),0,1)



def emotions18(chunks):
    """Twelve category masses plus four coverage/scope features. Fixed lexicon.
    Negated category words are attenuated, not reclassified into their opposite.
    This shallow local-scope heuristic is deliberately not a syntactic parser.
    """
    mass=np.zeros(len(EMOTION_TERMS18),np.float64);total=matches=negated=intense=0
    for chunk in chunks:
        # Scope ends at punctuation and contrast words, even within VADER chunks.
        for part in re.split(r'[,.!?;:\n]+',unicodedata.normalize('NFKC',chunk).casefold().replace('\u2019',"'")):
            prev=[]
            for word in WORDS18.findall(part):
                total+=1
                if word in SCOPE_RESET18:prev=[];continue
                cats=EMO_MAP18.get(word)
                if cats:
                    matches+=1
                    neg=any(w in NEG18 or w.endswith("n't") for w in prev[-3:])
                    boost=any(w in INTENS18 for w in prev[-2:]);dim=any(w in DIMIN18 for w in prev[-2:])
                    val=(.2 if neg else 1.)*(1.5 if boost else 1.)*(.65 if dim else 1.)
                    negated+=int(neg);intense+=int(boost and not neg)
                    # Preserve overlapping categories, sharing mass instead of counting twice.
                    for i in cats:mass[i]+=val/len(cats)
                prev.append(word)
                if len(prev)>3:prev.pop(0)
    scale=3./math.sqrt(max(1,total));strength=-np.expm1(-scale*mass)
    extras=[min(1.,4.*matches/max(1,total)),negated/max(1,matches),intense/max(1,matches),np.count_nonzero(mass>0)/len(mass)]
    return np.clip(np.concatenate((strength,np.asarray(extras))).astype(np.float32),0,1)



def ordinal18(features):
    """Uniform thermometer code: Hamming = sum of quantized L1 distances.
    The number of features must divide 1024 exactly. No fitting of thresholds.
    """
    x=np.asarray(features,np.float64)
    if x.ndim!=1 or len(x) not in (16,32) or not np.isfinite(x).all():raise ValueError('Invalid affect features')
    bins=1024//len(x);q=np.floor(np.clip(x,0,1)*bins+.5).astype(np.int32)
    return np.packbits((np.arange(bins)[None,:]<q[:,None]).reshape(1024),bitorder='little')



def planes18(text,analyzer):
    chunks=affect_chunks18(text);p=polarity18(chunks,analyzer);e=emotions18(chunks)
    return np.stack((ordinal18(p),ordinal18(np.concatenate((p,e)))),axis=0)



def load_vader18():
    """Pin and fingerprint the actual external dependency and lexical assets."""
    try:version=imetadata.version('vaderSentiment')
    except imetadata.PackageNotFoundError as exc:
        raise RuntimeError('V18 requires vaderSentiment==3.3.2 in the benchmark environment. Install with its Python: -m pip install --no-deps vaderSentiment==3.3.2') from exc
    if version!=VADER_PIN18:raise RuntimeError(f'Expected vaderSentiment=={VADER_PIN18}, found {version}')
    import vaderSentiment.vaderSentiment as mod
    folder=Path(mod.__file__).resolve().parent
    files={name:sha256(folder/name) for name in ('vaderSentiment.py','vader_lexicon.txt','emoji_utf8_lexicon.txt')}
    analyzer=mod.SentimentIntensityAnalyzer()
    a=analyzer.polarity_scores('I am very happy!')['compound'];b=analyzer.polarity_scores('I am not happy.')['compound']
    if not (a>0 and b<a):raise RuntimeError('VADER rule/lexicon startup probe failed')
    info={'package':'vaderSentiment','version':version,'sha256':files,'license':'MIT; C.J. Hutto and contributors','source':'https://github.com/cjhutto/vaderSentiment','lexicon_entries':len(analyzer.lexicon),'authored_emotion_terms':len(EMO_MAP18),'authored_emotion_sha256':jsonhash15(EMOTION_TERMS18),'polarity_feature_names':list(POLARITY_NAMES18),'affect_feature_names':list(POLARITY_NAMES18+EMOTION_NAMES18),'encoding':'uniform ordinal thermometer, 16 x 64 or 32 x 32 bits','cap_characters':AFFECT_CAP18,'maximum_chunks':AFFECT_CHUNKS18}
    return analyzer,info



WEIGHTS19 = tuple(CANDIDATES18['affect'])



STRUCT_WEIGHT20 = .5



STRUCT_BITS20 = 768



def affect_levels20(plane):
    """Lossless compression of V18's canonical 32 x 32 thermometer code."""
    p=np.asarray(plane)
    if p.dtype!=np.uint8 or p.ndim!=2 or p.shape[1]!=128:raise ValueError('Expected N x 128 V18 affect bytes')
    bits=np.unpackbits(p,axis=1,bitorder='little').reshape(len(p),32,32)
    levels=bits.sum(axis=2,dtype=np.uint8)
    if not np.array_equal(bits,np.arange(32,dtype=np.uint8)[None,None,:]<levels[:,:,None]):raise ValueError('Not a canonical V18 affect thermometer plane')
    return np.ascontiguousarray(levels)



def expand_affect20(levels):
    x=np.asarray(levels)
    if x.dtype!=np.uint8 or x.ndim!=2 or x.shape[1]!=32 or np.any(x>32):raise ValueError('Invalid typed affect levels')
    return np.packbits((np.arange(32,dtype=np.uint8)[None,None,:]<x[:,:,None]).reshape(len(x),1024),axis=1,bitorder='little')



def dense_typed20(codes,family,structure_enabled=True):
    c=checked_codes(codes,len(codes),5)
    if family=='affect':return dense_codes15(inject17(c,expand_affect20(c[:,4,:32])),WEIGHTS19)
    if family=='retrieval':return dense_codes15(c,RET15)
    if family=='semantic' or not structure_enabled:return dense_codes15(c,SEM15)
    if family not in ('relatedness','duplicate'):raise ValueError('Unknown V20 scoring family')
    # Weighted cosine of heterogeneous sign blocks. Weight is total block
    # mass, independent of its number of bits. No raw whole-P5 Hamming here.
    w=STRUCT_WEIGHT20;total=3.+w
    a=np.empty((len(c),2048+STRUCT_BITS20),np.float32)
    for i,weight in enumerate((1.,2.)):
        v=np.unpackbits(c[:,i],axis=1,bitorder='little').astype(np.float32);v*=2.;v-=1.;v*=np.float32(math.sqrt(weight/(1024*total)));a[:,1024*i:1024*(i+1)]=v
    v=np.unpackbits(c[:,4,32:],axis=1,bitorder='little').astype(np.float32);v*=2.;v-=1.;v*=np.float32(math.sqrt(w/(STRUCT_BITS20*total)));a[:,2048:]=v
    return a



WORD_COUNTS10={w:i for i,w in enumerate('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split())}



VERBS={'chase':'chases chased','treat':'treats treated','cause':'causes caused',
       'inhibit':'inhibits inhibited','increase':'increases increased','decrease':'decreases decreased',
       'contain':'contains contained','support':'supports supported','oppose':'opposes opposed',
       'follow':'follows followed','precede':'precedes preceded','attack':'attacks attacked'}



VERBS.update({'buy':'buys bought','sell':'sells sold','own':'owns owned','pay':'pays paid','lend':'lends lent','borrow':'borrows borrowed','reduce':'reduces reduced','raise':'raises raised','lower':'lowers lowered','measure':'measures measured','prevent':'prevents prevented'})



VROOT={v:r for r,forms in VERBS.items() for v in (r,*forms.split())}



NOUN=r'(?:[a-z][a-z0-9-]*)(?: [a-z][a-z0-9-]*)?'



VP='(?:'+'|'.join(sorted(VROOT,key=len,reverse=True))+')'



ACTIVE_RE=re.compile(rf'^(?:a |an |the )?({NOUN}) (?:((?:does|did) not) )?({VP}) (?:a |an |the )?({NOUN})[.!?]?$',re.I)



PASSIVE_VP='(?:'+'|'.join(sorted((forms.split()[-1] for forms in VERBS.values()),key=len,reverse=True))+')'



PASSIVE_RE=re.compile(rf'^(?:a |an |the )?({NOUN}) (?:is|was|are|were) (not )?({PASSIVE_VP}) by (?:a |an |the )?({NOUN})[.!?]?$',re.I)



def relation_features(text):
    t=' '.join(unicodedata.normalize('NFKC',text).casefold().split())
    m=PASSIVE_RE.fullmatch(t)
    if m:o,neg,v,s=m.groups()
    else:
        m=ACTIVE_RE.fullmatch(t)
        if not m:return Counter()
        s,neg,v,o=m.groups()
    # Regex is intentionally narrow; do not interpret pronouns, conjunctions,
    # modal or auxiliary words embedded in the nominal slots as resolved facts.
    bad={'and','or','but','not','no','is','are','was','were','has','have','had','it','they','he','she','we','you','i','that','which','can','could','may','might','must','should','will','would','by','to','of','in','on','at'}
    def clean(x):return ' '.join(w for w in x.split() if w not in ('a','an','the'))
    s,o=clean(s),clean(o)
    if not s or not o or bad.intersection(s.split()+o.split()):return Counter()
    return Counter({('triple',s,VROOT[v],o,'negative' if neg else 'positive'):1})



STOP20=frozenset('a an the is are was were be been being do does did has have had am will would shall should can could may might must to of in on at for with by from this that these those it its there as and or but'.split())



NEG20=frozenset(('not','never','no','without','cannot','neither','nor'))



RESET20=frozenset(('but','however','although','yet','and','or','whereas'))



BOUNDARY20=re.compile(r'[.!?;:\n]+')



NUMWORDS20={k:str(v) for k,v in WORD_COUNTS10.items()}



def root20(w):
    if w in NUMWORDS20:return NUMWORDS20[w]
    if w in VROOT:return VROOT[w]
    if w in ('children','men','women','people','mice','geese','feet','teeth'):
        return {'children':'child','men':'man','women':'woman','people':'person','mice':'mouse','geese':'goose','feet':'foot','teeth':'tooth'}[w]
    # Only inflections with relatively unambiguous spelling. The general
    # -ing/-ed forms remain literal instead of guessing a lemma.
    if len(w)>4 and w.endswith('ies'):return w[:-3]+'y'
    if len(w)>3 and w.endswith('s') and not w.endswith(('ss','us','is','ous','ics')):return w[:-1]
    return w



def clauses20(text):
    t=unicodedata.normalize('NFKC',text[:16000]).casefold().replace('\u2019',"'")
    t=re.sub(r"\bcan't\b",'can not',t);t=re.sub(r"\bwon't\b",'will not',t);t=re.sub(r"\b([a-z]+)n't\b",r'\1 not',t)
    return [s.strip() for s in BOUNDARY20.split(t) if s.strip()]



def structure_features20(text,blind=False):
    features=Counter();remaining=192
    for clause in clauses20(text):
        if remaining<=0:break
        ws=words9(clause)[:remaining];remaining-=len(ws)
        # Canonical exact active/passive matches from the existing conservative
        # V10 grammar. Generic text uses local word-order bindings instead.
        rel=relation_features(clause) if len(ws)<=16 else Counter()
        seq=[]
        if rel:
            for _,subj,verb,obj,pol in rel:
                a=' '.join(root20(w) for w in words9(subj));b=' '.join(root20(w) for w in words9(obj));r=root20(verb)
                left,right=sorted((a,b)) if blind else (a,b)
                features[('predicate',left,r,right,pol)]+=4
                seq.extend((root20(w),pol=='negative') for w in words9(subj)+[r]+words9(obj))
        else:
            neg=0
            for i,w in enumerate(ws):
                if w in RESET20:neg=0
                if w in NEG20:
                    if w=='not' and i+1<len(ws) and ws[i+1]=='only':continue
                    neg=3;continue
                if w in STOP20:continue
                seq.append((root20(w),neg>0));neg=max(0,neg-1)
        for i,(w,neg) in enumerate(seq):
            features[('word',w)]+=1
            if neg:features[('negated_word',w)]+=2
            if w.isdigit() and i+1<len(seq):features[('count',seq[i+1][0],w)]+=3
            for j in range(i+1,min(len(seq),i+4)):
                a=(w,int(neg));b=(seq[j][0],int(seq[j][1]));a,b=sorted((a,b)) if blind else (a,b)
                features[('local_pair',j-i,a,b)]+=2 if j==i+1 else 1
    return features



class Structure20:
    """Fixed signed projection of discrete local bindings, one binarization.
    Order-blind control changes only endpoint direction (same feature types,
    distances, negation and count bindings; collisions may merge counts).
    """
    def __init__(self,seed=20020):
        self.seed=int(seed);self.vector=lru_cache(maxsize=8192)(self._vector)
        self.tie=np.unpackbits(np.frombuffer(hashlib.shake_128(f'v20-tie:{seed}'.encode()).digest(96),np.uint8),bitorder='little').astype(bool)
    def _vector(self,key):
        b=hashlib.shake_128(repr((self.seed,key)).encode('utf-8')).digest(96)
        return np.unpackbits(np.frombuffer(b,np.uint8),bitorder='little').astype(np.int8)*2-1
    def project(self,f):
        z=np.zeros(STRUCT_BITS20,np.int32)
        for k,n in sorted(f.items(),key=lambda a:repr(a[0])):z+=self.vector(k).astype(np.int32)*min(6,int(n))
        return np.packbits(np.where(z==0,self.tie,z>0),bitorder='little')
    def one(self,t,blind=False):return self.project(structure_features20(t,blind))



class Native12:
    def __init__(self,cache,compiler=None,library=None):
        if library is None:raise ValueError("A packaged native library is required")
        self.path,self.built=Path(library).resolve(),False
        self.lib=C.CDLL(str(self.path));self.lib.v12_abi.restype=C.c_int
        if self.lib.v12_abi()!=1201:raise RuntimeError('Incompatible V12 DLL ABI')
        P=C.c_void_p;I=C.c_int;D=C.c_double
        sigs={'v12_build_taps':[P,I,P,P],'v12_project':[P,I,P,P,I,P,P,D,P],
              'v12_aggregate':[P,P,I,P,P,P,I,I,I,I,I,P,P], 'v12_pack':[P,I,I,P],
              'v12_scan4':[P,P,I,P],'v12_topk':[P,P,I,P,I,I,P],'v12_popcnt':[]}
        for name,sig in sigs.items():f=getattr(self.lib,name);f.argtypes=sig;f.restype=I
        self.popcnt=bool(self.lib.v12_popcnt());say(f'Native library: {self.path} | hardware POPCNT: {self.popcnt}')
    @staticmethod
    def check(rc,name):
        if rc:raise RuntimeError(f'V12 {name} failed: status {rc}')
    def taps(self,keys,salts):
        a=np.empty((len(keys),32),np.int16);self.check(self.lib.v12_build_taps(ptr12(keys),len(keys),ptr12(salts),ptr12(a)),'build_taps');return a
    def pack(self,logits):
        x=np.ascontiguousarray(logits,np.float32)
        if x.ndim!=3 or x.shape[2]!=1024 or not 1<=x.shape[1]<=5:raise ValueError('Invalid logits')
        a=np.empty((len(x),x.shape[1],128),np.uint8);self.check(self.lib.v12_pack(ptr12(x),len(x),x.shape[1],ptr12(a)),'pack');return a
    @staticmethod
    def packed(q,docs):
        q=np.ascontiguousarray(q);docs=np.ascontiguousarray(docs)
        if q.dtype!=np.uint8 or docs.dtype!=np.uint8 or q.size!=640 or docs.ndim not in (2,3) or docs.size!=len(docs)*640:raise ValueError('Expected packed 640-byte codes')
        return q.reshape(5,128),docs.reshape(-1,5,128)
    def scan(self,q,docs):
        q,d=self.packed(q,docs);out=np.empty((len(d),4),np.int32);self.check(self.lib.v12_scan4(ptr12(q),ptr12(d),len(d),ptr12(out)),'scan4');return out
    def topk(self,q,docs,weights,k=10,exclude=None):
        q,d=self.packed(q,docs);w=np.ascontiguousarray(weights,np.int32)
        if w.shape!=(5,) or np.any(w<0) or np.any(w>1024) or not np.any(w):raise ValueError('Invalid integer weights')
        ex=-1 if exclude is None else int(exclude);k=min(int(k),len(d)-(0<=ex<len(d)));out=np.empty(k,np.int32)
        if k:self.check(self.lib.v12_topk(ptr12(q),ptr12(d),len(d),ptr12(w),ex,k,ptr12(out)),'topk')
        return out



class Native13(Native12):
    def __init__(self,cache,compiler=None,library=None):
        super().__init__(cache,compiler,library)
        P=C.c_void_p;I=C.c_int;U=C.c_uint64;D=C.c_double;S=C.c_char_p
        self.lib.v13_abi.argtypes=[];self.lib.v13_abi.restype=I
        if self.lib.v13_abi()!=1301:raise RuntimeError('Incompatible V13 library')
        table=[S,I,I,P,P,P,P,D,U]
        sigs={'v13_lex_new':(table+table,P),'v13_lex_free':([P],None),'v13_lex_payload':([P],U),'v13_lex_encode':([P,S,P,I,P],I),'v13_hash':([S,I,U],U),'v13_split':([P,I,P,P,P],I),'v13_search':([P,P,P,I,I,I,I,P],I),'v13_refine':([P,P,P,I,P,I,I,P],I)}
        for name,(args,ret) in sigs.items():f=getattr(self.lib,name);f.argtypes=args;f.restype=ret
        say('V13 ABI verified: native lexical counting and split-layout search')



class Native14(Native13):
    def __init__(self,cache,compiler=None,library=None):
        super().__init__(cache,compiler,library)
        P=C.c_void_p;I=C.c_int;U=C.c_uint64;D=C.c_double;F=C.c_float;S=C.c_char_p
        table=[S,I,I,P,P,P,P,D,U]
        sigs={'v14_abi':([],I),'v14_avx2':([],I),'v14_lex_new':(table+table,P),'v14_lex_free':([P],None),'v14_lex_payload':([P],U),'v14_lex_encode':([P,S,P,I,P],I),'v14_heads':([P,P,I,I,I,P,P,P,P,P,F,F,I,P,P],I)}
        for name,(args,ret) in sigs.items():f=getattr(self.lib,name);f.argtypes=args;f.restype=ret
        if self.lib.v14_abi()!=1401:raise RuntimeError('Incompatible V14 ABI')
        self.avx2=bool(self.lib.v14_avx2());say(f'V14 ABI verified | AVX2 available: {self.avx2}')



class Index13:
    """A replacement, not an extra index: P1/P3 hot, P2/P4 cold, P5 reserved.
    Owns exactly N*640 bytes of codes, excluding IDs and transient query work.
    The caller may discard its original canonical code array after construction.
    """
    MODES={'base':0,'signed_p3':1,'signed_char':2,'p1_plus_p3':3,'p1':4}
    def __init__(self,kernel,docs):
        self.kernel=kernel;d=checked_codes(docs,len(docs),5);self.n=len(d)
        if self.n>2**31-1:raise ValueError('Index exceeds int32 row IDs')
        self.hot=np.empty((self.n,256),np.uint8);self.cold=np.empty_like(self.hot);self.reserved=np.empty((self.n,128),np.uint8)
        if self.n:kernel.check(kernel.lib.v13_split(ptr12(d),self.n,ptr12(self.hot),ptr12(self.cold),ptr12(self.reserved)),'split index')
        self.array_bytes=self.hot.nbytes+self.cold.nbytes+self.reserved.nbytes
        assert self.array_bytes==640*self.n
    def canonical(self):
        a=np.empty((self.n,5,128),np.uint8);a[:,0]=self.hot[:,:128];a[:,2]=self.hot[:,128:];a[:,1]=self.cold[:,:128];a[:,3]=self.cold[:,128:];a[:,4]=self.reserved;return a
    @staticmethod
    def query(q):
        q=np.ascontiguousarray(q)
        if q.dtype!=np.uint8 or q.size!=640:raise ValueError('Expected one 640-byte packed query')
        return q.reshape(5,128)
    def topk(self,q,profile='signed_char',k=10,exclude=None):
        q=self.query(q);ex=-1 if exclude is None else int(exclude);k=min(int(k),self.n-int(0<=ex<self.n))
        if k<0:raise ValueError('Negative k')
        out=np.empty(k,np.int32)
        if k:self.kernel.check(self.kernel.lib.v13_search(ptr12(q),ptr12(self.hot),ptr12(self.cold),self.n,ex,self.MODES[profile],k,ptr12(out)),'split search')
        return out
    def refine(self,q,candidates,k=10):
        q=self.query(q);ix=np.ascontiguousarray(candidates,np.int32);k=min(int(k),len(ix))
        if ix.ndim!=1 or k<0:raise ValueError('Invalid candidate array or k')
        out=np.empty(k,np.int32)
        if k:self.kernel.check(self.kernel.lib.v13_refine(ptr12(q),ptr12(self.hot),ptr12(self.cold),self.n,ptr12(ix),len(ix),k,ptr12(out)),'split refine')
        return out
    def progressive(self,q,k=10,candidates=500,exclude=None,first='p1_plus_p3'):
        if candidates<k:raise ValueError('candidate budget must be >= requested k')
        ix=self.topk(q,first,candidates,exclude);return self.refine(q,ix,k),ix



class Lexical:
    def __init__(self,arrays,meta,kernel):
        self.kernel=kernel;self.handle=None;self.arrays=arrays
        def table(p):
            taps=arrays[p+'_taps'];roots=arrays[p+'_roots'];salts=arrays[p+'_salts'];tie=arrays[p+'_tie'];blob=arrays[p+'_blob'].tobytes()
            n=len(roots)
            if n<1 or n>2**31-1 or taps.shape!=(n,32) or taps.dtype!=np.int16 or roots.shape!=(n,) or roots.dtype!=np.float64 or salts.dtype!=np.uint64 or tie.dtype!=np.uint8 or salts.shape!=(32,) or tie.size!=1024 or blob.count(b'\0')!=n or len(blob)>2**31-1 or not blob.endswith(b'\0'):
                raise ValueError('Invalid compiled lexical table '+p)
            if np.any(taps==0) or np.any(np.abs(taps.astype(np.int32))>1024) or not np.isfinite(roots).all():raise ValueError('Invalid lexical projection values')
            return [blob,len(blob),n,ptr12(taps),ptr12(roots),ptr12(salts),ptr12(tie),float(meta[p]['fallback']),int(meta[p]['seed'])&MASK64]
        self.handle=kernel.lib.v14_lex_new(*table('word'),*table('char'))
        if not self.handle:raise RuntimeError('Compact lexical table initialization failed')
        self.dictionary_payload_bytes=int(kernel.lib.v14_lex_payload(self.handle))
    def close(self):
        if self.handle:self.kernel.lib.v14_lex_free(self.handle);self.handle=None
    def __del__(self):
        if getattr(self,'handle',None):self.close()

    @staticmethod
    def normalize(text):
        return ' '.join(words9(text)).encode('utf-8')



    def encode_normalized(self,rows,out=None):
        if not self.handle:raise RuntimeError('Lexical engine closed')
        n=len(rows);sizes=[len(x) for x in rows];total=sum(sizes)
        if total>2**31-1:raise ValueError('Lexical batch too large')
        off=np.empty(n+1,np.int32);off[0]=0;np.cumsum(sizes,dtype=np.int32,out=off[1:]);blob=b''.join(rows)
        a=np.empty((n,2,128),np.uint8) if out is None else out
        if a.shape!=(n,2,128) or a.dtype!=np.uint8 or not a.flags.c_contiguous:raise ValueError('Expected contiguous lexical output')
        if n:self.kernel.check(self.kernel.lib.v14_lex_encode(self.handle,blob,ptr12(off),n,ptr12(a)),'compact lexical encode')
        return a



    def encode_batch(self,texts):return self.encode_normalized([self.normalize(s) for s in texts])



    def encode(self,text,out=None):
        a=self.encode_batch([text])[0]
        if out is not None:out[:]=a;return out
        return a



class Learned:
    def __init__(self,base,kernel,arrays,prune):
        self.base=base;self.kernel=kernel;self.cfg=base.cfg;self.prune=prune
        self.lex=arrays['lex'];self.ctx=arrays['ctx'];self.roles=arrays['roles'];self.hw=arrays['hw'];self.hb=arrays['hb']
        self.lw=self.lex.shape[1];self.cw=self.ctx.shape[1]
        self.ref=SimpleNamespace(lw=arrays['lw'],lb=arrays['lb'],compress=arrays.get('compress'),norm=self.norm)
        c=self.cfg;heads=2048 if prune else 4096
        shapes={'lex':((c.vocab_size,c.width),np.int8),'ctx':((c.vocab_size,self.cw),np.int8),'roles':((8,self.cw),np.int32),'hw':((c.bottleneck,heads),np.float32),'hb':((heads,),np.float32),'lw':((c.width,1024),np.float32),'lb':((1024,),np.float32)}
        if self.ref.compress is not None:shapes['compress']=((4*self.cw,c.bottleneck),np.float32)
        elif c.bottleneck!=4*self.cw:raise ValueError('Invalid missing compressor')
        for key,(shape,dt) in shapes.items():
            a=arrays[key]
            if a.shape!=shape or a.dtype!=dt or not a.flags.c_contiguous:raise ValueError('Invalid learned array '+key)
        if not 0<=c.pad_id<c.vocab_size or not 0<=c.unk_id<c.vocab_size:raise ValueError('Invalid tokenizer IDs')
    @staticmethod
    def norm(x,width):
        return x*(np.float32(math.sqrt(width))/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),np.float32(1e-8)))

    def batch_features(self,rows):
        if any(len(r)>1024 for r in rows):raise ValueError('Learned cap >1024 not validated')
        offsets=np.empty(len(rows)+1,np.int32);offsets[0]=0;np.cumsum([len(r) for r in rows],dtype=np.int32,out=offsets[1:]);ids=np.fromiter((i for row in rows for i in row),np.int32,count=int(offsets[-1]))
        l=np.empty((len(rows),self.lw),np.float32);z=np.empty((len(rows),4*self.cw),np.float32)
        self.kernel.check(self.kernel.lib.v12_aggregate(ptr12(ids),ptr12(offsets),len(rows),ptr12(self.lex),ptr12(self.ctx),ptr12(self.roles),self.cfg.vocab_size,self.lw,self.cw,self.cfg.pad_id,self.cfg.unk_id,ptr12(l),ptr12(z)),'aggregate')
        return l,z



    def features(self,rows):
        if len(rows)!=1:return self.batch_features(rows)
        ids=np.ascontiguousarray(rows[0],np.int32)
        if ids.ndim!=1 or len(ids)>1024:raise ValueError('Invalid learned token row')
        off=np.array([0,len(ids)],np.int32);l=np.empty((1,self.lw),np.float32);z=np.empty((1,4*self.cw),np.float32)
        self.kernel.check(self.kernel.lib.v12_aggregate(ptr12(ids),ptr12(off),1,ptr12(self.lex),ptr12(self.ctx),ptr12(self.roles),self.cfg.vocab_size,self.lw,self.cw,self.cfg.pad_id,self.cfg.unk_id,ptr12(l),ptr12(z)),'aggregate')
        return l,z



    def heads(self,l,z):
        r=self.ref;n=len(l);l=r.norm(l,self.cfg.width)@r.lw+r.lb
        if r.compress is not None:z=z@r.compress
        z=r.norm(z,self.cfg.bottleneck);raw=(z@self.hw+self.hb).reshape(n,2 if self.prune else 4,1024)
        if self.cfg.anchor_mix:raw[:,1:]+=np.float32(self.cfg.anchor_mix)*raw[:,:1]
        if self.prune:
            a=np.zeros((n,5,128),np.uint8);a[:,[0,1,4]]=self.kernel.pack(np.concatenate((raw[:,:1],l[:,None],raw[:,1:]),axis=1));return a
        return self.kernel.pack(np.concatenate((raw[:,:1],l[:,None],raw[:,1:]),axis=1))



    def encode(self,rows):return self.heads(*self.features(rows))



class TokenizerBase:
    def __init__(self,path,config,batch):
        from tokenizers import Tokenizer
        self.cfg=SimpleNamespace(**config);self.tok=Tokenizer.from_file(str(path));self.batch=batch
        if self.tok.get_vocab_size()!=self.cfg.vocab_size or self.tok.token_to_id('[PAD]')!=self.cfg.pad_id or self.tok.token_to_id('[UNK]')!=self.cfg.unk_id:raise ValueError('Tokenizer does not match model')

    @staticmethod
    def knowledge_text(text,e,budget):
        if budget=='v7':return text
        raw=text[:16000]
        if not e.overflowing:return raw
        # The original training tokenizer truncates on the right. Offsets are
        # into the original string, not vocabulary piece lengths. Never extend
        # to later words that the learned model did not receive.
        ends=[int(end) for start,end in e.offsets if end>start]
        if not ends:return ''
        end=max(ends)
        if end>len(raw):raise ValueError('Tokenizer offsets exceed source text; use --knowledge-budget v7 to compare the original raw-text policy')
        return raw[:end]



    def tokenize_one(self,text,length):
        self.tok.no_padding(); self.tok.enable_truncation(max_length=length)
        return self.tok.encode(text[:16000],add_special_tokens=False)



class Hybrid:
    def __init__(self,base,kernel,lex,learned):self.base=base;self.kernel=kernel;self.lex=lex;self.learned=learned

    def prepare(self,texts,learned_cap,lexical_cap):
        if not 1<=learned_cap<=1024 or not learned_cap<=lexical_cap<=4096:raise ValueError('Require 1 <= learned <= lexical <= 4096 and learned <=1024')
        tok=self.base.tok;tok.no_padding();tok.enable_truncation(max_length=lexical_cap)
        es=tok.encode_batch([t[:16000] for t in texts],add_special_tokens=False);unk=self.base.cfg.unk_id
        rows=[];prefix=[];trunc_l=0;trunc_x=0
        for text,e in zip(texts,es):
            rows.append([i for i in e.ids[:learned_cap] if i!=unk]);raw=self.base.knowledge_text(text,e,'model-prefix');prefix.append(raw)
            trunc_l+=len(e.ids)>learned_cap or bool(e.overflowing);trunc_x+=raw!=text
        return rows,prefix,trunc_l,trunc_x



    def encode_batch(self,texts,learned_cap,lexical_cap):
        out=np.empty((len(texts),5,128),np.uint8);tl=tx=0;st=time.perf_counter();parts=defaultdict(float)
        for i in range(0,len(texts),self.base.batch):
            t=texts[i:i+self.base.batch];a=time.perf_counter();rows,prefix,u,v=self.prepare(t,learned_cap,lexical_cap);parts['tokenization_prefix']+=time.perf_counter()-a;tl+=u;tx+=v
            a=time.perf_counter();l,z=self.learned.features(rows);parts['learned_accumulation']+=time.perf_counter()-a
            a=time.perf_counter();p=self.learned.heads(l,z);parts['learned_fp32_heads_pack']+=time.perf_counter()-a
            a=time.perf_counter();norm=[self.lex.normalize(s) for s in prefix];parts['unicode_word_boundaries']+=time.perf_counter()-a
            a=time.perf_counter();p[:,2:4]=self.lex.encode_normalized(norm);parts['native_lexical']+=time.perf_counter()-a;out[i:i+len(t)]=p
            if len(texts)>=10000 and i and (i//self.base.batch)%max(1,10000//self.base.batch)==0:say(f'  encoded {i:,}/{len(texts):,}')
        elapsed=time.perf_counter()-st;return out,{'texts':len(texts),'seconds':elapsed,'texts_per_second':len(texts)/max(elapsed,1e-12),'learned_truncated':int(tl),'lexical_truncated':int(tx),'bytes':out.nbytes,'cache_hit':False,'component_seconds':dict(parts)}



    def one(self,text,lc,xc):return self.one_components(text,lc,xc)[0]



    def one_components(self,text,lc,xc):
        if not 1<=lc<=min(1024,xc) or xc>4096:raise ValueError('Invalid query caps')
        a=time.perf_counter_ns();e=self.base.tokenize_one(text,xc);rows=[[i for i in e.ids[:lc] if i!=self.base.cfg.unk_id]];raw=self.base.knowledge_text(text,e,'model-prefix');b=time.perf_counter_ns();l,z=self.learned.features(rows);c=time.perf_counter_ns();p=self.learned.heads(l,z)[0];d=time.perf_counter_ns();s=self.lex.normalize(raw);f=time.perf_counter_ns();p[2:4]=self.lex.encode_normalized([s])[0];g=time.perf_counter_ns();return p,{'tokenizer_prefix':b-a,'learned_integer':c-b,'fp32_heads_pack':d-c,'unicode_word_boundaries':f-d,'native_lexical':g-f,'component_total':g-a}



def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()



def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))



def inside(path,root):
    try:Path(path).resolve().relative_to(Path(root).resolve());return True
    except ValueError:return False



def local_path(rel):
    p=(ROOT/rel).resolve()
    if not inside(p,ROOT):raise ValueError('Path escapes release: '+str(rel))
    return p



@dataclass(frozen=True)
class EncodedBatch:
    """Packed bytes plus explicit format/completeness metadata (not per-row storage)."""
    packed: np.ndarray
    model_id: str
    complete: bool
    role: str
    def __post_init__(self):
        x=np.asarray(self.packed)
        if x.dtype!=np.uint8 or x.ndim!=2 or x.shape[1]!=640:raise ValueError('Expected N x 640 uint8 codes')
        if self.role not in ('query','document','symmetric'):raise ValueError('Invalid role')
        if not isinstance(self.complete,bool):raise ValueError('Invalid completeness flag')
        if self.complete and np.any(x[:,512:544]>32):raise ValueError('Invalid typed affect levels')
        if not self.complete and np.any(x[:,512:]):raise ValueError('Retrieval-only codes must have zero P5')
        object.__setattr__(self,'packed',np.ascontiguousarray(x))
    @property
    def nbytes(self):return self.packed.nbytes
    def __len__(self):return len(self.packed)



class ReleaseIndex:
    def __init__(self,engine,codes):
        engine._validate(codes);self.model_id=codes.model_id;self.complete=codes.complete
        self.index=engine.mod.Index13(engine.kernel,codes.packed)
    @property
    def nbytes(self):return self.index.array_bytes
    def __len__(self):return self.index.n



class Runtime:
    """Exact V20 profiles. Encode full for all families; fast retrieval skips P5.
    Serialized calls protect the mutable tokenizer. No per-query checkpoint reads.
    """
    def __init__(self, verify_critical=True):
        from threadpoolctl import threadpool_limits
        self.cfg=read_json(ROOT/'release.json');self.model_id=self.cfg['model_id']
        if self.cfg['format']!=FORMAT:raise ValueError('Incompatible model format')
        if verify_critical:
            for rel,expected in self.cfg['critical_sha256'].items():
                if sha(local_path(rel))!=expected:raise RuntimeError('Model file changed: '+rel)
        self.mod=sys.modules[__name__];self.lock=threading.RLock();self.closed=False
        self.blas=threadpool_limits(limits=1,user_api='blas')
        self.kernel=Native14(ROOT/'native',library=local_path(self.cfg['paths']['native_library']))
        self.analyzer,self.knowledge=load_vader18()
        if jsonhash15(self.knowledge)!=jsonhash15(self.cfg['knowledge']):raise RuntimeError('Frozen affect lexicon or rules changed')
        self.structure=Structure20(seed=self.cfg['settings']['structure_seed'])
        with np.load(local_path(self.cfg['paths']['weights']),allow_pickle=False) as z:
            arrays={name:np.ascontiguousarray(z[name]) for name in z.files}
        self.base=TokenizerBase(local_path(self.cfg['paths']['tokenizer']),self.cfg['learned_config'],self.cfg['settings']['batch'])
        self.lex=Lexical(arrays,self.cfg['lexical_config'],self.kernel)
        try:self.hybrid=Hybrid(self.base,self.kernel,self.lex,Learned(self.base,self.kernel,arrays,self.cfg['settings']['prune_heads']))
        except BaseException:self.lex.close();raise
    def _check(self):
        if self.closed:raise RuntimeError('Runtime is closed')
    def _validate(self,codes):
        self._check()
        if not isinstance(codes,EncodedBatch) or codes.model_id!=self.model_id:raise ValueError('Codes must carry this release model_id')
    @staticmethod
    def _texts(texts):
        if isinstance(texts,str):texts=[texts]
        else:texts=list(texts)
        if not all(isinstance(t,str) for t in texts):raise TypeError('Texts must be strings')
        return texts
    @staticmethod
    def _caps(role):
        if role=='query':return 128,128
        if role in ('document','symmetric'):return 192,384
        raise ValueError('Role must be query, document or symmetric')
    def _encode(self,texts,role,complete):
        self._check();texts=self._texts(texts);lc,xc=self._caps(role)
        with self.lock:
            if not texts:return EncodedBatch(np.empty((0,640),np.uint8),self.model_id,complete,role)
            # Preserve actual V15 deployment convention: single-query / batched documents.
            if role=='query':c=np.stack([self.hybrid.one(t,lc,xc) for t in texts])
            else:c=self.hybrid.encode_batch(texts,lc,xc)[0]
            c=np.ascontiguousarray(c.reshape(-1,5,128));c[:,4]=0
            if complete:
                for i,t in enumerate(texts):
                    # Exactly the selected V18 affect candidate and V20 structure.
                    old=self.mod.planes18(t,self.analyzer)[1:2]
                    c[i,4,:32]=self.mod.affect_levels20(old)[0]
                    c[i,4,32:]=self.structure.one(t)
            return EncodedBatch(c.reshape(-1,640),self.model_id,complete,role)
    def encode(self,texts,role='symmetric'):
        """Complete V20 typed representation (affect and structure are computed)."""
        return self._encode(texts,role,True)
    def encode_query(self,text):return self.encode([text],role='query')
    def encode_documents(self,texts):return self.encode(texts,role='document')
    def encode_retrieval(self,texts,role='document'):
        """V14-speed P1-P4 plus zero P5; valid only for semantic/retrieval profiles."""
        return self._encode(texts,role,False)
    def encode_retrieval_query(self,text):return self.encode_retrieval([text],role='query')
    def family_for_task(self,task):
        try:return self.cfg['task_profiles'][task]
        except KeyError:raise ValueError('Unknown report task: declare an application family explicitly') from None
    @staticmethod
    def _family(family):
        aliases={'relatedness':'semantic','classification':'semantic','clustering':'semantic','summarization':'semantic','reranking':'retrieval','affective_classification':'affect'}
        f=aliases.get(family,family)
        if f not in ('semantic','retrieval','affect','duplicate'):raise ValueError('Invalid family: '+str(family))
        return f
    def vectors(self,codes,family='semantic'):
        """Temporary MTEB-compatible unit sign vectors, NOT 640-byte storage."""
        self._validate(codes);f=self._family(family)
        if f in ('affect','duplicate') and not codes.complete:raise ValueError('Complete typed P5 is required for '+f)
        return self.mod.dense_typed20(codes.packed.reshape(-1,5,128),f)
    def similarity(self,left,right,family='semantic'):
        """Rowwise cosine-equivalent similarity from integer Hamming/L1 distances.
        One-row broadcasting is supported. No float expansion of the embeddings.
        """
        self._validate(left);self._validate(right);f=self._family(family)
        if f in ('affect','duplicate') and not(left.complete and right.complete):raise ValueError('Complete typed P5 required')
        return packed_similarity(left.packed,right.packed,f,self.mod)
    def build_index(self,codes):return ReleaseIndex(self,codes)
    def search(self,text,index,k=10,candidates=None,exclude=None,profile='retrieval'):
        """Fast native retrieval. Default exact. Set candidates=500 for progressive.
        Returns corpus row IDs in ranked order. No affect/structure computation.
        """
        self._check();f=self._family(profile)
        if not isinstance(index,ReleaseIndex) or index.model_id!=self.model_id:raise ValueError('Index belongs to another release')
        if f not in ('semantic','retrieval'):raise ValueError('Native search supports semantic or retrieval profiles only')
        if isinstance(k,bool) or not isinstance(k,int) or k<0:raise ValueError('k must be nonnegative integer')
        if exclude is not None and (not isinstance(exclude,int) or not 0<=exclude<len(index)):raise ValueError('Invalid exclusion row')
        q=self.encode_retrieval_query(text).packed[0]
        if candidates is None:return index.index.topk(q,'base' if f=='semantic' else 'signed_char',k,exclude)
        if f!='retrieval' or not isinstance(candidates,int) or candidates<max(k,1):raise ValueError('Progressive retrieval requires candidates >= k and >= 1')
        return index.index.progressive(q,k,candidates,exclude)[0]
    def save_codes(self,codes,path):
        """Save .npy packed codes plus a JSON sidecar. No pickle, no overwrite."""
        self._validate(codes);p=Path(path)
        if p.suffix.lower()!='.npy':raise ValueError('Use an .npy path')
        side=p.with_suffix('.json');p.parent.mkdir(parents=True,exist_ok=True)
        if p.exists() or side.exists():raise FileExistsError(p)
        with p.open('xb') as h:np.save(h,codes.packed,allow_pickle=False)
        with side.open('x',encoding='utf-8') as h:json.dump({'format':FORMAT,'model_id':codes.model_id,'complete':codes.complete,'role':codes.role,'rows':len(codes),'sha256':sha(p)},h,indent=2)
    def load_codes(self,path):
        p=Path(path);meta=read_json(p.with_suffix('.json'))
        if meta['format']!=FORMAT or meta['model_id']!=self.model_id or sha(p)!=meta['sha256']:raise ValueError('Incompatible or corrupted code file')
        codes=EncodedBatch(np.load(p,allow_pickle=False),meta['model_id'],meta['complete'],meta['role'])
        if len(codes)!=meta['rows']:raise ValueError('Code row count mismatch')
        return codes
    def close(self):
        with self.lock:
            if not self.closed:self.lex.close();self.closed=True
    def __enter__(self):self._check();return self
    def __exit__(self,*exc):self.close()



def packed_similarity(a,b,f,mod):
    a=mod.checked_codes(a,len(a),5);b=mod.checked_codes(b,len(b),5)
    if len(a)!=len(b) and len(a)!=1 and len(b)!=1:raise ValueError('Row counts must match or one input must contain one row')
    pc=mod.POPCOUNT
    if f=='retrieval':weights=mod.RET15[:4]
    else:weights=mod.SEM15[:4]
    d=pc[np.bitwise_xor(a[:,:4],b[:,:4])].sum(axis=2,dtype=np.int64)
    numerator=(1.-2.*d/1024.)@np.asarray(weights,dtype=np.float64);total=float(sum(weights))
    if f=='affect':
        l=a[:,4,:32].astype(np.int16);r=b[:,4,:32].astype(np.int16)
        if np.any(l>32) or np.any(r>32):raise ValueError('Invalid affect levels')
        w=float(mod.WEIGHTS19[4]);numerator+=w*(1.-2.*np.abs(l-r).sum(axis=1,dtype=np.int64)/1024.);total+=w
    elif f=='duplicate':
        w=mod.STRUCT_WEIGHT20;numerator+=w*(1.-2.*pc[a[:,4,32:]^b[:,4,32:]].sum(axis=1,dtype=np.int64)/768.);total+=w
    return numerator/total



def verify_manifest():
    m=read_json(ROOT/'manifest.json');size=0
    for rel,info in m['files'].items():
        p=local_path(rel)
        if not p.is_file() or p.stat().st_size!=info['bytes'] or sha(p)!=info['sha256']:raise RuntimeError('Integrity failure: '+rel)
        size+=info['bytes']
    return {'verified_files':len(m['files']),'verified_bytes':size}

def smoke():
    result=verify_manifest();cfg=read_json(ROOT/'release.json');probes=read_json(ROOT/'parity_probes.json')
    with Runtime() as rt:
        texts=probes['texts'];c=rt.encode(texts);q=rt.encode(texts,'query');f=rt.encode_retrieval(texts,'symmetric');fq=rt.encode_retrieval(texts,'query')
        for key,code in [('document',c),('query',q),('fast_document',f),('fast_query',fq)]:
            if hashlib.sha256(code.packed.tobytes()).hexdigest()!=probes['sha256'][key]:raise RuntimeError('Export parity failed: '+key)
        for family in ('semantic','retrieval','affect','duplicate'):
            rev=EncodedBatch(c.packed[::-1].copy(),rt.model_id,True,'symmetric');s=rt.similarity(c,rev,family)
            if not np.allclose(s,(rt.vectors(c,family).astype(np.float64)*rt.vectors(rev,family).astype(np.float64)).sum(1),atol=2e-6,rtol=0):raise RuntimeError('Similarity mismatch: '+family)
        idx=rt.build_index(f);one=rt.encode_retrieval_query(texts[0]);oracle=np.lexsort((np.arange(len(f)),-rt.similarity(one,f,'retrieval')))[:5]
        if not np.array_equal(rt.search(texts[0],idx,k=5),oracle) or not np.array_equal(rt.search(texts[0],idx,k=5,candidates=500),oracle):raise RuntimeError('Search parity failed')
        results={'model_id':rt.model_id,'probe_count':len(texts),'packed_bytes':640,'reference_parity':'pass','search':'pass','profiles':'pass','weights_array_bytes':cfg['weights_array_bytes'],'native_dictionary_payload_bytes':rt.lex.dictionary_payload_bytes}
    heavy=[n for n in sys.modules if n.split('.')[0] in ('torch','tensorflow','keras','transformers','mteb','datasets','sentence_transformers','model2vec','sklearn','scipy')]
    if heavy:raise RuntimeError('Unexpected heavy dependencies: '+repr(heavy[:10]))
    return {**result,**results,'heavy_imports':0}

def main():
    p=argparse.ArgumentParser(description='MP-HDC V20 inference');p.add_argument('--verify',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--text');a=p.parse_args()
    if a.smoke:print(json.dumps(smoke(),indent=2));return
    if a.verify:print(json.dumps(verify_manifest(),indent=2));return
    if a.text is not None:
        with Runtime() as rt:print(rt.encode_query(a.text).packed[0].tobytes().hex())
    else:p.print_help()
if __name__=='__main__':main()
