"""Evaluate generator and ranking ablations on the same T-2 requests."""
from graph_eval import MIXES,CACHE,load,mix,quota,evaluate,pl,np,C
from temporal_sources import NAMES
from intent_features import DEST,queries
from check_recall import audit
from collections import defaultdict

def data():
    x,y=load()
    for file in ('graph','graph_best','temporal'):
        z=pl.read_parquet(CACHE/f'{file}.parquet')
        if file=='graph_best':z=z.rename({'items':'base'})
        x=x.join(z,on='request_id',validate='1:1')
    s=pl.read_parquet(DEST/'scores.parquet')
    scores=s.group_by('request_id').agg(C(k).sort_by('i') for k in s.columns[2:]+['i'])
    x=x.join(scores,on='request_id',how='left',validate='1:1')
    assert len(x)==len(y)
    return x,y

def variants(x):
    h=x['history']
    fallback=x['rrf']
    yield 'base',x['base']
    yield 'history',h
    weights=dict(MIXES['all_graph'],history=3.)
    score=defaultdict(float)
    def add(s,ls,w):
        for j,i in enumerate(ls,1):s[i]+=w/(15+j)
    for k,w in weights.items():add(score,x[k],w)
    def blend(names,scale=1):
        a=score.copy()
        for k in names:add(a,x[k],scale)
        return sorted(a,key=a.get,reverse=True)+fallback
    order=blend([])
    assert quota(h,order,7)==x['base']
    for name in NAMES:
        yield name,x[name]
        yield 'add_'+name,quota(h,blend([name]),7)
    for name,keys in [('seq',['adjacent','forward']),('active',['live','conversion']),('all',NAMES)]:
        yield 'add_'+name,quota(h,blend(keys,.5),7)
    for k in ('basic','gaps','returns','full'):
        prob=dict(zip(x['i'] or [],x[k] or []))
        # Unmatched items retain their exact slots in the fixed set.
        def replace(ls):
            swap=iter(sorted((i for i in ls if i in prob),key=prob.get,reverse=True))
            return [next(swap) if i in prob else i for i in ls]
        yield 'hist_'+k,replace(h)
        yield 'fixed_'+k,replace(x['base'])
        if k=='full':
            seq=replace(h)
            for n in [1,3,5,7,10]:
                yield 'priority_'+str(n),quota(seq,order,n)
            for p in [.01,.025,.05]:
                # Confidence gating, avoiding a forced minimum number of seen items.
                keep=[i for i in seq if prob.get(i,0)>=p]
                yield 'gate_'+str(p),quota(keep,order,10)
            yield 'full_active',quota(seq,blend(['live','conversion'],.5),7)
            yield 'full_seq',quota(seq,blend(['adjacent','forward'],.5),7)

def paired(y,z,ref,trial,metric):
    users=dict(queries(2).select('request_id','user_id').iter_rows())
    differences=defaultdict(float)
    for q,a,b in z.select('request_id',ref,trial).iter_rows():
        def val(ls):return evaluate({q:y[q]},{q:ls})[metric]
        differences[users[q]]+=val(b)-val(a)
    x=np.array(list(differences.values()))
    rng=np.random.default_rng(42)
    boot=np.concatenate([rng.choice(x,size=(50,len(x))).sum(axis=1)/len(y) for _ in range(40)])
    l,r=np.quantile(boot,[.025,.975])
    return dict(reference=ref,trial=trial,metric=metric,delta=x.sum()/len(y),low=l,high=r,users=len(x))

def main():
    a,y=data()
    chunks=[]
    for f in a.iter_slices(100):
        rows=[dict(variants(x)) for x in f.iter_rows(named=True)]
        chunks.append(pl.DataFrame(rows,schema={k:pl.List(pl.Int32) for k in rows[0]}))
    pred=pl.concat(chunks).with_columns(a['request_id'])
    keys=a['request_id'].to_list()
    report=[]
    for k in pred.columns[:-1]:
        m=evaluate(y,dict(zip(keys,pred[k].to_list())))
        report.append(dict(method=k,**{j:m[j] for j in ('recall100','ndcg10','recall10','hit10','evaluated')}))
    r=pl.DataFrame(report)
    r.write_csv(DEST/'metrics.csv')
    win=r.sort('recall100',descending=True)['method'][0]
    best=r.sort('ndcg10',descending=True)['method'][0]
    print('recall',win,'ndcg',best,flush=True)
    pred.select('request_id',C(win).alias('items')).write_parquet(CACHE/'temporal_best.parquet')
    pred.select('request_id',C(best).alias('items')).write_parquet(CACHE/'intent_best.parquet')
    tests=[('base',win,'recall100'),('base',best,'ndcg10'),('base','fixed_full','ndcg10'),
           ('fixed_basic','fixed_full','ndcg10'),('fixed_returns','fixed_full','ndcg10')]
    pl.DataFrame([paired(y,pred,*test) for test in tests if test[0]!=test[1]]).write_csv(DEST/'paired.csv')
    audit(NAMES,'temporal.parquet','temporal_best.parquet')
    audit([],'temporal.parquet','intent_best.parquet')
if __name__=='__main__':main()
