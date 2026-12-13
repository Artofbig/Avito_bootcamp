"""Candidate union and point-in-time ranking features."""
from collections import defaultdict
from run_training import Group,groups,labels,assess
from dataset import Path,pl,C,np,D
from heuristics import graph,neighbors,NAMES,SOURCES

WEIGHTS=dict(neighbors=1,geo_cf=1,anchor_cf=.35,wide=1,bm25=.6,rp3=.45,
             intent=.55,sknn=.25,view_msg=.25,history=3)

def make_rows(g,external,limit):
    a=g.a
    p=a.filter(C('u').is_in(g.q['user_id'].unique().to_list())).group_by('u','i').agg(
        (C('e')==2).any().alias('contact'),(C('e')==1).any().alias('fav'),C('t').max().alias('last')).sort('u','i')
    h={k:p[k].to_numpy() for k in p.columns}
    recent=a.filter(C('t')>=g.T-10*D)
    q=g.q.to_dicts()
    sources=defaultdict(dict)
    if len(recent):
        for fn,names in [(neighbors,SOURCES),(graph,NAMES)]:
            for r,*lists in fn(recent,q,h,g.T):
                sources[r].update(zip(names,lists))
    for j,row in enumerate(q):
        r=row['request_id']
        old,last,views,fav,msg=g.profile(j)
        strength=(1+np.log1p(views))*(1+3*(fav>0))*np.exp((last-g.T)/(3*D))
        pool=sources[r]
        for name in SOURCES+NAMES: pool.setdefault(name,[])
        pool['history']=[int(g.ids[z]) for z in old[np.argsort(-strength,kind='stable')] if g.ids[z]!=row['anchor_item_id'] and not msg[np.searchsorted(old,z)]][:100]
        pool['pop']=g.ids[g.select(j,g.pop,limit)].tolist()
        for name,data in external.items():
            items,scores,trained=data[r]
            pool[name]=items
        sums=defaultdict(float)
        for name,w in WEIGHTS.items():
            for k,i in enumerate(pool[name],1): sums[i]+=w/(15+k)
        base=list(dict.fromkeys(pool['history'][:7]+sorted(sums,key=sums.get,reverse=True)+pool['pop']))
        for name in external:
            for k,i in enumerate(pool[name],1): sums[i]+=.45/(15+k)
        ids=list(dict.fromkeys(base[:100]+sorted(sums,key=sums.get,reverse=True)+base))[:limit]
        if not ids: continue
        ix=np.searchsorted(g.ids,ids)
        assert np.array_equal(g.ids[ix],ids)
        assert row['anchor_item_id'] not in ids and not set(ix).intersection(old[msg>0])
        b={'request_id':[r]*len(ids),'i':np.array(ids,dtype='i4'),'order':np.arange(len(ids)),
            'same_location':g.loc[ix]==row['location_id'],'views24':g.v[ix],
            'messages':g.m[ix],'favorites':g.f[ix],'popularity':g.pop[ix],
            'total_sources':np.zeros(len(ids)),'rrf':[sums[i] for i in ids]}
        lookup={int(z):k for k,z in enumerate(old)}
        for name,col in [('ui_views',views),('ui_fav',fav),('ui_age',(g.T-last)/D),('ui_score',strength)]:
            b[name]=[col[lookup[z]] if z in lookup else -1 for z in ix]
        for name,items in pool.items():
            ranks={i:k for k,i in enumerate(items,1)}
            b['rank_'+name]=np.array([ranks.get(i,999) for i in ids])
            b['total_sources']+=b['rank_'+name]<999
            if name in external:
                score=dict(zip(items,external[name][r][1]))
                b['score_'+name]=[score.get(i,-10.) for i in ids]
                b['trained_'+name]=[external[name][r][2]]*len(ids)
        yield pl.DataFrame(b).with_columns(pl.exclude('request_id','i').cast(pl.Float32))

def build(data,out,day,paths,limit=200):
    requests=pl.read_parquet(Path(data)/f'day{day}'/'requests.parquet')['request_id'].to_list()
    ext={}
    for name,file in paths.items():
        tab=pl.read_parquet(file)
        if set(tab['request_id'])!=set(requests) or tab.height!=len(requests):
            raise ValueError(f'Wrong fold or incomplete cohort: {file}')
        ext[name]={r:(i,s,t) for r,i,s,t in tab.select('request_id','items','scores','trained').iter_rows()}
    dest=Path(out)/f'features_{day}.parquet'
    dest.parent.mkdir(exist_ok=True,parents=True)
    import pyarrow.parquet as pq
    y=labels(day)
    writer=None
    baseline={}
    try:
        for k,(_,a,q) in enumerate(groups(data,day)):
            batch=[]
            for x in make_rows(Group(a,q,day),ext,limit):
                r=x['request_id'][0]
                baseline[r]=x['i'].to_list()
                batch.append(x.with_columns(C('i').is_in(y[r]).cast(pl.UInt8).alias('target')))
            if not batch: continue
            table=pl.concat(batch).to_arrow()
            if writer is None: writer=pq.ParquetWriter(str(dest)+'.tmp',table.schema,compression='zstd')
            writer.write_table(table)
            if k%100==0: print(day,k,len(baseline),flush=True)
    finally:
        if writer: writer.close()
    Path(str(dest)+'.tmp').replace(dest)
    m=assess(baseline,day,requests)
    m['recall_pool']=m.pop('recall300')
    print('Pool',day,m)
    return dest

