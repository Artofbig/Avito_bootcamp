"""Audit eligibility against the independently cached T-2 item and user tables."""
from recall_sources import SOURCES,ROOT,CACHE,pl,C

def audit(names=SOURCES,sources='sources.parquet',best='best.parquet'):
    q=pl.read_parquet(ROOT/'cohort.parquet').select('request_id','user_id','anchor_item_id',c='microcat_id',r='region_id')
    p=pl.read_parquet(ROOT/'profiles.parquet').filter(C('contact')).select(user_id='u',i='i')
    s=pl.read_parquet(CACHE/sources).join(pl.read_parquet(CACHE/best),on='request_id',validate='1:1')
    assert s.height==q.height
    t=s.join(q,on='request_id',validate='1:1')
    assert t.height==q.height
    for name in names+['items']:
        a=t[name]
        assert a.null_count()==0 and a.list.len().max()<=100 and a.list.len().equals(a.list.n_unique())
    t=t.with_columns(((C('c').cast(pl.Int64)*31+C('r'))%32).alias('bucket'))
    total=0
    for j in range(32):
        valid=pl.read_parquet(ROOT/f'group{j}.parquet',columns=['i','c','r'])
        a=t.filter(C('bucket')==j).select('user_id','anchor_item_id','c','r',pl.concat_list(names+['items']).alias('i')).explode('i').drop_nulls()
        assert a.filter(C('i')==C('anchor_item_id')).is_empty()
        assert a.join(valid,on=['c','r','i'],how='anti').is_empty()
        assert a.join(p,on=['user_id','i'],how='semi').is_empty()
        total+=a.height
    print('Verified',total,'recommendations across',len(q),'requests')
if __name__=='__main__': audit()

