"""Partition by item first so contacts and last metadata survive group changes."""
from pathlib import Path
from contextlib import ExitStack
from tempfile import TemporaryDirectory
import numpy as np
import polars as pl
import pyarrow.parquet as pq

D=86400
C=pl.col
DT=np.dtype([(k,'u1' if k=='e' else '<i4') for k in 'uit ecrl'.replace(' ','')])
KIT=Path(__file__).parent
def queries(day):
    return pl.read_parquet(KIT/f'q{day}.parquet')
def bucket(c,r):
    return (c*31+r)%32

def prepare(history,out,days=(4,3,2),limit=None):
    out=Path(out)
    out.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=out) as tmp, ExitStack() as stack:
        shards=[stack.enter_context(open(Path(tmp)/str(j),'wb')) for j in range(64)]
        for batch in pq.ParquetFile(history).iter_batches(300000):
            x=pl.from_arrow(batch).select(u='user_id',i='item_id',
                 t=(C('event_time_offset_us')//1000000).cast(pl.Int32),
                 e=C('event_type').replace_strict({'view':0,'favorite':1,'first_text_message':2},return_dtype=pl.UInt8),
                 c='microcat_id',r=C('region_id').fill_null(-2147483648),l='location_id')
            a=x.to_numpy(structured=True)
            assert a.dtype==DT
            key=a['i']%64
            for f,z in zip(shards,np.split(a[np.argsort(key,kind='stable')],np.cumsum(np.bincount(key,minlength=64))[:-1])):
                f.write(z.tobytes())
        for f in shards: f.close()
        for day in days:
            q=queries(day)
            if limit:
                groups=q.group_by('microcat_id','region_id').len().filter(C('len')>=10).sort(['len','microcat_id','region_id']).head(limit)
                q=q.join(groups,on=['microcat_id','region_id'],how='semi')
            path=out/f'day{day}'
            path.mkdir(exist_ok=True)
            q.write_parquet(path/'requests.parquet')
            allowed=q.select(c='microcat_id',r='region_id').unique()
            with ExitStack() as handles:
                dest=[handles.enter_context(open(path/f'{j}.bin','wb')) for j in range(32)]
                for j in range(64):
                    a=pl.DataFrame(np.fromfile(Path(tmp)/str(j),dtype=DT)).filter(C('t')< -day*D)
                    meta=(a.sort('t','c','r','l').unique('i',keep='last').select('i','c','r','l')
                          .join(allowed,on=['c','r'],how='semi'))
                    a=a.select('u','i','t','e').join(meta,on='i')
                    for (k,),g in a.with_columns(bucket(C('c').cast(pl.Int64),C('r')).alias('b')).partition_by('b',as_dict=True).items():
                        z=g.drop('b').to_numpy(structured=True)
                        assert z.dtype==DT
                        dest[k].write(z.tobytes())
            print('Prepared day',day,len(q),flush=True)
    (out/'READY').write_text(','.join(map(str,days)))

def groups(data,day):
    path=Path(data)/f'day{day}'
    q=pl.read_parquet(path/'requests.parquet')
    assert (q['cutoff_us']==-day*D*1000000).all()
    requests=q.partition_by(['microcat_id','region_id'],as_dict=True)
    for j in range(32):
        a=pl.DataFrame(np.fromfile(path/f'{j}.bin',dtype=DT))
        if not len(a): continue
        assert a['t'].max() < -day*D
        for key,g in a.partition_by(['c','r'],as_dict=True).items():
            yield key,g.sort('u','t','i','e'),requests[key].sort('request_id')

