from checkpoints import Checkpoint,atomic,verified,noop
from pathlib import Path
import json,time
import numpy as np
import polars as pl
from dataset import groups,C,D,KIT
from models import neural,als
from metrics import evaluate

class Group:
    def __init__(self,a,q,day):
        self.T=-day*D
        self.a=a
        self.q=q
        self.t=a['t'].to_numpy()
        self.e=a['e'].to_numpy()
        self.users,self.u=np.unique(a['u'].to_numpy(),return_inverse=True)
        self.ids,first,self.i=np.unique(a['i'].to_numpy(),return_index=True,return_inverse=True)
        self.loc=a['l'].to_numpy()[first]
        self.qu=np.searchsorted(self.users,q['user_id'].to_numpy())
        self.known=self.users[self.qu.clip(max=len(self.users)-1)]==q['user_id'].to_numpy()
        self.qu=self.qu.clip(max=len(self.users)-1)
        self.ranges=np.searchsorted(self.u,np.arange(len(self.users)+1))
        def counts(w):
            return np.bincount(self.i,weights=w,minlength=len(self.ids))
        self.v=counts((self.e==0)&(self.t>=self.T-D))
        self.f=counts(self.e==1)
        self.m=counts(self.e==2)
        self.pop=counts(np.choose(self.e,[1.,3.,6.])*np.exp((self.t-self.T)/D))
    def profile(self,j):
        u=self.qu[j]
        sl=slice(*self.ranges[u:u+2]) if self.known[j] else slice(0,0)
        idx=self.i[sl]
        ids,inv=np.unique(idx,return_inverse=True)
        last=np.full(len(ids),-30*D,dtype='i4')
        np.maximum.at(last,inv,self.t[sl])
        views,fav,msg=[np.bincount(inv,weights=self.e[sl]==k,minlength=len(ids)) for k in range(3)]
        return ids,last,views,fav,msg
    def select(self,j,score,limit):
        old,_,_,_,msg=self.profile(j)
        score=score.copy()
        score[old[msg>0]]=-np.inf
        score[self.ids==self.q['anchor_item_id'][j]]=-np.inf
        n=min(limit,len(score))
        ix=np.flatnonzero(np.isfinite(score)&(score>=np.partition(score,-n)[-n]))
        return ix[np.argsort(-score[ix],kind='stable')[:n]]

def labels(day):
    return dict(pl.read_parquet(KIT/f'y{day}.parquet').iter_rows())

def assess(pred,day,requests):
    y=labels(day)
    return evaluate({q:y[q] for q in requests},pred)

def train(data,out,day,kind,dim=48,epochs=3,limit=200,save_vectors=False,sync=noop,**params):
    import torch
    torch.set_num_threads(2)
    root=Path(out)/f'{kind}_d{day}'
    root.mkdir(exist_ok=True,parents=True)
    config=dict(version=2,day=day,kind=kind,dim=dim,epochs=epochs,limit=limit,save_vectors=save_vectors,**params)
    requests=pl.read_parquet(Path(data)/f'day{day}'/'requests.parquet')['request_id'].to_list()
    import hashlib
    config['cohort']=hashlib.sha256('|'.join(sorted(requests)).encode()).hexdigest()
    cfg=root/'config.json'
    verified(cfg,config)
    stats=[]
    start=time.time()
    for k,(key,a,q) in enumerate(groups(data,day)):
        tag=f'{key[0]}_{key[1]}'
        file=root/(tag+'.parquet')
        log=root/(tag+'.json')
        if file.exists() and log.exists():
            record=json.loads(log.read_text())
            if not record['trained'] or (root/(tag+'.model.pt')).exists():
                stats.append(record)
                (root/(tag+'.resume.pt')).unlink(missing_ok=True)
                continue
        g=Group(a,q,day)
        cp=Checkpoint(root,tag,g,kind,sync)
        result=None
        if len(g.ids)>1 and len(g.i)>=32:
            if kind=='als':
                result=als(g,dim,epochs,checkpoint=cp)
            elif kind in ('item2vec','pool','sequential'):
                result=neural(g,kind,dim,epochs,checkpoint=cp,**params)
            elif kind=='lightgcn':
                from lightgcn import fit
                result=fit(g,dim,epochs,checkpoint=cp,**params)
            else: raise ValueError(kind)
        extra={}
        if result is not None:
            v,u,extra=result
            if save_vectors:
                np.savez(root/(tag+'.npz'),items=g.ids,vectors=v,request_id=q['request_id'].to_numpy().astype(str),query=u)
        rows=[]
        for j,r in enumerate(q['request_id']):
            trained=result is not None and bool(g.known[j])
            score=v@u[j] if trained else np.log1p(g.pop)
            if not np.isfinite(score).all(): raise ValueError((key,'nonfinite'))
            ix=g.select(j,score,limit)
            rows.append((r,g.ids[ix].tolist(),score[ix].tolist(),trained))
        frame=pl.DataFrame(rows,schema={'request_id':pl.String,'items':pl.List(pl.Int32),
            'scores':pl.List(pl.Float32),'trained':pl.Boolean},orient='row')
        atomic(file,frame.write_parquet)
        rec=dict(trained=result is not None,tag=tag,events=len(a),items=len(g.ids),**extra)
        stats.append(rec)
        atomic(log,lambda p:p.write_text(json.dumps(rec)))
        cp.resume.unlink(missing_ok=True)
        sync()
        if k%50==0: print(kind,day,k,round(time.time()-start),'sec',flush=True)
    pred=pl.read_parquet(str(root/'*.parquet'))
    assert pred['request_id'].n_unique()==len(pred)
    path=Path(out)/f'{kind}_{day}.parquet'
    atomic(path,pred.write_parquet)
    report=assess(dict(pred.select('request_id','items').iter_rows()),day,requests)
    report.pop('recall300',None)
    report['trained_queries']=int(pred['trained'].sum())
    report['groups']=len(stats)
    print(kind,day,report,flush=True)
    path.with_suffix('.json').write_text(json.dumps(report,indent=2))
    sync(force=True)
    return report

