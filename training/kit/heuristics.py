from dataset import D,np,pl,C
from scipy.sparse import csr_matrix
SOURCES=['pulse','contacts','anchor_cf','neighbors','geo_cf','blend']
def top(scores,n=100):
    ix=np.flatnonzero(scores>0)
    if len(ix)>n:
        v=scores[ix]
        ix=ix[v>=np.partition(v,-n)[-n]]
    return ix[np.argsort(-scores[ix],kind='stable')[:n]]

def neighbors(a,requests,profiles,T):
    users,u=np.unique(a['u'].to_numpy(),return_inverse=True)
    ids,first,i=np.unique(a['i'].to_numpy(),return_index=True,return_inverse=True)
    loc=a['l'].to_numpy()[first]
    age=(T-a['t'].to_numpy())/D
    e=a['e'].to_numpy()
    def total(x):
        return np.bincount(i,weights=x,minlength=len(ids))
    pulse=total(np.exp(-age/.45)*np.choose(e,[1,4,12]))
    contacts=total(np.exp(-age/2)*np.choose(e,[0,1,7]))
    w=np.exp(-age/3)*np.choose(e,[1,2,3])
    mat=csr_matrix((w.astype('f4'),(u,i)),shape=(len(users),len(ids)))
    mat.data=np.minimum(np.sqrt(mat.data),2)
    inv=mat.T.tocsr()
    norm=(3+np.diff(mat.indptr))**.65
    idf=(5+np.diff(inv.indptr))**(-.45)
    def neighbors(seed,wt,user):
        sim=np.asarray(inv[seed].T @ wt).ravel()/norm
        sim[users==user]=0
        idx=top(sim,120)
        if not len(idx):
            return np.zeros(len(ids))
        return np.asarray(mat[idx].T @ (sim[idx]**1.4)).ravel()
    for q in requests:
        user=q['user_id']
        anchor=q['anchor_item_id']
        s=slice(*np.searchsorted(profiles['u'],[user,user+1]))
        old=profiles['i'][s]
        pos=np.searchsorted(ids,old)
        valid=ids[pos.clip(max=len(ids)-1)]==old
        blocked=np.r_[pos[valid & profiles['contact'][s]],np.flatnonzero(ids==anchor)]
        recent=np.flatnonzero(valid)
        recent=recent[np.argsort(-profiles['last'][s][recent],kind='stable')[:25]]
        seed=pos[recent]
        wt=np.exp((profiles['last'][s][recent]-T)/(2*D))*(1+profiles['fav'][s][recent].astype(float))
        wt[ids[seed]==anchor]+=1
        cf=neighbors(seed,wt*idf[seed],user)
        single=neighbors(np.flatnonzero(ids==anchor),np.ones((ids==anchor).sum()),user)
        geo=np.where(loc==q['location_id'],3.,1.)
        geo_cf=cf*geo
        blend=geo*((cf/(cf.max()+1e-8))**.7 + .25*(pulse/(pulse.max()+1e-8))**.65)
        out=[]
        for score in [pulse*geo,contacts*geo,single,cf,geo_cf,blend]:
            score[blocked]=0
            rank=top(score)
            out.append(ids[rank].tolist())
        yield [q['request_id'],*out]

NAMES=['session_cov','view_fav','view_msg','sknn','bm25','rp3','wide','intent']

def session_ids(users,t):
    return np.r_[True,(users[1:]!=users[:-1])|(np.diff(t)>1800)].cumsum()-1

def product(mat,rows,weights):
    if not len(rows):
        return np.zeros(mat.shape[1])
    sub=mat[rows]
    return np.bincount(sub.indices,sub.data*np.repeat(weights,np.diff(sub.indptr)),minlength=mat.shape[1])

def graph(a,requests,h,T):
    a=a.sort('u','t','i','e')
    user=a['u'].to_numpy()
    t=a['t'].to_numpy()
    e=a['e'].to_numpy()
    users,u=np.unique(user,return_inverse=True)
    ids,i=np.unique(a['i'].to_numpy(),return_inverse=True)
    s=session_ids(user,t)
    owner=user[np.r_[True,np.diff(s)!=0]]
    age=(T-t)/D
    def matrix(rows,values):
        return csr_matrix((values.astype('f4'),(rows,i)),shape=(int(rows[-1])+1,len(ids)))
    sv=matrix(s,np.exp(-age/4)*(e==0))
    sv.eliminate_zeros()
    sv.data=np.sqrt(sv.data)
    st=sv.T.tocsr()
    extra=[]
    for typ in (1,2):
        m=matrix(s,np.exp(-age/5)*(e==typ))
        m.eliminate_zeros()
        extra.append(m)
    sn=1/np.sqrt(2+np.diff(sv.indptr))
    raw=matrix(u,np.exp(-age/5)*np.choose(e,[1,3,7]))
    base=raw.copy()
    base.data[:]=1
    bt=base.T.tocsr()
    deg=np.diff(base.indptr).astype(float)
    freq=np.diff(bt.indptr).astype(float)
    idf=np.log((len(ids)+1)/(deg+1))
    # BM25 item documents, users as terms.
    bm=raw.T.tocsr()
    lengths=np.asarray(bm.sum(axis=1)).ravel()
    den=1.5*(.25+.75*lengths/lengths.mean())
    bm.data=(bm.data*2.5/(bm.data+np.repeat(den,np.diff(bm.indptr)))*idf[bm.indices]).astype('f4')
    bm_back=bm.T.tocsr()
    raw.data=np.minimum(np.sqrt(raw.data),3)
    rt=raw.T.tocsr()
    for q in requests:
        v=q['user_id']
        anchor=q['anchor_item_id']
        sl=slice(*np.searchsorted(h['u'],[v,v+1]))
        old=h['i'][sl]
        pos=np.searchsorted(ids,old)
        valid=ids[pos.clip(max=len(ids)-1)]==old
        blocked=np.r_[pos[valid & h['contact'][sl]],np.flatnonzero(ids==anchor)]
        recent=np.flatnonzero(valid)
        recent=recent[np.argsort(-h['last'][sl][recent],kind='stable')[:50]]
        seed=pos[recent]
        wt=np.exp((h['last'][sl][recent]-T)/(3*D))*(1+h['fav'][sl][recent].astype(float))
        wt[ids[seed]==anchor]+=.6
        iw=wt/(5+freq[seed])**.45
        sim=product(st,seed,iw)*sn
        sim[owner==v]=0
        nz=np.flatnonzero(sim)
        scores=[product(m,nz,sim[nz]) for m in [sv,*extra]]
        near=top(sim,150)
        scores.append(product(sv,near,sim[near]**1.6))
        def overlap(mat,w):
            x=product(mat,seed,w)
            x[users==v]=0
            return x
        b=overlap(bm,wt)
        ix=np.flatnonzero(b)
        scores.append(product(bm_back,ix,b[ix]))
        walk=overlap(bt,wt/freq[seed]**.75)/deg**.75
        ix=np.flatnonzero(walk)
        scores.append(product(base,ix,walk[ix])/freq**.35)
        sim=overlap(rt,iw)/(deg+3)**.5
        near=top(sim,500)
        wide=product(raw,near,sim[near]**1.7)
        scores.append(wide)
        scores.append((scores[0]+2*scores[1]+6*scores[2])/(freq+10)**.2)
        out=[]
        for score in scores:
            score[blocked]=0
            out.append(ids[top(score)].tolist())
        yield [q['request_id'],*out]

