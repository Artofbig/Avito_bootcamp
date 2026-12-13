"""One model per eligible category and region. No evaluation labels here."""
import numpy as np
from scipy.sparse import csr_matrix
from dataset import D

def als(g,dim,epochs,**kw):
    from implicit.als import AlternatingLeastSquares
    values=np.choose(g.e,[1.,4.,10.])*np.exp((g.t-g.T)/(7*D))
    mat=csr_matrix((values.astype('f4'),(g.u,g.i)),shape=(len(g.users),len(g.ids)))
    mat.data=1+12*np.log1p(mat.data)
    model=AlternatingLeastSquares(factors=dim,regularization=.08,iterations=epochs,
        use_gpu=False,num_threads=2,random_state=42)
    import torch
    cp=kw.get('checkpoint')
    state=cp.read() if cp else None
    if state:
        model.item_factors=state['item'].numpy().copy()
        model.user_factors=state['user'].numpy().copy()
    model.iterations=1
    for step in range(state['epoch'] if state else 0,epochs):
        model.fit(mat,show_progress=False)
        if cp:
            cp.save(epoch=step+1,item=torch.from_numpy(model.item_factors),user=torch.from_numpy(model.user_factors))
    if cp:
        cp.export(users=torch.tensor(g.users),vectors=torch.from_numpy(model.item_factors),
                  user_vectors=torch.from_numpy(model.user_factors))

    return model.item_factors,model.user_factors[g.qu],{}

def windows(g,end,length):
    # end is exclusive. Never let a prefix cross a user boundary.
    ix=end[:,None]-np.arange(length,0,-1)
    ix=np.maximum(ix,0)
    valid=(g.u[ix]==g.u[end-1,None]) & (end[:,None]>=np.arange(length,0,-1))
    return np.where(valid,ix+1,0)

def neural(g,kind,dim,epochs,batch=512,length=32,cap=300000,**kw):
    import torch
    from torch import nn
    import torch.nn.functional as F
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(42)
    rng=np.random.default_rng(42)
    n=len(g.ids)
    sg=kind=='item2vec'
    seq=kind=='sequential'
    valid=np.flatnonzero((g.u[1:]==g.u[:-1])&(g.t[1:]>g.t[:-1]))+1
    if sg:
        valid=valid[(g.t[valid]-g.t[valid-1])<=1800]
    if not len(valid) or n<2:
        return None
    def tensor(x): return torch.as_tensor(x,dtype=torch.long,device=device)
    item=tensor(np.r_[0,g.i+1])
    event=tensor(np.r_[0,g.e+1])
    gap=tensor(np.r_[0,np.clip(np.log2(1+np.diff(g.t,prepend=g.t[0]).clip(min=0)).astype(int),0,23)+1])
    gap[tensor(np.flatnonzero(np.r_[True,g.u[1:]!=g.u[:-1]])+1)]=1
    loc=tensor(np.r_[0,np.unique(g.loc,return_inverse=True)[1]+1])
    from tower_net import Tower
    net=Tower(n,dim,kind,length,loc).to(device)
    for emb in [net.src,net.dst]:
        nn.init.normal_(emb.weight,std=.12)
        with torch.no_grad(): emb.weight[0].zero_()
    opt=torch.optim.AdamW(net.parameters(),lr=.004)
    cp=kw.get("checkpoint")
    start_epoch,losses=cp.restore(net,opt,rng) if cp else (0,[])
    # Adjacent gap constraint for skip-gram context sampling.
    session=np.cumsum(np.r_[True,(g.u[1:]!=g.u[:-1])|(np.diff(g.t)>1800)])
    for epoch in range(start_epoch,epochs):
        picks=rng.choice(valid,min(cap,len(valid)),replace=False)
        total=torch.zeros((),device=device)
        count=0
        for start in range(0,len(picks),batch):
            end=picks[start:start+batch]
            if sg:
                left=np.maximum(0,end-rng.integers(1,6,len(end)))
                left=np.where(session[left]==session[end],left,end-1)
                a,b=tensor(left+1),tensor(end+1)
                swap=torch.rand(len(end),device=device)<.5
                q=net.query(torch.where(swap,b,a),item,event,gap)
                pos=item[torch.where(swap,a,b)]
                neg=torch.randint(1,n+1,(len(end),10),device=device)
                loss=-F.logsigmoid((q*net.target(pos)).sum(-1))
                loss=loss-(F.logsigmoid(-(q[:,None]*net.target(neg)).sum(-1))*neg.ne(pos[:,None])).sum(1)
            else:
                q=net.query(tensor(windows(g,end,length)),item,event,gap)
                pos=item[tensor(end+1)]
                # In-batch negatives plus uniform negatives from this same group.
                pool=torch.cat([pos,torch.randint(1,n+1,(128,),device=device)])
                logits=q@net.target(pool).T/.1
                y=torch.arange(len(end),device=device)
                mask=pos[:,None].eq(pool)
                mask[y,y]=False
                loss=F.cross_entropy(logits.masked_fill(mask,-1e9),y,reduction='none')
                loss=loss*tensor(np.choose(g.e[end],[1,3,8]))
            loss=loss.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total+=loss.detach()
            count+=1
        losses.append(float(total/count))
        if cp: cp.epoch(net,opt,rng,losses)
    net.eval()
    if cp:
        cp.export(weights=net.state_dict(),dim=dim,length=length)

    with torch.no_grad():
        last=np.searchsorted(g.u,g.qu,side='right')
        ix=tensor(windows(g,last,length))
        if sg:
            vectors=F.normalize(net.src.weight[1:]+net.dst.weight[1:],dim=-1)
            w=torch.exp(torch.arange(1-length,1,device=device)/6)*ix.ne(0)
            query=F.normalize((vectors[item[ix]-1]*w.unsqueeze(-1)).sum(1),dim=-1)
        else:
            vectors=net.target(torch.arange(1,n+1,device=device))
            query=net.query(ix,item,event,gap)
        return vectors.cpu().numpy(),query.cpu().numpy(),{'loss':losses}

