"""One atomic recovery file per active group, plus independent inference exports."""
import os,time,json,hashlib
from pathlib import Path
import numpy as np

def atomic(path,write):
    path=Path(path)
    tmp=path.with_name(path.name+'.pending')
    write(tmp)
    os.replace(tmp,path)

def digest(arrays):
    h=hashlib.sha256()
    for a in arrays:
        a=np.ascontiguousarray(a)
        h.update(str((a.shape,a.dtype)).encode())
        h.update(memoryview(a).cast('B'))
    return h.hexdigest()

def verified(path,config):
    if path.exists():
        if json.loads(path.read_text())!=config:
            raise ValueError(f'Incompatible checkpoint settings in {path}. Use a fresh run directory.')
    else:
        atomic(path,lambda p:p.write_text(json.dumps(config)))

def noop(*args,**kwargs): pass

class Checkpoint:
    def __init__(self,root,tag,g,kind,sync=noop):
        self.resume=root/(tag+'.resume.pt')
        self.final=root/(tag+'.model.pt')
        self.sync=sync
        self.kind=kind
        self.g=g
        self.fingerprint=digest([g.ids,g.users,g.loc,g.u,g.i,g.t,g.e])
    def read(self):
        import torch
        if not self.resume.exists(): return None
        state=torch.load(self.resume,map_location='cpu',weights_only=True)
        if state['data']!=self.fingerprint: raise ValueError('Group data changed')
        print('Restore',self.resume.name,'completed epochs',state['epoch'],flush=True)
        return state
    def save(self,**state):
        import torch
        state['data']=self.fingerprint
        atomic(self.resume,lambda p:torch.save(state,p))
        self.sync()
    def restore(self,net,opt,rng):
        import torch
        state=self.read()
        if not state: return 0,[]
        net.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        rng.bit_generator.state=state['numpy']
        torch.set_rng_state(state['cpu'])
        if torch.cuda.is_available() and state['cuda'] is not None:
            torch.cuda.set_rng_state(state['cuda'])
        return state['epoch'],state['loss']
    def epoch(self,net,opt,rng,losses):
        import torch
        self.save(epoch=len(losses),model=net.state_dict(),optimizer=opt.state_dict(),
                  numpy=rng.bit_generator.state,cpu=torch.get_rng_state(),
                  cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None,loss=losses)
    def export(self,**parts):
        import torch
        parts.update(kind=self.kind,items=torch.tensor(self.g.ids),cutoff=self.g.T,version=1)
        atomic(self.final,lambda p:torch.save(parts,p))

class Backup:
    """Optional opt-in. Use a separate private HF model repo and a unique run name."""
    def __init__(self,root,repo,token,run,minutes=10):
        from huggingface_hub import HfApi,snapshot_download
        import re
        if not re.fullmatch('[a-zA-Z0-9_-]+',run) or not token: raise ValueError('Invalid run or missing token')
        self.api=HfApi(token=token)
        self.root=Path(root)
        self.repo=repo
        self.prefix=run+'/'+self.root.name
        self.interval=minutes*60
        self.last=time.monotonic()
        self.prev={}
        self.check()
        if not any(self.root.iterdir()):
            if any(f.startswith(self.prefix+'/') for f in self.api.list_repo_files(repo)):
                import shutil
                stage=self.root.parent/('.restore_'+self.root.name)
                snapshot_download(repo_id=repo,token=token,allow_patterns=[self.prefix+'/*',self.prefix+'/**/*'],
                                  local_dir=stage,max_workers=2)
                src=stage/self.prefix
                if not src.is_dir(): raise RuntimeError('No backup files downloaded')
                for f in src.rglob('*'):
                    if f.is_file() and not f.is_symlink() and f.suffix in self.ext:
                        dest=self.root/f.relative_to(src)
                        dest.parent.mkdir(parents=True,exist_ok=True)
                        os.replace(f,dest)
                self.prev=self.scan()
                print('Restored',len(self.prev),'files')
        elif not (self.root/'.backup_id').exists():
            raise ValueError('Use a clean OUT when enabling remote backup')
        verified(self.root/'.backup_id',dict(repo=repo,prefix=self.prefix))
    ext={'.pt','.parquet','.json','.npz','.txt','.cbm','.csv','.cbsnapshot'}
    def check(self):
        if self.api.repo_info(self.repo).private is not True:
            raise ValueError('Backup requires a private repo')
    def scan(self):
        return {p.relative_to(self.root).as_posix():(p.stat().st_size,p.stat().st_mtime_ns)
                for p in self.root.rglob('*') if p.is_file() and not p.is_symlink() and p.suffix in self.ext}
    def __call__(self,force=False):
        if not force and time.monotonic()-self.last<self.interval: return
        try:
            self._send()
        except Exception as exc:
            self.last=time.monotonic()
            print('WARNING: remote backup failed. Local files retained.',type(exc).__name__,flush=True)
            if force: raise
    def _send(self):
        now=self.scan()
        changed=[f for f in now if self.prev.get(f)!=now[f]]
        removed=list(self.prev.keys()-now.keys())
        if not changed and not removed: return
        self.check()
        from huggingface_hub import CommitOperationAdd,CommitOperationDelete
        # Commit completed files together. Never remove unrelated remote paths.
        ops=[CommitOperationAdd(path_in_repo=self.prefix+'/'+f,path_or_fileobj=str(self.root/f)) for f in changed]
        ops.extend(CommitOperationDelete(path_in_repo=self.prefix+'/'+f) for f in removed if f.endswith('.resume.pt'))
        if ops:
            self.api.create_commit(repo_id=self.repo,operations=ops,commit_message='Save training progress')
        self.prev=now
        self.last=time.monotonic()
        print('Remote backup complete',self.prefix,len(changed),flush=True)

