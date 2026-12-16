"""Exploratory five-fold rotation of calibration and evaluation for frozen models."""
from resampling import np, A, load_cases, write, ProcessPoolExecutor
from power_planning import generate, population, brentq, summarize

def evaluate(data,t,pool,folds):
    # Arrays indexed by seed, replicate, observation. One tune fit per replicate.
    p,e,z=data
    x=p[:,t]
    X=np.stack([np.ones_like(x),x,x*x],-1)
    T=X.swapaxes(-1,-2)
    co=np.linalg.solve(T@X,T@np.stack([e[:,t],z[:,t]],-1))
    def scale(i):
        x=p[:,i]
        def pred(col):
            a,b,c=np.moveaxis(co[...,col],-1,0)[...,None]
            return a+x*(b+x*c)
        return np.maximum(.5,pred(0)),z[:,i]-pred(1)
    g,r=scale(t)
    mu=r.mean(-1,keepdims=True)
    sd=r.std(-1,keepdims=True)+1e-9
    v=(r-mu)/sd
    y=np.log(np.maximum(.1,e[:,t])/g)
    beta=(v*y).sum(-1,keepdims=True)/np.maximum((v*v).sum(-1,keepdims=True),1e-12)
    g,r=scale(pool)
    b=np.stack([g,g*np.exp(np.clip(beta*(r-mu)/sd,-1.5,1.5))])
    err=e[:,pool]
    scores=err/b
    w=cov=0
    for test in folds:
        cal=np.ones(pool.shape[1],bool)
        cal[test]=False
        k=int(np.ceil(.9*(cal.sum()+1)))-1
        q=np.partition(scores[...,cal],k,axis=-1)[...,k,None]
        half=q*b[...,test]
        w=w+half.sum(-1)
        cov=cov+(err[...,test]<=half[1]).sum(-1)
    a,b=w.mean(1)
    return 100*(b/a-1),cov.mean(0)/pool.shape[1]

def arrays(roles,f):
    fields=['id','a','a_hat',f]
    stack={k:np.stack([np.concatenate([x[k] for x in row]) for row in roles]) for k in fields}
    for k in ['id','a']:
        for row in stack[k]: np.testing.assert_array_equal(row,stack[k][0])
    assert len(set(stack['id'][0]))==stack['id'].shape[1]
    p=stack['a_hat']
    return ((p-30)/15,abs(stack['a']-p),np.log(np.maximum(stack[f],1e-6)))

def reference(roles,f,n,folds):
    # Independent check with the registered interval implementation.
    totals=[]
    for row in roles:
        allrows={k:np.concatenate([x[k] for x in row]) for k in row[0]}
        sc=A.fit_scales(A.subset(allrows,np.arange(n)),f)
        for test in folds:
            cal=np.setdiff1d(np.arange(len(allrows['a'])-n),test)
            iv=A.intervals(sc,A.subset(allrows,n+cal),A.subset(allrows,n+test),.1)
            totals.append([iv[k]['half'].sum() for k in ['age_only','age+u']]+[iv['age+u']['cover'].sum(),len(test)])
    a,b,c,d=np.sum(totals,0)
    return [100*(b/a-1),c/d]

def audit(job,seed=8801):
    task,head,f,level,seeds=job
    roles=[(t,*p['internal']) for t,p in seeds]
    data=arrays(roles,f)
    n=520 if task=='Dental' else 319
    m=data[0].shape[1]-n
    assert m==(521 if task=='Dental' else 1012)
    rng=np.random.default_rng(seed)
    # Keep MRI source proportions balanced in each fold.
    groups=[np.arange(m)] if task=='Dental' else [np.arange(650),np.arange(650,m)]
    blocks=[np.array_split(rng.permutation(g),5) for g in groups]
    folds=[np.concatenate(x) for x in zip(*blocks)]
    np.testing.assert_array_equal(np.sort(np.concatenate(folds)),np.arange(m))
    d,c=evaluate(data,np.arange(n)[None,:],n+np.arange(m)[None,:],folds)
    np.testing.assert_allclose([d.item(),c.item()],reference(roles,f,n,folds),atol=1e-7)
    draws=[]
    for _ in range(125):
        t=rng.integers(n,size=(32,n))
        pool=np.empty((32,m),int)
        for block in blocks:
            for j in block:
                pool[:,j]=n+rng.choice(j,size=(32,len(j)))
        draws.extend(evaluate(data,t,pool,folds)[0])
    lo,hi=np.quantile(draws,[(1-level)/2,(1+level)/2])
    decision='excluded' if lo> -5 else 'established' if hi<=-5 and c.item()>=.875 else 'unresolved'
    return dict(seed=seed,task=task,head=head,tune=n,pool=m,delta=d.item(),coverage=c.item(),lo=lo,hi=hi,decision=decision)

if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        rows=[]
        for row in pool.map(audit,[x for x in load_cases() if x[2]!='sigma']):
            print(row,flush=True)
            rows.append(row)
        write('F0088_rotation',rows)

