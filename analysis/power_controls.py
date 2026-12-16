"""F0070. Single fixed predictor, size and CI level matched to each task."""
from resampling import A,np,sys,D,write,ProcessPoolExecutor
from sensitivity import CODE
sys.path.insert(0,str(CODE))
from panocnn.tmi2.forecast import maxent_spread
from scipy.stats import binomtest
sizes={'Dental':(260,260,521),'OpenBHB':(319,650,362)}
scenarios=['age_first_maxent','age_first_noise','prediction_first_proxy','prediction_first_signal','prediction_first_flag']
def generate(sc,n,rng):
    x=rng.uniform(5,80,n)
    eps=rng.laplace(size=n)
    if sc.startswith('age_first'):
        p=x-(1+.06*abs(x-20))*eps
        u=maxent_spread(p) if sc.endswith('maxent') else np.exp(rng.normal(size=n))
        return x,p,u
    p=x
    if sc.endswith('proxy'):
        h=1+.06*abs(p-20)
    elif sc.endswith('signal'):
        h=np.exp(.85*rng.normal(size=n))
    else:
        h=np.where(rng.random(n)<.05,4.,1.)
    return p+h*eps,p,h

def batch(data,idx):
    # Batched least squares in rescaled age coordinates, checked against frozen code.
    p,err,lu=data
    it,ic,ie=idx
    x=p[it]
    basis=np.stack([np.ones_like(x),x,x*x],axis=2)
    tr=basis.transpose(0,2,1)
    co=np.linalg.solve(tr@basis,tr@np.stack([err[it],lu[it]],axis=2))
    def vals(i):
        x=p[i]
        def poly(k):
            a,b,c=co[:,:,k].T
            return a[:,None]+x*(b[:,None]+x*c[:,None])
        return np.maximum(.5,poly(0)),lu[i]-poly(1)
    g,r=vals(it)
    mu=r.mean(1,keepdims=True)
    sd=r.std(1,keepdims=True)+1e-9
    z=(r-mu)/sd
    y=np.log(np.maximum(.1,err[it])/g)
    beta=(z*(y-y.mean(1,keepdims=True))).sum(1,keepdims=True)/np.maximum((z*z).sum(1,keepdims=True),1e-12)
    def scales(i):
        g,r=vals(i)
        return g,g*np.exp(np.clip(beta*(r-mu)/sd,-1.5,1.5))
    k=int(np.ceil(.9*(ic.shape[1]+1)))-1
    def half(c,e):
        q=np.partition(err[ic]/c,k,axis=1)[:,k]
        return q[:,None]*e
    a,b=[half(c,e) for c,e in zip(scales(ic),scales(ie))]
    return 100*(b.mean(1)/a.mean(1)-1),(err[ie]<=b).mean(1)

def run(job):
    task,sc,j=job
    rng=np.random.default_rng([7001,list(sizes).index(task),scenarios.index(sc),j])
    ns=sizes[task]
    a,p,u=generate(sc,sum(ns),rng)
    data=((p-40)/30,abs(a-p),np.log(np.maximum(1e-6,u)))
    roles=np.split(np.arange(len(a)),np.cumsum(ns)[:-1])
    def check(idx):
        v,cov=batch(data,idx)
        t,c,e=[dict(a=a[i[0]],a_hat=p[i[0]],u=u[i[0]]) for i in idx]
        iv=A.intervals(A.fit_scales(t,'u'),c,e,.1)
        np.testing.assert_allclose(v[0],100*(iv['age+u']['half'].mean()/iv['age_only']['half'].mean()-1),atol=1e-7)
        np.testing.assert_allclose(cov[0],iv['age+u']['cover'].mean())
        return v[0],cov[0]
    point,cov=check([i[None,:] for i in roles])
    vals=[]
    for b in range(40):
        idx=[rng.integers(i[0],i[-1]+1,(100,len(i))) for i in roles]
        if b==0: check([i[:1] for i in idx])
        vals.extend(batch(data,idx)[0])
    tail=.025/(4 if task=='Dental' else 3)
    lo,hi=np.quantile(vals,[tail,1-tail])
    return dict(task=task,scenario=sc,rep=j,delta=point,cov=cov,low=lo,high=hi,
                apparent=int(point<=-5),established=int(hi<=-5 and cov>=.875),excluded=int(lo> -5))
def summary(rows):
    result=[]
    for task in sizes:
        for sc in scenarios:
            r=[v for v in rows if v['task']==task and v['scenario']==sc]
            if not r: continue
            n=len(r); count=sum(v['established'] for v in r)
            ci=binomtest(count,n).proportion_ci(method='wilson')
            result.append(dict(task=task,scenario=sc,n=n,median=np.median([v['delta'] for v in r]),
                               apparent=sum(v['apparent'] for v in r),established=count,
                               wilson_low=ci.low,wilson_high=ci.high,excluded=sum(v['excluded'] for v in r)))
    return result
if __name__=='__main__':
    jobs=[(t,s,j) for j in range(100) for s in scenarios for t in sizes]
    rows=[]
    with ProcessPoolExecutor(4) as pool:
        for r in pool.map(run,jobs):
            rows.append(r)
            if len(rows)%50==0:
                print(len(rows),flush=True)
                write('F0070_draws',rows)
                write('F0070',summary(rows))
