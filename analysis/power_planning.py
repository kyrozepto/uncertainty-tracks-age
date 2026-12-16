"""Exploratory comparison of Monte Carlo planning limits and nested pipeline refits."""
from resampling import A,D,write,np,ProcessPoolExecutor
from sensitivity import CODE,WS,dental
from scipy.special import ndtr,roots_legendre
from scipy.optimize import brentq
from scipy.stats import binomtest
import json
sizes={'Dental':(260,260,521),'MRI':(319,650,362)}
def correlation(task):
    ts=[]
    for seed in [42,1337,2718]:
        if task=='MRI':
            t=A.read_role(CODE/f'result/nb18/d2_core/D2_dldl_s{seed}','tune')
        else:
            p=dental.SEED42/'M2_dldl_fixed_val.npz' if seed==42 else WS/f'result/nb19/s1/s1/preds/M2_dldl_fixed_s{seed}_val.npz'
            with np.load(p) as val: t=dental.table(val,val['age'])
        ts.append(t)
        for k in ['id','a']: np.testing.assert_array_equal(t[k],ts[0][k])
    return float(np.corrcoef([t['a']-t['a_hat'] for t in ts])[np.triu_indices(3,1)].mean())

def population(s,n=64):
    # Conditional expectation of log(max(.1, h*|N|)) via its derivative in log h.
    x,w=roots_legendre(n)
    def grid(cuts):
        a,b=np.array(cuts[:-1]),np.array(cuts[1:])
        z=((b+a)[:,None]+(b-a)[:,None]*x)/2
        wt=(b-a)[:,None]*w/2*np.exp(-z*z/2)/np.sqrt(2*np.pi)
        return z.ravel(),wt.ravel()
    if s==0: return 0.
    d=min(2/s,10.)
    z,wt=grid([-10.,-d,d,10.])
    u=np.clip(s*z,-2,2)
    beta=wt@(z*u*(ndtr(-.1*np.exp(-u[:,None]*(x+1)/2))@w))
    t=min(1.5/beta,10.)
    z,wt=grid(sorted(set([-10.,-d,-t,t,d,10.])))
    h=np.exp(np.clip(s*z,-2,2))
    def width(b): return brentq(lambda q:wt@ndtr(-q*b/h)-.05,.0001,50)*(wt@b)
    return 100*(1-width(np.exp(np.clip(beta*z,-1.5,1.5)))/width(np.ones_like(z)))
def generate(rng,n,rho,s):
    # Shared reference and common log-spread. Each member prediction marginally
    # independent of its own error conditional on z, with variance 12**2.
    z=rng.standard_normal(n)
    h=np.exp(np.clip(s*z,-2,2))
    e=h*(np.sqrt(rho)*rng.standard_normal(n)+np.sqrt(1-rho)*rng.standard_normal((3,n)))
    a=np.sqrt(144-h*h*(3/(1+2*rho)-1))*rng.standard_normal(n)+e.sum(0)/(1+2*rho)
    return (a-e)/12,abs(e),z
def calc(data,idx):
    p,err,z=data
    i,c,e=idx
    x=p[:,i]
    X=np.stack([np.ones_like(x),x,x*x],axis=-1)
    Y=np.stack([err[:,i],np.broadcast_to(z[i],x.shape)],axis=-1)
    T=X.swapaxes(-1,-2)
    co=np.linalg.solve(T@X,T@Y)
    def val(j):
        x=p[:,j]
        def poly(k):
            a,b,d=np.moveaxis(co[...,k],-1,0)[...,None]
            return a+x*(b+x*d)
        return np.maximum(.5,poly(0)),z[j]-poly(1)
    g,r=val(i)
    mu=r.mean(-1,keepdims=True)
    sd=r.std(-1,keepdims=True)+1e-9
    v=(r-mu)/sd
    y=np.log(np.maximum(.1,Y[...,0])/g)
    beta=(v*y).sum(-1,keepdims=True)/(v*v).sum(-1,keepdims=True)
    def scales(j):
        g,r=val(j)
        return g,g*np.exp(np.clip(beta*(r-mu)/sd,-1.5,1.5))
    k=int(np.ceil(.9*(c.shape[1]+1)))-1
    def half(b,v):
        return np.partition(err[:,c]/b,k,axis=-1)[...,k,None]*v
    a,b=[half(u,v) for u,v in zip(scales(c),scales(e))]
    return 100*(b.mean((0,2))/a.mean((0,2))-1),(err[:,e]<=b).mean((0,2))
def check(data,idx,delta,cov):
    p,err,z=data
    w=[]
    for j in range(3):
        t,c,e=[dict(a_hat=40+12*p[j,i],a=40+12*p[j,i]+err[j,i],u=np.exp(z[i])) for i in idx]
        iv=A.intervals(A.fit_scales(t,'u'),c,e,.1)
        w.append([iv[k]['half'].mean() for k in ['age_only','age+u']]+[iv['age+u']['cover'].mean()])
    a,b,cc=np.mean(w,axis=0)
    np.testing.assert_allclose([delta,cov],[100*(b/a-1),cc],atol=1e-7)
def summarize(d,c,lo,hi):
    ret=dict(n=len(d),median=np.median(d),sd=np.std(d),coverage=c.mean(),guard=(c>=.875).mean())
    for key,ev in [('est',(hi<=-5)&(c>=.875)),('exclude',lo> -5)]:
        ci=binomtest(int(ev.sum()),len(d)).proportion_ci(method='wilson')
        ret.update({key:ev.mean(),key+'_lo':ci.low,key+'_hi':ci.high})
    return ret
def run(job):
    task,rho,target,s,design,ns,j=job
    rng=np.random.default_rng([7201,j])
    tail=.025/(4 if task=='Dental' else 3)
    N=sum(ns)
    out=[]
    trials=4000
    for start in range(0,trials,32):
        data=generate(rng,N*32,rho,s)
        idx=np.split(np.arange(N*32).reshape(32,N),np.cumsum(ns)[:-1],axis=1)
        d,c=calc(data,idx)
        if start==0: check(data,[i[0] for i in idx],d[0],c[0])
        out.append(np.stack([d,c]))
    d,c=np.concatenate(out,axis=1)
    # Independent training trials approximate pivot distribution, including bias.
    l,h=np.quantile(d[:2000]+target,[tail,1-tail])
    return dict(task=task,design=design,tune=ns[0],cal=ns[1],evaluation=ns[2],total=N,target=target,rho=rho,s=s,
                pivot_low=l,pivot_high=h,**summarize(d[2000:],c[2000:],d[2000:]-h,d[2000:]-l))
def nested(job):
    task,rho,target,s,design,ns,j=job
    rng=np.random.default_rng([7202,j])
    tail=.025/(4 if task=='Dental' else 3)
    N=sum(ns)
    data=generate(rng,N,rho,s)
    idx=np.split(np.arange(N)[None,:],np.cumsum(ns)[:-1],axis=1)
    d,c=calc(data,idx)
    vals=[]
    for b in range(40):
        ii=[rng.integers(i.min(),i.max()+1,(100,i.size)) for i in idx]
        a,v=calc(data,ii)
        if not b: check(data,[i[0] for i in ii],a[0],v[0])
        vals.extend(a)
    lo,hi=np.quantile(vals,[tail,1-tail])
    return dict(task=task,design=design,target=target,j=j,delta=d[0],coverage=c[0],lo=lo,hi=hi)
if __name__=='__main__':
    rho={k:correlation(k) for k in sizes}
    sig={t:brentq(lambda s:population(s)-t,0,1.2) for t in range(0,21,5)}
    for t,s in sig.items(): np.testing.assert_allclose(population(s,128),t,atol=1e-7)
    print(rho,sig,flush=True)
    jobs=[]
    for task,ns in sizes.items():
        designs={'current':ns}
        for total in (250,500,1000,2000,4000,6000,8000,10000):
            a,b=[round(total*n/sum(ns)) for n in ns[:2]]
            designs['n'+str(total)]=(a,b,total-a-b)
        for i,k in enumerate(['tune','cal','evaluation']):
            designs[k]=tuple(n+1000*(i==j) for j,n in enumerate(ns))
        for name,nn in designs.items():
            for t,s in sig.items(): jobs.append((task,rho[task],t,s,name,nn,len(jobs)))
    with ProcessPoolExecutor(5) as pool:
        rows=[]
        for r in pool.map(run,jobs):
            rows.append(r)
            if len(rows)%10==0:
                print(len(rows),flush=True)
                write('F0072_grid',rows)
        checks=[job for job in jobs if job[4]=='current' and job[2] in [0,15]]
        jj=[(*job[:-1],i*len(checks)+k) for i in range(100) for k,job in enumerate(checks)]
        draws=[]
        for r in pool.map(nested,jj):
            draws.append(r)
            if len(draws)%20==0:
                print('nested',len(draws),flush=True)
                write('F0072_nested',draws)
