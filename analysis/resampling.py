"""Run from this directory. All outputs are exploratory aggregates."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[k]='1'
import csv,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import minimize
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
OUT=D.parent/'result'/'analysis'
OUT.mkdir(parents=True,exist_ok=True)
from sensitivity import load_cases,A
import dental_baselines as B

def write(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def sample(roles,rng):
    idx=[rng.integers(len(t['a']),size=len(t['a'])) for t in roles[0]]
    return [[A.subset(t,i) for t,i in zip(triple,idx)] for triple in roles]

def matched(roles,f,curves=None):
    allcov=[]
    for t,c,e in roles:
        sc=A.fit_scales(t,f)
        q=A.conformal_q(abs(c['a']-c['a_hat'])/sc('age_only',c),.1)
        b=np.stack([sc(k,e) for k in sc.names()])
        budget=2*q*b[1].mean()
        widths=budget*b/b.mean(axis=1,keepdims=True)
        err=2*abs(e['a']-e['a_hat'])
        allcov.append(100*(err<=widths).mean(axis=1))
        if curves is not None:
            np.testing.assert_allclose(widths.mean(axis=1),budget)
            oracle=np.sort(err/b,axis=1)[:,int(np.ceil(.9*len(err)))-1]*b.mean(axis=1)
            curves.append([[budget*m,100*(err<=w*m).mean(),o] for w,o in zip(widths,oracle)
                           for m in np.arange(12,29)/20])
    return np.mean(allcov,axis=0)

def f69(job):
    ctx,roles,f=job
    curves=[]
    point=matched(roles,f,curves)
    rng=np.random.default_rng(6901)
    draws=np.array([matched(sample(roles,rng),f) for _ in range(4000)])
    out=[]; lines=[]
    for j,k in enumerate(['abs','age_only','u','age+u']):
        lo,hi=np.percentile(draws[:,j]-draws[:,1],[2.5,97.5])
        for i,(budget,cov,oracle) in enumerate(np.mean(curves,axis=0)[17*j:17*j+17]):
            lines.append(dict(**ctx,method=k,factor=(12+i)/20,width=budget,coverage=cov,oracle90=oracle))
            if i==8:
                out.append(dict(**ctx,method=k,width=budget,coverage=point[j],delta_pp=point[j]-point[1],
                                low=lo,high=hi,oracle90=oracle))
    return out,lines

def ensemble(tabs,f):
    p=np.stack([t['a_hat'] for t in tabs])
    return dict(a_hat=p.mean(axis=0),a=tabs[0]['a'],member_sd=np.sqrt(np.mean([t[f]**2 for t in tabs],axis=0)),
                disagreement=np.maximum(p.std(axis=0,ddof=1),1e-6))

def gaussian(fit,t,c,e):
    # Zero-mean Gaussian conditional on fixed ensemble prediction. Convex log SD fit.
    center,scale,co,sd,_=fit
    def design(r):
        z=(r['a_hat']-center)/scale
        x=np.column_stack((np.ones_like(z),z,z*z))
        u=np.column_stack([np.log(np.maximum(r[k],1e-6)) for k in B.FEATURES])
        return np.column_stack((x,(u-x@co)/sd))
    x,y,z=map(design,(t,c,e))
    err=t['a']-t['a_hat']
    out={}
    for n,key in [(3,'gauss_age'),(5,'gauss_full')]:
        a=x[:,:n]
        def loss(v):
            l=a@v
            r=err**2*np.exp(-2*l)
            return np.mean(l+.5*r),a.T@(1-r)/len(l)
        init=np.zeros(n); init[0]=np.log(np.sqrt(np.mean(err**2)))
        res=minimize(loss,init,jac=True,method='BFGS',tol=1e-6)
        if not res.success and abs(res.jac).max()>1e-4: raise ValueError(res)
        def b(m): return np.exp(np.clip(m[:,:n]@res.x,-6,6))
        h=A.conformal_q(abs(c['a']-c['a_hat'])/b(y),.1)*b(z)
        out[key]=(2*h,abs(e['a']-e['a_hat'])<=h)
    return out

def baseline(triple):
    t,c,e=triple
    fit=B.fit_cqr(t)
    iv=B.evaluate_cqr(fit,A.fit_scales(t,None),c,e)
    iv.update(gaussian(fit,t,c,e))
    for f in B.FEATURES:
        v=A.intervals(A.fit_scales(t,f),c,e,.1)['age+u']
        iv[f]=(2*v['half'],v['cover'])
    return {k:np.array([w.mean(),100*r.mean()]) for k,(w,r) in iv.items()}

def f71(job):
    ctx,roles,f=job
    triple=[ensemble(g,f) for g in zip(*roles)]
    point=baseline(triple)
    rng=np.random.default_rng(7101)
    draws=[baseline(sample([triple],rng)[0]) for _ in range(1000)]
    out=[]
    for k in point:
        ref={B.OUTPUT_CQR:B.AGE_CQR,'gauss_full':'gauss_age'}.get(k,B.AGE_ONLY)
        def delta(d): return [100*(d[k][0]/d[ref][0]-1),d[k][1]-d[ref][1]]
        lo,hi=np.percentile([delta(x) for x in draws],[2.5,97.5],axis=0)
        out.append(dict(**ctx,method=k,reference=ref,width=point[k][0],coverage=point[k][1],
                        delta_pct=delta(point)[0],low=lo[0],high=hi[0],delta_pp=delta(point)[1],
                        cov_low=lo[1],cov_high=hi[1]))
    return out

def jobs(older):
    for task,head,f,_,seeds in load_cases():
        if f=='sigma': continue
        for pop in list(seeds[0][1])+(['BRAR60'] if older and task=='Dental' else []):
            roles=[]
            for t,ps in seeds:
                c,e=ps['external_E0' if pop=='BRAR60' else pop]
                if pop=='BRAR60': e=A.subset(e,e['a']>=60)
                roles.append((t,c,e))
            for g in zip(*roles):
                for t in g:
                    for k in ['id','a']: np.testing.assert_array_equal(t[k],g[0][k])
            yield dict(task=task,head=head,pop=pop,n=len(e['a'])),roles,f

if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:
        for which in sys.argv[1:]:
            rows=[]; curves=[]
            for i,r in enumerate(pool.map(f69 if which=='69' else f71,jobs(which=='69'))):
                if which=='69':
                    r,line=r
                    curves.extend(line)
                    write('F0069_frontiers',curves)
                rows.extend(r)
                write('F00'+which,rows)
                print(which,i,flush=True)
