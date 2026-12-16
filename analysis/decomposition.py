"""Coverage contributions for two fixed-center interval procedures."""
from resampling import A,np,write,jobs,sample,ProcessPoolExecutor
from itertools import permutations
import sys
orders=list(permutations(range(3)))
edges=[]
for order in orders:
    u=0
    v=[None]*3
    for j in order:
        v[j]=(u,u+2**j)
        u+=2**j
    edges.append(v)
edges=np.asarray(edges)
cols=['start','end','total','mean','group','individual','first_mean','first_group','first_individual','min_mean','min_group','min_individual','max_mean','max_group','max_individual']
def game(h,err,g,expected=False):
    # h has dimensions seed, method, person. Error has dimensions seed, person.
    groups=[~g,g]
    overall=h.mean(-1,keepdims=True)
    local=np.stack([h[:,:,m].mean(-1) for m in groups],axis=2)[:,:,g.astype(int)]
    factors=(overall,local/overall,h/local)
    w=np.stack([factors[0][:,i&1]*factors[1][:,(i>>1)&1]*factors[2][:,i>>2] for i in range(8)])
    # Reuse exact original values at both endpoints to preserve ties.
    w[0],w[7]=h[:,0],h[:,1]
    cover=(-np.expm1(-w/err) if expected else w>=err).mean(1)*100
    value=np.stack([cover.mean(1)]+[cover[:,m].mean(1) for m in groups],axis=1)
    inc=value[edges[:,:,1]]-value[edges[:,:,0]]
    return np.vstack([value[0],value[7],value[7]-value[0],inc.mean(0),inc[0],inc.min(0),inc.max(0)]).T

def evaluate(roles,f,older):
    iv=[A.intervals(A.fit_scales(t,f),c,e,.1) for t,c,e in roles]
    h=np.array([[v[k]['half'] for k in ['u','age_only','age+u']] for v in iv])
    p=np.stack([e['a_hat'] for t,c,e in roles])
    a=roles[0][-1]['a']
    pred=p.mean(0)
    gs=[pred>=np.median(pred)]
    if older: gs.append(a>=60)
    return np.array([[game(h[:,k:k+2],abs(a-p),g) for k in range(2)] for g in gs]),gs

def run(job):
    ctx,roles,f=job
    old=ctx['task']=='Dental' and ctx['pop']=='external_E0'
    point,gs=evaluate(roles,f,old)
    rng=np.random.default_rng(7601)
    draws=np.array([evaluate(sample(roles,rng),f,old)[0] for j in range(1000)])
    for a in (point,draws):
        assert np.isfinite(a).all()
        for i in (3,6): np.testing.assert_allclose(a[...,i:i+3].sum(-1),a[...,2],atol=1e-9)
    lo,hi=np.percentile(draws,[2.5,97.5],axis=0)
    out=[]
    for i,g in enumerate(gs):
        for j,key in enumerate(['raw_to_age','age_to_aug']):
            for k,group in enumerate(['all','lower','upper']):
                n=[len(g),sum(~g),sum(g)][k]
                r=dict(**ctx,boundary=['prediction_median','reference60'][i],contrast=key,stratum=group,count=n)
                for l,name in enumerate(cols):
                    r[name]=point[i,j,k,l]
                    if 2<=l<=5: r[name+'_lo'],r[name+'_hi']=lo[i,j,k,l],hi[i,j,k,l]
                out.append(r)
    return out
def synthetic():
    # Balanced group and individual difficulty, exponential absolute errors.
    g=np.repeat([False,True],200)
    x=np.tile([-1.,1.],200)
    scale=(1+.25*(2*g.astype(float)-1))*(1+.45*x)
    rng=np.random.default_rng(7501)
    out=[]
    for mask in [0,1,2,4,7]:
        start=np.full(400,1.5)
        end=(2. if mask&1 else 1.5)*(1+.25*(2*g.astype(float)-1) if mask&2 else 1)*(1+.45*x if mask&4 else 1)*np.ones(400)
        h=np.array([[start,end]])
        truth=game(h,scale[None,:],g,True)
        # Independent analytic path using explicit factor values and factorial weights.
        v=[]
        for i in range(8):
            w=(2 if mask&i&1 else 1.5)*(1+.25*(2*g.astype(float)-1) if mask&i&2 else 1)*(1+.45*x if mask&i&4 else 1)
            y=100*(1-np.exp(-w/scale))
            v.append([y.mean(),y[~g].mean(),y[g].mean()])
        v=np.array(v)
        for bit in (1,2,4):
            phi=sum((v[i+bit]-v[i])/(6 if i.bit_count()==1 else 3) for i in range(8) if not i&bit)
            np.testing.assert_allclose(phi,truth[:,3+bit.bit_length()-1],atol=1e-10)
        sims=np.array([game(h,rng.exponential(scale)[None,:],g) for _ in range(1000)])
        for k,group in enumerate(['all','lower','upper']):
            for j,name in enumerate(cols[2:6],2):
                vals=sims[:,k,j]
                out.append(dict(mask=mask,group=group,component=name,truth=truth[k,j],estimate=vals.mean(),se=vals.std(ddof=1)/np.sqrt(len(vals)),rmse=np.sqrt(np.mean((vals-truth[k,j])**2))))
    write('F0075_synthetic',out)
if __name__=='__main__':
    synthetic()
    with ProcessPoolExecutor(5) as pool:
        rows=[]
        for r in pool.map(run,[job for job in jobs(False) if job[0]['pop'] in ('internal','external_E0')]):
            rows.extend(r)
            print(len(rows),flush=True)
        assert len(rows)==108
        write('F0076_components',rows)

