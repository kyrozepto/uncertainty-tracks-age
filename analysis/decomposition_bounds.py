"""Post hoc boundary sensitivity. All results are descriptive."""
from decomposition import *
import csv
def read(name):
    with open(name+'.csv') as file: return list(csv.DictReader(file))
def verify():
    rows=read('F0076_components')
    assert len({tuple(r[k] for k in ('task','head','pop','boundary','contrast','stratum')) for r in rows})==108
    for r in rows:
        if r['boundary']=='reference60' and r['stratum']=='upper' and r['contrast']=='raw_to_age':
            org=[float(x['pp']) for x in read('F0069_path') if x['head']==r['head']]
            np.testing.assert_allclose(org,[float(r[k]) for k in ['first_mean','first_group','first_individual','total']],atol=1e-8)
    print('max absolute error',max(abs(float(r['estimate'])-float(r['truth'])) for r in read('F0075_synthetic')))
    rng=np.random.default_rng(7801)
    out=[]
    for ctx,roles,f in jobs(False):
        if ctx['pop'] not in ('internal','external_E0'):continue
        iv=[A.intervals(A.fit_scales(t,f),c,e,.1) for t,c,e in roles]
        h=np.array([[v[k]['half'] for k in ['u','age_only','age+u']] for v in iv])
        p=np.stack([e['a_hat'] for t,c,e in roles])
        e=abs(roles[0][-1]['a']-p)
        for j,key in enumerate(['raw_to_age','age_to_aug']):
            h2=h[:,j:j+2]
            def val(g):
                a=game(h2,e,g)[0]
                b=game(h2[:,::-1],e,g)[0]
                np.testing.assert_allclose(a[2:6],-b[2:6],atol=1e-9)
                return a[2:6]
            pred=p.mean(0)
            for cut in [.25,.4,.5,.6,.75]:
                g=pred>=np.quantile(pred,cut)
                a=val(g)
                if cut==.5:
                    ref,=[r for r in rows if r['boundary']=='prediction_median' and r['stratum']=='all' and r['contrast']==key and all(r[k]==ctx[k] for k in ['task','head','pop'])]
                    np.testing.assert_allclose(a,[float(ref[k]) for k in cols[2:6]])
                    random=np.array([game(h2,e,rng.permutation(g))[0,2:6] for _ in range(1000)])
                    for quant in [.025,.5,.975]:
                        out.append(dict(**ctx,contrast=key,cut='random_'+str(quant),**dict(zip(cols[2:6],np.quantile(random,quant,axis=0)))))
                out.append(dict(**ctx,contrast=key,cut=cut,**dict(zip(cols[2:6],a))))
    write('F0076_sensitivity',out)
if __name__=='__main__': verify()
