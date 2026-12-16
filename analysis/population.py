"""Population reference for two independent scale-mixture controls."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import roots_hermitenorm,exp1
from scipy.integrate import quad
import json
from pathlib import Path

def compute(n):
    z,w=roots_hermitenorm(n)
    cases={'lognormal':(np.exp(.85*z),w/np.sqrt(2*np.pi)),'flag':(np.array([1.,4.]),np.array([.95,.05]))}
    out={}
    for name,(h,wt) in cases.items():
        tail=lambda r:float(wt@np.exp(-r/h))
        radius=brentq(lambda r:tail(r)-.1,.01,100)
        perfect=np.log(10)*(wt@h)
        # E log max(h*Exp(1),0.1) = log(0.1) + E1(0.1/h).
        logh=np.log(h)
        x=(logh-wt@logh)/(np.sqrt(wt@((logh-wt@logh)**2))+1e-9)
        beta=(wt@(x*exp1(.1/h)))/(wt@(x*x))
        if name=='flag':
            b=np.exp(np.clip(beta*x,-1.5,1.5))
            mean=wt@b
            exceed=lambda q:wt@np.exp(-q*b/h)
        else:
            def expectation(fn):
                return quad(lambda v: float(np.exp(-v*v/2)/np.sqrt(2*np.pi)*fn(np.exp(np.clip(beta*v*.85/(.85+1e-9),-1.5,1.5)),np.exp(.85*v))),
                            -12,12,points=[-1.5*(.85+1e-9)/(.85*beta),1.5*(.85+1e-9)/(.85*beta)],epsabs=1e-12)[0]
            mean=expectation(lambda b,h:b)
            exceed=lambda q:expectation(lambda b,h:np.exp(-q*b/h))
        q=brentq(lambda q:exceed(q)-.1,.001,100)
        out[name]=dict(beta=beta,limit_hard_coverage=float(1-np.exp(-q*b[1]/4)) if name=="flag" else None,limit_width=2*q*mean,limit_delta_pct=100*(q*mean/radius-1),constant_width=2*radius,proportional_width=2*perfect,proportional_delta_pct=100*(perfect/radius-1),
                       constant_hard_coverage=(1-np.exp(-radius/4)) if name=='flag' else None)
    return out

def _result(name):
    path = Path(__file__).resolve().parents[1] / "result" / "analysis" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


if __name__=='__main__':
    a,b=compute(96),compute(192)
    for k in b:
        for key in ('limit_delta_pct','proportional_delta_pct','beta'): np.testing.assert_allclose(a[k][key],b[k][key],atol=1e-8,rtol=1e-8)
    print(b)
    _result('F0070_population.json').write_text(json.dumps(b,indent=2))
