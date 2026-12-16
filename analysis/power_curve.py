"""Planning only. Simulated critical values under the 5% boundary, independent validation.

These critical values are known only in simulation. rotation_validation.py gives the power and the error
rate of the bootstrap rule that the paper applies to real data.
"""
from rotation import evaluate, generate, population, brentq, summarize, np, write, ProcessPoolExecutor

def simulate(job):
    task,n,m,target,count=job
    rho=.9511131737322321 if task=='Dental' else .9247598659830988
    rng=np.random.default_rng([8802,n,m,target,count])
    s=brentq(lambda x:population(x)-target,0,1.2)
    folds=np.array_split(np.arange(m),5)
    vals=[]
    for _ in range(count//32):
        data=generate(rng,(m+n)*32,rho,s)
        i=np.arange(32*(m+n)).reshape(32,-1)
        vals.append(evaluate((data[0],data[1],np.broadcast_to(data[2],data[0].shape)),i[:,:n],i[:,n:],folds))
    return np.concatenate(vals,axis=1)

if __name__=='__main__':
    rows=[]
    with ProcessPoolExecutor(3) as workers:
        for task,n,m in [('Dental',259,781),('MRI',319,1012),('MRI',1000,3000),('MRI',2000,6000),('Dental',1000,3000),('Dental',2000,6000)]:
            tail=.025/(5 if task=='Dental' else 3)
            targets=[0,5,10,15]
            ref,*trials=workers.map(simulate,[(task,n,m,5,4096)]+[(task,n,m,k,1024) for k in targets])
            left,right=np.quantile(ref[0],[tail,1-tail])
            for target,(d,c) in zip(targets,trials):
                # summarize expects limits relative to -5. Here only the decisions matter.
                row=dict(task=task,tune=n,pool=m,target=target,left=left,right=right,
                         **summarize(d,c,d-right-5,d-left-5))
                rows.append(row)
                print(task,n,m,target,round(row['est'],3),round(row['exclude'],3),flush=True)
            write('F0088_planning',rows)
