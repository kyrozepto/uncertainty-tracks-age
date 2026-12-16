from rotation import audit,load_cases,ProcessPoolExecutor,write
if __name__=='__main__':
    cases=[x for x in load_cases() if x[2]!='sigma']
    rows=[]
    with ProcessPoolExecutor(3) as pool:
        for seed in range(8801,8806):
            rows.extend(pool.map(audit,cases,[seed]*len(cases)))
            write('F0088_stability',rows)
            if seed==8801: write('F0088_rotation',rows)
            print(seed,[x['decision'] for x in rows[-7:]],flush=True)
