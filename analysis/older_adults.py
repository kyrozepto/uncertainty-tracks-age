"""Post hoc F0068 uncertainty on the selected BRAR 60+ coverage/width tradeoff."""
import csv
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import precision as V
from sensitivity import WS, dental as D
DENT = WS / "result/nb19/analysis"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))



def audit():
    D.check_registration()
    base = WS/"result/nb19/s1/s1/preds"
    refs = rows(DENT/"bands.csv")
    result = {}
    rng = np.random.default_rng(68017)
    for head in D.MODELS:
        roles = []
        for seed in D.SEEDS:
            t,pops = D.populations(D.load(head,seed,base))
            c,e = pops["external_E0"]
            roles.append((t,c,D.A.subset(e,e["a"]>=60)))
        for group in zip(*roles):
            for m in group[1:]:
                np.testing.assert_array_equal(group[0]["id"],m["id"])
        sizes = [len(r["id"]) for r in roles[0]]
        assert sizes==[260,260,153]
        def metrics(indices):
            out = []
            for triple in roles:
                t,c,e = [D.A.subset(table,i) for table,i in zip(triple,indices)]
                iv = D.A.intervals(D.A.fit_scales(t,"s"),c,e,.10)
                out.append([[100*iv[k]["cover"].mean(),2*iv[k]["half"].mean()]
                            for k in ("u","age_only")])
            return np.mean(out,axis=0)
        point = metrics([np.arange(n) for n in sizes])
        for j,scale in enumerate(("u","age_only")):
            r, = [r for r in refs if (r["model"],r["feature"],r["population"],r["alpha"],r["band"],r["scale"])
                  ==(head,"s","external_E0","0.1","60+",scale)]
            np.testing.assert_allclose(point[j],[100*float(r["coverage"]),float(r["mean_width"])])
        draws = []
        for _ in range(4000):
            scores = metrics([rng.integers(n,size=n) for n in sizes])
            draws.append(scores[1]-scores[0])
        result[head]=dict(raw=point[0].tolist(),age_only=point[1].tolist(),
                          difference=(point[1]-point[0]).tolist(),
                          pointwise95=np.percentile(draws,[2.5,97.5],axis=0).T.tolist())
        print(head,result[head],flush=True)
    _result("F0068_brar.json").write_text(json.dumps(result,indent=2))


def _result(name):
    path = Path(__file__).resolve().parents[1] / "result" / "analysis" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


if __name__=="__main__":
    with threadpool_limits(limits=1):
        audit()

