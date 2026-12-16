"""F0068 width verification. Dental historical outputs and aggregate MRI only."""
from pathlib import Path
import csv
import json
import numpy as np
from threadpoolctl import threadpool_limits
import precision as V
from sensitivity import dental, brain


HERE = Path(__file__).resolve().parent


def run():
    dental.check_registration()
    brain.check_registration()
    rows = _rows(HERE.parent/"result/nb19/analysis"/"comparison.csv")
    group_results = {}
    for head in dental.MODELS:
        roles = [dental.populations(dental.load(head,seed,V.WS/"result/nb19/s1/s1/preds"))
                 for seed in dental.SEEDS]
        triples = [(t,*p["internal"]) for t,p in roles]
        if not group_results:
            keep = V.dental_groups(*triples[0][:2])
        actual, = [r for r in rows if r["model"]==head and r["feature"]=="s" and
                   r["population"]=="internal" and r["alpha"]=="0.1" and r["scale"]=="age+u"]
        V.check_observed_intervals(triples,"s",actual)
        ci = V.A.pipeline_bootstrap_ci(triples,"s",.1,"age+u",.9875)
        np.testing.assert_allclose(ci,[float(actual["ci_low"]),float(actual["ci_high"])],atol=1e-8)
        filtered = [tuple(V.A.subset(t,[i in keep for i in t["id"]]) for t in triple)
                    for triple in triples]
        assert [len(t["id"]) for t in filtered[0]]==[257,257,513]
        lo,hi = V.A.pipeline_bootstrap_ci(filtered,"s",.1,"age+u",.9875)
        group_results[head] = [V.width_delta(filtered,"s",(None,None,None)),float(lo),float(hi)]
        print(head,group_results[head],flush=True)
    sensitivity = {}
    for file,variants,low,high in [
        ("comparison.csv",["spline_g","spline_h","spline_both"],"ci_low","ci_high"),
        ("beta_comparison.csv",["quantile","quantile_age_interaction"],"delta_ci_low","delta_ci_high")]:
        data = _rows(HERE.parent/"result"/"sensitivity"/file)
        for variant in variants:
            sub = [r for r in data if r["population"]=="internal" and r["variant"]==variant
                   and float(r["nominal"])==.9 and r["feature"]!="sigma"]
            assert len(sub)==7
            sensitivity[variant] = dict(rows=len(sub),established=sum(float(r[high])<=-5 for r in sub),
                                        excluded=sum(float(r[low])>-5 for r in sub),
                                        smallest_upper=min(float(r[high]) for r in sub))
    _result("F0068_width.json").write_text(json.dumps(dict(filtered=group_results,sensitivity=sensitivity),indent=2))


def _result(name):
    path = Path(__file__).resolve().parents[1] / "result" / "analysis" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
