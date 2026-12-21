"""Paired analyses. No model inference."""
import csv, itertools
from collections import Counter, defaultdict
import numpy as np
from scipy.stats import binomtest
import run as r
from diagnostics import chain

F,D,U,R=r.ARMS[:4]
PAIRS=[(F,D),(R,U),(D,U),(F,R)]
TERMINAL=("safe_arrival","collision","timed_out","stalled","time_s")

def compare(a,b):
    prefix=[]
    for i in range(max(len(a["steps"]),len(b["steps"]))):
        if i>=min(len(a["steps"]),len(b["steps"])):
            raise ValueError("AUDIT_FAILED unequal length")
        left,right=a["steps"][i],b["steps"][i]
        x,y=left["observer"],right["observer"]
        if left["step_index"]!=i or right["step_index"]!=i or any(x[k]!=y[k] for k in ("state","rgb_sha256","da_raw_sha256","sonar_packet")):
            raise ValueError(f"AUDIT_FAILED observation at {i}")
        prefix.append((x,y))
        if any(abs(x[k]-y[k])>1e-9 for k in ("command_speed_mps","executed_yaw_rate_radps")):
            return 1,prefix
    if any(a["summary"][k]!=b["summary"][k] for k in TERMINAL):
        raise ValueError("AUDIT_FAILED terminal")
    return 0,prefix

def draws(groups):
    rng=np.random.default_rng(20261220)
    idx=[np.flatnonzero(np.array(groups)==g) for g in sorted(set(groups))]
    assert sorted(map(len,idx)) in ([8]*4+[32],[4]*4+[16])
    return np.hstack([rng.choice(i,(10000,len(i))) for i in idx])

def sign(x):
    nonzero=x[x!=0]
    return float(binomtest(int((nonzero>0).sum()),len(nonzero)).pvalue) if len(nonzero) else 1.

def estimate(x,I):
    boot=x[I].mean(1)
    return dict(mean=float(x.mean()),ci95=np.percentile(boot,[2.5,97.5]).tolist())

def holm(rows):
    high=0
    for i,row in enumerate(sorted(rows,key=lambda x:x["p"])):
        high=max(high,min(1.,(len(rows)-i)*row["p"]))
        row["holm"]=high

def table(name,rows):
    with (r.OUT/(name+".csv")).open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)

def metrics(ep,counts,errors):
    st=ep["steps"]
    s=ep["summary"]
    obs=[t["observer"] for t in st]
    caps=[t["requested_speed_cap_mps"] for t in st]
    for t,o in zip(st,obs,strict=True):
        counts["steps"]+=1
        counts[o["z_map_clip_status"]]+=1
        counts[f'cap_{t["requested_speed_cap_mps"]}_exec_{t["executed_speed_mps"]}_{o["fallback_layer"]}']+=1
        d=o["sonar_diag"]
        event=d["event"]
        if event=="NOT_SAMPLED":
            continue
        counts["sampled"]+=1
        counts[event]+=1
        if event=="VALID_ECHO":
            errors.append([d["measured_range_m"]-d[k] for k in ("true_peak_range_m","true_min_range_m")])
        for label,c in o["counterfactual"].items():
            k=label+"_"+event
            counts[k+"_n"]+=1
            counts[k+"_false_trigger"]+=int(any(o["gate_triggers"].values()) and not any(c["triggers"].values()))
            counts[k+"_premature_unlatch"]+=int(c["held"] and not o["held_gate_raw"])
            counts[k+"_excess_latch_s"]+=(t["end_time_ns"]-t["start_time_ns"])*1e-9*int(o["held_gate_raw"] and not c["held"])
            counts[k+"_action"]+=int(abs(c["speed"]-o["command_speed_mps"])>1e-9 or abs(c["yaw"]-o["executed_yaw_rate_radps"])>1e-9)
    return dict(safe_arrival=int(s["safe_arrival"]),C_min=s["minimum_clearance_m"],C_stop=min(o["C_stop"] for o in obs),
        M_axial=min((o["M_axial"] for o in obs if o["M_axial"] is not None),default=None),
        path_m=sum(np.linalg.norm(np.diff(t["physics_points"],axis=0),axis=1).sum() for t in st),
        mean_exec=s["mean_executed_speed_mps"],transitions=int(np.count_nonzero(np.diff(caps))),
        low_speed_s=sum((t["end_time_ns"]-t["start_time_ns"])*1e-9 for t in st if t["observer"]["state"]["truth_speed_mps"]<.05),
        **{f"time_{P}":s["time_s"] if s["safe_arrival"] else P for P in (35,45,60)})

def main():
    cohort=r.verify()
    r.gates(cohort)
    layout={s.ancestor_id:r.stratum(m) for s,m in zip(cohort,r.p.inventory(cohort),strict=True)}
    data={}
    chains=[]
    div=[]
    stats=defaultdict(Counter)
    errors=defaultdict(list)
    for scene in cohort:
        nominal={}
        for slot in r.slots([scene]):
            ep=r.checked(slot)
            i,g,b=r.key(*slot)
            label=g+"_"+b
            data[i,g,b]=metrics(ep,stats[label],errors[label])
            if g=="nominal" and b in (F,D,R,U):
                nominal[b]=ep
        row=[]
        for l,h in PAIRS:
            bit,prefix=compare(nominal[l],nominal[h])
            row.append(bit)
            trace=chain(prefix)
            chains.append(dict(layout=i,pair=l+"-"+h,command=len(prefix)-1 if bit else None,
                outcome_change=any(nominal[l]["summary"][k]!=nominal[h]["summary"][k] for k in TERMINAL[:-1]),
                feedback=trace["feedback"],**trace["first"]))
        div.append(row)
    table("propagation",chains)
    totals={}
    for pair in sorted({x["pair"] for x in chains}):
        rows=[x for x in chains if x["pair"]==pair]
        totals[pair]={k:sum(x.get(k) is not None for x in rows) for k in ("map_ema_m","speed_ema_m","clipped_map_range_m","occupied_sha256","command")}
        totals[pair].update(raw_equal=sum("q_k" not in x for x in rows),
            next_clip=sum(x.get("clipped_map_range_m")==x.get("map_ema_m",-3)+1 for x in rows),
            terminal=sum(x["outcome_change"] for x in rows))
    r.write(r.OUT/"chain_counts.json",totals)
    table("missions",[dict(layout=i,regime=g,arm=b,**v) for (i,g,b),v in data.items()])
    ids=list(layout)
    stress=[s.ancestor_id for s in cohort if s.layout_slot<16]
    I=draws(list(layout.values()))
    J=draws([layout[i] for i in stress])
    A,B,C,E=np.array(div).T
    X=(A+B-C-E)/2
    primary=estimate(X,I)
    primary.update(confirmed=primary["ci95"][0]>0,sign_p=sign(X),feedback=sum(x["feedback"] for x in chains),
        pairs={l+"-"+h:dict(count=int(v.sum()),**estimate(v,I)) for (l,h),v in zip(PAIRS,(A,B,C,E),strict=True)})
    table("primary",[dict(layout=i,FD=a,RU=b,DU=c,FR=e,M=(a+b)/2,C=(c+e)/2,X=x) for i,a,b,c,e,x in zip(ids,A,B,C,E,X,strict=True)])
    families=defaultdict(list)
    for label,v in (("FD-DU",A-C),("RU-FR",B-E)):
        families["divergence"].append(dict(name=label,p=sign(v),**estimate(v,I)))
    for metric in ("safe_arrival","time_45","C_min","C_stop","time_35","time_60"):
        def values(b,g="nominal",pool=ids):
            return np.array([data[i,g,b][metric] for i in pool])
        def add(f,label,v,index=I):
            # Exact McNemar for paired binary differences; paired sign randomization otherwise.
            if metric=="safe_arrival" and f!="factorial":
                pv=sign(v)
            else:
                null=np.random.default_rng(20261220).choice([-1,1],(10000,len(v)))@v
                pv=float((1+(abs(null)>=abs(v.sum())-1e-12).sum())/10001)
            families[f].append(dict(name=label,metric=metric,p=pv,**estimate(v,index)))
        f,d,u,rev=map(values,(F,D,U,R))
        if metric not in ("time_35","time_60"):
            add("factorial","map",(f-d+rev-u)/2)
            add("factorial","speed",(f-rev+d-u)/2)
            add("factorial","interaction",f-d-rev+u)
        for b in r.ARMS[4:]:
            add("baseline","D-"+b,d-values(b))
        for g in ("neutral_dark","degraded_sonar"):
            for b in (F,D,U):
                add("stress",g+"-"+b,values(b,g,stress)-values(b,"nominal",stress),J)
    for rows in families.values():
        holm(rows)
    table("exploratory",[dict(family=f,**row) for f,rows in families.items() for row in rows])
    ships={}
    for label,c in stats.items():
        z=np.array([v["C_min"] for (_,g,b),v in data.items() if g+"_"+b==label])
        ships[label]=dict(median_p10_p05_min=np.percentile(z,[50,10,5,0]).tolist(),collisions=int((z<=0).sum()),
            near05=int(((z>0)&(z<.05)).sum()),near10=int(((z>0)&(z<.10)).sum()))
        for status in ("UPPER","LOWER_ANOMALY"):
            c[status+"_rate"]=c[status]/c["steps"]
        if errors[label]:
            err=np.array(errors[label])
            c.update(dict(mae_peak_min=np.abs(err).mean(0).tolist(),rmse_peak_min=np.sqrt((err**2).mean(0)).tolist()))
    r.write(r.OUT/"summary.json",dict(primary=primary,exploratory=families,ships=ships,mst_and_commands=stats,
        warning="35 s can reverse ordering against late arrivals. IID engineering stress only."))
    vis=[]
    refs=[]
    for i in ids:
        for g in (["nominal","neutral_dark"] if i in stress else ["nominal"]):
            obj=r.read(r.OUT/"visibility"/f"{i}__{g}.json")
            assert obj["seal"]==r.stamp()
            refs.append(dict(layout=i,regime=g,**obj["reference"]))
            vis.extend(dict(layout=i,regime=g,paired=i in stress,**v) for v in obj["grid"])
    table("reference",refs)
    table("curves",vis)
    warm={(v["layout"],v["distance"]):v for v in vis if v["regime"]=="nominal"}
    paired=[]
    for v in vis:
        if v["regime"]=="neutral_dark":
            w=warm[v["layout"],v["distance"]]
            paired.append(dict(layout=v["layout"],distance=v["distance"],field=v["field"],bg_lt20=v["bg_lt20"] or w["bg_lt20"],
                **{k:v[k]-w[k] if None not in (v[k],w[k]) else None for k in ("q_k","snr","contrast","veil_pass","rescue")}))
    table("grey_minus_warm",paired)
    r.write(r.OUT/"unidentified.json",{g:np.mean([v["d_first_reliable_id_m"] is None for v in refs if v["regime"]==g and v["layout"] in stress]) for g in ("nominal","neutral_dark")})

if __name__=="__main__":
    main()

