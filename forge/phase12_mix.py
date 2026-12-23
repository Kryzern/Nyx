"""Average several pointers that share a first look. `python phase12_mix.py out.pt a.pt b.pt [...]`

No training. Each file counts the same. Refuses files whose locked first look differs.
"""
import sys

import torch


def average(files):
    first = files[0]
    for ck in files[1:]:
        for part in ("new","probes","spatial"):
            if any(not torch.equal(v,ck[part][k]) for k,v in first[part].items()):
                raise ValueError("These pointers do not share a first look")
    mean = lambda ts:sum(t.double() for t in ts).div(len(ts)).to(ts[0].dtype) if ts[0].is_floating_point() else ts[0]
    out = {k:first[k] for k in ("new","probes","spatial")}
    out["late"] = {k:{n:mean([ck["late"][k][n] for ck in files]) for n in m} for k,m in first["late"].items()}
    # A branch is b @ a, so average the products and split each one back to the same rank.
    out["eyes"] = dict(first["eyes"])
    for k in [k for k in first["eyes"] if k.endswith(".b")]:
        ka = k[:-1]+"a"
        a = torch.cat([ck["eyes"][ka].float() for ck in files])
        b = torch.cat([ck["eyes"][k].float()/len(files) for ck in files],1)
        rank = first["eyes"][k].size(1)
        qa,ra = torch.linalg.qr(a.T)
        qb,rb = torch.linalg.qr(b)
        u,s,v = torch.linalg.svd(rb@ra.T)
        root = s[:rank].sqrt()
        out["eyes"][k] = (qb@u[:,:rank]*root).to(first["eyes"][k].dtype).cpu()
        out["eyes"][ka] = (root[:,None]*(v[:rank]@qa.T)).to(first["eyes"][ka].dtype).cpu()
    return out


if __name__=="__main__":
    out,*names = sys.argv[1:]
    torch.save(average([torch.load(n,map_location="cpu",weights_only=True) for n in names]),out)
    print("MIX",out,"from",names)
