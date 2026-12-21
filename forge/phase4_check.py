"""Two local optimizer steps on training screens. No checkpoint is promoted."""
import io
import json
import time

import torch

from lora import DEPTH, RANK, Student, disable, phase3_inputs
from region_data import SEED, atomic
from region_train import read_group
from replay import RESULTS


def smoke():
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    groups,ck,sha = phase3_inputs()
    net = Student(ck)
    print("Loaded",len(net.adapters),"rank",RANK,"adapters",flush=True)
    frozen = [(p,p._version) for p in net.model.net.parameters() if not p.requires_grad]
    sample = read_group(groups[0])
    image,labels,boxes = sample
    with disable(net.adapters):
        ref = net.predict([image],labels[:1])
    torch.testing.assert_close(net.predict([image],labels[:1]),ref,atol=0,rtol=0)
    print("Zero-init parity passed",flush=True)
    teacher = net.teacher(image,labels[:1])
    print("Frozen teacher output",teacher,flush=True)
    losses, norms = [], []
    for i in range(2):
        loss,_ = net.backward(image,labels[:1],boxes[:1],1.,teacher)
        for key,p in {**net.params,**net.heads}.items():
            if p.grad is None:
                raise ValueError("Disconnected gradient: "+key)
        # On the first backward pass B=0, so dL/dA must be zero.
        grads = {k:p.grad.norm() for k,p in net.params.items() if i or k.endswith(".b")}
        for k,p in net.heads.items():
            grads[k] = p.grad.norm()
        for probe in (0,1):
            grads[f"pointer_{probe}"] = net.probes.keys.grad[probe].norm()
        for key,val in grads.items():
            if not (0<val.item()<float("inf")):
                raise ValueError("Zero or invalid gradient: "+key)
        norms.append(net.step())
        losses.append(loss)
        print("Step",i+1,"loss",loss,"norm",norms[-1],flush=True)
    if any(p.grad is not None or p._version!=version for p,version in frozen):
        raise ValueError("Base weights changed")
    out = net.predict([image],labels[:1])
    stream = io.BytesIO()
    torch.save(net.snapshot(),stream)
    with torch.no_grad():
        for p in [*net.params.values(),*net.heads.values()]:
            p.zero_()
    net.opt.state.clear()
    stream.seek(0)
    net.restore(torch.load(stream,map_location="cpu",weights_only=True))
    torch.testing.assert_close(net.predict([image],labels[:1]),out,atol=0,rtol=0)
    if len(net.opt.state)!=len(net.params)+len(net.heads):
        raise ValueError("Missing optimizer state")
    if net.teacher(image,labels[:1])!=teacher:
        raise ValueError("Adapter update leaked into teacher")
    return dict(status="passed",ts=time.time(),device=torch.cuda.get_device_name(),
                rank=RANK,depth=DEPTH,adapters=len(net.adapters),resolution=list(image.size),
                phase3_sha256=sha,trainable=sum(p.numel() for p in [*net.params.values(),*net.heads.values()]),
                losses=losses,grad_norms=norms,frozen_verified=True,teacher_isolated=True,
                restore_verified=True,snapshot_bytes=stream.getbuffer().nbytes,peak_gib=torch.cuda.max_memory_allocated()/2**30,
                seconds=time.monotonic()-start)


if __name__=="__main__":
    folder = RESULTS/"nyx_phase4"
    folder.mkdir(exist_ok=True)
    report = smoke()
    atomic(folder/"smoke.json",report)
    print(json.dumps(report),flush=True)
