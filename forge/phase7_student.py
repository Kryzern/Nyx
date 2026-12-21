"""Distill verified MultiZoom corrections into a residual on the global pointer."""
import torch
from torch import nn
from torch.nn import functional as F

from innerzoom import GRID, inside, ranked_cells
from multizoom import select
from phase7 import Report
from region_train import region_loss


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Conv2d(480,48,1)
        self.head = nn.Sequential(nn.Conv2d(51,48,3,padding=1),nn.GELU(),nn.Conv2d(48,3,1))
        # Epoch zero is the original pointer, including its sub-cell offsets.
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self,maps,prob,shift):
        x = maps.float()
        x = x-x.mean((2,3),keepdim=True)
        x = x*(x.square().mean((2,3),keepdim=True)+.25).rsqrt()
        logp = prob.clamp_min(1e-12).log()
        cues = torch.cat((logp[...,None]/8,shift),-1).transpose(1,2).reshape(-1,3,*GRID)
        correction = self.head(torch.cat((F.gelu(self.project(x)),cues),1)).flatten(2)
        logits = logp+correction[:,0]
        offset = (shift+.35*correction[:,1:].transpose(1,2).tanh()).clamp(1e-5,1-1e-5)
        return logits,offset


def supervision(rows,teacher):
    xy,weight = [],[]
    for row in rows:
        target = select(row,teacher)
        correct = inside(target["xy"],row["box"])
        original = inside(row["points"][0]["xy"],row["box"])
        xy.append(target["xy"])
        weight.append((.25 if original else 1.) if correct and target["kind"]!="global" else 0.)
    return torch.tensor(xy),torch.tensor(weight)


def loss(logits,offset,original,boxes,teacher,weight):
    h,w = GRID
    coords = teacher*teacher.new_tensor([w,h])
    cell = coords.long()
    index = (cell[:,1]*w+cell[:,0]).clamp(0,h*w-1)
    delta = offset[torch.arange(len(boxes),device=index.device),index]
    imitation = F.cross_entropy(logits,index,reduction="none")+3*(delta-(coords-cell)).square().sum(1)
    preserve = F.kl_div(logits.log_softmax(-1),original,reduction="batchmean")
    return (region_loss(logits[None],offset[None],boxes,GRID)+
            .65*(weight*imitation).mean()+.35*preserve)


def dataset(report,part):
    if part not in ("train","dev"):
        raise ValueError("Not a fitting split")
    rows = report.teacher.read(part)
    chunks = [report.load(f"{part}-{i:03d}") for i in range((len(rows)+31)//32)]
    tensors = tuple(torch.cat(xs).cuda() for xs in zip(*chunks,strict=True))
    if any(len(x)!=len(rows) for x in tensors):
        raise ValueError("Missing teacher examples")
    return rows,tensors


@torch.no_grad()
def assess(head,data,rows):
    results = []
    for i in range(0,len(rows),32):
        logits,shift = head(*(t[i:i+32] for t in data))
        results.extend(ranked_cells(logits.softmax(-1),shift,2).tolist())
    hits = sum(inside(r[0],row["box"]) for r,row in zip(results,rows,strict=True))
    return hits,results


def restore(report,epoch):
    head = Student()
    head.load_state_dict(report.load(f"student-{epoch}"))
    return head.eval().cuda()


def train(report):
    if "locked" in report.state["traces"]:
        raise ValueError("Cannot refit a locked policy")
    torch.manual_seed(7091)
    report.update(status="running",phase="Distilling verified MultiZoom corrections",eta_s=None)
    train_rows,train_data = dataset(report,"train")
    dev_rows,dev_data = dataset(report,"dev")
    xy,weight = supervision(train_rows,report.rule)
    boxes = torch.tensor([r["box"] for r in train_rows],device="cuda")
    xy,weight = xy.cuda(),weight.cuda()
    head = Student().cuda()
    optimizer = torch.optim.AdamW(head.parameters(),lr=.0015,weight_decay=.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,16,eta_min=.0001)
    metrics = dict(n=len(train_rows),distilled=int((weight>0).sum()),corrections=int((weight==1).sum()),
                   parameters=sum(p.numel() for p in head.parameters()),history=[])
    best = -1
    for epoch in range(17):
        total = 0.
        if epoch:
            head.train()
            for idx in torch.randperm(len(train_rows),device="cuda").split(32):
                optimizer.zero_grad(set_to_none=True)
                logits,delta = head(*(x[idx] for x in train_data))
                value = loss(logits,delta,train_data[1][idx],boxes[idx],xy[idx],weight[idx])
                value.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
                total += value.item()*len(idx)
            schedule.step()
        hits,trace = assess(head.eval(),dev_data,dev_rows)
        metrics["history"].append(dict(epoch=epoch,hits=hits,loss=total/len(train_rows) if epoch else None))
        if hits>best or epoch==1:
            report.checkpoint(f"student-{epoch}",head.state_dict())
        if hits>best:
            best = hits
            metrics.update(best_epoch=epoch,dev_hits=hits)
            report.save("student-dev",trace)
        report.update(student=metrics,evaluated=epoch,eval_total=16,peak_gib=torch.cuda.max_memory_allocated()/2**30)
        print(epoch,hits,round(total/len(train_rows),4),flush=True)
    selected = restore(report,metrics["best_epoch"])
    if assess(selected,dev_data,dev_rows)[1]!=report.read("student-dev"):
        raise ValueError("Checkpoint failed to reproduce dev predictions")
    report.update(status="ready",phase="Student verified")
    print("Verified",metrics["best_epoch"],metrics["dev_hits"],metrics["corrections"],flush=True)


if __name__=="__main__":
    torch.set_num_threads(3)
    report = Report()
    try:
        train(report)
    except Exception as exc:
        report.update(status="failed",error=str(exc)[:240])
        raise
