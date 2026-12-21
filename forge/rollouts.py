"""Stage 3 interfaces. Supply an isolated, resettable Windows worker, never the host desktop."""
from dataclasses import dataclass
from typing import Protocol

import torch


@dataclass(frozen=True)
class Observation:
    frame_id: str
    screenshot: bytes
    choices: tuple[str, ...]  # worker-approved actions, including wait and back
    interrupted: bool = False


class Sandbox(Protocol):
    def reset(self, snapshot: str) -> Observation: ...
    def step(self, frame_id: str, choice: str) -> Observation: ...
    def verified(self) -> bool: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class Step:
    frame_id: str
    proposal: str
    executed: str
    teacher: str | None


@dataclass(frozen=True)
class Episode:
    snapshot: str
    trace: tuple[Step, ...]
    status: str


def rollout(worker: Sandbox, snapshot, policy, *, teacher=None, limit=20):
    """DAgger collects teacher labels on visited states, separate from on-policy GRPO."""
    trace = []
    try:
        obs = worker.reset(snapshot)
        if obs.interrupted or worker.verified():
            return Episode(snapshot, (), "invalid_start")
        for _ in range(limit):
            if obs.interrupted:
                return Episode(snapshot, tuple(trace), "interrupted")
            proposal = policy(obs)
            label = teacher(obs) if teacher else None
            if proposal not in obs.choices or (label is not None and label not in obs.choices):
                return Episode(snapshot, tuple(trace), "refused")
            # Teacher labels are for supervised replay, not replacements for the learner.
            next_obs = worker.step(obs.frame_id, proposal)
            trace.append(Step(obs.frame_id, proposal, proposal, label))
            if next_obs.interrupted:
                return Episode(snapshot, tuple(trace), "interrupted")
            if worker.verified():
                return Episode(snapshot, tuple(trace), "verified")
            obs = next_obs
        return Episode(snapshot, tuple(trace), "budget")
    finally:
        worker.close()


def group_loss(episodes, current, previous, reference, *, clip=.2, kl_weight=.02):
    """Masked clipped GRPO loss on chosen-action log probabilities [rollout, step]."""
    if len(episodes) < 2 or len({e.snapshot for e in episodes}) != 1:
        raise ValueError("Expected multiple attempts from one snapshot")
    if any(e.status not in ("verified","budget") or not e.trace or
           any(s.teacher is not None or s.proposal != s.executed for s in e.trace) for e in episodes):
        raise ValueError("Do not train on interrupted, invalid or teacher-assisted groups")
    if current.ndim != 2 or previous.shape != current.shape or reference.shape != current.shape:
        raise ValueError("Unmatched log probabilities")
    lengths = torch.tensor([len(e.trace) for e in episodes], device=current.device)
    if current.size(0) != len(episodes) or lengths.max() > current.size(1):
        raise ValueError("Truncated rollout")
    mask = torch.arange(current.size(1), device=current.device)[None, :] < lengths[:, None]
    rewards = current.new_tensor([float(e.status=="verified") for e in episodes]).float()
    if rewards.min() == rewards.max():
        return None  # skip optimizer step when the group has no relative signal
    adv = (rewards-rewards.mean()) / rewards.std(unbiased=False).clamp_min(1e-6)
    logp = current[mask].float()
    ratio = (logp-previous.detach()[mask].float()).exp()
    a = adv[:, None].expand_as(current)[mask]
    surrogate = torch.minimum(ratio*a, ratio.clamp(1-clip,1+clip)*a)
    delta = reference.detach()[mask].float()-logp
    loss = kl_weight * (torch.expm1(delta)-delta) - surrogate
    if not torch.isfinite(loss).all():
        raise ValueError("Non-finite policy objective")
    return (loss / lengths[:,None].expand_as(current)[mask]).sum() / len(episodes)
