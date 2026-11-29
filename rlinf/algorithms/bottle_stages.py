"""Group-relative credit for the four native Dojo bottle milestones."""
import torch


@torch.no_grad()
def stage_advantages(rewards, loss_mask, group_size):
    """Use the goal outstanding when a 50-action chunk was sampled."""
    if rewards.ndim != 3 or loss_mask is None or loss_mask.shape != (*rewards.shape[:2], 1):
        raise ValueError("Expected per-action rewards [T,B,H] and a valid-chunk mask [T,B,1]")
    steps, batch, _ = rewards.shape
    if batch % group_size:
        raise ValueError("A layout group was split across actor batches")
    valid = loss_mask[..., 0].bool()
    deltas = rewards.float().sum(-1) * valid
    post = deltas.cumsum(0)
    before = torch.cat((torch.zeros_like(post[:1]), post[:-1]), dim=0)
    targets = (0.10, 0.25, 0.40, 1.00)
    stage = sum((before >= value - 1e-5).long() for value in targets[:3])
    advantages = torch.zeros_like(deltas)
    mixed = []
    for k, target in enumerate(targets):
        chunks = valid & (stage == k)
        eligible = chunks.any(0).reshape(-1, group_size)
        achieved = (post[-1] >= target - 1e-5).reshape(-1, group_size)
        n = eligible.sum(-1, keepdim=True)
        wins = (eligible & achieved).sum(-1, keepdim=True)
        has_signal = (wins > 0) & (wins < n)
        mean = wins.float() / n.clamp_min(1)
        centered = achieved.float() - mean
        variance = (centered.square() * eligible).sum(-1, keepdim=True) / (n - 1).clamp_min(1)
        score = torch.where(eligible & has_signal, centered / (variance.sqrt() + 1e-6), 0.)
        advantages += chunks * score.reshape(1, batch)
        mixed.append(has_signal.sum())
    return advantages.unsqueeze(-1), torch.stack(mixed)
