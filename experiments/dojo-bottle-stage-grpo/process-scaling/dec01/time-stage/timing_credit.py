"""Timing tie-break among trajectories that reached the same native milestone."""
import torch


def action_progress(rewards, valid):
    """Cumulative official progress at each individual action, in chronological order."""
    batch_first = (rewards.float() * valid[..., None]).transpose(0, 1)
    return batch_first.flatten(1).cumsum(-1)


def completion_time_credit(progress, target, winners, completion_adv, mixed):
    """Center completion times among eligible winners; cap the tie-break in mixed groups."""
    horizon = progress.shape[-1]
    first_hit = (progress >= target - 1e-5).int().argmax(-1).reshape_as(winners) + 1
    n_winners = winners.sum(-1, keepdim=True)
    mean_hit = (first_hit * winners).sum(-1, keepdim=True) / n_winners.clamp_min(1)
    delta = (mean_hit - first_hit) / horizon
    # In mixed groups, even the slowest winner retains positive stage credit.
    scale = torch.where(mixed, completion_adv.clamp(0, 1), 1.0)
    return torch.where(winners, delta * scale, 0.0)
