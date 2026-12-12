"""Sparse, coordinate-aware TaR with unpooled Value-norm (VaN)."""

import torch
import torch.nn.functional as F


def recent_query_groups(current_groups, target_groups, area, tar_ratio, query_ratio):
    """Keep the original whole-group rounding and clamp to the TaR budget."""
    target = target_groups * area
    tar_budget = target - round((1 - tar_ratio) * target)
    if tar_budget < area:
        return tar_budget, 0
    return tar_budget, min(max(1, int(current_groups * query_ratio)),
                           tar_budget // area, current_groups - 1)


def tar_scores(keys, token_ids, area, next_group, query_groups):
    """Negative mean cosine to available recent keys at exactly the same cell.

    Keys are [heads, tokens, dim]; sorted IDs are absolute group*area+cell
    per head. An unmatched cell has no TaR score (VaN can still select it).
    """
    first_recent = (next_group - query_groups) * area
    recent = token_ids >= first_recent
    cells = token_ids.remainder(area)
    normalized = F.normalize(keys.float(), dim=-1)

    # Look up only the recent source grid, not a dense copy of the history.
    # searchsorted also avoids CUDA floating-point scatter-add tie instability.
    sought = torch.arange(first_recent, next_group * area, device=keys.device)
    sought = sought.expand(token_ids.shape[0], -1).contiguous()
    indices = torch.searchsorted(token_ids, sought).clamp_max(token_ids.shape[1] - 1)
    valid = token_ids.gather(1, indices) == sought
    recent_keys = normalized.gather(1, indices.unsqueeze(-1).expand(-1, -1, keys.shape[-1]))
    recent_keys = recent_keys.masked_fill(~valid.unsqueeze(-1), 0)
    counts = valid.unflatten(1, (query_groups, area)).sum(1)
    cell_means = recent_keys.unflatten(1, (query_groups, area)).sum(1) / counts.clamp_min(1).unsqueeze(-1)
    references = cell_means.gather(1, cells.unsqueeze(-1).expand_as(normalized))
    comparable = (counts.gather(1, cells) > 0) & ~recent
    return -(normalized * references).sum(-1), comparable, recent


def select_visual_indices(keys, values, token_ids, area, next_group, target, tar_budget, query_groups):
    """Reserve actual recent tokens, then TaR novelty, then fill with VaN.

    If recent cells are absent, they are not imputed. An unused novelty
    quota goes to VaN. Stable ties favor earlier source tokens.
    """
    value_scores = values.float().norm(dim=-1)
    if query_groups:
        scores, comparable, recent = tar_scores(keys, token_ids, area, next_group, query_groups)
        order = scores.masked_fill(~comparable, -torch.inf).argsort(dim=1, descending=True, stable=True)
        ranks = torch.empty_like(order)
        ranks.scatter_(1, order, torch.arange(order.shape[1], device=order.device).expand_as(order))
        novel = comparable & (ranks < tar_budget - recent.sum(dim=1, keepdim=True))
        value_scores = value_scores.masked_fill(novel | recent, torch.inf)
    retained = value_scores.argsort(dim=1, descending=True, stable=True)[:, :target]
    return retained.sort(dim=1).values
