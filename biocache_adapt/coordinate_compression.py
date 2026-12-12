"""Sparse, coordinate-aware TaR and Value-norm (VaN) selection."""

import torch
import torch.nn.functional as F


# Algorithm 2 specifies the bins and ordering, but not their numeric thresholds.
VAN_CV_THRESHOLDS = (0.25, 0.50, 0.75)
_POOL_GROUPS_PER_TILE = 22


def van_cv(value_scores):
    """Population CV over the resident visual Value norms of all heads in a layer."""
    scores = value_scores.float()
    peak = scores.amax()
    # CV is scale invariant. Rescale before std to handle tiny values, with
    # CV=0 for an all-zero layer.
    scores = scores / torch.where(peak > 0, peak, 1.0)
    std, mean = torch.std_mean(scores, correction=0)
    return std / mean.clamp_min(torch.finfo(scores.dtype).tiny)


def van_kernel_size(cv):
    """Lower CV means stronger locality and a larger spatial kernel."""
    return 7 - 2 * sum(cv >= threshold for threshold in VAN_CV_THRESHOLDS)


def pool_visual_scores(value_scores, token_ids, spatial_grid, kernel_size):
    """Masked 2D average within each original temporal group and KV head.

    The IDs are sorted and unique per head. Look up only occupied source
    groups in bounded tiles, even if a long stream left widely spaced IDs.
    Only scores are pooled; the corresponding K, V, and IDs are unchanged.
    """
    value_scores = value_scores.float()
    if kernel_size == 1:
        return value_scores

    height, width = spatial_grid
    area = height * width
    groups = torch.unique(token_ids // area, sorted=True)
    cells = torch.arange(area, device=token_ids.device)
    result = torch.empty_like(value_scores)
    heads = token_ids.shape[0]
    for tile in groups.split(_POOL_GROUPS_PER_TILE):
        sought = (tile[:, None] * area + cells).flatten()
        offsets = torch.searchsorted(token_ids, sought.expand(heads, -1).contiguous())
        offsets.clamp_max_(token_ids.shape[1] - 1)
        valid = token_ids.gather(1, offsets) == sought
        scores = value_scores.gather(1, offsets).masked_fill(~valid, 0)
        # Pool sums and population separately so holes and edge padding do
        # not enter the denominator (a resident norm of zero still counts).
        def spatial_sum(x):
            return F.avg_pool2d(x.reshape(heads, tile.numel(), height, width),
                                kernel_size, stride=1, padding=kernel_size // 2,
                                divisor_override=1).flatten(1)

        pooled = spatial_sum(scores) / spatial_sum(valid.float()).clamp_min_(1)
        head, cell = valid.nonzero(as_tuple=True)
        result[head, offsets[head, cell]] = pooled[head, cell]
    return result


def adaptive_van_scores(values, token_ids, spatial_grid):
    """Score one layer and return the applied CV and kernel size for reporting."""
    scores = values.float().norm(dim=-1)
    cv = van_cv(scores).item()
    kernel_size = van_kernel_size(cv)
    return pool_visual_scores(scores, token_ids, spatial_grid, kernel_size), cv, kernel_size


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


def select_visual_indices(keys, values, token_ids, area, next_group, target, tar_budget, query_groups,
                          *, value_scores=None):
    """Reserve actual recent tokens, then TaR novelty, then fill with VaN.

    If recent cells are absent, they are not imputed. An unused novelty
    quota goes to VaN. Stable ties favor earlier source tokens.
    """
    if value_scores is None:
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
