"""InfiniPot-V: TaR + value-norm cache compression for streaming Qwen."""
import torch

from kvcache_utils import process_kv_cache
from .coordinate_compression import adaptive_van_scores, recent_query_groups, select_visual_indices
from .qwen_stream import cache_from, clone_cache, pairs


class Policy:
    name = 'InfiniPot-V/Qwen2.5-VL'

    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self):
        self.cache = None
        self.tokens_per_pair = None
        self.spatial_grid = None
        self.temporal_groups = 0
        self.token_ids = None
        self.last_tar_split = None
        self.last_van_pooling = None
        self.compression_events = 0
        self.last_compression = None

    def initialize(self, engine):
        if self.config.coordinate_aware and engine.model.config.model_type != 'qwen2_5_vl':
            raise ValueError('coordinate_aware requires native Qwen2.5-VL')
        self.cache = clone_cache(engine.system_cache)

    def ingest(self, engine, features, positions, grid):
        area = features.shape[1]
        if self.tokens_per_pair not in (None, area):
            raise ValueError('InfiniPot-V requires constant video spatial grid')
        spatial_grid = None
        if self.config.coordinate_aware:
            merge = engine.model.config.vision_config.spatial_merge_size
            if grid is None or grid.shape != (1, 3):
                raise ValueError('coordinate_aware requires one Qwen video grid per ingest')
            time, height, width = grid[0].tolist()
            spatial_grid = (height // merge, width // merge)
            if time != 1 or height % merge or width % merge or spatial_grid[0] * spatial_grid[1] != area:
                raise ValueError('video prefill must represent one complete merged temporal group')
            if self.spatial_grid not in (None, spatial_grid):
                raise ValueError('InfiniPot-V requires constant video spatial grid (H, W)')

        prefix = engine.system_cache.get_seq_length()
        max_pairs, keep_pairs = self._thresholds(prefix, area)
        self.tokens_per_pair, self.spatial_grid = area, spatial_grid
        if max_pairs is not None:
            maximum = max_pairs * area
            before = self.cache.get_seq_length() - prefix
            # Never exceed the visual budget during prefill.
            if before + area > maximum:
                self._compress(engine, prefix, keep_pairs, before)

        self.cache = engine.forward(features, self.cache, positions).past_key_values
        if self.config.coordinate_aware:
            ids = torch.arange(self.temporal_groups * area, (self.temporal_groups + 1) * area,
                               device=features.device)
            previous = self.token_ids if self.token_ids is not None else [None] * len(self.cache.layers)
            self.token_ids = [
                ids.expand(k.shape[1], -1) if old is None else
                torch.cat((old, ids.expand(k.shape[1], -1)), dim=1)
                for (k, _), old in zip(pairs(self.cache), previous)
            ]
            self.temporal_groups += 1

        current = self.cache.get_seq_length() - prefix
        if (max_pairs is not None and current >= max_pairs * area) or (
                max_pairs is None and current > keep_pairs * area):
            self._compress(engine, prefix, keep_pairs, current)

    def _thresholds(self, prefix, area):
        if self.config.max_visual_tokens is not None:
            # Round both visual budgets down to complete Qwen temporal units.
            max_pairs = self.config.max_visual_tokens // area
            keep_pairs = self.config.target_visual_tokens // area
            if not 1 <= keep_pairs < max_pairs:
                raise ValueError(f'thresholds must fit distinct whole temporal units ({area} tokens/group); '
                                 f'rounded trigger={max_pairs}, target={keep_pairs} groups')
            return max_pairs, keep_pairs
        keep_pairs = (self.config.cache_tokens - prefix) // area
        if keep_pairs < 1:
            raise ValueError(f'cache_tokens must fit prefix and one temporal pair ({prefix + area} tokens)')
        return None, keep_pairs

    def _compress(self, engine, prefix, keep_pairs, before):
        tar_ratio, query_ratio = self.config.tar_ratio, self.config.query_ratio
        if self.config.coordinate_aware:
            area = self.tokens_per_pair
            tar_budget, query_groups = recent_query_groups(before // area, keep_pairs, area, tar_ratio, query_ratio)
            selected_layers, selected_ids = [], []
            pooling = [] if self.config.adaptive_pooling else None
            for (k, v), ids in zip(pairs(self.cache), self.token_ids):
                visual_values = v[0, :, prefix:]
                value_scores = None
                if pooling is not None:
                    value_scores, cv, kernel_size = adaptive_van_scores(visual_values, ids, self.spatial_grid)
                    pooling.append({'cv': cv, 'kernel_size': kernel_size})
                indices = select_visual_indices(k[0, :, prefix:], visual_values, ids,
                                                area, self.temporal_groups, keep_pairs * area,
                                                tar_budget, query_groups, value_scores=value_scores)
                selected_ids.append(ids.gather(1, indices))
                selected_layers.append(tuple(
                    torch.cat((x[:, :, :prefix], x[:, :, prefix:].gather(
                        2, indices[None, :, :, None].expand(1, -1, -1, x.shape[-1]))), dim=2)
                    for x in (k, v)))
            self.cache = cache_from(selected_layers, state_from=self.cache)
            self.token_ids = selected_ids
            self.last_tar_split = {'tar_budget': tar_budget, 'recent_query_groups': query_groups}
            self.last_van_pooling = pooling
        else:
            self.cache, _ = process_kv_cache(self.cache, engine.model, prefix, 0,
                                             self.tokens_per_pair, keep_pairs,
                                             method='infinipot-v', tar_ratio=tar_ratio, query_ratio=query_ratio)
        self.compression_events += 1
        self.last_compression = {'before_visual_tokens': before,
                                 'after_visual_tokens': self.cache.get_seq_length() - prefix}

    def query_cache(self, engine, embeddings):
        return clone_cache(self.cache)

    def compression_report(self, prefix):
        trigger = target = None
        if self.tokens_per_pair is not None:
            max_pairs, keep_pairs = self._thresholds(prefix, self.tokens_per_pair)
            trigger = (max_pairs if max_pairs is not None else keep_pairs + 1) * self.tokens_per_pair
            target = keep_pairs * self.tokens_per_pair
        return {'events': self.compression_events, 'last': self.last_compression,
                'last_tar_split': self.last_tar_split, 'adaptive_pooling': self.config.adaptive_pooling,
                'last_van_pooling': self.last_van_pooling,
                'tokens_per_group': self.tokens_per_pair, 'spatial_grid_hw': self.spatial_grid,
                'effective_trigger_visual_tokens': trigger, 'effective_target_visual_tokens': target}

    def state(self):
        state = {'cache': self.cache, 'tokens_per_pair': self.tokens_per_pair,
                 'compression_events': self.compression_events, 'last_compression': self.last_compression}
        if self.config.coordinate_aware:
            state.update(spatial_grid=self.spatial_grid, temporal_groups=self.temporal_groups,
                         token_ids=self.token_ids, last_tar_split=self.last_tar_split)
        if self.last_van_pooling is not None:
            state['last_van_pooling'] = self.last_van_pooling
        return state
