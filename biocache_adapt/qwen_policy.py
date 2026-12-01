"""InfiniPot-V: official TAR + value-norm cache compression, native Qwen."""
from .qwen_stream import clone_cache
from kvcache_utils import process_kv_cache


class Policy:
    name = 'InfiniPot-V/Qwen2.5-VL'

    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self):
        self.cache = None
        self.tokens_per_pair = None
        self.compression_events = 0
        self.last_compression = None

    def initialize(self, engine):
        self.cache = clone_cache(engine.system_cache)

    def ingest(self, engine, features, positions, grid):
        if self.tokens_per_pair not in (None, features.shape[1]):
            raise ValueError('InfiniPot-V requires constant video spatial grid')
        self.tokens_per_pair = features.shape[1]
        prefix = engine.system_cache.get_seq_length()
        if self.config.max_visual_tokens is not None:
            # Round both visual budgets down to complete Qwen temporal units.
            max_pairs = self.config.max_visual_tokens // self.tokens_per_pair
            keep_pairs = self.config.target_visual_tokens // self.tokens_per_pair
            if not 1 <= keep_pairs < max_pairs:
                raise ValueError('thresholds must fit distinct whole temporal units')
            maximum = max_pairs * self.tokens_per_pair
            target = keep_pairs * self.tokens_per_pair
            before = self.cache.get_seq_length() - prefix
            # Never exceed the visual budget during prefill.
            if before + features.shape[1] > maximum:
                self._compress(engine, prefix, keep_pairs, before)
            self.cache = engine.forward(features, self.cache, positions).past_key_values
            current = self.cache.get_seq_length() - prefix
            if current >= maximum:
                self._compress(engine, prefix, keep_pairs, current)
        else:
            self.cache = engine.forward(features, self.cache, positions).past_key_values
            keep_pairs = (self.config.cache_tokens - prefix) // self.tokens_per_pair
            if keep_pairs < 1:
                raise ValueError('cache_tokens must fit prefix and one temporal pair')
            current = self.cache.get_seq_length() - prefix
            if current > keep_pairs * self.tokens_per_pair:
                self._compress(engine, prefix, keep_pairs, current)

    def _compress(self, engine, prefix, keep_pairs, before):
        self.cache, _ = process_kv_cache(self.cache, engine.model, prefix, 0,
                                         self.tokens_per_pair, keep_pairs,
                                         method='infinipot-v', tar_ratio=.5, query_ratio=.25)
        self.compression_events += 1
        self.last_compression = {'before_visual_tokens': before,
                                 'after_visual_tokens': self.cache.get_seq_length() - prefix}

    def query_cache(self, engine, embeddings):
        return clone_cache(self.cache)

    def state(self):
        return {'cache': self.cache, 'tokens_per_pair': self.tokens_per_pair,
                'compression_events': self.compression_events, 'last_compression': self.last_compression}
