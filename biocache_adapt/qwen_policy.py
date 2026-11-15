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

    def initialize(self, engine):
        self.cache = clone_cache(engine.system_cache)

    def ingest(self, engine, features, positions, grid):
        if self.tokens_per_pair not in (None, features.shape[1]):
            raise ValueError('InfiniPot-V requires constant video spatial grid')
        self.tokens_per_pair = features.shape[1]
        self.cache = engine.forward(features, self.cache, positions).past_key_values
        prefix = engine.system_cache.get_seq_length()
        keep_pairs = (self.config.cache_tokens - prefix) // self.tokens_per_pair
        if keep_pairs < 1:
            raise ValueError('cache_tokens must fit the prompt and at least one temporal pair')
        self.cache, _ = process_kv_cache(self.cache, engine.model, prefix, 0,
                                         self.tokens_per_pair, keep_pairs,
                                         method='infinipot-v', tar_ratio=.5, query_ratio=.25)

    def query_cache(self, engine, embeddings):
        return clone_cache(self.cache)

    def state(self):
        return {'cache': self.cache, 'tokens_per_pair': self.tokens_per_pair}
