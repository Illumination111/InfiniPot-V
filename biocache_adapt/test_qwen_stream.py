"""CPU integration tests using real, randomly initialized tiny Qwen2.5-VL.

Exercises the native vision encoder and decoder, GQA/MRoPE, compression,
retrieval/quantization, repeated query isolation, and streaming tail handling.
No 7B weights or benchmark data are required.
"""
import copy
import json
import os
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
from .coordinate_compression import (
    adaptive_van_scores, pool_visual_scores, recent_query_groups, select_visual_indices, tar_scores,
    van_cv, van_kernel_size,
)
from .protocol import StreamQuery
from .qwen_stream import QwenStreamAdapter, StreamConfig, limit_cpu, pairs, parse_answer, storage_report, retrieval_cache

MODEL = os.environ.get('QWEN_TEST_PROCESSOR', '/publicdata/model/Qwen2.5-VL-7B-Instruct')
PRIMARY = Path(__file__).with_name('streamingbench_primary.json')


def tensors(value):
    from transformers.cache_utils import DynamicCache
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, DynamicCache):
        yield from tensors(pairs(value))
    elif isinstance(value, dict):
        for child in value.values():
            yield from tensors(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from tensors(child)


class CoordinateCompressionTests(unittest.TestCase):
    def test_primary_config_and_legacy_defaults(self):
        primary = StreamConfig(**json.loads(PRIMARY.read_text()))
        self.assertEqual((primary.max_visual_tokens, primary.target_visual_tokens), (4096, 3072))
        self.assertEqual((primary.tar_ratio, primary.query_ratio, primary.coordinate_aware), (.5, .125, True))
        self.assertTrue(primary.adaptive_pooling)
        legacy = StreamConfig()
        self.assertEqual((legacy.tar_ratio, legacy.query_ratio, legacy.coordinate_aware), (.5, .25, False))
        self.assertEqual((legacy.cache_tokens, legacy.max_visual_tokens, legacy.target_visual_tokens),
                         (6000, None, None))
        self.assertFalse(legacy.adaptive_pooling)
        for invalid in ({'tar_ratio': -0.1}, {'query_ratio': 0}, {'query_ratio': 1.1},
                        {'coordinate_aware': 'yes'}, {'max_visual_tokens': 4096},
                        {'adaptive_pooling': True}, {'coordinate_aware': True, 'adaptive_pooling': 1},
                        {'max_visual_tokens': 64.5, 'target_visual_tokens': 48}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                StreamConfig(**invalid)

    def test_sparse_recent_cells_match_same_source_coordinate_per_head(self):
        # 2x3 frame grid, with different holes in different KV heads.
        ids = torch.tensor([[0, 1, 2, 4, 7, 10, 12, 14, 16],
                            [0, 1, 2, 3, 10, 11, 13, 16, 17]])
        keys = torch.tensor([[[1., 0.], [0., -1.], [1., 0.], [1., 0.], [0., 1.], [1., 0.],
                              [1., 0.], [0., 1.], [-1., 0.]],
                             [[1., 0.], [0., -1.], [1., 0.], [0., 1.], [1., 0.], [1., 0.],
                              [0., 1.], [1., 0.], [1., 0.]]])
        scores, comparable, recent = tar_scores(keys, ids, 6, 3, 2)
        torch.testing.assert_close(scores[0, :4], torch.tensor([-1., 1., 0., 0.]))
        self.assertEqual(comparable.tolist(), [[True] * 4 + [False] * 5,
                                               [False, True, False, False] + [False] * 5])
        self.assertTrue(torch.equal(recent, ids.ge(6)))
        # VaN prefers offsets 3 then 2 then 0, but each matched TaR selection
        # (and all five recent tokens) is protected before VaN fills the rest.
        values = torch.tensor([[1., 0., 2., 3., 0., 0., 0., 0., 0.]]).expand(2, -1)[..., None]
        selected = select_visual_indices(keys, values, ids, 6, 3, 8, 8, 2)
        self.assertEqual(ids.gather(1, selected).tolist(), [[1, 2, 4, 7, 10, 12, 14, 16],
                                                          [1, 2, 3, 10, 11, 13, 16, 17]])
        self.assertEqual(recent_query_groups(2, 1, 6, .5, .125), (3, 0))
        only_van = select_visual_indices(keys, values, ids, 6, 3, 2, 0, 0)
        self.assertEqual(only_van.tolist(), [[2, 3], [2, 3]])

    def test_dense_coordinate_scores_match_upstream_taR(self):
        from kvcache_utils import tar_scores_chunked
        generator = torch.Generator().manual_seed(7)
        heads, groups, area, dim = 2, 5, 6, 8
        keys = torch.randn(heads, groups * area, dim, generator=generator)
        ids = torch.arange(groups * area).repeat(heads, 1)
        actual, comparable, recent = tar_scores(keys, ids, area, groups, 2)
        dense = (keys / (keys.norm(dim=-1, keepdim=True) + 1e-9)).view(1, heads, groups, area, dim)
        expected = tar_scores_chunked(dense[:, :, -2:], dense[:, :, :-2])
        torch.testing.assert_close(actual[:, :3 * area], expected[0], atol=1e-7, rtol=1e-5)
        self.assertTrue(torch.equal(comparable, ~recent))

    def test_van_kernel_uses_layer_cv_across_heads_and_handles_zero(self):
        ids = torch.tensor([[0, 1], [0, 5]])
        for a, b, expected_kernel in ((0, 0, 7), (9, 11, 7), (1, 2, 5), (1, 4, 3), (0, 4, 1)):
            with self.subTest(norms=(a, b)):
                v = torch.tensor([[[a, 0], [a, 0]], [[b, 0], [b, 0]]], dtype=torch.bfloat16)
                pooled, cv, kernel = adaptive_van_scores(v, ids, (2, 3))
                self.assertAlmostEqual(cv, abs(a - b) / (a + b) if a + b else 0., places=6)
                self.assertEqual(kernel, expected_kernel)
                torch.testing.assert_close(pooled, v[..., 0].float())
        self.assertEqual([van_kernel_size(cv) for cv in (0., .25, .50, .75)], [7, 5, 3, 1])
        self.assertAlmostEqual(van_cv(torch.tensor([0., 1e-30])).item(), 1.)

    def test_masked_spatial_pooling_on_sparse_10_by_18_source_grid(self):
        # Distinct holes per head, plus gaps and more than 22 occupied groups.
        height, width = 10, 18
        area = height * width
        groups = [0, 1] + [1000 + 13 * i for i in range(23)]
        ids = torch.tensor([
            [t * area + cell for t in groups for cell in (0, 1, width - 1, width, area - 1)],
            [(t + (2 if t > 1 else 0)) * area + cell
             for t in groups for cell in (0, width, width + 1, 2 * width - 1, area - 1)],
        ])
        scores = torch.tensor([
            [score + 20 * t for t in range(len(groups)) for score in (0, 6, 90, 12, 100)],
            [score + 10 * t for t in range(len(groups)) for score in (20, 0, 13, 30, 0)],
        ], dtype=torch.bfloat16)

        def coords(token_id):
            t, cell = divmod(token_id, area)
            return t, cell // width, cell % width

        for kernel in (1, 3, 5, 7):
            with self.subTest(kernel=kernel):
                expected = []
                for head_ids, head_scores in zip(ids.tolist(), scores.tolist()):
                    source = [coords(i) for i in head_ids]
                    pooled = []
                    for t, y, x in source:
                        neighbors = [score for (nt, ny, nx), score in zip(source, head_scores)
                                     if t == nt and max(abs(y - ny), abs(x - nx)) <= kernel // 2]
                        pooled.append(sum(neighbors) / len(neighbors))
                    expected.append(pooled)
                with patch('torch.nn.functional.avg_pool2d', wraps=torch.nn.functional.avg_pool2d) as pool:
                    actual = pool_visual_scores(scores, ids, (height, width), kernel)
                torch.testing.assert_close(actual, torch.tensor(expected))
                if kernel > 1:
                    self.assertEqual(actual[0, 0].item(), 6.)  # zero counts; distant raster edge does not
                    self.assertGreater(len(pool.call_args_list), 2)
                    for call in pool.call_args_list:
                        self.assertLessEqual(call.args[0].shape[1], 22)

    def test_pooled_van_changes_fill_without_displacing_tar_or_recent(self):
        ids = torch.arange(24).view(1, -1)
        keys = torch.ones(1, 24, 1)
        values = torch.tensor([1, 1, 8, 1, 1, 1, 5, 5, 5, 1, 1, 1] + [4] * 12).view(1, 24, 1)
        scores, _, kernel = adaptive_van_scores(values, ids, (1, 12))
        self.assertEqual(kernel, 3)
        args = (keys, values, ids, 12, 2, 14, 13, 1)
        self.assertEqual(select_visual_indices(*args).tolist(), [[0, 2, *range(12, 24)]])
        for _ in range(2):
            selected = select_visual_indices(*args, value_scores=scores)
            self.assertEqual(selected.tolist(), [[0, 7, *range(12, 24)]])


class NativeQwenTests(unittest.TestCase):
    def setUp(self):
        limit_cpu()
        torch.manual_seed(11)
        cfg = Qwen2_5_VLConfig(
            text_config={'vocab_size': 152064, 'hidden_size': 56, 'intermediate_size': 64,
                         'num_hidden_layers': 2, 'num_attention_heads': 7, 'num_key_value_heads': 1,
                         'max_position_embeddings': 8192, 'use_sliding_window': False,
                         'rope_scaling': {'type': 'mrope', 'mrope_section': [2, 1, 1]}},
            vision_config={'depth': 2, 'hidden_size': 32, 'intermediate_size': 64, 'num_heads': 4,
                           'out_hidden_size': 56, 'tokens_per_second': 2, 'patch_size': 14, 'spatial_merge_size': 2,
                           'temporal_patch_size': 2, 'fullatt_block_indexes': [1], 'window_size': 112},
            image_token_id=151655, video_token_id=151656,
            vision_start_token_id=151652, vision_end_token_id=151653)
        model = Qwen2_5_VLForConditionalGeneration(cfg)
        model.config.text_config._attn_implementation = 'sdpa'
        model.config.vision_config._attn_implementation = 'sdpa'
        model.generation_config.eos_token_id = [151643, 151645]
        processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True, min_pixels=784, max_pixels=12544)
        config = StreamConfig(device='cpu', max_pixels=12544, max_new_tokens=3, recent_tokens=16,
                              retain_tokens=4, group_size=4, retrieval_tokens=8,
                              short_pairs=1, long_pairs=2, granularities=(4, 8, 16),
                              keep_ratios=(.7, .5, .3), granularity_topks=(2, 1, 1))
        self.adapter = QwenStreamAdapter(model, processor, config)
        self.adapter.open_stream('native-integration')
        self.adapter.config.cache_tokens = self.adapter.system_cache.get_seq_length() + 48

    def tearDown(self):
        self.adapter.dispose()

    def test_stream_compress_retrieve_and_query_isolation(self):
        a = self.adapter
        for i in range(16):
            a.push_frames([(float(i), Image.new('RGB', (112, 112), (i*13 % 255, 40, 190)))])
        state = [t.clone() for t in tensors(a.persistent_state())]
        text1 = a.answer('What appears in the video?', query_time=15.)
        tokens1 = list(a.last_answer['token_ids'])
        text2 = a.answer('What appears in the video?', query_time=15.)
        self.assertEqual(tokens1, a.last_answer['token_ids'])
        self.assertEqual(text1, text2)
        after = list(tensors(a.persistent_state()))
        self.assertEqual(len(state), len(after))
        for before, now in zip(state, after):
            self.assertTrue(torch.equal(before, now), 'query mutated persistent tensor')
        self.assertTrue(all(not p.requires_grad for p in a.model.parameters()))
        self.assertLessEqual(len(__import__('os').sched_getaffinity(0)), 2)
        self.assertGreater(a.report()['persistent']['total'], 0)
        self.assertLess(a.report()['static_extra']['total'], 100000)
        if 'InfiniPot' in a.policy.name or 'LiveVLM' in a.policy.name:
            self.assertLessEqual(a.policy.cache.get_seq_length(), a.config.cache_tokens)
        if 'LiveVLM' in a.policy.name:
            self.assertTrue(any(t['available_chunks'] > t['selected_chunks'] > 0
                                for t in a.policy.selection_trace))
        if 'DSCache' in a.policy.name:
            self.assertGreater(a.policy.evictions, 0)
            self.assertEqual(len(a.policy.short), 1)
        if 'MuKV' in a.policy.name:
            self.assertTrue(all(len(x['keys']) > 0 for x in a.policy.store.kv_stores.values()))
        if 'StreamingTOM' in a.policy.name:
            self.assertTrue(a.policy.oqm.quantized_storage['stream'][0])
            self.assertTrue(a.policy.selection_trace)
        with self.assertRaises(ValueError):
            a.answer('Question before known history', query_time=3.)
        with self.assertRaises(ValueError):
            a.push_frames([(15., Image.new('RGB', (112, 112)))])
        a.push_frames([(16., Image.new('RGB', (112, 112)))])
        self.assertEqual(len(a.pending), 1)
        pending = a.pending[0]
        a.answer('Describe the last frame.', query_time=16.)
        self.assertIs(a.pending[0], pending)
        self.assertEqual(a.frames_seen, 17)
        report = a.close_stream()
        self.assertEqual(report['frames_seen'], 17)
        a.open_stream('second-video')
        self.assertEqual(a.frames_seen, 0)
        self.assertEqual(len(a.pending), 0)
        a.close_stream()
        print(json.dumps({'method': a.policy.name, 'validation': 'native tiny Qwen vision + decoder',
                          'persistent_bytes': report['persistent'], 'status': 'passed'}))

    def test_native_retrieval_mask_is_causal(self):
        a = self.adapter
        selected = []
        masks = []
        def select(i, q):
            selected.append((i, q.clone()))
            k, v = pairs(a.system_cache)[i]
            return k[:, :, :2].clone(), v[:, :, :2].clone()
        cache = retrieval_cache(a.system_cache, select)
        def inspect_mask(module, args, kwargs):
            masks.append(kwargs['attention_mask'].clone())
        handle = a.text_model.layers[-1].self_attn.register_forward_pre_hook(inspect_mask, with_kwargs=True)
        try:
            ids = torch.tensor([[50, 51, 52]], device=a.device)
            pos = torch.arange(a.next_position, a.next_position+3).view(1, 1, -1).expand(3, 1, -1)
            output = a.forward(a.embedding(ids), cache, pos)
        finally:
            handle.remove()
        self.assertEqual(len(selected), 2)
        self.assertEqual(output.past_key_values.get_seq_length(), 5)
        self.assertEqual(masks[0].shape, (1, 1, 3, 5))
        self.assertEqual(float(masks[0][0, 0, 0, 2]), 0.)
        self.assertLess(float(masks[0][0, 0, 0, 3]), -1e10)
        self.assertLess(float(masks[0][0, 0, 1, 4]), -1e10)
        self.assertTrue(torch.isfinite(output.last_hidden_state).all())

    def test_dialogue_future_guard_and_total_budget(self):
        a = self.adapter
        a.inject_dialogue(2., 'user', 'Remember the red object.')
        with self.assertRaises(ValueError):
            a.answer('Which object?', query_time=1.)
        a.answer('Which object?', query_time=2.)
        self.assertIsNone(a.temporary_state()['active_query_kv'])
        self.assertEqual(len(a.dialogue_events), 1)
        a.reset()
        self.assertEqual(len(a.dialogue_events), 0)
        self.assertIsNotNone(a.system_cache)
        a.answer('New stream state?', query_time=0.)
        a.config.total_budget_bytes = 1
        with self.assertRaises(MemoryError):
            a.push_frames([(3., Image.new('RGB', (112, 112)))])
        self.assertIsNotNone(a.report()['budget_violation'])

    def test_video_positions_follow_real_pts(self):
        a = self.adapter
        image = Image.new('RGB', (112, 112))
        features, positions, grid = a._prepare_pair([(4., image), (5., image)])
        self.assertEqual(features.shape, (1, 16, 56))
        self.assertTrue((positions[0] == a.video_origin + 8).all())
        self.assertEqual(int(positions[1].min()), a.video_origin)
        self.assertEqual(int(positions[1].max()), a.video_origin + 3)
        self.assertEqual(grid.tolist(), [[1, 8, 8]])

    def test_distinct_visual_trigger_and_target(self):
        a=self.adapter
        a.config.max_visual_tokens=64
        a.config.target_visual_tokens=48
        for i in range(8):
            a.push_frames([(float(i),Image.new('RGB',(112,112),(i*20,50,100)))])
        self.assertEqual(a.policy.compression_events,1)
        self.assertEqual(a.policy.last_compression,{'before_visual_tokens':64,'after_visual_tokens':48})
        a.push_frames([(8.,Image.new('RGB',(112,112))),(9.,Image.new('RGB',(112,112)))])
        self.assertEqual(a.policy.compression_events,2)
        self.assertEqual(a.policy.cache.get_seq_length()-a.system_cache.get_seq_length(),48)

    def test_primary_repeated_compression_on_native_10_by_18_grid(self):
        a = self.adapter
        for name, value in json.loads(PRIMARY.read_text()).items():
            setattr(a.config, name, value)
        a.config.max_pixels = 153664
        image = Image.new('RGB', (504, 280), (30, 50, 180))
        _, positions, grid = a._prepare_pair([(0., image), (1., image)])
        self.assertEqual(grid.tolist(), [[1, 20, 36]])
        self.assertEqual((positions[1, 0] - a.video_origin).tolist(),
                         torch.arange(10).repeat_interleave(18).tolist())
        self.assertEqual((positions[2, 0] - a.video_origin).tolist(), torch.arange(18).repeat(10).tolist())
        prefix = a.system_cache.get_seq_length()
        compress = a.policy._compress
        compressed_at = []

        def verify_gather(*args):
            source_ids = a.policy.token_ids
            source_kv = pairs(a.policy.cache)
            compress(*args)
            compressed_at.append(a.policy.temporal_groups)
            for (_, value), stats in zip(source_kv, a.policy.last_van_pooling):
                std, mean = torch.std_mean(value[:, :, prefix:].float().norm(dim=-1), correction=0)
                self.assertAlmostEqual(stats['cv'], (std / mean).item(), places=6)
                self.assertIn(stats['kernel_size'], (1, 3, 5, 7))
            latest = a.policy.temporal_groups * 180
            for old_ids, ids, old_kv, kv in zip(source_ids, a.policy.token_ids, source_kv, pairs(a.policy.cache)):
                self.assertEqual(ids.shape[-1], 3060)
                self.assertTrue((ids.diff(dim=1) > 0).all())
                self.assertEqual(ids[0, -360:].tolist(), list(range(latest - 360, latest)))
                indices = torch.searchsorted(old_ids, ids) + prefix
                torch.testing.assert_close(old_ids.gather(1, indices - prefix), ids)
                for before, after in zip(old_kv, kv):
                    torch.testing.assert_close(after[:, :, :prefix], before[:, :, :prefix])
                    torch.testing.assert_close(after[:, :, prefix:], before.gather(
                        2, indices[None, :, :, None].expand(1, -1, -1, before.shape[-1])))

        with patch.object(a.policy, '_compress', side_effect=verify_gather):
            for group in range(27):
                a.push_frames([(float(2 * group), image), (float(2 * group + 1), image)])
                self.assertLess(a.policy.cache.get_seq_length() - prefix, 4096)
        self.assertEqual(compressed_at, [22, 27])
        report = a.report()['compression']
        self.assertEqual(report['spatial_grid_hw'], (10, 18))
        self.assertEqual(report['last'], {'before_visual_tokens': 3960, 'after_visual_tokens': 3060})
        self.assertEqual(report['last_tar_split'], {'tar_budget': 1530, 'recent_query_groups': 2})
        self.assertTrue(report['adaptive_pooling'])
        self.assertEqual(len(report['last_van_pooling']), len(a.policy.cache.layers))
        self.assertEqual(report['effective_trigger_visual_tokens'], 3960)
        self.assertEqual(report['effective_target_visual_tokens'], 3060)

        # Equal area alone does not make an orientation change safe.
        features, positions, grid = a._prepare_pair([(54., image), (55., image)])
        with self.assertRaisesRegex(ValueError, 'constant video spatial grid'):
            a.policy.ingest(a, features, positions, grid[:, [0, 2, 1]])
        self.assertEqual(a.policy.temporal_groups, 27)

        a.push_frames([(54., image)])
        history = [t.clone() for t in tensors(a.persistent_state())]
        answer = a.answer('What color is visible?', query_time=55.)
        self.assertEqual(answer, a.answer('What color is visible?', query_time=55.))
        self.assertEqual(a.policy.temporal_groups, 27)
        self.assertEqual(len(a.pending), 1)
        current = list(tensors(a.persistent_state()))
        self.assertEqual(len(history), len(current))
        for before, after in zip(history, current):
            self.assertTrue(torch.equal(before, after))

    def test_prompt_precedence_and_legacy_fallback_at_tokenizer(self):
        a = self.adapter
        tokenizer = Mock(wraps=a.processor.tokenizer)
        tokenizer.decode.return_value = 'B'
        explicit = 'Benchmark template\nA. A compass.\nB. A map.\n'

        def expect(query, prompt, **kwargs):
            a.answer(query, **kwargs)
            self.assertEqual(tokenizer.call_args.args[0], a._question_prompt(prompt))

        with patch.object(a.processor, 'tokenizer', tokenizer):
            expect({'question': 'Not the template', 'prompt': explicit, 'question_span': (0, 10),
                    'options': ['A. A compass.', 'B. A map.'], 'query_time': 0.}, explicit)
            self.assertEqual(a.last_answer['parsed']['indices'], [1])
            expect('Describe the video.', 'Describe the video.')
            expect(StreamQuery(0., 'Choose one.', ['A. A. A compass.', '(b) A map.']),
                   'Choose one.\nA. A compass.\nB. A map.\nReturn only the correct option letter.')
            expect('Choose all.', 'Choose all.\nA. A compass.\nB. A map.\n'
                   'Return all correct option letters, comma-separated.',
                   options=['A compass.', 'B) A map.'], multiple=True)
            with self.assertRaisesRegex(ValueError, 'prompt must be nonempty'):
                a.answer({'question': 'Choose one.', 'prompt': '   '})

    def test_chunked_tar_matches_original(self):
        from kvcache_utils import tar_scores_chunked
        for dtype in (torch.float32,torch.bfloat16):
            q=torch.randn(1,4,3,7,8).to(dtype)
            k=torch.randn(1,4,19,7,8).to(dtype)
            expected=-(q.unsqueeze(3)*k.unsqueeze(2)).sum(-1).mean(2).flatten(2)
            torch.testing.assert_close(tar_scores_chunked(q,k),expected,rtol=0,atol=0)

    def test_accounting_does_not_retain_tensor_references(self):
        import gc, weakref
        gc.collect()
        enabled=gc.isenabled();gc.disable()
        try:
            tensor=torch.zeros(100)
            ref=weakref.ref(tensor)
            storage_report({'tensor':tensor})
            del tensor
            self.assertIsNone(ref(), 'accounting retained a tensor until cyclic GC')
        finally:
            if enabled:gc.enable()

    def test_multiple_cache_objects_counted(self):
        from .qwen_stream import cache_from
        a=cache_from([(torch.zeros(1, 1, 2, 2), torch.zeros(1, 1, 2, 2))])
        b=cache_from([(torch.zeros(1, 1, 3, 2), torch.zeros(1, 1, 3, 2))])
        self.assertEqual(storage_report({'system':a,'history':b})['cpu'],80)

    def test_strict_parser_and_storage_aliases(self):
        self.assertTrue(parse_answer('A,C', ['a', 'b', 'c'], True)['valid'])
        self.assertFalse(parse_answer('A,C', ['a', 'b', 'c'])['valid'])
        self.assertFalse(parse_answer('A or B', ['a', 'b'])['valid'])
        x = torch.zeros(100)
        self.assertEqual(storage_report([x, x[:2]])['cpu'], 400)
        self.assertEqual(storage_report([x.clone(), x.clone()])['cpu'], 800)


if __name__ == '__main__':
    unittest.main()
