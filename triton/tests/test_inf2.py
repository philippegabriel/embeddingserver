"""Check bucket input padding and artifact validation without Neuron hardware."""

from contextlib import nullcontext
from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from typing import Any
import unittest
from unittest.mock import patch

import numpy as np

from embeddingserver.engine import InputTooLong
from embeddingserver.settings import load_settings
from embeddingserver_triton.launch import write_repository
from embeddingserver_triton.inf2 import CORE_COUNT, CompilationMetadata, Inf2Encoder, TritonPythonModel


@dataclass
class Encoding:
    ids: list[int]
    attention_mask: list[int]


class FakeTokenizer:
    def no_padding(self) -> None:
        """Leave padding to the adapter under test."""

    def no_truncation(self) -> None:
        """Never shorten the test inputs."""

    def token_to_id(self, token: str) -> int:
        return 0

    def encode_batch(self, texts: list[str]) -> list[Encoding]:
        return [Encoding([1] + [2] * len(text), [1] * (len(text) + 1)) for text in texts]


class FakeOutput:
    def __init__(self, values: Any) -> None:
        self.values = values

    def detach(self) -> 'FakeOutput':
        return self

    def cpu(self) -> 'FakeOutput':
        return self

    def numpy(self) -> Any:
        return self.values


class FakeModel:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, Any]] = []

    def eval(self) -> None:
        """The fake model has no training state."""

    def __call__(self, ids: Any, masks: Any) -> FakeOutput:
        self.calls.append((ids, masks))
        return FakeOutput(np.eye(4, 256, dtype=np.float32))


class Inf2Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.profile = load_settings().model.model_copy(update={'max_tokens': 1024})
        self.metadata: CompilationMetadata = {'revision': self.profile.revision, 'batch_size': 4,
            'sequence_lengths': [384, 1024], 'bucketing': 'independent', 'dimensions': 256, 'dtype': 'float32',
            'status': 'torchscript_saved_not_hardware_validated'}
        (self.root / 'compilation-result.json').write_text(json.dumps(self.metadata))
        (self.root / 'tokenizer').mkdir()
        (self.root / 'tokenizer/tokenizer_config.json').write_text(
            json.dumps({'padding_side': 'right', 'pad_token': '<pad>'}))
        self.models = {length: FakeModel() for length in (384, 1024)}
        self.model = self.models[384]
        torch = SimpleNamespace(jit=SimpleNamespace(load=lambda path: self.models[int(Path(path).stem.split('-')[1])]),
            set_num_threads=lambda count: None, int64=np.int64,
            tensor=lambda values, dtype: np.asarray(values, dtype=dtype),
            inference_mode=nullcontext)
        self.placements: list[tuple[FakeModel, int]] = []
        neuronx = SimpleNamespace(move_trace_to_device=lambda model, core:
            self.placements.append((model, core)))
        modules = {'torch': torch, 'torch_neuronx': neuronx, 'setuptools': SimpleNamespace(),
            'tokenizers': SimpleNamespace(Tokenizer=SimpleNamespace(
                from_file=lambda path: FakeTokenizer()))}
        self.patcher = patch('embeddingserver_triton.inf2.importlib.import_module',
                             side_effect=lambda name: modules[name])
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def test_repository_starts_two_distinct_cpu_workers(self) -> None:
        """Two named workers reuse the same fixed batch shape and model profile."""
        write_repository(self.root, self.profile, 4, 2000, 64, instance_count=CORE_COUNT)
        configuration = (self.root / 'embedding/config.pbtxt').read_text()
        self.assertIn('name: "embedding" count: 2 kind: KIND_CPU', configuration)
        self.assertIn('max_batch_size: 4', configuration)
        with self.assertRaises(ValueError):
            write_repository(self.root, self.profile, 4, 2000, 64, instance_count=0)

    def test_each_worker_selects_its_core_before_loading(self) -> None:
        """Workers reserve disjoint cores before importing the Neuron model runtime."""
        self.patcher.stop()
        (self.root / 'profile.json').write_text(self.profile.model_dump_json())
        configuration = {'max_batch_size': 4, 'parameters': {
            'embedding_configuration': {'string_value': self.profile.model_dump_json()}}}
        assignments: list[str] = []

        def load_encoder(directory: Path, profile: object) -> FakeModel:
            assignments.append(os.environ['NEURON_RT_VISIBLE_CORES'])
            return self.model

        with patch('embeddingserver_triton.inf2.Path', return_value=self.root), \
             patch('embeddingserver_triton.inf2.Inf2Encoder', side_effect=load_encoder), \
             patch('embeddingserver_triton.inf2.importlib.import_module'), \
             patch.dict(os.environ, {'NEURON_RT_VISIBLE_CORES': '0-1'}):
            for core in range(CORE_COUNT):
                TritonPythonModel().initialize({'model_config': json.dumps(configuration),
                    'model_instance_kind': 'CPU', 'model_instance_name': f'embedding_{core}'})
            self.assertEqual(assignments, ['0', '1'])
            for name in ('', 'embedding_2', 'other_0'):
                with self.assertRaisesRegex(ValueError, 'Unexpected Inf2 model instance'):
                    TritonPythonModel().initialize({'model_config': json.dumps(configuration),
                        'model_instance_kind': 'CPU', 'model_instance_name': name})
            self.assertEqual(assignments, ['0', '1'])

    def test_partial_batches_pad_and_keep_only_real_outputs(self) -> None:
        """Every 1–4 input batch uses the fixed shape and preserves real row ordering."""
        encoder = Inf2Encoder(self.root, self.profile)
        self.assertEqual(self.placements, [(self.models[384], 0), (self.models[1024], 0)])
        for size in (1, 2, 3, 4):
            with self.subTest(size=size):
                texts = ['x' * index for index in range(1, size + 1)]
                result = encoder.encode(texts)
                ids, masks = self.model.calls[-1]
                self.assertEqual(ids.shape, (4, 384))
                self.assertEqual(masks.shape, (4, 384))
                self.assertEqual(ids.dtype, np.int64)
                self.assertEqual(result['prompt_tokens'], sum(len(text) + 1 for text in texts))
                self.assertEqual(np.asarray(result['vectors']).shape, (size, 256))
                self.assertEqual(np.argmax(result['vectors'], axis=1).tolist(), list(range(size)))
                for index, text in enumerate(texts):
                    count = len(text) + 1
                    self.assertTrue(np.all(ids[index, count:] == 0))
                    self.assertTrue(np.all(masks[index, :count] == 1))
                    self.assertTrue(np.all(masks[index, count:] == 0))
                for index in range(size, 4):
                    np.testing.assert_array_equal(ids[index], ids[size - 1])
                    np.testing.assert_array_equal(masks[index], masks[size - 1])

    def test_bucket_boundaries_and_mixed_lengths_preserve_real_width(self) -> None:
        """Choose the smallest fitting model, including mixed and partial batches."""
        encoder = Inf2Encoder(self.root, self.profile)
        for length in (384, 385, 1024):
            for size in (1, 2, 3, 4):
                texts = ['x'] * (size - 1) + ['x' * (length - 1)]
                width = 384 if length <= 384 else 1024
                selected = self.models[width]
                other = self.models[1024 if width == 384 else 384]
                other_calls = len(other.calls)
                result = encoder.encode(texts)
                ids, masks = selected.calls[-1]
                self.assertEqual(len(other.calls), other_calls)
                self.assertEqual(ids.shape, (4, width))
                self.assertEqual(masks.shape, (4, width))
                self.assertEqual(len(result['vectors']), size)
                self.assertEqual(result['prompt_tokens'], 2 * (size - 1) + length)
                for row in range(size - 1):
                    self.assertTrue(np.all(masks[row, 2:] == 0))
                self.assertTrue(np.all(masks[size - 1, :length] == 1))
                self.assertTrue(np.all(masks[size - 1, length:] == 0))

    def test_overlength_and_invalid_batch_sizes_never_execute(self) -> None:
        """Reject input outside the compiled contract instead of truncating it."""
        encoder = Inf2Encoder(self.root, self.profile)
        for texts in ([], ['x'] * 5):
            with self.assertRaises(ValueError):
                encoder.encode(texts)
        with self.assertRaises(InputTooLong):
            encoder.encode(['x' * 1024])
        self.assertTrue(all(not model.calls for model in self.models.values()))
        self.assertEqual(encoder.validate_inputs(['x' * 1023]), [1024])

    def test_incompatible_artifact_is_rejected_before_loading(self) -> None:
        """Model identity and compiled tensor shapes must match the bundled profile."""
        for field, value in (('revision', '0' * 40), ('batch_size', 8),
                             ('sequence_lengths', [384]), ('bucketing', 'custom'), ('dimensions', 768), ('dtype', 'bfloat16')):
            with self.subTest(field=field):
                metadata = dict(self.metadata)
                metadata[field] = value
                (self.root / 'compilation-result.json').write_text(json.dumps(metadata))
                with self.assertRaisesRegex(ValueError, 'differs'):
                    Inf2Encoder(self.root, self.profile)


if __name__ == '__main__':
    unittest.main()
