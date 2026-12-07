"""Verify model configuration and offline encoder behaviour without loading weights."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from pydantic import ValidationError

from embeddingserver.engine import InputTooLong, SentenceEncoder, cached_snapshot
from embeddingserver.settings import ModelConfiguration, Settings, load_settings


class EngineTests(unittest.TestCase):
    def test_configuration_validation_and_environment(self) -> None:
        """Keep vector identity independent from runtime batching and thread count."""
        default = load_settings()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.json'
            path.write_text(json.dumps({**default.model.model_dump(), 'max_tokens': 512}))
            with patch.dict(os.environ, {'EMBEDDING_CONFIG': str(path), 'EMBEDDING_BATCH_SIZE': '3', 'EMBEDDING_THREADS': '2'}):
                configured = load_settings()
            self.assertEqual(configured.model.max_tokens, 512)
            self.assertEqual(configured.batch_size, 3)
            self.assertEqual(configured.threads, 2)
            self.assertNotIn('batch_size', configured.model.model_dump())
        for fields in ({'revision': 'main'}, {'precision': 'bfloat16'}, {'normalized': False}, {'dimensions': True}, {'threads': 4}):
            with self.subTest(fields=fields), self.assertRaises(ValidationError):
                ModelConfiguration.model_validate({**default.model.model_dump(), **fields})

    def test_missing_cache_fails_without_downloading(self) -> None:
        """Missing local files fail before importing any inference dependencies."""
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(model=load_settings().model, cache=Path(directory))
            with self.assertRaisesRegex(ValueError, 'hf download'):
                cached_snapshot(settings)

    def test_exact_format_token_limit_and_encoding_options(self) -> None:
        """Do not add prompts or truncate input; honour dimensions and FP32 CPU."""
        settings = load_settings()
        torch = MagicMock()
        sentence = MagicMock()
        model = sentence.SentenceTransformer.return_value
        model.tokenizer.return_value = {'input_ids': [[1, 2], [3]]}
        model.encode.return_value.tolist.return_value = [[1.0] + [0.0] * 255] * 2
        with patch('embeddingserver.engine.cached_snapshot', return_value=Path('/unused')), \
             patch('embeddingserver.engine.importlib.import_module', side_effect=[torch, sentence]):
            encoder = SentenceEncoder(settings)
            result = encoder.encode(['title: none | text: hello', 'task: search result | query: hello'])
        self.assertEqual(result['prompt_tokens'], 3)
        self.assertEqual(model.encode.call_args.args[0], ['title: none | text: hello', 'task: search result | query: hello'])
        self.assertEqual(model.encode.call_args.kwargs['prompt'], '')
        self.assertEqual(model.encode.call_args.kwargs['truncate_dim'], 256)
        self.assertTrue(model.encode.call_args.kwargs['normalize_embeddings'])
        self.assertEqual(sentence.SentenceTransformer.call_args.kwargs['device'], 'cpu')
        model.tokenizer.return_value = {'input_ids': [[1] * (settings.model.max_tokens + 1)]}
        model.encode.reset_mock()
        with self.assertRaises(InputTooLong):
            encoder.encode(['too long'])
        model.encode.assert_not_called()

    def test_cuda_requires_a_gpu_and_preserves_fp32(self) -> None:
        """CUDA never silently falls back to CPU or changes model precision."""
        settings = load_settings().model_copy(update={'device': 'cuda'})
        torch = MagicMock()
        sentence = MagicMock()
        with patch('embeddingserver.engine.cached_snapshot', return_value=Path('/unused')), \
             patch('embeddingserver.engine.importlib.import_module', side_effect=[torch, sentence]):
            SentenceEncoder(settings)
        options = sentence.SentenceTransformer.call_args.kwargs
        self.assertEqual(options['device'], 'cuda:0')
        self.assertEqual(options['model_kwargs']['dtype'], torch.float32)
        self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
        self.assertFalse(torch.backends.cudnn.allow_tf32)
        torch.cuda.is_available.return_value = False
        sentence.reset_mock()
        with patch('embeddingserver.engine.cached_snapshot', return_value=Path('/unused')), \
             patch('embeddingserver.engine.importlib.import_module', side_effect=[torch, sentence]):
            with self.assertRaisesRegex(RuntimeError, 'no usable GPU'):
                SentenceEncoder(settings)
        sentence.SentenceTransformer.assert_not_called()


if __name__ == '__main__':
    unittest.main()
