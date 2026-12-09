"""Check that the image cannot combine incompatible independent compiler outputs."""

import json
from pathlib import Path
import tempfile
import unittest

from embeddingserver.settings import load_settings
from embeddingserver_triton.assemble_inf2 import CompilerResult, assemble


class AssemblyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        for length in (384, 1024):
            directory = self.root / str(length)
            (directory / 'tokenizer').mkdir(parents=True)
            (directory / 'model.pt').write_bytes(b'model')
            for filename in ('tokenizer.json', 'tokenizer_config.json'):
                (directory / 'tokenizer' / filename).write_text('{}')
            metadata: CompilerResult = {'revision': load_settings().model.revision,
                'batch_size': 4, 'sequence_length': length, 'dimensions': 256,
                'dtype': 'float32', 'artifact_bytes': 5,
                'compiler_args': ['--auto-cast', 'none', '--target', 'inf2',
                    '--model-type', 'transformer', '--optlevel', '2'],
                'status': 'torchscript_saved_not_hardware_validated'}
            (directory / 'compilation-result.json').write_text(json.dumps(metadata))

    def test_matching_outputs_produce_both_models_and_truthful_profile(self) -> None:
        """Only validated complete artifacts produce the image payload."""
        destination = self.root / 'assembled'
        assemble(self.root, destination)
        self.assertEqual((destination / 'model-384.pt').read_bytes(), b'model')
        self.assertEqual((destination / 'model-1024.pt').read_bytes(), b'model')
        profile = json.loads((destination / 'profile.json').read_text())
        self.assertEqual(profile['max_tokens'], 1024)

    def test_wrong_shape_and_truncated_model_are_rejected(self) -> None:
        """Refuse shape mismatches and incomplete uploads before copying models."""
        path = self.root / '1024/compilation-result.json'
        original = path.read_text()
        metadata = json.loads(original)
        metadata['sequence_length'] = 384
        path.write_text(json.dumps(metadata))
        with self.assertRaises(ValueError):
            assemble(self.root, self.root / 'wrong-shape')
        path.write_text(original)
        (self.root / '1024/model.pt').write_bytes(b'partial')
        with self.assertRaises(ValueError):
            assemble(self.root, self.root / 'partial')

    def test_different_tokenizers_are_rejected(self) -> None:
        """Equal model names alone do not establish tokenizer compatibility."""
        (self.root / '1024/tokenizer/tokenizer.json').write_text('{"different": true}')
        with self.assertRaisesRegex(ValueError, 'different tokenizers'):
            assemble(self.root, self.root / 'different-tokenizer')
