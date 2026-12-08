"""Exercise startup cache reuse and download failure without network or weights."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from embeddingserver.engine import cached_snapshot
from embeddingserver.prepare import prepare_model
from embeddingserver.settings import Settings, load_settings


def complete_snapshot(settings: Settings) -> Path:
    """Create the required cache files for one synthetic pinned model revision."""
    snapshot = (settings.cache / ('models--' + settings.model.model_id.replace('/', '--')) /
                'snapshots' / settings.model.revision)
    snapshot.mkdir(parents=True, exist_ok=True)
    for name in ('config.json', 'tokenizer.json', 'modules.json', 'model.safetensors'):
        (snapshot / name).write_text('{}')
    return snapshot


class PreparationTests(unittest.TestCase):
    def test_complete_cache_never_downloads(self) -> None:
        """A warm restart needs neither network access nor a token."""
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(model=load_settings().model, cache=Path(directory))
            complete_snapshot(settings)
            with patch('embeddingserver.prepare.subprocess.run') as download:
                prepare_model(settings)
            download.assert_not_called()

    def test_missing_cache_downloads_pinned_revision(self) -> None:
        """Only the child CLI goes online; authentication stays out of arguments."""
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(model=load_settings().model, cache=Path(directory))
            with patch.dict(os.environ, {'HF_TOKEN': 'test-token', 'HF_HUB_OFFLINE': '1'}), \
                 patch('embeddingserver.prepare.subprocess.run',
                       side_effect=lambda *args, **kwargs: complete_snapshot(settings)) as download:
                prepare_model(settings)
                self.assertEqual(os.environ['HF_HUB_OFFLINE'], '1')
            args = download.call_args.args[0]
            self.assertIn(settings.model.revision, args)
            self.assertNotIn('test-token', args)
            environment = download.call_args.kwargs['env']
            self.assertEqual(environment['HF_TOKEN'], 'test-token')
            self.assertEqual(environment['HF_HUB_OFFLINE'], '0')
            self.assertEqual(cached_snapshot(settings).name, settings.model.revision)

    def test_download_failure_aborts_without_exposing_diagnostics(self) -> None:
        """Authentication or network errors stop startup without logging secrets."""
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(model=load_settings().model, cache=Path(directory))
            error = subprocess.CalledProcessError(1, ['hf'], stderr='sensitive-token')
            with patch('embeddingserver.prepare.subprocess.run', side_effect=error):
                with self.assertRaisesRegex(RuntimeError, 'Model download failed') as caught:
                    prepare_model(settings)
            self.assertNotIn('sensitive-token', str(caught.exception))

    def test_incomplete_download_does_not_pass_validation(self) -> None:
        """A successful CLI exit cannot make a partial snapshot ready."""
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(model=load_settings().model, cache=Path(directory))
            snapshot = complete_snapshot(settings)
            (snapshot / 'model.safetensors').unlink()
            with patch('embeddingserver.prepare.subprocess.run') as download:
                with self.assertRaises(ValueError):
                    prepare_model(settings)
            download.assert_called_once()

    def test_sharded_model_requires_every_weight_file(self) -> None:
        """An index alone is insufficient evidence of a complete model download."""
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(model=load_settings().model, cache=Path(directory))
            snapshot = complete_snapshot(settings)
            (snapshot / 'model.safetensors').unlink()
            index = snapshot / 'model.safetensors.index.json'
            index.write_text(json.dumps({'weight_map': {'layer': 'part.safetensors'}}))
            with self.assertRaisesRegex(ValueError, 'incomplete safetensors index'):
                cached_snapshot(settings)
            (snapshot / 'part.safetensors').write_text('weights')
            self.assertEqual(cached_snapshot(settings), snapshot)
