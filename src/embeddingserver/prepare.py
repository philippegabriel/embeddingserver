"""Prepare the pinned Hugging Face model before either server starts."""

import logging
import os
import subprocess
import sys

from embeddingserver.engine import cached_snapshot
from embeddingserver.settings import Settings


def prepare_model(settings: Settings) -> None:
    """Reuse a complete local snapshot or download it with the Hugging Face CLI.

    The caller must provide a writable cache for downloads. HF_TOKEN, when set,
    is inherited through the environment rather than passed as a CLI argument.
    Download failures abort startup before either server can report readiness.
    """
    logger = logging.getLogger(__name__)
    try:
        cached_snapshot(settings)
    except ValueError:
        logger.info('Downloading model %s at revision %s into %s',
                    settings.model.model_id, settings.model.revision, settings.cache)
    else:
        logger.info('Reusing cached model %s at revision %s',
                    settings.model.model_id, settings.model.revision)
        return
    environment = dict(os.environ, HF_HUB_OFFLINE='0', TRANSFORMERS_OFFLINE='0')
    try:
        subprocess.run([
            sys.executable, '-c', 'from huggingface_hub.cli.hf import main; main()',
            'download', settings.model.model_id, '--revision', settings.model.revision,
            '--cache-dir', str(settings.cache), '--quiet',
        ], env=environment, check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError):
        # Do not echo CLI diagnostics, which may contain authentication details.
        raise RuntimeError('Model download failed. Check network access, cache write '
                           'permissions, HF_TOKEN and access to the pinned model revision.') from None
    cached_snapshot(settings)
    logger.info('Model download complete')
