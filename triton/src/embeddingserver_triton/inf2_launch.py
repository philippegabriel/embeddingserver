"""Create the Triton repository for the bundled experimental Inf2 artifact."""

import os
from pathlib import Path

from embeddingserver.settings import ModelConfiguration
from embeddingserver_triton.inf2 import BATCH_SIZE, CORE_COUNT
from embeddingserver_triton.launch import write_repository


def main() -> None:
    """Advertise the largest compiled bucket limit and start Triton with strict readiness."""
    profile = ModelConfiguration.model_validate_json(Path('/opt/embeddingserver/profile.json').read_text(
        encoding='utf-8'))
    directory = Path('/tmp/embeddingserver-models')
    write_repository(directory, profile, BATCH_SIZE, 2000, 64, instance_count=CORE_COUNT)
    (directory / 'embedding/1/model.py').write_text(
        'from embeddingserver_triton.inf2 import TritonPythonModel\n', encoding='utf-8')
    os.execvp('tritonserver', ['tritonserver', f'--model-repository={directory}',
        '--disable-auto-complete-config', '--strict-readiness=true',
        '--exit-on-error=true', '--allow-gpu-metrics=false'])


if __name__ == '__main__':
    main()
