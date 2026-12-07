"""Generate a Triton model repository from the same immutable model profile."""

import json
import os
from pathlib import Path

from embeddingserver.settings import ModelConfiguration, load_settings


def model_configuration(model: ModelConfiguration, max_batch_size: int,
                        queue_delay_us: int, queue_size: int) -> str:
    """Describe string inputs, FP32 vectors, one CPU instance and bounded batching."""
    if max_batch_size < 1 or queue_delay_us < 0 or queue_size < 1:
        raise ValueError('Batch size and queue size must be positive; delay must be nonnegative')
    identity = json.dumps(model.model_dump_json())
    return f'''name: "embedding"
backend: "python"
max_batch_size: {max_batch_size}
input [ {{ name: "TEXT" data_type: TYPE_STRING dims: [ 1 ] }} ]
output [ {{ name: "EMBEDDINGS" data_type: TYPE_FP32 dims: [ {model.dimensions} ] }} ]
instance_group [ {{ count: 1 kind: KIND_CPU }} ]
parameters {{ key: "embedding_configuration" value {{ string_value: {identity} }} }}
dynamic_batching {{
  max_queue_delay_microseconds: {queue_delay_us}
  default_queue_policy {{ max_queue_size: {queue_size} }}
}}
'''


def write_repository(directory: Path, model: ModelConfiguration, max_batch_size: int,
                     queue_delay_us: int, queue_size: int) -> None:
    """Write startup-only model files; no inputs or outputs are stored on disk."""
    configuration = model_configuration(model, max_batch_size, queue_delay_us, queue_size)
    version = directory / 'embedding' / '1'
    version.mkdir(parents=True, exist_ok=True)
    (version.parent / 'config.pbtxt').write_text(configuration, encoding='utf-8')
    (version / 'model.py').write_text(
        'from embeddingserver_triton.backend import TritonPythonModel\n', encoding='utf-8')


def main() -> None:
    """Create an ephemeral repository and replace this process with Triton."""
    directory = Path('/tmp/embeddingserver-models')
    write_repository(directory, load_settings().model,
        int(os.environ.get('TRITON_MAX_BATCH_SIZE', '8')),
        int(os.environ.get('TRITON_QUEUE_DELAY_US', '2000')),
        int(os.environ.get('TRITON_QUEUE_SIZE', '64')))
    os.execvp('tritonserver', ['tritonserver', f'--model-repository={directory}',
        '--disable-auto-complete-config', '--strict-readiness=true'])


if __name__ == '__main__':
    main()
