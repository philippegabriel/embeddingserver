"""Generate a Triton model repository from the same immutable model profile."""

import json
import logging
import os
from pathlib import Path
from typing import Literal

from embeddingserver.prepare import prepare_model
from embeddingserver.settings import ModelConfiguration, load_settings


def model_configuration(model: ModelConfiguration, max_batch_size: int,
                        queue_delay_us: int, queue_size: int,
                        device: Literal['cpu', 'cuda'] = 'cpu', instance_count: int = 1) -> str:
    """Describe string inputs, FP32 vectors, device instances and bounded batching."""
    if max_batch_size < 1 or queue_delay_us < 0 or queue_size < 1 or instance_count < 1:
        raise ValueError('Batch size, queue size and instance count must be positive; delay must be nonnegative')
    instance = 'KIND_GPU gpus: [0]' if device == 'cuda' else 'KIND_CPU'
    identity = json.dumps(model.model_dump_json())
    return f'''name: "embedding"
backend: "python"
max_batch_size: {max_batch_size}
input [ {{ name: "TEXT" data_type: TYPE_STRING dims: [ 1 ] }} ]
output [ {{ name: "EMBEDDINGS" data_type: TYPE_FP32 dims: [ {model.dimensions} ] }} ]
instance_group [ {{ name: "embedding" count: {instance_count} kind: {instance} }} ]
parameters {{ key: "embedding_configuration" value {{ string_value: {identity} }} }}
dynamic_batching {{
  max_queue_delay_microseconds: {queue_delay_us}
  default_queue_policy {{ max_queue_size: {queue_size} }}
}}
'''


def write_repository(directory: Path, model: ModelConfiguration, max_batch_size: int,
                     queue_delay_us: int, queue_size: int,
                     device: Literal['cpu', 'cuda'] = 'cpu', instance_count: int = 1) -> None:
    """Write startup-only model files; no inputs or outputs are stored on disk."""
    configuration = model_configuration(model, max_batch_size, queue_delay_us, queue_size, device, instance_count)
    version = directory / 'embedding' / '1'
    version.mkdir(parents=True, exist_ok=True)
    (version.parent / 'config.pbtxt').write_text(configuration, encoding='utf-8')
    (version / 'model.py').write_text(
        'from embeddingserver_triton.backend import TritonPythonModel\n', encoding='utf-8')


def main() -> None:
    """Create an ephemeral repository and replace this process with Triton."""
    directory = Path('/tmp/embeddingserver-models')
    settings = load_settings()
    logging.basicConfig(level=logging.INFO)
    prepare_model(settings)
    write_repository(directory, settings.model,
        int(os.environ.get('TRITON_MAX_BATCH_SIZE', '8')),
        int(os.environ.get('TRITON_QUEUE_DELAY_US', '2000')),
        int(os.environ.get('TRITON_QUEUE_SIZE', '64')), settings.device)
    arguments = ['tritonserver', f'--model-repository={directory}',
        '--disable-auto-complete-config', '--strict-readiness=true']
    gpu_metrics = os.environ.get('TRITON_ALLOW_GPU_METRICS')
    if gpu_metrics is not None:
        arguments.append(f'--allow-gpu-metrics={gpu_metrics}')
    minimum = os.environ.get('TRITON_MIN_COMPUTE_CAPABILITY')
    if minimum is not None:
        arguments.append(f'--min-supported-compute-capability={float(minimum)}')
    os.execvp('tritonserver', arguments)


if __name__ == '__main__':
    main()
