"""Load immutable model identity and independent runtime settings."""

from importlib.resources import files
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ModelConfiguration(BaseModel):
    """Vector compatibility settings advertised by the readiness endpoint."""

    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)
    model_id: str = Field(pattern=r'^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$')
    revision: str = Field(pattern=r'^[0-9a-f]{40}$')
    precision: Literal['float32'] = 'float32'
    dimensions: int = Field(default=256, gt=0, le=768)
    normalized: Literal[True] = True
    max_tokens: int = Field(default=8192, gt=0)


class Settings(BaseModel):
    """Keep scheduling and memory choices separate from vector identity."""

    model_config = ConfigDict(frozen=True, extra='forbid')
    model: ModelConfiguration
    cache: Path
    device: Literal['cpu', 'cuda'] = 'cpu'
    batch_size: int = Field(default=1, gt=0)
    threads: int = Field(default=4, gt=0)
    max_inputs: int = Field(default=128, gt=0, le=128)


def load_settings() -> Settings:
    """Read a pinned model file and environment settings once at startup."""
    configured = os.environ.get('EMBEDDING_CONFIG')
    text = (Path(configured).expanduser().read_text(encoding='utf-8') if configured else
            files('embeddingserver').joinpath('config', 'model.json').read_text(encoding='utf-8'))
    home = Path(os.environ.get('HF_HOME', str(Path(os.environ.get('XDG_CACHE_HOME',
                str(Path.home() / '.cache'))) / 'huggingface')))
    device = os.environ.get('EMBEDDING_DEVICE', 'cpu')
    if device not in ('cpu', 'cuda'):
        raise ValueError('EMBEDDING_DEVICE must be cpu or cuda')
    return Settings(model=ModelConfiguration.model_validate_json(text),
        cache=Path(os.environ.get('HF_HUB_CACHE', str(home / 'hub'))).expanduser(),
        device=device,
        batch_size=int(os.environ.get('EMBEDDING_BATCH_SIZE', '1')),
        threads=int(os.environ.get('EMBEDDING_THREADS', '4')),
        max_inputs=int(os.environ.get('EMBEDDING_MAX_INPUTS', '128')))
