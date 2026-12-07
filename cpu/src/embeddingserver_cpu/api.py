"""OpenAI-compatible embedding endpoints backed by a single persistent encoder."""

import base64
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
import logging
import math
import struct
from threading import Lock
from typing import Annotated, Literal, TypedDict

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictStr

from embeddingserver.engine import Encoder, InputTooLong, load_encoder
from embeddingserver.settings import ModelConfiguration, Settings, load_settings


class EmbeddingRequest(BaseModel):
    """Supported text-only subset of the OpenAI embeddings request schema."""

    model_config = ConfigDict(extra='forbid')
    model: StrictStr = Field(min_length=1)
    input: StrictStr | Annotated[list[StrictStr], Field(min_length=1, max_length=128)]
    dimensions: Annotated[int, Field(gt=0, strict=True)] | None = None
    encoding_format: Literal['float', 'base64'] = 'float'
    user: StrictStr | None = None


class Usage(TypedDict):
    prompt_tokens: int
    total_tokens: int


class EmbeddingItem(TypedDict):
    object: Literal['embedding']
    index: int
    embedding: list[float] | str


class EmbeddingsResponse(TypedDict):
    object: Literal['list']
    data: list[EmbeddingItem]
    model: str
    usage: Usage


class ReadyResponse(TypedDict):
    status: Literal['ready']
    configuration: ModelConfiguration


class ModelInfo(TypedDict):
    id: str
    object: Literal['model']
    created: int
    owned_by: str


class ModelsResponse(TypedDict):
    object: Literal['list']
    data: list[ModelInfo]


class ErrorDetail(TypedDict):
    message: str
    type: str
    param: str | None
    code: str | None


class ErrorResponse(TypedDict):
    error: ErrorDetail


class APIError(Exception):
    """Carry an OpenAI-shaped error without exposing inference internals."""

    def __init__(self, message: str, status: int = 400, *, param: str | None = None,
                 code: str | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.param = param
        self.code = code


def error_response(message: str, status: int, param: str | None = None,
                   code: str | None = None) -> JSONResponse:
    """Use the same structured error envelope for validation and runtime errors."""
    payload: ErrorResponse = {'error': {'message': message,
        'type': 'server_error' if status >= 500 else 'invalid_request_error',
        'param': param, 'code': code}}
    return JSONResponse(status_code=status, content=payload)


class State:
    """Share one model and serialize inference while readiness remains responsive."""

    def __init__(self) -> None:
        self.encoder: Encoder | None = None
        self.lock = Lock()


def create_app(settings: Settings | None = None,
               encoder_factory: Callable[[Settings], Encoder] = load_encoder) -> FastAPI:
    """Load one encoder at startup and release it after normal process shutdown.

    Texts arrive preformatted. No database access, model download, automatic retry
    or lifecycle-management endpoints are part of this application.
    """
    settings = settings if settings is not None else load_settings()
    state = State()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        """Finish loading before readiness, and release the model when exiting."""
        state.encoder = encoder_factory(settings)
        try:
            yield
        finally:
            state.encoder = None

    app = FastAPI(title='Embedding server', version='0.1.0', lifespan=lifespan)

    @app.exception_handler(APIError)
    async def api_error(request: Request, exc: APIError) -> JSONResponse:
        """Translate domain errors into OpenAI-compatible response envelopes."""
        return error_response(str(exc), exc.status, exc.param, exc.code)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        """Return HTTP 400 rather than FastAPI's default validation response."""
        first = exc.errors()[0]
        param = '.'.join(str(part) for part in first['loc'] if part != 'body') or None
        return error_response(first['msg'], 400, param, 'invalid_request')

    @app.get('/health/ready')
    def ready() -> ReadyResponse:
        """Advertise readiness and immutable model identity without locking inference."""
        if state.encoder is None:
            raise APIError('Model is not ready', 503, code='not_ready')
        return {'status': 'ready', 'configuration': settings.model}

    @app.get('/v1/models')
    def models() -> ModelsResponse:
        """List the single configured model; its historical creation date is unknown."""
        return {'object': 'list', 'data': [{'id': settings.model.model_id,
            'object': 'model', 'created': 0, 'owned_by': 'embeddingserver'}]}

    @app.post('/v1/embeddings')
    def embeddings(body: EmbeddingRequest) -> EmbeddingsResponse:
        """Encode texts in order, using float arrays or little-endian FP32 base64."""
        if body.model != settings.model.model_id:
            raise APIError('Unknown model', 404, param='model', code='model_not_found')
        if body.dimensions is not None and body.dimensions != settings.model.dimensions:
            raise APIError(f'This server produces {settings.model.dimensions} dimensions',
                           param='dimensions', code='unsupported_dimensions')
        texts = [body.input] if isinstance(body.input, str) else body.input
        if len(texts) > settings.max_inputs:
            raise APIError(f'At most {settings.max_inputs} input texts are supported', param='input')
        if any(not text.strip() for text in texts):
            raise APIError('Input texts must not be empty', param='input')
        with state.lock:
            if state.encoder is None:
                raise APIError('Model is not ready', 503, code='not_ready')
            try:
                result = state.encoder.encode(texts)
                vectors = result['vectors']
                if len(vectors) != len(texts):
                    raise RuntimeError('Encoder returned the wrong number of vectors')
                for vector in vectors:
                    if (len(vector) != settings.model.dimensions or any(not math.isfinite(x) for x in vector)
                            or abs(sum(x*x for x in vector) - 1) > 0.0001):
                        raise RuntimeError('Encoder returned an invalid normalized vector')
            except InputTooLong as exc:
                raise APIError(str(exc), param='input', code='context_length_exceeded') from exc
            except Exception as exc:
                logging.getLogger(__name__).exception('Embedding inference failed')
                raise APIError('Embedding inference failed', 500, code='inference_failed') from exc
        data: list[EmbeddingItem] = []
        for index, vector in enumerate(vectors):
            encoded: list[float] | str = vector
            if body.encoding_format == 'base64':
                encoded = base64.b64encode(struct.pack(f'<{len(vector)}f', *vector)).decode('ascii')
            data.append({'object': 'embedding', 'index': index, 'embedding': encoded})
        return {'object': 'list', 'data': data, 'model': settings.model.model_id,
                'usage': {'prompt_tokens': result['prompt_tokens'], 'total_tokens': result['prompt_tokens']}}

    return app


app = create_app()
