"""Run one Uvicorn process and therefore one loaded model."""

import argparse
import logging
import os

import uvicorn

from embeddingserver.prepare import prepare_model
from embeddingserver.settings import load_settings


def main() -> None:
    """Start HTTP serving; model loading occurs in the application's lifespan."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default=os.environ.get('EMBEDDING_HOST', '127.0.0.1'))
    parser.add_argument('--port', type=int, default=int(os.environ.get('EMBEDDING_PORT', '8000')))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    prepare_model(load_settings())
    uvicorn.run('embeddingserver_cpu.api:app', host=args.host, port=args.port, workers=1)


if __name__ == '__main__':
    main()
