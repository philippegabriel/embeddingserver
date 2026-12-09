FROM python:3.12-slim-trixie
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libnuma1 libarchive13t64 util-linux && rm -rf /var/lib/apt/lists/*
ENV UV_NO_CACHE=1 UV_LINK_MODE=copy HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_CACHE=/models TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
RUN uv pip install --system --index-strategy unsafe-best-match --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pip.repos.neuron.amazonaws.com \
 'torch==2.9.1+cpu' 'torchvision==0.24.1+cpu' 'torch-neuronx==2.9.0.2.15.32035' 'torch-xla==2.9.0' 'libneuronxla==2.2.17544.0' 'neuronx-cc==2.26.6360.0' \
 'setuptools==84.2.1' 'nki==0.5.0' 'transformers==5.20.2' 'sentence-transformers==6.1.0' 'numpy==2.5.2' 'huggingface-hub==1.33.0'
ADD https://apt.repos.neuron.amazonaws.com/pool/main/a/aws-neuronx-runtime-lib/aws-neuronx-runtime-lib_2.33.10.0-3dcef56f0_amd64.deb /tmp/neuron-runtime.deb
RUN dpkg -i /tmp/neuron-runtime.deb && rm /tmp/neuron-runtime.deb
ARG COMPILER_UID=1000
RUN useradd --create-home --uid ${COMPILER_UID} compiler
WORKDIR /work
RUN apt-get update && apt-get install -y --no-install-recommends libatomic1 && rm -rf /var/lib/apt/lists/*
COPY --chmod=755 compiler-bin/neuronx-cc /opt/compiler-bin/neuronx-cc
ENV PATH=/opt/compiler-bin:${PATH}
ENTRYPOINT ["python", "-u", "/work/compile_probe.py"]
