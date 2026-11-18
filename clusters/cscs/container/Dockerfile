# Container image for the CSCS Alps (aarch64 / GH200) runs: vLLM plus this
# package and its GPU and evaluation extras. Built once, then referenced from
# clusters/cscs/edf/granitechem.toml.
#
#   podman build -t granitechem:latest -f clusters/cscs/container/Dockerfile .
#   enroot import -o granitechem.sqsh podman://granitechem:latest
#
# The vLLM tag below is the one the published results were produced with; it
# must stay in step with the `vllm` pin in pyproject.toml.
FROM docker.io/vllm/vllm-openai:v0.10.2

ENV DEBIAN_FRONTEND=noninteractive \
    MAX_JOBS=4 \
    NVCC_THREADS=4 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# Install the package and its dependencies from the pinned project metadata, so
# the image and a local `uv sync` resolve to the same versions. Jobs then run
# from the submission directory without installing anything at runtime.
WORKDIR /opt/granitechem
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN pip install --no-build-isolation ".[gpu,eval]"

# chembench is only needed for the text benchmarks and is not on PyPI in a
# version matching the harness; install it from source.
RUN pip install --no-build-isolation "git+https://github.com/lamalab-org/chembench.git"

WORKDIR /workspace
