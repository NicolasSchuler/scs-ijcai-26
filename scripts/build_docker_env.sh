#!/bin/bash
set -xe

# Build the Docker image for SCS experiments
# Uses uv for package management with pyproject.toml + uv.lock

docker build \
    -f ./docker/environment/Dockerfile \
    --build-arg UID="$(id -u)" \
    --build-arg GID="$(id -g)" \
    --build-arg USERNAME="$(id -un)" \
    -t scs-env \
    .

echo "Build complete. Start with: ./scripts/start_docker_env.sh"
