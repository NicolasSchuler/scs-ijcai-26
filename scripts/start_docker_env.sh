#!/bin/bash
set -xe

# Remove existing container if it exists
docker rm -f scs-env 2>/dev/null || true

# Start container with workspace mounted correctly
# Mount to /workspace to match WORKDIR in Dockerfile
docker run \
    -v "$(pwd)":/workspace \
    --network="host" \
    --name scs-env \
    -dit \
    scs-env \
    /bin/bash

echo "Container started. Attach with: docker exec -it scs-env bash"
