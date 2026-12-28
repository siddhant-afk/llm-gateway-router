#!/bin/sh
# Starts the gateway inside the Docker image.
set -e

# Some hosts mount /data so that only root can write to it. If the container was
# started as root, fix that, then carry on without root access.
if [ "$(id -u)" = 0 ]; then
    chown -R gateway:gateway /data
    exec setpriv --reuid=gateway --regid=gateway --init-groups sh "$0"
fi

alembic upgrade head

# exec lets uvicorn receive stop signals directly.
exec uvicorn main:app --host 0.0.0.0 --port "${PORT:-8000}"
