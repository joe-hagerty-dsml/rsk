#!/usr/bin/env bash
# rsk container entrypoint dispatcher.
#
#   docker run rsk ...                        -> rsk CLI (default: `rsk run ...`)
#   docker run rsk run --state RI --assets ..  -> full risk chain
#   docker run rsk serve --data-dir /out/RI    -> interactive Dash dashboard
#
# `serve` binds 0.0.0.0 by default (so a mapped -p port is reachable) and honours
# RSK_DASH_HOST / RSK_DASH_PORT. Everything else is passed straight to `rsk`.
set -euo pipefail

mode="${1:-}"
case "$mode" in
  serve|dashboard)
    shift || true
    exec micromamba run -n base rsk viz serve \
        --host "${RSK_DASH_HOST:-0.0.0.0}" \
        --port "${RSK_DASH_PORT:-8050}" \
        "$@"
    ;;
  *)
    exec micromamba run -n base rsk "$@"
    ;;
esac
