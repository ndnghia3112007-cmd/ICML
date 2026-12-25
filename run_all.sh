#!/usr/bin/env bash
# Existing, hashed finite pools are declared inputs. No paid APIs.
set -euo pipefail
cd "$(dirname "$0")"
exec python3 experiments/reproduce.py "$@"
