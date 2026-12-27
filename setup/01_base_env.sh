#!/usr/bin/env bash
# System packages, the serving environment (/opt/rci-venv) and the dependencies of the official RCI code.
# Requires RCI-official/ at the repository root. Run as root: it installs apt packages and writes to /opt.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
REPO=$(dirname "$(cd "$(dirname "$(readlink -f "$0")")" && pwd)")/RCI-official
VENV=/opt/rci-venv

apt-get update -qq
apt-get install -y -qq python3-venv python3-pip git curl build-essential python3-dev > /tmp/apt.log 2>&1
tail -n 2 /tmp/apt.log

[ -d "$VENV" ] || python3 -m venv "$VENV"
"$VENV/bin/pip" install -q --upgrade pip
cd "$REPO"
"$VENV/bin/pip" install -q -e ".[bench,test]" 2>&1 | tail -n 3
"$VENV/bin/python" -c "import rci, sys; print('rci ok, python', sys.version.split()[0])"
du -sh "$VENV"
