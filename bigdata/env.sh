#!/bin/sh
# Run a command with JDK 21 and the native libraries pip wheels need on NixOS.
# Usage: bigdata/env.sh .venv-bigdata/bin/python -m bigdata.run all
LIBS=$(nix build --no-link --print-out-paths 'nixpkgs#stdenv.cc.cc.lib' 'nixpkgs#zlib' | sed 's|$|/lib|' | tr '\n' ':')
exec nix shell nixpkgs#jdk21 -c sh -c '
export LD_LIBRARY_PATH="$0${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export JAVA_HOME="$(dirname "$(dirname "$(readlink -f "$(which java)")")")"
exec "$@"' "$LIBS" "$@"
