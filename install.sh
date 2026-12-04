#!/bin/sh
# monk — one-line installer. Builds from source with cargo.
#
#   curl -fsSL https://raw.githubusercontent.com/foolish-dev/monk/main/install.sh | sh
#
# Needs a Rust toolchain (https://rustup.rs). Installs the `monk` binary into
# ~/.cargo/bin.
set -eu

REPO="https://github.com/foolish-dev/monk"

if ! command -v cargo >/dev/null 2>&1; then
    echo "monk: cargo (Rust) not found — install Rust first:" >&2
    echo "      https://rustup.rs" >&2
    echo "      curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh" >&2
    exit 1
fi

echo "monk: building from source (this compiles Candle — give it a few minutes)…"
cargo install --git "$REPO" --locked

bin="$(command -v monk 2>/dev/null || echo "${CARGO_HOME:-$HOME/.cargo}/bin/monk")"
echo ""
echo "monk: installed → $bin"
case ":${PATH}:" in
    *":${CARGO_HOME:-$HOME/.cargo}/bin:"*) ;;
    *) echo "monk: add ~/.cargo/bin to your PATH to run 'monk' from anywhere." ;;
esac
echo "monk: try  'monk tui'  or  'monk abliterate --help'"
