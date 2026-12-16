# Sourced by the other scripts: builds and runs a magma binary, in the Nix shell if Nix is
# installed, else with the Rust toolchain on the PATH. The working directory stays the
# caller's, so relative model paths work.

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export MAGMA_CONFIG="${MAGMA_CONFIG:-$root/config.toml}"

# run_magma PACKAGE ARGS...
run_magma() {
  local package="$1"
  shift
  local cmd=(cargo run --release --manifest-path "$root/Cargo.toml" -p "$package" -- "$@")
  if [[ -z "${IN_NIX_SHELL:-}" ]] && command -v nix >/dev/null; then
    cmd=(nix --extra-experimental-features "nix-command flakes" develop "$root" -c "${cmd[@]}")
  fi
  exec "${cmd[@]}"
}
