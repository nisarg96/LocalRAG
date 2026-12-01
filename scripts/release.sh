#!/usr/bin/env bash
# Release helper for LocalRAG. It only reads, writes local files, or runs a
# read-only download. It never creates tags, pushes, commits, or calls the GitHub CLI.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_URL="https://github.com/nisarg96/LocalRAG"

die() {
  echo "release.sh: $*" >&2
  exit 1
}

usage() {
  cat >&2 <<'EOF'
usage:
  release.sh check VERSION [--allow-dirty]
  release.sh local-tarball VERSION OUT_DIR
  release.sh local-formula VERSION TARBALL TAP_DIR OUT_RB
  release.sh sha VERSION
  release.sh formula VERSION SHA256 FORMULA_PATH
EOF
  exit 2
}

pyproject_version() {
  sed -n 's/^version = "\(.*\)"$/\1/p' "$ROOT/pyproject.toml" | head -n 1
}

package_version() {
  sed -n 's/^__version__ = "\(.*\)"$/\1/p' "$ROOT/localrag/__init__.py" | head -n 1
}

cmd_check() {
  local version="${1:-}"
  local allow_dirty=0
  [ -n "$version" ] || usage
  shift || true
  while [ $# -gt 0 ]; do
    case "$1" in
      --allow-dirty) allow_dirty=1 ;;
      *) die "unknown option: $1" ;;
    esac
    shift
  done

  local py pkg
  py="$(pyproject_version)"
  pkg="$(package_version)"
  if [ "$py" != "$version" ] || [ "$pkg" != "$version" ]; then
    die "version mismatch: pyproject.toml=${py:-missing} localrag/__init__.py=${pkg:-missing} requested=$version"
  fi
  echo "OK version $version matches pyproject.toml and localrag/__init__.py"

  if git -C "$ROOT" show-ref --verify --quiet "refs/tags/v$version"; then
    die "tag v$version already exists locally"
  fi
  echo "OK tag v$version does not exist locally"

  grep -Fq "## [$version]" "$ROOT/CHANGELOG.md" 2>/dev/null \
    || die "CHANGELOG.md has no entry for [$version]"
  echo "OK CHANGELOG.md has an entry for [$version]"

  local lines
  lines="$(wc -l < "$ROOT/README.md" | tr -d ' ')"
  [ "$lines" -lt 80 ] || die "README.md has $lines lines; the limit is 79"
  echo "OK README.md has $lines lines"

  if [ "$allow_dirty" -eq 0 ]; then
    [ -z "$(git -C "$ROOT" status --porcelain)" ] \
      || die "working tree is dirty (pass --allow-dirty to check anyway)"
  fi
  echo "OK working tree check done (allow-dirty=$allow_dirty)"
}

cmd_local_tarball() {
  local version="${1:-}" out_dir="${2:-}"
  [ -n "$version" ] && [ -n "$out_dir" ] || usage
  mkdir -p "$out_dir"
  local out="$out_dir/localrag-$version.tar.gz"
  COPYFILE_DISABLE=1 tar -czf "$out" \
    --exclude='.git' --exclude='.venv' --exclude='data' --exclude='__pycache__' \
    --exclude='.pytest_cache' --exclude='dist' --exclude='.claude' \
    -s ",^\.,localrag-$version," \
    -C "$ROOT" .
  echo "$out"
  shasum -a 256 "$out"
}

cmd_local_formula() {
  local version="${1:-}" tarball="${2:-}" tap_dir="${3:-}" out_rb="${4:-}"
  [ -n "$version" ] && [ -n "$tarball" ] && [ -n "$tap_dir" ] && [ -n "$out_rb" ] || usage
  [ -f "$tarball" ] || die "no tarball at $tarball"
  [ -f "$tap_dir/Formula/localrag.rb" ] || die "no formula at $tap_dir/Formula/localrag.rb"
  local sha
  sha="$(shasum -a 256 "$tarball" | cut -d' ' -f1)"
  cp "$tap_dir/Formula/localrag.rb" "$out_rb"
  sed -E -i '' \
    -e "s|^  url \".*\"|  url \"file://$tarball\"|" \
    -e "s|^  sha256 \".*\"|  sha256 \"$sha\"|" \
    "$out_rb"
  echo "wrote $out_rb"
}

cmd_sha() {
  local version="${1:-}"
  [ -n "$version" ] || usage
  curl -fsSL "$REPO_URL/archive/refs/tags/v$version.tar.gz" | shasum -a 256 | cut -d' ' -f1
}

cmd_formula() {
  local version="${1:-}" sha="${2:-}" formula="${3:-}"
  [ -n "$version" ] && [ -n "$sha" ] && [ -n "$formula" ] || usage
  [[ "$sha" =~ ^[0-9a-fA-F]{64}$ ]] || die "SHA256 must be 64 hex characters"
  [ -f "$formula" ] || die "no formula at $formula"
  local url="$REPO_URL/archive/refs/tags/v$version.tar.gz"
  sed -E -i '' \
    -e "s|^  url \".*\"|  url \"$url\"|" \
    -e "s|^  sha256 \".*\"|  sha256 \"$sha\"|" \
    "$formula"
  local dir
  dir="$(dirname "$formula")"
  if git -C "$dir" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git -C "$dir" diff -- "$formula" || true
  fi
  echo "updated $formula"
}

main() {
  local cmd="${1:-}"
  [ $# -gt 0 ] && shift
  case "$cmd" in
    check) cmd_check "$@" ;;
    local-tarball) cmd_local_tarball "$@" ;;
    local-formula) cmd_local_formula "$@" ;;
    sha) cmd_sha "$@" ;;
    formula) cmd_formula "$@" ;;
    *) usage ;;
  esac
}

main "$@"
