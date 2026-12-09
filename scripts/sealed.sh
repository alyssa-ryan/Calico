#!/bin/sh
# What agents may not read, kept in its own repository beside the private material:
# scripts/sealed.sh paths | init URL | status | save | verify | backup DIR
set -eu
cd "$(dirname "$0")/.."
LIST=.private/sealed-paths.txt
REMOTE=calico-sealed
set -f

sg() { git --git-dir=.sealed.git --work-tree=. "$@"; }
refuse() {
  echo "refused: $*" >&2
  exit 1
}
sha256() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum; else shasum -a 256; fi | cut -d' ' -f1
}

paths() {
  [ -f "$LIST" ] || refuse "$LIST is missing; restore it from the overlay before going on"
  lines=$(grep -v -e '^#' -e '^[[:space:]]*$' "$LIST" || true)
  [ -n "$lines" ] || refuse "$LIST lists no path; restore it from the overlay before going on"
  bad=$(printf '%s\n' "$lines" | grep -v -E '^[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)*/?$' || true)
  bad="$bad$(printf '%s\n' "$lines" | grep -E '(^|/)\.\.?(/|$)' || true)"
  [ -z "$bad" ] || refuse "$LIST: every line must be a plain relative path (no '*', ':(', spaces, '.' or '..'), not: $bad"
  printf '%s\n' "$lines" | sed 's:/*$::'
}

is_sealed() {
  for s in $sealed; do
    case "$1" in "$s" | "$s"/*) return 0 ;; esac
  done
  return 1
}

verify_report() {
  tip="refs/remotes/$REMOTE/main"
  if [ "$(sg rev-parse -q --verify refs/heads/main || true)" = "$(sg rev-parse -q --verify "$tip")" ]; then
    echo "OK main is $REMOTE/main"
  else
    echo "FAILED main is not $REMOTE/main"
  fi
  for p in $sealed; do
    if [ -e "$p" ]; then find "$p" -type f ! -name .DS_Store ! -path '*/__pycache__/*'; fi
  done | sort | while IFS= read -r f; do
    if [ "$(sg hash-object -- "$f")" = "$(sg rev-parse -q --verify "$tip:$f" 2>/dev/null || true)" ]; then
      echo "OK $f"
    else
      echo "FAILED $f differs from $REMOTE"
    fi
  done
  # shellcheck disable=SC2086
  sg ls-tree -r --name-only "$tip" -- $sealed | while IFS= read -r f; do
    [ -f "$f" ] || echo "FAILED $f is on $REMOTE but not here"
  done
  for p in $sealed; do
    sums="$(dirname "$p")/SHA256SUMS"
    [ -f "$sums" ] || continue
    while read -r digest name; do
      full="$(dirname "$p")/$name"
      case "$full" in "$p" | "$p"/*) ;; *) continue ;; esac
      if [ "$(sg cat-file blob "$tip:$full" 2>/dev/null | sha256)" = "$digest" ]; then
        echo "OK $full matches SHA256SUMS"
      else
        echo "FAILED $full on $REMOTE does not match SHA256SUMS"
      fi
    done <"$sums"
  done
}

command=${1:-status}
if [ "$command" = paths ]; then
  paths
  exit 0
fi
sealed=$(paths)

case "$command" in
  init | status | save | verify | backup) ;;
  *)
    echo "usage: scripts/sealed.sh paths | init URL | status | save | verify | backup DIR" >&2
    exit 2
    ;;
esac

if [ "$command" = init ]; then
  url=${2:-}
  [ -n "$url" ] || refuse "give the sealed store's URL: scripts/sealed.sh init URL"
  case "$url" in
    *-sealed | *-sealed.git | *-sealed/) ;;
    *) refuse "the sealed store's repository name ends in -sealed, so the hooks know it; $url does not" ;;
  esac
  [ ! -e .sealed.git ] || refuse ".sealed.git exists already"
  git init -q --bare -b main .sealed.git
  git --git-dir=.sealed.git config core.bare false
  git --git-dir=.sealed.git config core.worktree "$(pwd)"
  git --git-dir=.sealed.git config status.showUntrackedFiles no
  git --git-dir=.sealed.git config core.hooksPath scripts/git-hooks
  git --git-dir=.sealed.git remote add "$REMOTE" "$url"
  if [ -d .private.git ]; then
    for key in user.name user.email core.ignorecase core.precomposeunicode; do
      value=$(git --git-dir=.private.git config "$key" || true)
      [ -z "$value" ] || git --git-dir=.sealed.git config "$key" "$value"
    done
  fi
  echo "Made .sealed.git, which pushes to $url. Next: make sealed-save"
  exit 0
fi

if [ ! -d .sealed.git ]; then
  if [ "$command" = status ]; then
    echo "No sealed store in this checkout."
    exit 0
  fi
  refuse "no sealed store in this checkout: make one with scripts/sealed.sh init URL"
fi

case "$command" in
  status)
    # shellcheck disable=SC2086
    sg status --short --untracked-files=all --ignored=traditional -- $sealed |
      grep -v -E '(/__pycache__/|(^|/)\.DS_Store$)' | sed 's/^!! /?? /'
    ;;
  save)
    for p in $sealed; do
      if [ -n "$(sg ls-files -- "$p")" ]; then sg add -u -- "$p"; fi
      if [ -e "$p" ]; then
        find "$p" -type f ! -name .DS_Store ! -path '*/__pycache__/*' \
          -exec git --git-dir=.sealed.git --work-tree=. add --force -- {} +
      fi
    done
    outside=$(sg diff --cached --name-only | while IFS= read -r f; do
      is_sealed "$f" || printf '%s ' "$f"
    done)
    [ -z "$outside" ] || refuse "the sealed store holds only what $LIST lists; unstage the rest with git --git-dir=.sealed.git restore --staged -- PATH: $outside"
    if sg diff --cached --quiet; then
      echo "Nothing new in the sealed store."
    else
      sg commit -q -m "Sealed material, $(date +%Y-%m-%d)"
      echo "Committed: $(sg log -1 --format='%h %s')"
    fi
    sg push -q "$REMOTE" main
    echo "Pushed to $REMOTE."
    exec sh scripts/sealed.sh verify
    ;;
  verify)
    sg fetch -q "$REMOTE" || refuse "could not fetch $REMOTE"
    sg rev-parse -q --verify "refs/remotes/$REMOTE/main" >/dev/null || refuse "$REMOTE has no main yet: run make sealed-save"
    report=$(verify_report)
    printf '%s\n' "$report"
    checks=$(printf '%s\n' "$report" | grep -c '')
    failed=$(printf '%s\n' "$report" | grep -c '^FAILED' || true)
    if [ "$failed" -ne 0 ]; then
      echo "verify: FAILED ($failed of $checks checks)"
      exit 1
    fi
    echo "verify: OK ($checks checks)"
    ;;
  backup)
    dir=${2:-}
    { [ -n "$dir" ] && [ -d "$dir" ]; } || refuse "give a folder that exists: scripts/sealed.sh backup DIR"
    out="$dir/calico-sealed-$(date +%Y-%m-%d-%H%M%S).bundle"
    [ ! -e "$out" ] || refuse "$out exists already"
    sg bundle create -q "$out" --all
    sg bundle verify -q "$out"
    echo "Wrote $out"
    echo "SHA-256: $(sha256 <"$out")"
    ;;
esac
