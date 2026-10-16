#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# scripts/setup_site.sh: create or update site.env interactively.
#
#   bash scripts/setup_site.sh
#
# Walks site.env.template top to bottom. For each variable it shows the comment
# block above it and asks for a value; Enter keeps the current value (from an
# existing site.env) or leaves it empty. Comments and order follow the template,
# so re-running after the template gains a variable picks it up.
# -----------------------------------------------------------------------------
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TEMPLATE="$REPO/site.env.template"
OUT="$REPO/site.env"

declare -A current=()
if [ -f "$OUT" ]; then
    while IFS='=' read -r k v || [ -n "$k" ]; do
        case "$k" in ''|\#*) continue ;; esac
        current["$k"]="$v"
    done < "$OUT"
    echo "Updating $OUT (Enter keeps the value in brackets)."
else
    echo "Creating $OUT (Enter leaves a value empty, i.e. use the default)."
fi
echo

tmp="$(mktemp)"
comment=""
exec 3<&0     # answers come from the caller's stdin; the loop's stdin is the template
while IFS= read -r line || [ -n "$line" ]; do
    case "$line" in
        \#*|'')
            echo "$line" >> "$tmp"
            # Show only the comment block directly above a variable.
            if [ -z "$line" ]; then comment=""; else comment+="$line"$'\n'; fi
            ;;
        *=*)
            key="${line%%=*}"
            cur="${current[$key]:-}"
            printf '%s' "$comment"
            read -r -p "$key [${cur}]: " val <&3 || val=""
            echo "$key=${val:-$cur}" >> "$tmp"
            comment=""
            echo
            ;;
    esac
done < "$TEMPLATE"

mv "$tmp" "$OUT"
chmod 600 "$OUT"      # holds local paths only; keep it private
echo "Wrote $OUT."
