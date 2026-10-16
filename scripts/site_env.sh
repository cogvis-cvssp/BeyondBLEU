# -----------------------------------------------------------------------------
# scripts/site_env.sh: export site.env into the environment. Source it.
#
#   . "$REPO/scripts/site_env.sh"
#
# The shell counterpart of bootstrap._load_site_env, and the only shell code that
# reads site.env. It parses KEY=VALUE lines rather than sourcing the file, so a
# config file cannot run code. An already-exported variable is never clobbered,
# and an empty value is skipped, so the template's blank lines mean "unset".
#
# Locates the repo from its own path, so it works from any working directory.
# bash only (BASH_SOURCE).
# -----------------------------------------------------------------------------

_site_file="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/site.env"
if [ -f "$_site_file" ]; then
    while IFS='=' read -r _k _v || [ -n "$_k" ]; do
        _k="${_k//[[:space:]]/}"
        case "$_k" in ''|\#*) continue ;; esac
        _v="${_v%%[[:space:]]#*}"                       # trailing " # comment"
        _v="${_v#"${_v%%[![:space:]]*}"}"; _v="${_v%"${_v##*[![:space:]]}"}"
        _v="${_v%\"}"; _v="${_v#\"}"; _v="${_v%\'}"; _v="${_v#\'}"
        [ -z "$_v" ] && continue
        [ -z "${!_k:-}" ] && export "$_k=$_v"
    done < "$_site_file"
    unset _k _v
fi

# Fail with the fix rather than with a path error 40 minutes in.
site_require() {
    local v
    for v in "$@"; do
        if [ -z "${!v:-}" ]; then
            echo "ERROR: $v is not set." >&2
            echo "  Set it in site.env (cp site.env.template site.env, or bash scripts/setup_site.sh)" >&2
            echo "  or export it in the environment." >&2
            return 1
        fi
    done
}
unset _site_file
