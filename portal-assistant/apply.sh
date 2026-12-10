#!/bin/sh
# Applies the assistant's portal changes to a checkout of the portal repo.
#
#   sh portal-assistant/apply.sh frontend /path/to/gt-b2b-portal-ui
#   sh portal-assistant/apply.sh backend  /path/to/gt-portal-backend
#
# Copies the new files and applies the patch for the changed ones. Nothing is committed: review with
# `git status` / `git diff` in the portal repo afterwards. The patch was made on the commit in BASE_COMMIT;
# on a later commit it is applied with a three-way merge and may report conflicts to resolve by hand.
set -eu

side="${1:-}"
repo="${2:-}"
here="$(cd "$(dirname "$0")" && pwd)"
case "$side" in frontend|backend) ;; *) echo "usage: $0 frontend|backend <portal repo>" >&2; exit 2 ;; esac
[ -d "$repo/.git" ] || [ -f "$repo/.git" ] || { echo "not a git checkout: $repo" >&2; exit 2; }
if [ -n "$(git -C "$repo" status --porcelain --untracked-files=no)" ]; then
    echo "$repo has uncommitted changes; commit or stash them first" >&2
    exit 1
fi

git -C "$repo" apply --3way --whitespace=nowarn "$here/$side/assistant.patch"
(cd "$here/$side/files" && find . -type f) | while read -r path; do
    mkdir -p "$repo/$(dirname "$path")"
    cp "$here/$side/files/$path" "$repo/$path"
done
echo "applied the $side changes to $repo (made on $(cut -c1-7 "$here/$side/BASE_COMMIT")); review with git status"
