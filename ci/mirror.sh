#!/usr/bin/env bash
# Pushes this GitLab repository to its GitHub mirror. Fast-forward only.
# GITHUB_MIRROR_KEY is a file variable (protected, environment github): a write deploy key.
# GITHUB_MIRROR_REPO is owner/name, for example Materyx/mx-benchmark.
set -euo pipefail
repo=${GITHUB_MIRROR_REPO:?}
[ -n "${GITHUB_MIRROR_KEY:-}" ] || { echo "mirror: GITHUB_MIRROR_KEY is not set" >&2; exit 1; }
[[ -z $(tail -c 1 "$GITHUB_MIRROR_KEY") ]] || echo >>"$GITHUB_MIRROR_KEY"
chmod 600 "$GITHUB_MIRROR_KEY"
install -d -m 700 ~/.ssh
printf '%s\n' 'github.com ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl' >~/.ssh/known_hosts
export GIT_SSH_COMMAND="ssh -i ${GITHUB_MIRROR_KEY} -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile=${HOME}/.ssh/known_hosts"
git fetch origin '+refs/heads/*:refs/remotes/origin/*' --tags --prune
git push "git@github.com:${repo}.git" 'refs/remotes/origin/*:refs/heads/*'
git push "git@github.com:${repo}.git" --tags
