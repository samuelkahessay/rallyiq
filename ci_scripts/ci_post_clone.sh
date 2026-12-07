#!/bin/sh
# Xcode Cloud runs this after cloning. The court model is not in git, so fetch it here, or the
# build ships without automatic Court Lock.
set -e
cd "$CI_PRIMARY_REPOSITORY_PATH"
scripts/fetch-court-model
