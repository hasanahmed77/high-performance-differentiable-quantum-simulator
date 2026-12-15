#!/usr/bin/env bash
# Builds LLVM's OpenMP runtime, libomp, for the macOS wheels (QS-709, ADR-0009 D5).
#
# Apple's clang has no OpenMP runtime. Homebrew's libomp was used first, but Homebrew no longer
# ships prebuilt packages for Intel Macs, so it compiled LLVM from source and the job ran past
# its time limit. Building only libomp, from a pinned LLVM release, takes a few minutes on both
# architectures, and it targets the wheel's own minimum macOS version instead of the runner's.
#
# Usage: OpenMP_ROOT=<install prefix> MACOSX_DEPLOYMENT_TARGET=<version> environment/build_libomp.sh
set -euo pipefail

llvm_tag=llvmorg-23.1.7
llvm_commit=6532c21545b74e8dbc62183785d397da73e2442e  # what $llvm_tag points to

prefix=${OpenMP_ROOT:?set OpenMP_ROOT to the directory libomp is installed in}
target=${MACOSX_DEPLOYMENT_TARGET:?set MACOSX_DEPLOYMENT_TARGET to the wheel minimum macOS version}

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# Only the folders the runtimes build reads, without the rest of LLVM's history or sources.
git -c advice.detachedHead=false clone --quiet --depth 1 --filter=blob:none --no-checkout \
  --branch "$llvm_tag" https://github.com/llvm/llvm-project.git "$work/src"
git -C "$work/src" sparse-checkout set --cone runtimes cmake openmp llvm/cmake third-party
git -C "$work/src" checkout --quiet
actual=$(git -C "$work/src" rev-parse HEAD)
if [ "$actual" != "$llvm_commit" ]; then
  echo "error: $llvm_tag is $actual, expected $llvm_commit" >&2
  exit 1
fi

# An absolute install name, as Homebrew's has, so delocate finds the library and bundles it.
cmake -S "$work/src/runtimes" -B "$work/build" \
  -DLLVM_ENABLE_RUNTIMES=openmp \
  -DLLVM_INCLUDE_TESTS=OFF \
  -DLLVM_INCLUDE_DOCS=OFF \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$prefix" \
  -DCMAKE_INSTALL_NAME_DIR="$prefix/lib" \
  -DCMAKE_BUILD_WITH_INSTALL_NAME_DIR=ON \
  -DCMAKE_OSX_DEPLOYMENT_TARGET="$target" \
  -DLIBOMP_INSTALL_ALIASES=OFF \
  -DLIBOMP_OMPT_SUPPORT=OFF \
  -DLIBOMP_OMPD_SUPPORT=OFF \
  -DLIBOMP_USE_HWLOC=OFF
cmake --build "$work/build" --parallel
cmake --install "$work/build"

test -f "$prefix/lib/libomp.dylib"
test -f "$prefix/include/omp.h"
echo "libomp from $llvm_tag installed in $prefix for macOS $target or later"
