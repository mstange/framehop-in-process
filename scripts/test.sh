#!/bin/sh
# Runs all tests, including the ones that load and unload a library.
# Arguments go to `cargo test`, for example `scripts/test.sh --release`.
set -eu
cd "$(dirname "$0")/.."
case "$(uname -s)" in
Linux | FreeBSD)
	out="${CARGO_TARGET_DIR:-target}/test-fixtures"
	mkdir -p "$out"
	"${CC:-cc}" -shared -fPIC -O1 -o "$out/libframehop_unload_test.so" tests/fixtures/unloadable.c
	FRAMEHOP_UNLOAD_TEST_LIBRARY="$(cd "$out" && pwd)/libframehop_unload_test.so"
	export FRAMEHOP_UNLOAD_TEST_LIBRARY
	exec cargo test "$@" -- --test-threads=1
	;;
*)
	exec cargo test "$@"
	;;
esac
