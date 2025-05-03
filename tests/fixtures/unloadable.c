/* A shared library for the unload tests in src/unwinder.rs. scripts/test.sh
 * builds it on Linux. For Android, build it with the NDK's clang:
 * aarch64-linux-android30-clang -shared -fPIC -O1 -o
 * libframehop_unload_test.so unloadable.c */
int framehop_unload_test_function(int x) { return x * 3 + 1; }
