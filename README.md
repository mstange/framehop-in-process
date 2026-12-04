# framehop-in-process

This crate lets you do "in-process" stack walking, i.e. it helps you collect the
native stacks of threads that run in the same process as the unwinder. It was
created for use in the Gecko profiler (the built-in profiler in Firefox).

It is a wrapper around [framehop](https://crates.io/crates/framehop).
Framehop needs a list of modules and unwind information, and a function
that reads stack memory. This crate provides the right APIs to safely do this
for the in-process case.

## Supported targets

At the moment, framehop-in-process supports `aarch64` and `x86_64` on macOS,
Linux, Android and FreeBSD. It also supports `riscv64`, `loongarch64` and
little-endian `mips64` on Linux. These three are built but never tested. 32-bit targets and Windows are not
supported.

## Functionality

- Keeping track of modules: We need to list the loaded modules, and notice
  when the list changes. On macOS, you pass in the images from dyld's add and
  remove callbacks. On Linux, Android and FreeBSD, the crate copies the dynamic
  linker's module list. It notices loads and unloads cheaply: with glibc, on
  FreeBSD, and with bionic from Android 11 (API level 30), it compares the
  dynamic linker's load counters. Without them, it rescans at most every 100 ms.
- Safe stackwalking while a library is being unloaded: On Linux, Android and FreeBSD, `dlclose`
  can unmap a library at any time, and there is no notification. So walks never
  read a loaded library's memory. The crate reads unwind information from its
  own read-only mapping of each library's file, and keeps that mapping until
  the next module scan has seen the library disappear. An unloaded library can give
  wrong frames, but never a crash.
- No allocation and no locks during a walk: The suspended thread may hold
  the malloc lock or any other lock. A walk only reads the unwinder and the stack you
  pass in, and updates the unwinder cache.
- JIT code: You can add code ranges that aren't part of a module, together with
  unwinding information for them in the `.eh_frame` format.

Unlike the `backtrace` crate, this crate walks the stacks of other threads, and
the walk can run while the thread is suspended at any instruction.

No symbol resolution: This crate only reports addresses, no strings. If you
record the module list, with each module's path, address range and
build ID, then you can look up the addresses later, for example with the `wholesym`
crate.

## Example

A sampler thread on Linux, Android or FreeBSD takes a sample like this. Suspending the
thread and reading its registers is up to you. A common way is to send the
thread a signal, and to have the signal handler copy the registers out of its
`ucontext_t` and wait until the sampler is done.

```rust,ignore
use std::sync::{LazyLock, Mutex};

use framehop_in_process::{Regs, Unwinder, UnwinderCache, scan_loaded_modules};

static UNWINDER: LazyLock<Mutex<Unwinder>> = LazyLock::new(|| Mutex::new(Unwinder::new()));

/// Takes one sample of `thread`. Runs on the sampler thread.
fn sample(
    thread: &SampledThread,
    cache: &mut UnwinderCache,
    pcs: &mut [usize],
    sps: &mut [usize],
) -> usize {
    // 1. Pick up the libraries that were loaded or unloaded since the last
    //    sample. The scan takes the dynamic linker's lock. So don't hold the
    //    unwinder's lock during the scan, and don't scan while a thread is
    //    suspended.
    let since = UNWINDER.lock().unwrap().module_list_version();
    // SAFETY: the sampler thread is never inside dlopen or dlclose.
    if let Some(scan) = unsafe { scan_loaded_modules(since) } {
        UNWINDER.lock().unwrap().apply_module_scan(scan);
    }

    // 2. Take the unwinder's lock before suspending the thread. Otherwise
    //    the thread could be suspended while it holds the lock.
    let unwinder = UNWINDER.lock().unwrap();
    let suspended = thread.suspend(); // Your code.
    let regs = Regs::new(suspended.pc, suspended.lr, suspended.sp, suspended.fp);
    // The stack from the thread's stack pointer to its stack base.
    let stack: std::ops::Range<*const usize> = suspended.stack();

    // 3. Walk. This doesn't allocate or take locks.
    // SAFETY: the thread's stack stays mapped while the thread is suspended.
    let count = unsafe { unwinder.walk_stack_and_collect(&regs, stack, cache, pcs, sps) };
    thread.resume();
    count
}
```

`pcs[0]` is the thread's instruction pointer, and the other entries are return
addresses, from the innermost frame to the outermost.

On `x86_64`, `Regs::new` takes the instruction pointer, the stack pointer and the
frame pointer. On `riscv64`, `loongarch64` and `mips64`, it takes the same registers as on
`aarch64`: the program counter, the return address register `ra`, the stack
pointer and the frame pointer.

## macOS

On macOS, register callbacks with `_dyld_register_func_for_add_image` and
`_dyld_register_func_for_remove_image`, and call
`Unwinder::add_module_macho` and `Unwinder::remove_module_macho` from them.
Take the unwinder's lock in these callbacks too. On macOS, walks read unwind
information from the loaded images. So a walk must not run while an image is
removed, and the lock ensures this. There is no module scan on macOS, so skip
step 1 of the example.

## JIT code

`Unwinder::add_code_range_with_eh_frame` adds a range of generated code, with
an `.eh_frame` section that describes how to unwind it. One set of unwind rules
can cover the whole range, if all the generated code uses the same frame
layout. `Unwinder::remove_code_range` removes the range again.

## Running the tests

`cargo test` runs the tests. The tests that load and unload a library need a
library to load. `scripts/test.sh` builds it and runs all tests:

```sh
scripts/test.sh
```

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or
  <http://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or <http://opensource.org/licenses/MIT>)

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in the work by you, as defined in the Apache-2.0 license, shall
be dual licensed as above, without any additional terms or conditions.
