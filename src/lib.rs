#![doc = include_str!("../README.md")]
// This crate is empty on targets that it doesn't support, so that depending
// on it doesn't break the build there.
#![cfg(all(
    any(
        target_os = "macos",
        target_os = "linux",
        target_os = "android",
        target_os = "freebsd"
    ),
    any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "riscv64",
        target_arch = "loongarch64"
    )
))]
#![warn(missing_debug_implementations)]

#[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd"))]
mod dynamic_linker;
#[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd"))]
mod elf;
#[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd"))]
mod elf_file;
#[cfg(target_os = "macos")]
mod macho;
mod module_data;
mod unwinder;

#[cfg(target_os = "macos")]
pub use unwinder::AddModuleError;
#[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd"))]
pub use unwinder::{ElfModuleScan, ModuleListVersion, scan_loaded_modules};
pub use unwinder::{Regs, Unwinder, UnwinderCache};
