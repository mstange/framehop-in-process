use std::collections::{HashMap, HashSet};
#[cfg(target_os = "macos")]
use std::ffi::c_void;
use std::ops::Range;
use std::sync::Arc;

use framehop::{
    CacheNative, ExplicitModuleSectionInfo, FrameAddress, Module, MustNotAllocateDuringUnwind,
    UnwindRegsNative, UnwinderNative,
};

#[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd"))]
use crate::dynamic_linker::{self, LoadCounters, LoadedModule as ListedModule};
#[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd"))]
use crate::elf::get_module_elf;
#[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd"))]
use crate::elf_file::{MapError, ModuleSource, borrow_vdso, find_module_sources, map_module_file};
#[cfg(target_os = "macos")]
use crate::macho::get_module_macho;
#[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd"))]
use object::LittleEndian;
#[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd"))]
use object::elf::ProgramHeader64;

use super::module_data::{ModuleDataSlice, RawModuleData};

/// Unwinds the native stacks of threads in the current process.
///
/// It knows the process's modules and their unwind information. Keep it up
/// to date with `add_module_macho` and `remove_module_macho` on macOS, and
/// with `scan_loaded_modules` and `apply_module_scan` on Linux, Android and
/// FreeBSD.
///
/// # Serialization contract
///
/// The methods that change the module list take `&mut self`, so they can't
/// run during [`walk_stack_and_collect`](Self::walk_stack_and_collect). The
/// unwinder itself takes no locks. To share it between threads, put it in a
/// mutex, and take that mutex before suspending the thread to walk.
///
/// # macOS
///
/// On macOS this is a hard requirement, not merely a data-race safety
/// concern. `walk_stack_and_collect` reads unwind info directly from the
/// loaded modules' address ranges. If a module is unloaded (via
/// `remove_module_macho` followed by the dyld unmap) while a walk is in
/// progress, the walk can dereference freed memory.
///
/// Only the external lock prevents this. A walk borrows the module data
/// and never clones its `Arc`, so the reference count check in
/// `remove_module_macho` cannot detect a concurrent walk.
/// That check is a backstop against a different bug: a reference that
/// outlives the module's removal from framehop.
///
/// Firefox satisfies this by keeping the `Unwinder` inside a mutex, and by
/// taking that mutex both in the dyld add and remove callbacks and on the
/// sampler thread, before it suspends the thread to walk.
///
/// # Linux, Android and FreeBSD
///
/// There are no notifications for module loads and unloads, and `dlclose`
/// can unmap a module at any time. So walks never read a loaded module's
/// memory: each module's read-only segments come from this crate's own
/// read-only mapping of the module's file. The mapping stays until
/// `apply_module_scan` removes the module or the unwinder is dropped. A
/// module that was unloaded since the last scan gives wrong frames at worst,
/// never a read of unmapped memory.
pub struct Unwinder {
    framehop: UnwinderNative<ModuleDataSlice>,
    all_modules: HashMap<usize, LoadedModule>,
    /// The start addresses of the ranges added with
    /// `add_code_range_with_eh_frame`.
    code_ranges: HashSet<u64>,
    #[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd"))]
    elf: ElfModuleList,
}

struct LoadedModule {
    data: Arc<RawModuleData>,
    /// The start of the module's address range, which framehop's
    /// `remove_module` takes. It differs from the base AVMA for an ELF
    /// module whose first `PT_LOAD` has a nonzero `p_vaddr`.
    framehop_key: u64,
    #[cfg(all(
        test,
        any(target_os = "linux", target_os = "android", target_os = "freebsd")
    ))]
    name: String,
}

/// What a module scan needs to know about the ELF modules, keyed by
/// `dlpi_addr` like `Unwinder::all_modules`.
#[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd"))]
#[derive(Default)]
struct ElfModuleList {
    identities: HashMap<usize, ElfModuleIdentity>,
    /// The load counters of the last applied scan, if the C library has them.
    applied_counters: Option<LoadCounters>,
    /// When the last applied scan was taken, from `scan_clock`; 0 if never.
    applied_scan_time: u64,
    /// Whether the last applied scan had a module that may be added on
    /// another try.
    retry_pending: bool,
}

/// Identifies a loaded ELF module: a module loaded at the same address as an
/// unloaded one has a different program header table, or one at a different
/// address, unless it is the same file.
#[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd"))]
struct ElfModuleIdentity {
    phdrs_ptr: usize,
    phdrs: Vec<ProgramHeader64<LittleEndian>>,
    /// False for modules that can't be added while they stay loaded, such
    /// as modules without a file. Remembering them avoids retrying them on
    /// every scan. Modules that may work on another try aren't remembered.
    in_unwinder: bool,
    seen_in_scan: bool,
}

#[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd"))]
impl ElfModuleIdentity {
    fn matches(&self, module: &ListedModule) -> bool {
        self.phdrs_ptr == module.phdrs_ptr
            && object::pod::bytes_of_slice(self.phdrs.as_slice())
                == object::pod::bytes_of_slice(module.phdrs.as_slice())
    }
}

/// The version of the module list that an [`Unwinder`] has applied, from
/// [`Unwinder::module_list_version`]. Pass it to [`scan_loaded_modules`].
///
/// It is `#[repr(C)]` so that an embedder can copy it across an FFI; the
/// fields are not meant to be read.
#[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd"))]
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct ModuleListVersion {
    has_counters: u64,
    adds: u64,
    subs: u64,
    scan_time: u64,
}

#[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd"))]
impl ModuleListVersion {
    fn new(counters: Option<LoadCounters>, scan_time: u64) -> Self {
        match counters {
            Some(counters) => Self {
                has_counters: 1,
                adds: counters.adds,
                subs: counters.subs,
                scan_time,
            },
            None => Self {
                has_counters: 0,
                adds: 0,
                subs: 0,
                scan_time,
            },
        }
    }

    fn counters(self) -> Option<LoadCounters> {
        (self.has_counters != 0).then_some(LoadCounters {
            adds: self.adds,
            subs: self.subs,
        })
    }
}

/// A copy of the dynamic linker's module list, from [`scan_loaded_modules`].
/// Pass it to [`Unwinder::apply_module_scan`].
#[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd"))]
pub struct ElfModuleScan {
    scan: dynamic_linker::ModuleScan,
    time: u64,
}

#[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd"))]
impl std::fmt::Debug for ElfModuleScan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ElfModuleScan")
            .field("modules", &self.scan.modules.len())
            .finish_non_exhaustive()
    }
}

/// How long `scan_loaded_modules` waits between scans when it can't tell
/// whether the module list changed. A full scan takes 0.1-0.3 ms on a phone
/// with 300 modules, too long to repeat for every sample. Waiting is safe:
/// a module that was unloaded in between gives wrong frames at worst.
#[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd"))]
const RESCAN_INTERVAL: std::time::Duration = std::time::Duration::from_millis(100);

/// Nanoseconds on a monotonic clock, never 0.
#[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd"))]
fn scan_clock() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let nanos = START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_nanos();
    u64::try_from(nanos).unwrap_or(u64::MAX - 1) + 1
}

/// Copies the dynamic linker's module list. Returns `None` if nothing was
/// loaded or unloaded since `since`. Without load counters, which Android
/// has only from API level 30, it can't tell, and instead returns `None` if
/// `since` is less than 100 ms old.
///
/// This takes the dynamic linker's lock, so call it without holding any lock
/// that a thread may take while it is inside `dlopen`, such as the lock
/// around the unwinder: bionic runs library constructors under that lock.
/// For the same reason, don't call it while a thread that may hold the
/// dynamic linker's lock is suspended.
///
/// # Safety
///
/// The current thread must not be inside `dlopen` or `dlclose`, for example
/// in a malloc hook or a signal handler, because the dynamic linker's list
/// can then contain a module that is not mapped. A sampler thread that never
/// loads modules itself is fine.
#[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd"))]
#[must_use]
pub unsafe fn scan_loaded_modules(since: ModuleListVersion) -> Option<ElfModuleScan> {
    let time = scan_clock();
    let counters = since.counters();
    if counters.is_none()
        && since.scan_time != 0
        && time.saturating_sub(since.scan_time) < RESCAN_INTERVAL.as_nanos() as u64
    {
        return None;
    }
    unsafe { dynamic_linker::scan(counters) }.map(|scan| ElfModuleScan { scan, time })
}

/// Scratch memory which allows [`Unwinder::walk_stack_and_collect`] to be allocation-free.
///
/// A cache can be used with any `Unwinder`. Use one cache per sampler thread.
pub struct UnwinderCache(CacheNative<MustNotAllocateDuringUnwind>);

impl std::fmt::Debug for UnwinderCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UnwinderCache").finish_non_exhaustive()
    }
}

impl Default for UnwinderCache {
    fn default() -> Self {
        Self::new()
    }
}

impl UnwinderCache {
    /// Creates an empty cache. This allocates.
    #[must_use]
    pub fn new() -> Self {
        Self(CacheNative::default())
    }
}

/// The register values of the thread whose stack is walked, at the moment it
/// was interrupted.
///
/// Get them from the signal handler's `ucontext_t` on Linux, Android and
/// FreeBSD, or
/// from `thread_get_state` on macOS.
#[cfg(target_arch = "aarch64")]
#[derive(Debug, Clone)]
pub struct Regs {
    pc: u64,
    lr: u64,
    sp: u64,
    fp: u64,
}

#[cfg(target_arch = "aarch64")]
impl Regs {
    /// Creates the register set from the program counter, the link register
    /// (x30), the stack pointer and the frame pointer (x29).
    #[must_use]
    pub fn new(pc: u64, lr: u64, sp: u64, fp: u64) -> Self {
        Self { pc, lr, sp, fp }
    }

    fn ip(&self) -> u64 {
        self.pc
    }
    fn sp(&self) -> u64 {
        self.sp
    }
    fn to_framehop_regs(&self) -> UnwindRegsNative {
        UnwindRegsNative::new(self.lr, self.sp, self.fp)
    }
}

/// The register values of the thread whose stack is walked, at the moment it
/// was interrupted.
///
/// Get them from the signal handler's `ucontext_t` on Linux, Android and
/// FreeBSD, or
/// from `thread_get_state` on macOS.
#[cfg(target_arch = "x86_64")]
#[derive(Debug, Clone)]
pub struct Regs {
    ip: u64,
    sp: u64,
    bp: u64,
}

#[cfg(target_arch = "x86_64")]
impl Regs {
    /// Creates the register set from the instruction pointer (rip), the stack
    /// pointer (rsp) and the frame pointer (rbp).
    #[must_use]
    pub fn new(ip: u64, sp: u64, bp: u64) -> Self {
        Self { ip, sp, bp }
    }

    fn ip(&self) -> u64 {
        self.ip
    }
    fn sp(&self) -> u64 {
        self.sp
    }
    fn to_framehop_regs(&self) -> UnwindRegsNative {
        UnwindRegsNative::new(self.ip, self.sp, self.bp)
    }
}

/// The register values of the thread whose stack is walked, at the moment it
/// was interrupted.
///
/// Get them from the signal handler's `ucontext_t`.
#[cfg(any(
    target_arch = "riscv64",
    target_arch = "loongarch64",
    target_arch = "mips64"
))]
#[derive(Debug, Clone)]
pub struct Regs {
    pc: u64,
    ra: u64,
    sp: u64,
    fp: u64,
}

#[cfg(any(
    target_arch = "riscv64",
    target_arch = "loongarch64",
    target_arch = "mips64"
))]
impl Regs {
    /// Creates the register set from the program counter, the return address
    /// register (`ra`), the stack pointer and the frame pointer (`s0` on
    /// riscv64, `$fp` on loongarch64 and mips64).
    #[must_use]
    pub fn new(pc: u64, ra: u64, sp: u64, fp: u64) -> Self {
        Self { pc, ra, sp, fp }
    }

    fn ip(&self) -> u64 {
        self.pc
    }
    fn sp(&self) -> u64 {
        self.sp
    }
    fn to_framehop_regs(&self) -> UnwindRegsNative {
        UnwindRegsNative::new(self.ra, self.sp, self.fp)
    }
}

/// The error type for [`Unwinder::add_module_macho`].
#[cfg(target_os = "macos")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum AddModuleError {
    /// The image's Mach-O header or load commands can't be parsed.
    InvalidMachO,
    /// An image at this address was added before and not removed.
    AlreadyAdded,
}

#[cfg(target_os = "macos")]
impl std::fmt::Display for AddModuleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidMachO => f.write_str("the Mach-O image can't be parsed"),
            Self::AlreadyAdded => f.write_str("an image at this address was added already"),
        }
    }
}

#[cfg(target_os = "macos")]
impl std::error::Error for AddModuleError {}

/// The address of the first byte of the module's lowest `PT_LOAD`, and that
/// segment's file offset.
#[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd"))]
fn first_load(module: &ListedModule) -> Option<(u64, u64)> {
    let endian = LittleEndian;
    module
        .phdrs
        .iter()
        .filter(|phdr| phdr.p_type.get(endian) == object::elf::PT_LOAD)
        .min_by_key(|phdr| phdr.p_vaddr.get(endian))
        .map(|phdr| {
            (
                module.addr + phdr.p_vaddr.get(endian),
                phdr.p_offset.get(endian),
            )
        })
}

impl std::fmt::Debug for Unwinder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Unwinder")
            .field("modules", &self.all_modules.len())
            .field("code_ranges", &self.code_ranges.len())
            .finish_non_exhaustive()
    }
}

impl Default for Unwinder {
    fn default() -> Self {
        Self::new()
    }
}

impl Unwinder {
    /// Creates an unwinder without modules.
    #[must_use]
    pub fn new() -> Self {
        Self {
            framehop: UnwinderNative::new(),
            all_modules: HashMap::new(),
            code_ranges: HashSet::new(),
            #[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd"))]
            elf: ElfModuleList::default(),
        }
    }

    /// Walks the stack of an interrupted thread, starting from `init_regs`.
    ///
    /// Writes one entry per frame to `pcs` and `sps`, from the innermost frame
    /// to the outermost, and returns the number of entries written. The first
    /// entry is the instruction pointer of `init_regs`; the others are return
    /// addresses. `sps` gets the stack pointer at each entry. The walk stops
    /// when unwinding fails or one of the buffers is full.
    ///
    /// `stack` is the thread's stack: it usually starts at the stack pointer
    /// of `init_regs` and ends at or before the thread's stack base. Reads
    /// outside of it fail, which ends the walk. So do reads of the memory of
    /// `pcs`, `sps` and `cache`, which the walk writes. They can lie in
    /// `stack` when the thread walks its own stack.
    ///
    /// The walk reads `stack` word by word with volatile reads and never
    /// creates a reference to it, so the stack can change while the walk
    /// reads it. A write by another thread to a word that the walk reads at
    /// the same time is still a data race in Rust's memory model, such as an
    /// atomic flag on the stack of a suspended thread. No stable Rust
    /// operation avoids that. In practice the read gives an old or new value,
    /// and so possibly a wrong frame.
    ///
    /// This doesn't allocate or take locks, so it can run while the thread
    /// is suspended, whatever locks that thread holds.
    ///
    /// See the "Serialization contract" in the type documentation: this must
    /// not run concurrently with a method that takes `&mut self`.
    ///
    /// # Safety
    ///
    /// All of `stack` must stay mapped and readable until this returns.
    #[allow(clippy::similar_names)] // init_sp / init_ip are the natural names here
    pub unsafe fn walk_stack_and_collect(
        &self,
        init_regs: &Regs,
        stack: Range<*const usize>,
        cache: &mut UnwinderCache,
        pcs: &mut [usize],
        sps: &mut [usize],
    ) -> usize {
        let max_count = pcs.len().min(sps.len());
        if max_count == 0 {
            return 0;
        }
        let init_sp = init_regs.sp();
        let init_ip = init_regs.ip();
        let mut regs = init_regs.to_framehop_regs();

        let address_range = |start: *const u8, len: usize| {
            let start = start as u64;
            start..start.saturating_add(len as u64)
        };
        let written = [
            address_range(pcs.as_ptr().cast(), size_of_val(pcs)),
            address_range(sps.as_ptr().cast(), size_of_val(sps)),
            address_range((&raw const *cache).cast(), size_of::<UnwinderCache>()),
        ];
        let stack_start = stack.start as u64;
        let stack_end = stack.end as u64;
        let word_size = size_of::<usize>() as u64;
        let mut read_stack = |addr: u64| {
            let word_end = addr.checked_add(word_size).ok_or(())?;
            if addr < stack_start
                || word_end > stack_end
                || !addr.is_multiple_of(align_of::<usize>() as u64)
                || written
                    .iter()
                    .any(|range| addr < range.end && word_end > range.start)
            {
                return Err(());
            }
            let offset = usize::try_from(addr - stack_start).map_err(|_| ())?;
            // SAFETY: the word is aligned and inside `stack`, which the caller
            // guarantees is readable, and it isn't part of the memory that
            // `pcs`, `sps` or `cache` refer to.
            let value = unsafe { stack.start.byte_add(offset).read_volatile() };
            Ok(value as u64)
        };

        pcs[0] = init_ip as usize;
        sps[0] = init_sp as usize;

        let mut count = 1;
        let mut address = FrameAddress::InstructionPointer(init_ip);
        while count < max_count {
            let result =
                self.framehop
                    .unwind_frame(address, &mut regs, &mut cache.0, &mut read_stack);
            let Ok(Some(next_address)) = result else {
                break;
            };
            pcs[count] = next_address.address() as usize;
            sps[count] = regs.sp() as usize;
            count += 1;

            address = next_address;
        }

        count
    }

    /// The version of the module list that this unwinder has applied. Pass it
    /// to [`scan_loaded_modules`] to find out whether there is anything new.
    #[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd"))]
    #[must_use]
    pub fn module_list_version(&self) -> ModuleListVersion {
        // A pending retry needs a scan even if the counters are unchanged.
        let counters = if self.elf.retry_pending {
            None
        } else {
            self.elf.applied_counters
        };
        ModuleListVersion::new(counters, self.elf.applied_scan_time)
    }

    /// Brings the module list in line with `scan`: removes the modules that
    /// it doesn't list, and maps the files of the modules that are new.
    ///
    /// This reads the process's memory map, opens files and allocates, so don't call
    /// it while a thread that may hold a lock inside those is suspended.
    #[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd"))]
    pub fn apply_module_scan(&mut self, scan: ElfModuleScan) {
        let ElfModuleScan { scan, time } = scan;
        for identity in self.elf.identities.values_mut() {
            identity.seen_in_scan = false;
        }
        let mut new_modules = Vec::new();
        let mut new_bases = std::collections::HashSet::new();
        for module in scan.modules {
            let base = module.addr as usize;
            if new_bases.contains(&base) {
                // Two modules at the same address. Only the first is used.
                continue;
            }
            if let Some(identity) = self.elf.identities.get_mut(&base) {
                if identity.matches(&module) {
                    identity.seen_in_scan = true;
                    continue;
                }
                // A different module now lives at this address.
                self.remove_elf_module(base);
            }
            new_bases.insert(base);
            new_modules.push(module);
        }
        let unloaded: Vec<usize> = self
            .elf
            .identities
            .iter()
            .filter(|(_, identity)| !identity.seen_in_scan)
            .map(|(base, _)| *base)
            .collect();
        for base in unloaded {
            self.remove_elf_module(base);
        }

        let mut retry_pending = false;
        if !new_modules.is_empty() {
            let first_loads: Vec<(u64, u64)> = new_modules
                .iter()
                .map(|module| first_load(module).unwrap_or((u64::MAX, 0)))
                .collect();
            if let Ok(sources) = find_module_sources(&first_loads) {
                for (module, source) in new_modules.into_iter().zip(sources) {
                    let in_unwinder = match self.add_elf_module(&module, source) {
                        Ok(()) => true,
                        Err(MapError::Unsupported) => false,
                        Err(MapError::Transient) => {
                            retry_pending = true;
                            continue;
                        }
                    };
                    self.elf.identities.insert(
                        module.addr as usize,
                        ElfModuleIdentity {
                            phdrs_ptr: module.phdrs_ptr,
                            phdrs: module.phdrs,
                            in_unwinder,
                            seen_in_scan: true,
                        },
                    );
                }
            } else {
                retry_pending = true;
            }
        }
        self.elf.applied_counters = scan.counters;
        self.elf.applied_scan_time = time;
        self.elf.retry_pending = retry_pending;
    }

    #[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd"))]
    fn add_elf_module(
        &mut self,
        module: &ListedModule,
        source: Option<ModuleSource>,
    ) -> Result<(), MapError> {
        let (data, loads) = match source {
            Some(ModuleSource::File(file)) => map_module_file(&file, &module.phdrs)?,
            // The program headers were copied from the vDSO, which the
            // kernel never unmaps.
            Some(ModuleSource::Vdso) => unsafe { borrow_vdso(module.addr, &module.phdrs) }
                .map_err(|()| MapError::Unsupported)?,
            None => return Err(MapError::Unsupported),
        };
        let framehop_module = get_module_elf(
            module.addr,
            &module.phdrs,
            module.name.clone(),
            &data,
            &loads,
        )
        .map_err(|()| MapError::Unsupported)?;
        self.add_module(data, framehop_module);
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd"))]
    fn remove_elf_module(&mut self, base: usize) {
        let Some(identity) = self.elf.identities.remove(&base) else {
            return;
        };
        if identity.in_unwinder {
            self.remove_module(base);
        }
    }

    /// Adds a loaded Mach-O image. Call it from the callback that you
    /// register with `_dyld_register_func_for_add_image`, which also runs
    /// for the images that are loaded already.
    ///
    /// This allocates.
    ///
    /// # Errors
    ///
    /// Fails if the image's Mach-O header can't be parsed, or if an image at
    /// this address was added before and not removed.
    ///
    /// # Safety
    ///
    /// - `base_ptr` must be a (correctly-aligned) pointer to a `mach_header_64`.
    ///   In practice this comes from a dyld add-image callback, which guarantees
    ///   a valid mach header for a currently-loaded image.
    /// - The library must remain loaded until the matching call to
    ///   `remove_module_macho`.
    /// - See the "Serialization contract" in the type documentation: this
    ///   must not run concurrently with `walk_stack_and_collect`.
    #[cfg(target_os = "macos")]
    pub unsafe fn add_module_macho(
        &mut self,
        base_ptr: *const c_void,
    ) -> Result<(), AddModuleError> {
        if self.all_modules.contains_key(&(base_ptr as usize)) {
            return Err(AddModuleError::AlreadyAdded);
        }
        let (module_data, module) =
            get_module_macho(base_ptr).map_err(|()| AddModuleError::InvalidMachO)?;
        self.add_module(module_data, module);
        Ok(())
    }

    /// Adds a range of code that is not part of a loaded module, such as the
    /// memory that a JIT allocates its code in, with unwind info from
    /// `eh_frame`.
    ///
    /// `eh_frame` is an `.eh_frame` section whose addresses are offsets from
    /// `avma_range.start`. Use absolute pointer encodings: the section isn't
    /// in memory next to the code, so PC-relative pointers would resolve
    /// wrongly. The range stays in the unwinder until
    /// [`remove_code_range`](Self::remove_code_range) removes it, or until
    /// another range with the same start replaces it.
    ///
    /// Returns `false`, and adds nothing, if the range is empty or larger
    /// than 4 GiB.
    ///
    /// This allocates. See the "Serialization contract" in the type
    /// documentation: this must not run concurrently with
    /// `walk_stack_and_collect`.
    #[must_use]
    pub fn add_code_range_with_eh_frame(
        &mut self,
        name: String,
        avma_range: std::ops::Range<u64>,
        eh_frame: Vec<u8>,
    ) -> bool {
        let Some(len) = avma_range.end.checked_sub(avma_range.start) else {
            return false;
        };
        if len == 0 || len > u64::from(u32::MAX) {
            return false;
        }
        let _ = self.remove_code_range(avma_range.start);
        let eh_frame_len = eh_frame.len() as u64;
        let section_info = ExplicitModuleSectionInfo {
            base_svma: 0,
            text_svma: Some(0..len),
            eh_frame_svma: Some(len..len + eh_frame_len),
            eh_frame: Some(ModuleDataSlice::Owned(eh_frame.into())),
            text: None,
            stubs_svma: None,
            stub_helper_svma: None,
            got_svma: None,
            unwind_info: None,
            eh_frame_hdr_svma: None,
            eh_frame_hdr: None,
            debug_frame: None,
            text_segment_svma: None,
            text_segment: None,
            pdata: None,
            rdata_svma: None,
            rdata: None,
            xdata_svma: None,
            xdata: None,
        };
        let base_avma = avma_range.start;
        self.code_ranges.insert(base_avma);
        self.framehop
            .add_module(Module::new(name, avma_range, base_avma, section_info));
        true
    }

    /// Removes the code range that starts at `start`, which
    /// [`add_code_range_with_eh_frame`](Self::add_code_range_with_eh_frame)
    /// added. Returns whether there was one.
    ///
    /// See the "Serialization contract" in the type documentation: this must
    /// not run concurrently with `walk_stack_and_collect`.
    #[must_use]
    pub fn remove_code_range(&mut self, start: u64) -> bool {
        if !self.code_ranges.remove(&start) {
            return false;
        }
        self.framehop.remove_module(start);
        true
    }

    fn add_module(&mut self, module_data: Arc<RawModuleData>, module: Module<ModuleDataSlice>) {
        let base_addr = module.base_avma() as usize;
        let loaded = LoadedModule {
            data: module_data,
            framehop_key: module.avma_range().start,
            #[cfg(all(
                test,
                any(target_os = "linux", target_os = "android", target_os = "freebsd")
            ))]
            name: module.name().to_owned(),
        };
        let prev_val = self.all_modules.insert(base_addr, loaded);
        assert!(
            prev_val.is_none(),
            "The module at this address was added twice without being removed"
        );

        self.framehop.add_module(module);
    }

    /// Removes an image that [`add_module_macho`](Self::add_module_macho)
    /// added. Call it from the callback that you register with
    /// `_dyld_register_func_for_remove_image`. Does nothing if no image was
    /// added at `base_ptr`.
    ///
    /// # Safety
    ///
    /// - `base_ptr` must be the same pointer that was previously passed to
    ///   `add_module_macho`.
    /// - The library must still be loaded at the point of this call.
    /// - See the "Serialization contract" in the type documentation: this
    ///   must not run concurrently with `walk_stack_and_collect`. In
    ///   particular, no stack walk may be in progress: the module's memory
    ///   is about to be unmapped, and any concurrent walk holding references
    ///   into it would use freed memory.
    ///
    /// # Panics
    ///
    /// Panics if the internal `Arc` for the module's data still has other
    /// owners after framehop's `Unwinder::remove_module` has run. framehop's
    /// `Module` holds the only other clones, and `remove_module` drops it.
    /// So a failed check means that a reference leaked, or that
    /// `remove_module` did not find the module under the key that was stored
    /// when it was added. The check cannot detect a concurrent walk,
    /// which only borrows the data; the serialization contract alone rules
    /// that out.
    ///
    /// The panic must abort the process rather than unwind, because the
    /// caller unmaps the module after this returns. Calls through an
    /// `extern "C"` function abort on panic, and so does a `panic = "abort"`
    /// build.
    #[cfg(target_os = "macos")]
    pub unsafe fn remove_module_macho(&mut self, base_ptr: *const c_void) {
        self.remove_module(base_ptr as usize);
    }

    fn remove_module(&mut self, base_addr: usize) {
        let Some(LoadedModule {
            data: module_data,
            framehop_key,
            ..
        }) = self.all_modules.remove(&base_addr)
        else {
            // Incorrect call?
            return;
        };

        self.framehop.remove_module(framehop_key);

        // Now module_data should be the last owner of the Arc.
        let Some(inner_module_data) = Arc::into_inner(module_data) else {
            panic!(
                "Module data is still referenced after removing the module from framehop. \
                Either a reference leaked or remove_module did not find the module. \
                We cannot allow this because the module is about to be unloaded."
            );
        };
        let _ = inner_module_data;
    }
}

#[cfg(test)]
mod code_range_tests {
    use super::*;
    use gimli::write::{
        Address, CallFrameInstruction, CommonInformationEntry, EhFrame, EndianVec,
        FrameDescriptionEntry, FrameTable,
    };

    #[cfg(target_arch = "aarch64")]
    const DWARF_FP: gimli::Register = gimli::AArch64::X29;
    #[cfg(target_arch = "aarch64")]
    const DWARF_SP: gimli::Register = gimli::AArch64::SP;
    #[cfg(target_arch = "aarch64")]
    const DWARF_RA: gimli::Register = gimli::AArch64::X30;
    #[cfg(target_arch = "x86_64")]
    const DWARF_FP: gimli::Register = gimli::X86_64::RBP;
    #[cfg(target_arch = "x86_64")]
    const DWARF_SP: gimli::Register = gimli::X86_64::RSP;
    #[cfg(target_arch = "x86_64")]
    const DWARF_RA: gimli::Register = gimli::X86_64::RA;
    #[cfg(target_arch = "riscv64")]
    const DWARF_FP: gimli::Register = gimli::RiscV::S0;
    #[cfg(target_arch = "riscv64")]
    const DWARF_SP: gimli::Register = gimli::RiscV::SP;
    #[cfg(target_arch = "riscv64")]
    const DWARF_RA: gimli::Register = gimli::RiscV::RA;
    #[cfg(target_arch = "loongarch64")]
    const DWARF_FP: gimli::Register = gimli::LoongArch::FP;
    #[cfg(target_arch = "loongarch64")]
    const DWARF_SP: gimli::Register = gimli::LoongArch::SP;
    #[cfg(target_arch = "loongarch64")]
    const DWARF_RA: gimli::Register = gimli::LoongArch::RA;
    #[cfg(target_arch = "mips64")]
    const DWARF_FP: gimli::Register = gimli::MIPS::FP;
    #[cfg(target_arch = "mips64")]
    const DWARF_SP: gimli::Register = gimli::MIPS::SP;
    #[cfg(target_arch = "mips64")]
    const DWARF_RA: gimli::Register = gimli::MIPS::RA;

    const CODE: std::ops::Range<u64> = 0x1000_0000..0x2000_0000;

    /// An `.eh_frame` with one FDE that covers `len` bytes from offset 0.
    fn eh_frame(len: u64, instructions: &[CallFrameInstruction]) -> Vec<u8> {
        let encoding = gimli::Encoding {
            format: gimli::Format::Dwarf32,
            version: 1,
            address_size: 8,
        };
        let mut table = FrameTable::default();
        let mut cie = CommonInformationEntry::new(encoding, 1, -8, DWARF_RA);
        for instruction in instructions {
            cie.add_instruction(instruction.clone());
        }
        let cie_id = table.add_cie(cie);
        table.add_fde(
            cie_id,
            FrameDescriptionEntry::new(Address::Constant(0), len as u32),
        );
        let mut eh_frame = EhFrame(EndianVec::new(gimli::LittleEndian));
        table.write_eh_frame(&mut eh_frame).unwrap();
        eh_frame.0.into_vec()
    }

    fn walk(unwinder: &Unwinder, stack: &[usize], pc: u64, fp: u64) -> Vec<(u64, u64)> {
        let sp = stack.as_ptr() as u64;
        #[cfg(not(target_arch = "x86_64"))]
        let regs = Regs::new(pc, 0xbad, sp, fp);
        #[cfg(target_arch = "x86_64")]
        let regs = Regs::new(pc, sp, fp);
        let mut pcs = [0usize; 16];
        let mut sps = [0usize; 16];
        let mut cache = UnwinderCache::new();
        let count = unsafe {
            unwinder.walk_stack_and_collect(
                &regs,
                stack.as_ptr_range(),
                &mut cache,
                &mut pcs,
                &mut sps,
            )
        };
        (0..count).map(|i| (pcs[i] as u64, sps[i] as u64)).collect()
    }

    fn sp_relative_eh_frame() -> Vec<u8> {
        eh_frame(
            CODE.end - CODE.start,
            &[
                CallFrameInstruction::Cfa(DWARF_SP, 16),
                CallFrameInstruction::Offset(DWARF_RA, -8),
            ],
        )
    }

    #[test]
    fn frame_records_in_code_range() {
        let mut unwinder = Unwinder::new();
        assert!(unwinder.add_code_range_with_eh_frame(
            "jit".to_string(),
            CODE,
            eh_frame(
                CODE.end - CODE.start,
                &[
                    CallFrameInstruction::Cfa(DWARF_FP, 16),
                    CallFrameInstruction::Offset(DWARF_FP, -16),
                    CallFrameInstruction::Offset(DWARF_RA, -8),
                ],
            ),
        ));
        let mut stack = vec![0usize; 16];
        let addr = |stack: &[usize], i: usize| (stack.as_ptr() as usize + i * 8) as u64;
        stack[4] = addr(&stack, 8) as usize;
        stack[5] = 0x1000_0200;
        stack[8] = addr(&stack, 12) as usize;
        stack[9] = 0x1000_0300;
        let frames = walk(&unwinder, &stack, 0x1000_0100, addr(&stack, 4));
        assert_eq!(
            frames,
            [
                (0x1000_0100, addr(&stack, 0)),
                (0x1000_0200, addr(&stack, 6)),
                (0x1000_0300, addr(&stack, 10)),
            ]
        );
    }

    #[test]
    fn code_range_uses_its_eh_frame() {
        // Without the code range, the fallback rule would follow fp.
        let mut unwinder = Unwinder::new();
        assert!(unwinder.add_code_range_with_eh_frame(
            "jit".to_string(),
            CODE,
            sp_relative_eh_frame()
        ));
        let mut stack = vec![0usize; 8];
        let addr = |stack: &[usize], i: usize| (stack.as_ptr() as usize + i * 8) as u64;
        stack[1] = 0x1000_0200;
        let frames = walk(&unwinder, &stack, 0x1000_0100, 0);
        assert_eq!(
            frames[..2],
            [
                (0x1000_0100, addr(&stack, 0)),
                (0x1000_0200, addr(&stack, 2))
            ]
        );
    }

    #[test]
    fn removed_code_range_is_not_used() {
        let mut unwinder = Unwinder::new();
        assert!(unwinder.add_code_range_with_eh_frame(
            "jit".to_string(),
            CODE,
            sp_relative_eh_frame()
        ));
        assert!(unwinder.remove_code_range(CODE.start));
        assert!(!unwinder.remove_code_range(CODE.start));
        let mut stack = vec![0usize; 8];
        stack[1] = 0x1000_0200;
        // With fp 0, the fallback rule finds no caller.
        let frames = walk(&unwinder, &stack, 0x1000_0100, 0);
        assert!(
            frames.iter().all(|(pc, _)| *pc != 0x1000_0200),
            "{frames:x?}"
        );
    }

    #[test]
    #[allow(clippy::reversed_empty_ranges)]
    fn invalid_code_ranges_are_rejected() {
        let mut unwinder = Unwinder::new();
        let eh_frame = sp_relative_eh_frame();
        assert!(!unwinder.add_code_range_with_eh_frame("empty".into(), 5..5, eh_frame.clone()));
        assert!(!unwinder.add_code_range_with_eh_frame("reversed".into(), 6..5, eh_frame.clone()));
        assert!(!unwinder.add_code_range_with_eh_frame("huge".into(), 0..(1 << 33), eh_frame));
    }

    #[test]
    fn reads_below_the_stack_end_the_walk() {
        // The CFA rule points below the stack: sp - 64.
        let mut unwinder = Unwinder::new();
        assert!(unwinder.add_code_range_with_eh_frame(
            "jit".to_string(),
            CODE,
            eh_frame(
                CODE.end - CODE.start,
                &[
                    CallFrameInstruction::Cfa(DWARF_SP, -64),
                    CallFrameInstruction::Offset(DWARF_RA, -8),
                ],
            ),
        ));
        // Reading the return address below the stack must fail, not panic.
        let stack = [0usize; 8];
        let frames = walk(&unwinder, &stack, 0x1000_0100, 0);
        assert!(frames.len() <= 2, "{frames:x?}");
    }

    #[test]
    fn empty_output_buffers() {
        let unwinder = Unwinder::new();
        let stack = [0usize; 8];
        #[cfg(not(target_arch = "x86_64"))]
        let regs = Regs::new(0x1000, 0, stack.as_ptr() as u64, 0);
        #[cfg(target_arch = "x86_64")]
        let regs = Regs::new(0x1000, stack.as_ptr() as u64, 0);
        let mut cache = UnwinderCache::new();
        let count = unsafe {
            unwinder.walk_stack_and_collect(
                &regs,
                stack.as_ptr_range(),
                &mut cache,
                &mut [],
                &mut [],
            )
        };
        assert_eq!(count, 0);
    }
}

#[cfg(all(
    test,
    any(target_os = "linux", target_os = "android", target_os = "freebsd")
))]
mod elf_tests {
    use super::*;
    use std::ffi::{CString, c_char, c_int, c_void};
    use std::sync::atomic::{AtomicBool, Ordering};

    #[cfg_attr(any(target_os = "linux", target_os = "android"), link(name = "dl"))]
    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }
    const RTLD_NOW: c_int = 2;

    // Build tests/fixtures/unloadable.c and point this variable at the
    // result, or use scripts/test.sh. Run with --test-threads=1: the tests
    // load and unload it. System libraries make poor test subjects: many of
    // them never unload.
    const TEST_LIBRARY_VAR: &str = "FRAMEHOP_UNLOAD_TEST_LIBRARY";
    const TEST_LIBRARY: &str = "libframehop_unload_test.so";

    fn test_library_path() -> Option<CString> {
        if let Ok(path) = std::env::var(TEST_LIBRARY_VAR) {
            Some(CString::new(path).unwrap())
        } else {
            eprintln!("{TEST_LIBRARY_VAR} is not set; skipping");
            None
        }
    }

    fn load_test_library(path: &CString) -> *mut c_void {
        let handle = unsafe { dlopen(path.as_ptr(), RTLD_NOW) };
        assert!(!handle.is_null(), "dlopen({path:?}) failed");
        handle
    }

    fn refresh(unwinder: &mut Unwinder) -> bool {
        match unsafe { scan_loaded_modules(unwinder.module_list_version()) } {
            Some(scan) => {
                unwinder.apply_module_scan(scan);
                true
            }
            None => false,
        }
    }

    /// The base of the test library according to the unwinder, if it has it.
    fn test_library_base(unwinder: &Unwinder) -> Option<usize> {
        unwinder
            .all_modules
            .iter()
            .find(|(_, module)| module.name.ends_with(TEST_LIBRARY))
            .map(|(base, _)| *base)
    }

    /// Whether the dynamic linker lists the library. /proc/self/maps can't
    /// tell, because it also shows the unwinder's own mapping of the file.
    fn loader_lists(name: &str) -> bool {
        let scan = unsafe { dynamic_linker::scan(None) }.unwrap();
        scan.modules
            .iter()
            .any(|module| module.name.ends_with(name))
    }

    /// Reads every byte that each module's unwind info could come from.
    fn read_all_module_data(unwinder: &Unwinder) -> u64 {
        let mut sum = 0u64;
        for module in unwinder.all_modules.values() {
            let data = module.data.slice(0, module.data.byte_len).unwrap();
            for chunk in data.chunks(4096) {
                sum = sum.wrapping_add(u64::from(unsafe {
                    std::ptr::read_volatile(chunk.as_ptr())
                }));
                sum = sum.wrapping_add(u64::from(chunk[chunk.len() - 1]));
            }
        }
        sum
    }

    #[test]
    fn scan_is_skipped_when_nothing_changed() {
        let mut unwinder = Unwinder::new();
        let start = std::time::Instant::now();
        assert!(refresh(&mut unwinder));
        eprintln!(
            "first refresh: {} modules in {:?}",
            unwinder.all_modules.len(),
            start.elapsed()
        );
        assert!(!unwinder.all_modules.is_empty());
        // glibc, FreeBSD and API level 30+ have the counters, so a second scan finds
        // nothing to do.
        assert!(!refresh(&mut unwinder));
    }

    #[test]
    fn scan_without_counters_waits_between_scans() {
        let mut unwinder = Unwinder::new();
        assert!(refresh(&mut unwinder));
        let mut version = unwinder.module_list_version();
        version.has_counters = 0;
        assert!(unsafe { scan_loaded_modules(version) }.is_none());
        version.scan_time = 1;
        assert!(unsafe { scan_loaded_modules(version) }.is_some());
    }

    #[test]
    fn vdso_is_read_in_place() {
        let Some(vdso) = crate::elf_file::vdso_address() else {
            return;
        };
        let vdso = vdso as usize;
        let mut unwinder = Unwinder::new();
        refresh(&mut unwinder);
        assert!(
            unwinder
                .all_modules
                .values()
                .any(|module| module.framehop_key as usize == vdso),
            "no vDSO module"
        );
    }

    #[test]
    fn stale_module_stays_readable_after_unload() {
        let Some(path) = test_library_path() else {
            return;
        };
        let mut unwinder = Unwinder::new();
        let handle = load_test_library(&path);
        refresh(&mut unwinder);
        let base = test_library_base(&unwinder).expect("test library not added");
        unsafe { dlclose(handle) };
        let start = std::time::Instant::now();
        let scan = unsafe { scan_loaded_modules(unwinder.module_list_version()) }.unwrap();
        eprintln!("scan after one unload: {:?}", start.elapsed());
        assert!(
            !loader_lists(TEST_LIBRARY),
            "dlclose didn't unload the library"
        );

        // The unwinder still lists the library, and its data comes from the
        // unwinder's own mapping, so reading it can't fault.
        assert_eq!(test_library_base(&unwinder), Some(base));
        read_all_module_data(&unwinder);

        let start = std::time::Instant::now();
        unwinder.apply_module_scan(scan);
        eprintln!("apply after one unload: {:?}", start.elapsed());
        assert_eq!(test_library_base(&unwinder), None);
        let handle = load_test_library(&path);
        let start = std::time::Instant::now();
        assert!(refresh(&mut unwinder));
        eprintln!("refresh after one load: {:?}", start.elapsed());
        assert!(test_library_base(&unwinder).is_some());
        unsafe { dlclose(handle) };
    }

    #[test]
    fn walks_own_stack() {
        #[inline(never)]
        fn walk(unwinder: &Unwinder, stack: Range<*const usize>) -> usize {
            #[cfg(target_arch = "aarch64")]
            let (sp, regs) = {
                let (pc, lr, sp, fp): (u64, u64, u64, u64);
                unsafe {
                    std::arch::asm!(
                        "adr {pc}, .", "mov {lr}, x30", "mov {sp}, sp", "mov {fp}, x29",
                        pc = out(reg) pc, lr = out(reg) lr, sp = out(reg) sp, fp = out(reg) fp,
                    );
                }
                (sp, Regs::new(pc, lr, sp, fp))
            };
            #[cfg(target_arch = "x86_64")]
            let (sp, regs) = {
                let (ip, sp, bp): (u64, u64, u64);
                unsafe {
                    std::arch::asm!(
                        "lea {ip}, [rip]", "mov {sp}, rsp", "mov {bp}, rbp",
                        ip = out(reg) ip, sp = out(reg) sp, bp = out(reg) bp,
                    );
                }
                (sp, Regs::new(ip, sp, bp))
            };
            #[cfg(target_arch = "riscv64")]
            let (sp, regs) = {
                let (pc, ra, sp, fp): (u64, u64, u64, u64);
                unsafe {
                    std::arch::asm!(
                        "auipc {pc}, 0", "mv {ra}, ra", "mv {sp}, sp", "mv {fp}, s0",
                        pc = out(reg) pc, ra = out(reg) ra, sp = out(reg) sp, fp = out(reg) fp,
                    );
                }
                (sp, Regs::new(pc, ra, sp, fp))
            };
            #[cfg(target_arch = "loongarch64")]
            let (sp, regs) = {
                let (pc, ra, sp, fp): (u64, u64, u64, u64);
                unsafe {
                    std::arch::asm!(
                        "pcaddi {pc}, 0", "move {ra}, $ra", "move {sp}, $sp", "move {fp}, $fp",
                        pc = out(reg) pc, ra = out(reg) ra, sp = out(reg) sp, fp = out(reg) fp,
                    );
                }
                (sp, Regs::new(pc, ra, sp, fp))
            };
            #[cfg(target_arch = "mips64")]
            let (sp, regs) = {
                let (pc, ra, sp, fp): (u64, u64, u64, u64);
                // mips64r2 has no PC-relative addressing. `bal` puts the address
                // after its delay slot into $ra, which is restored afterwards.
                unsafe {
                    std::arch::asm!(
                        ".set push", ".set noreorder",
                        "move {ra}, $ra", "move {sp}, $sp", "move {fp}, $fp",
                        "bal 2f", "nop", "2:", "move {pc}, $ra", "move $ra, {ra}",
                        ".set pop",
                        pc = out(reg) pc, ra = out(reg) ra, sp = out(reg) sp, fp = out(reg) fp,
                    );
                }
                (sp, Regs::new(pc, ra, sp, fp))
            };
            let stack = stack
                .start
                .wrapping_byte_add(sp as usize - stack.start as usize)
                ..stack.end;
            // The buffers and the cache are inside `stack`. The walk must not
            // read them.
            let mut pcs = [0usize; 64];
            let mut sps = [0usize; 64];
            let mut cache = UnwinderCache::new();
            unsafe { unwinder.walk_stack_and_collect(&regs, stack, &mut cache, &mut pcs, &mut sps) }
        }

        // Stack memory from well below the current SP to well above it.
        let marker = 0u64;
        let here = (&raw const marker) as usize & !7;
        let stack = (here - 0x4000) as *const usize..(here + 0x4000) as *const usize;

        let mut unwinder = Unwinder::new();
        refresh(&mut unwinder);
        let depth = walk(&unwinder, stack);
        assert!(depth >= 4, "only {depth} frames");
    }

    #[test]
    fn concurrent_unloads_never_leave_unreadable_modules() {
        let Some(path) = test_library_path() else {
            return;
        };
        let stop = Arc::new(AtomicBool::new(false));
        let churn = {
            let stop = Arc::clone(&stop);
            std::thread::spawn(move || {
                let mut cycles = 0u64;
                // The pauses let the refreshing thread take the dynamic
                // linker's lock, which isn't fair, and see the library both
                // loaded and unloaded.
                let pause = std::time::Duration::from_micros(50);
                while !stop.load(Ordering::Relaxed) {
                    let handle = load_test_library(&path);
                    std::thread::sleep(pause);
                    unsafe { dlclose(handle) };
                    std::thread::sleep(pause);
                    cycles += 1;
                }
                cycles
            })
        };

        let mut unwinder = Unwinder::new();
        let (mut seen_loaded, mut seen_unloaded) = (0, 0);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while std::time::Instant::now() < deadline {
            refresh(&mut unwinder);
            // By now the library may be unloaded again; its data must still
            // be readable.
            read_all_module_data(&unwinder);
            if test_library_base(&unwinder).is_some() {
                seen_loaded += 1;
            } else {
                seen_unloaded += 1;
            }
        }
        stop.store(true, Ordering::Relaxed);
        let cycles = churn.join().unwrap();
        eprintln!(
            "{cycles} load cycles, {seen_loaded} refreshes saw the library, {seen_unloaded} didn't"
        );
        assert!(cycles > 0 && seen_loaded > 0 && seen_unloaded > 0);
    }
}
