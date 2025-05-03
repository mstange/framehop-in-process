//! Mappings of loaded ELF modules' files that stay valid after the module is
//! unloaded.
//!
//! Stack walks never read a loaded module's own memory, which `dlclose` can
//! unmap at any time. Instead, each module's read-only segments are read from
//! a separate read-only mapping of the module's file, which only this crate
//! unmaps. libunwindstack does the same (`MapInfo::CreateFileMemory`). The
//! vDSO has no file but is never unmapped, so it is read in place. Other
//! modules without a file are skipped.
//!
//! The file is found through `/proc/self/maps`, not `dlpi_name`, because a
//! library loaded from inside an APK starts at an offset in the APK, and
//! `dlpi_name` is empty for the main executable. The opened file must be the
//! one that is mapped, and its program header table must match the loaded
//! module's, so a file replaced on disk is rejected.
//!
//! A mapped file that is truncated later makes reads past its new end raise
//! SIGBUS. Shared libraries and APKs are replaced, not truncated in place, so
//! this crate accepts that, as libunwindstack does.
//!
//! Crash reporters such as minidump-writer list each mapping of a file at
//! file offset 0 as a module, so a minidump of a process with these mappings
//! lists most modules twice, at different addresses. The extra entries hold
//! no running code, so they don't change how frames are symbolicated.

use std::ffi::c_void;
use std::fs::File;
use std::io::ErrorKind;
use std::ops::Range;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::sync::Arc;

use object::LittleEndian;
use object::elf::{PF_W, PT_LOAD, ProgramHeader64};
use object::pod::bytes_of_slice;

use super::module_data::RawModuleData;

unsafe extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64)
    -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
    fn getauxval(kind: u64) -> u64;
}

const PROT_READ: i32 = 1;
const MAP_PRIVATE: i32 = 2;
const MAP_FAILED: *mut c_void = !0usize as *mut c_void;
const AT_PAGESZ: u64 = 6;

/// A read-only `PT_LOAD` segment and where its file bytes start in the
/// module's `RawModuleData`.
pub struct LoadSegment {
    pub svma: Range<u64>,
    pub data_offset: usize,
}

/// The file behind a module, from `/proc/self/maps`.
pub struct ModuleFile {
    pub path: String,
    /// The file offset of the ELF header.
    pub elf_offset: u64,
    dev_major: u64,
    dev_minor: u64,
    inode: u64,
}

/// The error type for `map_module_file`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MapError {
    /// Another try may work, for example after running out of file
    /// descriptors or address space.
    Transient,
    /// The module can't be mapped while it stays loaded, for example because
    /// its file was replaced.
    Unsupported,
}

fn io_error(error: &std::io::Error) -> MapError {
    match error.kind() {
        ErrorKind::NotFound | ErrorKind::PermissionDenied | ErrorKind::UnexpectedEof => {
            MapError::Unsupported
        }
        _ => MapError::Transient,
    }
}

/// The major and minor numbers of a Linux `dev_t`, as in glibc's
/// `gnu_dev_major` and `gnu_dev_minor`.
fn dev_major_minor(dev: u64) -> (u64, u64) {
    (
        ((dev >> 32) & 0xffff_f000) | ((dev >> 8) & 0xfff),
        ((dev >> 12) & 0xffff_ff00) | (dev & 0xff),
    )
}

/// Where a module's bytes come from.
pub enum ModuleSource {
    File(ModuleFile),
    Vdso,
}

/// Finds the source of each module, given the address of the first byte of
/// its first `PT_LOAD` and that segment's `p_offset`. The source is `None`
/// for an address without a file-backed or vDSO mapping. Fails if
/// `/proc/self/maps` can't be read.
pub fn find_module_sources(modules: &[(u64, u64)]) -> Result<Vec<Option<ModuleSource>>, ()> {
    let mut sources: Vec<Option<ModuleSource>> = modules.iter().map(|_| None).collect();
    let maps = std::fs::read_to_string("/proc/self/maps").map_err(|_| ())?;
    for line in maps.lines() {
        // start-end perms offset dev inode [path]
        let mut fields = line.split_ascii_whitespace();
        let (Some(range), Some(_perms), Some(offset), Some(dev), Some(inode)) = (
            fields.next(),
            fields.next(),
            fields.next(),
            fields.next(),
            fields.next(),
        ) else {
            continue;
        };
        let path = fields.collect::<Vec<_>>().join(" ");
        let Some((start, end)) = range.split_once('-') else {
            continue;
        };
        let (Ok(start), Ok(end), Ok(offset)) = (
            u64::from_str_radix(start, 16),
            u64::from_str_radix(end, 16),
            u64::from_str_radix(offset, 16),
        ) else {
            continue;
        };
        for (source, &(addr, first_load_offset)) in sources.iter_mut().zip(modules) {
            if source.is_some() || !(start..end).contains(&addr) {
                continue;
            }
            if path == "[vdso]" {
                *source = Some(ModuleSource::Vdso);
            } else if inode != "0" && path.starts_with('/') && !path.ends_with(" (deleted)") {
                let Some(elf_offset) = (offset + (addr - start)).checked_sub(first_load_offset)
                else {
                    continue;
                };
                let Some((Ok(dev_major), Ok(dev_minor))) =
                    dev.split_once(':').map(|(major, minor)| {
                        (
                            u64::from_str_radix(major, 16),
                            u64::from_str_radix(minor, 16),
                        )
                    })
                else {
                    continue;
                };
                let Ok(inode) = inode.parse() else {
                    continue;
                };
                *source = Some(ModuleSource::File(ModuleFile {
                    path: path.clone(),
                    elf_offset,
                    dev_major,
                    dev_minor,
                    inode,
                }));
            }
        }
    }
    Ok(sources)
}

fn read_only_loads(
    phdrs: &[ProgramHeader64<LittleEndian>],
) -> impl Iterator<Item = (u64, u64, u64)> {
    let endian = LittleEndian;
    phdrs.iter().filter_map(move |phdr| {
        let filesz = phdr.p_filesz.get(endian);
        (phdr.p_type.get(endian) == PT_LOAD
            && phdr.p_flags.get(endian).0 & PF_W.0 == 0
            && filesz > 0)
            .then(|| (phdr.p_vaddr.get(endian), phdr.p_offset.get(endian), filesz))
    })
}

/// Maps the read-only segments of `file` and checks that its program header
/// table equals `phdrs`.
pub fn map_module_file(
    file: &ModuleFile,
    phdrs: &[ProgramHeader64<LittleEndian>],
) -> Result<(Arc<RawModuleData>, Vec<LoadSegment>), MapError> {
    use MapError::{Transient, Unsupported};

    let f = File::open(&file.path).map_err(|e| io_error(&e))?;
    let metadata = f.metadata().map_err(|e| io_error(&e))?;
    if metadata.ino() != file.inode
        || dev_major_minor(metadata.dev()) != (file.dev_major, file.dev_minor)
    {
        return Err(Unsupported);
    }
    let file_len = metadata.len();

    let mut ehdr = [0u8; 64];
    f.read_exact_at(&mut ehdr, file.elf_offset)
        .map_err(|e| io_error(&e))?;
    // e_ident: ELF magic, ELFCLASS64, ELFDATA2LSB.
    if ehdr[0..6] != *b"\x7fELF\x02\x01" {
        return Err(Unsupported);
    }
    let e_phoff = u64::from_le_bytes(ehdr[32..40].try_into().unwrap());
    let e_phentsize = u16::from_le_bytes(ehdr[54..56].try_into().unwrap());
    let e_phnum = u16::from_le_bytes(ehdr[56..58].try_into().unwrap());
    let expected = bytes_of_slice(phdrs);
    if usize::from(e_phentsize) != size_of::<ProgramHeader64<LittleEndian>>()
        || usize::from(e_phnum) != phdrs.len()
    {
        return Err(Unsupported);
    }
    let mut file_phdrs = vec![0u8; expected.len()];
    let phdrs_offset = file.elf_offset.checked_add(e_phoff).ok_or(Unsupported)?;
    f.read_exact_at(&mut file_phdrs, phdrs_offset)
        .map_err(|e| io_error(&e))?;
    if file_phdrs != expected {
        return Err(Unsupported);
    }

    // The program headers equal the loaded module's, so these sums can only
    // overflow for a module that the dynamic linker couldn't have loaded.
    let lo = read_only_loads(phdrs)
        .map(|(_, off, _)| off)
        .min()
        .ok_or(Unsupported)?;
    let hi = read_only_loads(phdrs)
        .map(|(_, off, size)| off.checked_add(size))
        .try_fold(0, |max, end| end.map(|end| max.max(end)))
        .ok_or(Unsupported)?;
    let page_size = unsafe { getauxval(AT_PAGESZ) }.max(4096);
    let map_start = file.elf_offset.checked_add(lo).ok_or(Unsupported)? & !(page_size - 1);
    let map_end = file.elf_offset.checked_add(hi).ok_or(Unsupported)?;
    if map_end > file_len {
        return Err(Unsupported);
    }
    let map_len = usize::try_from(map_end - map_start).map_err(|_| Unsupported)?;
    let map_offset = i64::try_from(map_start).map_err(|_| Unsupported)?;
    let addr = unsafe {
        mmap(
            std::ptr::null_mut(),
            map_len,
            PROT_READ,
            MAP_PRIVATE,
            f.as_raw_fd(),
            map_offset,
        )
    };
    if addr == MAP_FAILED {
        return Err(Transient);
    }
    let data = Arc::new(unsafe { RawModuleData::from_mapping(addr.cast(), map_len) });
    let loads = read_only_loads(phdrs)
        .map(|(vaddr, off, size)| LoadSegment {
            svma: vaddr..vaddr + size,
            data_offset: (file.elf_offset + off - map_start) as usize,
        })
        .collect();
    Ok((data, loads))
}

/// Describes the vDSO's read-only segments in place. The kernel maps the
/// vDSO at exec and never unmaps it, so unlike a library it can be read
/// directly.
///
/// # Safety
///
/// `base_avma` and `phdrs` must describe the vDSO.
pub unsafe fn borrow_vdso(
    base_avma: u64,
    phdrs: &[ProgramHeader64<LittleEndian>],
) -> Result<(Arc<RawModuleData>, Vec<LoadSegment>), ()> {
    let lo = read_only_loads(phdrs)
        .map(|(vaddr, _, _)| vaddr)
        .min()
        .ok_or(())?;
    let hi = read_only_loads(phdrs)
        .map(|(vaddr, _, size)| vaddr + size)
        .max()
        .ok_or(())?;
    // Only the segments themselves are read: `get_module_elf` keeps every
    // slice inside one of `loads`, so gaps between them are never touched.
    let data = unsafe { RawModuleData::new((base_avma + lo) as *const u8, (hi - lo) as usize) };
    let loads = read_only_loads(phdrs)
        .map(|(vaddr, _, size)| LoadSegment {
            svma: vaddr..vaddr + size,
            data_offset: (vaddr - lo) as usize,
        })
        .collect();
    Ok((Arc::new(data), loads))
}

/// # Safety
///
/// `addr..addr + len` must be a mapping that `map_module_file` created and
/// that nothing reads anymore.
pub unsafe fn unmap(addr: *const u8, len: usize) {
    unsafe { munmap(addr.cast_mut().cast(), len) };
}
