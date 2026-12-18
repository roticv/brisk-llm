//! The agent's sandbox for `run`: a command may read anything the user can, but
//! write only in the project, a private temporary directory of the session (its
//! TMPDIR) and the directories given with --writable, and (without --net) open no
//! network connection. macOS: `sandbox-exec` with a generated profile. Linux:
//! Landlock, applied in the child before it starts the shell (write rights
//! beneath those directories only; TCP bind and connect denied from Landlock ABI
//! 4, Linux 6.7). A sandbox that cannot be set up is an error, never a silent
//! fallback to running unconfined.

use std::path::{Path, PathBuf};
use std::process::Command;

pub struct Sandbox {
    /// Canonical: the project, the private temporary directory, the extra ones.
    writable: Vec<PathBuf>,
    tmp: PathBuf,
    net: bool,
    #[cfg(target_os = "linux")]
    abi: i64,
}

impl Sandbox {
    /// A sandbox for commands run in `root`: writable there, in a new private
    /// temporary directory and in `extra`; network only with `net`.
    pub fn new(root: &Path, extra: &[PathBuf], net: bool) -> Result<Sandbox, String> {
        let canonical = |p: &Path| std::fs::canonicalize(p).map_err(|e| format!("{}: {e}", p.display()));
        let base = std::env::temp_dir().join(format!("brisk-agent-{}", std::process::id()));
        let mut tmp = base.clone();
        let mut n = 0;
        while tmp.exists() {
            n += 1;
            tmp = PathBuf::from(format!("{}-{n}", base.display()));
        }
        std::fs::create_dir_all(&tmp).map_err(|e| format!("the sandbox's temporary directory: {e}"))?;
        let tmp = canonical(&tmp)?;
        let mut writable = vec![canonical(root)?, tmp.clone()];
        for d in extra {
            writable.push(canonical(d).map_err(|e| format!("--writable {e}"))?);
        }
        let s = Sandbox {
            writable,
            tmp,
            net,
            #[cfg(target_os = "linux")]
            abi: 0,
        };
        s.check()
    }

    /// What it allows, for the agent's first line.
    pub fn describe(&self) -> String {
        format!(
            "commands sandboxed: writes only in the project, a private TMPDIR{}; {}",
            if self.writable.len() > 2 { " and --writable" } else { "" },
            if self.net {
                "network allowed (--net)"
            } else {
                "no network (--net allows it)"
            }
        )
    }

    /// `/bin/sh -c command`, confined.
    pub fn command(&self, command: &str) -> Command {
        let mut cmd = self.platform_command(command);
        cmd.env("TMPDIR", &self.tmp);
        cmd
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.tmp);
    }
}

/// A string literal of the macOS sandbox profile language.
#[cfg(any(target_os = "macos", test))]
fn sbpl_string(p: &Path) -> String {
    let mut out = String::from("\"");
    for c in p.to_string_lossy().chars() {
        if c == '"' || c == '\\' {
            out.push('\\');
        }
        out.push(c);
    }
    out.push('"');
    out
}

/// The macOS profile: everything but file writes outside `writable` (and the
/// terminal and null devices) and, without `net`, network other than local sockets.
#[cfg(any(target_os = "macos", test))]
fn macos_profile(writable: &[PathBuf], net: bool) -> String {
    let mut p = String::from("(version 1)\n(allow default)\n(deny file-write*)\n(allow file-write*");
    for d in writable {
        p.push_str(&format!(" (subpath {})", sbpl_string(d)));
    }
    p.push_str(" (literal \"/dev/null\") (literal \"/dev/zero\") (regex #\"^/dev/tty\") (regex #\"^/dev/fd/\"))\n");
    if !net {
        p.push_str("(deny network*)\n(allow network* (local unix) (remote unix))\n");
    }
    p
}

#[cfg(target_os = "macos")]
const SANDBOX_EXEC: &str = "/usr/bin/sandbox-exec";

#[cfg(target_os = "macos")]
impl Sandbox {
    fn check(self) -> Result<Sandbox, String> {
        if !Path::new(SANDBOX_EXEC).exists() {
            return Err(format!("{SANDBOX_EXEC} is missing"));
        }
        // The profile is checked by running a command under it once.
        let status = Command::new(SANDBOX_EXEC)
            .arg("-p")
            .arg(macos_profile(&self.writable, self.net))
            .arg("/usr/bin/true")
            .status()
            .map_err(|e| format!("{SANDBOX_EXEC}: {e}"))?;
        if !status.success() {
            return Err(format!("{SANDBOX_EXEC} refused the profile ({status})"));
        }
        Ok(self)
    }

    fn platform_command(&self, command: &str) -> Command {
        let mut cmd = Command::new(SANDBOX_EXEC);
        cmd.arg("-p")
            .arg(macos_profile(&self.writable, self.net))
            .arg("/bin/sh")
            .arg("-c")
            .arg(command);
        cmd
    }
}

#[cfg(target_os = "linux")]
mod landlock {
    // The kernel's ABI (include/uapi/linux/landlock.h).
    pub const CREATE_RULESET_VERSION: u32 = 1;
    pub const RULE_PATH_BENEATH: u32 = 1;
    pub const WRITE_FILE: u64 = 1 << 1;
    pub const REMOVE_DIR: u64 = 1 << 4;
    pub const REMOVE_FILE: u64 = 1 << 5;
    pub const MAKE_CHAR: u64 = 1 << 6;
    pub const MAKE_DIR: u64 = 1 << 7;
    pub const MAKE_REG: u64 = 1 << 8;
    pub const MAKE_SOCK: u64 = 1 << 9;
    pub const MAKE_FIFO: u64 = 1 << 10;
    pub const MAKE_BLOCK: u64 = 1 << 11;
    pub const MAKE_SYM: u64 = 1 << 12;
    pub const REFER: u64 = 1 << 13; // ABI 2
    pub const TRUNCATE: u64 = 1 << 14; // ABI 3
    pub const NET_BIND_TCP: u64 = 1 << 0; // ABI 4
    pub const NET_CONNECT_TCP: u64 = 1 << 1;

    #[repr(C)]
    pub struct RulesetAttr {
        pub handled_access_fs: u64,
        pub handled_access_net: u64,
    }

    #[repr(C, packed)]
    pub struct PathBeneathAttr {
        pub allowed_access: u64,
        pub parent_fd: i32,
    }

    /// The write rights a ruleset of `abi` handles (reads and execution stay free).
    pub fn write_rights(abi: i64) -> u64 {
        let mut r = WRITE_FILE
            | REMOVE_DIR
            | REMOVE_FILE
            | MAKE_CHAR
            | MAKE_DIR
            | MAKE_REG
            | MAKE_SOCK
            | MAKE_FIFO
            | MAKE_BLOCK
            | MAKE_SYM;
        if abi >= 2 {
            r |= REFER;
        }
        if abi >= 3 {
            r |= TRUNCATE;
        }
        r
    }
}

#[cfg(target_os = "linux")]
impl Sandbox {
    fn check(mut self) -> Result<Sandbox, String> {
        // SAFETY: the version query takes no attribute.
        let abi = unsafe {
            libc::syscall(
                libc::SYS_landlock_create_ruleset,
                std::ptr::null::<landlock::RulesetAttr>(),
                0usize,
                landlock::CREATE_RULESET_VERSION,
            )
        };
        if abi < 1 {
            return Err(format!(
                "the kernel has no Landlock ({}; Linux 5.13 or later, with Landlock enabled)",
                std::io::Error::last_os_error()
            ));
        }
        if !self.net && abi < 4 {
            return Err(format!(
                "this kernel's Landlock (ABI {abi}) cannot block the network (ABI 4, Linux 6.7); \
                 --net runs commands with network access"
            ));
        }
        self.abi = abi as i64;
        Ok(self)
    }

    fn platform_command(&self, command: &str) -> Command {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        use std::os::unix::process::CommandExt;
        let mut cmd = Command::new("/bin/sh");
        cmd.arg("-c").arg(command);
        // Everything the child needs, made before it forks: it only makes system calls.
        let rights = landlock::write_rights(self.abi);
        let net = if self.net {
            0
        } else {
            landlock::NET_BIND_TCP | landlock::NET_CONNECT_TCP
        };
        let mut paths: Vec<(CString, u64)> = self
            .writable
            .iter()
            .filter_map(|p| CString::new(p.as_os_str().as_bytes()).ok())
            .map(|c| (c, rights))
            .collect();
        // /dev: the null and terminal devices are written to (no creating or removing there).
        let dev_rights = landlock::WRITE_FILE | if self.abi >= 3 { landlock::TRUNCATE } else { 0 };
        paths.push((CString::new("/dev").unwrap(), dev_rights));
        // /dev/shm: shared memory as files (Python's multiprocessing, for one).
        paths.push((CString::new("/dev/shm").unwrap(), rights));
        // SAFETY: the closure runs in the child between fork and exec, and only makes
        // system calls (open, landlock's, prctl, close) on data prepared above.
        unsafe {
            cmd.pre_exec(move || {
                let attr = landlock::RulesetAttr {
                    handled_access_fs: rights,
                    handled_access_net: net,
                };
                let size = if net == 0 {
                    8
                } else {
                    size_of::<landlock::RulesetAttr>()
                };
                let fd = libc::syscall(libc::SYS_landlock_create_ruleset, &attr, size, 0u32) as i32;
                if fd < 0 {
                    return Err(std::io::Error::last_os_error());
                }
                for (path, allowed) in &paths {
                    let dir = libc::open(path.as_ptr(), libc::O_PATH | libc::O_CLOEXEC);
                    if dir < 0 {
                        continue; // (a directory removed since: nothing to allow there)
                    }
                    let rule = landlock::PathBeneathAttr {
                        allowed_access: *allowed,
                        parent_fd: dir,
                    };
                    let r = libc::syscall(
                        libc::SYS_landlock_add_rule,
                        fd,
                        landlock::RULE_PATH_BENEATH,
                        &rule,
                        0u32,
                    );
                    libc::close(dir);
                    if r < 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                }
                if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                if libc::syscall(libc::SYS_landlock_restrict_self, fd, 0u32) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                libc::close(fd);
                Ok(())
            });
        }
        cmd
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
impl Sandbox {
    fn check(self) -> Result<Sandbox, String> {
        Err("no sandbox on this system".to_string())
    }

    fn platform_command(&self, _command: &str) -> Command {
        unreachable!("check refuses")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_macos_profile_quotes_paths_and_blocks_writes_and_the_network() {
        let p = macos_profile(&[PathBuf::from("/a b/c\"d"), PathBuf::from("/t")], false);
        assert!(p.contains("(deny file-write*)"));
        assert!(p.contains(r#"(subpath "/a b/c\"d") (subpath "/t")"#), "{p}");
        assert!(p.contains("(deny network*)"));
        assert!(!macos_profile(&[PathBuf::from("/t")], true).contains("network"));
    }

    /// The real thing: a command may write in the project and TMPDIR, not elsewhere.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn commands_write_only_where_allowed() {
        let base = std::env::temp_dir().join(format!("brisk-sandbox-test-{}", std::process::id()));
        let root = base.join("project");
        let outside = base.join("outside");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        let s = match Sandbox::new(&root, &[], true) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("sandbox unavailable here, skipped: {e}");
                return;
            }
        };
        let run = |c: &str| {
            let out = s.command(c).current_dir(&root).output().unwrap();
            (out.status.success(), String::from_utf8_lossy(&out.stderr).into_owned())
        };
        assert!(run("echo x > inside.txt && echo y > \"$TMPDIR/t.txt\" && cat \"$TMPDIR/t.txt\" > /dev/null").0);
        assert!(root.join("inside.txt").exists());
        let (ok, err) = run(&format!("echo x > {}/escaped.txt", outside.display()));
        assert!(!ok && !outside.join("escaped.txt").exists(), "{err}");
        assert!(run(&format!("cat {}/inside.txt", root.display())).0); // reads stay free
        drop(s);
        std::fs::remove_dir_all(&base).unwrap();
    }
}
