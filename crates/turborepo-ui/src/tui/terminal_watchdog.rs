//! Restores the terminal if turbo dies without running any cleanup
//! (SIGKILL, OOM, force-kill by a process manager) — nothing in-process can
//! run then, and the terminal is left spewing mouse-escape garbage
//! (vercel/turborepo#9304).
//!
//! When the TUI takes terminal ownership it arms a watchdog process holding
//! the read end of a pipe: clean shutdown writes [`DISARM_BYTE`], while EOF
//! means turbo died and the watchdog writes [`RESTORE_SEQUENCE`] to the tty
//! (harmless if cleanup already ran). A two-stage spawn reparents it out of
//! turbo's process tree, in its own process group, so process-tree walks and
//! group signals cannot kill it together with turbo.

use std::io::{Read, Write};

/// Hidden argv[1] routing this binary to the watchdog entrypoint.
pub const INTERNAL_COMMAND: &str = "__internal_terminal_watchdog";

/// argv[2] flag selecting the short-lived detach stage.
pub const DETACH_FLAG: &str = "--detach";

/// Written by turbo on clean shutdown; any other byte is ignored.
pub const DISARM_BYTE: u8 = 0x01;

/// Undoes every terminal mode the TUI sets: the mouse-capture modes of
/// crossterm's `EnableMouseCapture` (1000/1002/1003/1006/1015), the alternate
/// screen, cursor visibility, and text attributes. Raw mode is termios state
/// this process has no saved copy of; shells reset it at the next prompt.
pub const RESTORE_SEQUENCE: &[u8] =
    b"\x1b[?1000l\x1b[?1002l\x1b[?1003l\x1b[?1006l\x1b[?1015l\x1b[?1049l\x1b[?25h\x1b[0m";

#[derive(Debug, PartialEq, Eq)]
enum WatchOutcome {
    Disarmed,
    Restored,
    SkippedNotTty,
}

/// Blocks until [`DISARM_BYTE`] (clean shutdown) or EOF (turbo died); on EOF
/// writes [`RESTORE_SEQUENCE`]. Best-effort: write errors are ignored.
fn watch(mut input: impl Read, mut output: impl Write, output_is_tty: bool) -> WatchOutcome {
    let mut buf = [0u8; 64];
    loop {
        match input.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                if buf[..n].contains(&DISARM_BYTE) {
                    return WatchOutcome::Disarmed;
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            // Restore on unexpected read errors; failing to restore is the bug.
            Err(_) => break,
        }
    }
    if !output_is_tty {
        return WatchOutcome::SkippedNotTty;
    }
    let _ = output.write_all(RESTORE_SEQUENCE);
    let _ = output.flush();
    WatchOutcome::Restored
}

#[derive(Debug, PartialEq, Eq)]
pub enum Stage {
    /// Re-spawn the watchdog detached, then exit, orphaning it out of
    /// turbo's process tree.
    Detach,
    /// The long-lived watchdog itself.
    Run,
}

/// Entrypoint for [`INTERNAL_COMMAND`] invocations; returns the exit code.
#[cfg(unix)]
pub fn run(stage: Stage) -> i32 {
    match stage {
        Stage::Detach => detach(),
        Stage::Run => {
            use std::io::IsTerminal;

            let stdout = std::io::stdout();
            let output_is_tty = stdout.is_terminal();
            watch(std::io::stdin().lock(), stdout.lock(), output_is_tty);
            0
        }
    }
}

#[cfg(not(unix))]
pub fn run(_stage: Stage) -> i32 {
    0
}

/// Re-spawn the watchdog and exit without waiting: the orphan is reparented
/// out of turbo's process tree, and its own process group keeps group
/// signals aimed at turbo from reaching it.
#[cfg(unix)]
fn detach() -> i32 {
    use std::os::unix::process::CommandExt;

    let Ok(exe) = std::env::current_exe() else {
        return 1;
    };
    match std::process::Command::new(exe)
        .arg(INTERNAL_COMMAND)
        .stdin(std::process::Stdio::inherit())
        .stdout(std::process::Stdio::inherit())
        .stderr(std::process::Stdio::null())
        .process_group(0)
        .spawn()
    {
        Ok(_watchdog) => 0,
        Err(_) => 1,
    }
}

/// Holds the pipe write end. Dropping without [`disarm`](Self::disarm) reads
/// as turbo dying: the watchdog restores, which is harmless after cleanup.
#[cfg(unix)]
pub struct TerminalWatchdog {
    pipe: std::process::ChildStdin,
}

#[cfg(unix)]
impl TerminalWatchdog {
    /// Best-effort: `None` just means no hard-kill safety net.
    pub fn arm() -> Option<Self> {
        let exe = std::env::current_exe().ok()?;
        let mut intermediate = std::process::Command::new(exe)
            .arg(INTERNAL_COMMAND)
            .arg(DETACH_FLAG)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::inherit())
            .stderr(std::process::Stdio::null())
            .spawn()
            .ok()?;
        let mut pipe = intermediate.stdin.take()?;
        // Reap the intermediate (exits immediately) off the render thread.
        let reaper = std::thread::Builder::new()
            .name("turbo-watchdog-reaper".into())
            .spawn(move || {
                let _ = intermediate.wait();
            });
        if reaper.is_err() {
            // Disarm rather than leak a zombie; a plain drop of `pipe` would
            // trigger a restore mid-startup.
            let _ = pipe.write_all(&[DISARM_BYTE]);
            return None;
        }
        Some(Self { pipe })
    }

    /// Stand the watchdog down after cleanup has restored the terminal.
    pub fn disarm(mut self) {
        let _ = self.pipe.write_all(&[DISARM_BYTE]);
        let _ = self.pipe.flush();
    }
}

#[cfg(not(unix))]
pub struct TerminalWatchdog {}

#[cfg(not(unix))]
impl TerminalWatchdog {
    /// Unix-only; other platforms have no hard-kill safety net.
    pub fn arm() -> Option<Self> {
        None
    }

    pub fn disarm(self) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disarm_byte_exits_without_writing() {
        let input: &[u8] = &[DISARM_BYTE];
        let mut output = Vec::new();

        let outcome = watch(input, &mut output, true);

        assert_eq!(outcome, WatchOutcome::Disarmed);
        assert!(output.is_empty(), "disarmed watchdog must not write");
    }

    #[test]
    fn eof_restores_terminal() {
        let input: &[u8] = &[];
        let mut output = Vec::new();

        let outcome = watch(input, &mut output, true);

        assert_eq!(outcome, WatchOutcome::Restored);
        assert_eq!(output, RESTORE_SEQUENCE);
    }

    #[test]
    fn eof_without_tty_writes_nothing() {
        let input: &[u8] = &[];
        let mut output = Vec::new();

        let outcome = watch(input, &mut output, false);

        assert_eq!(outcome, WatchOutcome::SkippedNotTty);
        assert!(output.is_empty());
    }

    #[test]
    fn unknown_bytes_are_ignored_until_eof() {
        let input: &[u8] = &[0x00, 0x42, 0xff];
        let mut output = Vec::new();

        let outcome = watch(input, &mut output, true);

        assert_eq!(outcome, WatchOutcome::Restored);
        assert_eq!(output, RESTORE_SEQUENCE);
    }

    #[test]
    fn disarm_byte_within_noise_disarms() {
        let input: &[u8] = &[0x00, DISARM_BYTE];
        let mut output = Vec::new();

        let outcome = watch(input, &mut output, true);

        assert_eq!(outcome, WatchOutcome::Disarmed);
        assert!(output.is_empty());
    }

    #[test]
    fn restore_sequence_disables_all_modes_the_tui_enables() {
        for disable in [
            "\x1b[?1000l",
            "\x1b[?1002l",
            "\x1b[?1003l",
            "\x1b[?1006l",
            "\x1b[?1015l",
            "\x1b[?1049l",
            "\x1b[?25h",
        ] {
            let sequence = String::from_utf8_lossy(RESTORE_SEQUENCE).into_owned();
            assert!(
                sequence.contains(disable),
                "restore sequence is missing {disable:?}"
            );
        }
    }
}
