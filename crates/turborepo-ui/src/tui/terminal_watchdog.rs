//! A detached helper process that restores the terminal if turbo dies
//! without running any cleanup.
//!
//! The TUI enables raw mode, the alternate screen, and mouse capture. Normal
//! exits restore these in `final_cleanup`, and panics restore them via
//! `restore_terminal_best_effort` — but nothing in-process can run when turbo
//! is killed with SIGKILL, OOM-killed, or force-killed by a parent process
//! manager (node's `tree-kill` and friends). The terminal is then left with
//! mouse reporting enabled and every mouse movement prints escape-sequence
//! garbage into the shell (vercel/turborepo#9304).
//!
//! The watchdog covers exactly that gap: when the TUI takes ownership of the
//! terminal it arms a small helper process that inherits the tty on stdout
//! and holds the read end of a pipe on stdin. The helper is spawned in two
//! stages (turbo spawns a `--detach` intermediate, which re-spawns the real
//! watchdog in its own process group and exits) so the watchdog is
//! reparented to init: kills that walk turbo's process tree or signal its
//! process group cannot reach it. On clean shutdown turbo writes
//! [`DISARM_BYTE`] and the watchdog exits silently; if the pipe instead
//! reaches EOF — turbo died, cleanly or not — the watchdog writes
//! [`RESTORE_SEQUENCE`] to the tty. Restoring after a clean exit is a no-op:
//! the sequences are idempotent and invisible.

use std::io::{Read, Write};

/// Hidden argv[1] command routing a `turbo` invocation to the watchdog
/// entrypoint instead of the CLI. Spawned with `current_exe()`, never through
/// the shim.
pub const INTERNAL_COMMAND: &str = "__internal_terminal_watchdog";

/// argv[2] flag marking the short-lived first stage of the two-stage spawn.
pub const DETACH_FLAG: &str = "--detach";

/// Byte written by turbo on clean shutdown to tell the watchdog its services
/// are not needed. Any other byte is ignored.
pub const DISARM_BYTE: u8 = 0x01;

/// Escape sequences restoring the terminal out of every mode the TUI enables:
/// all mouse-capture modes set by crossterm's `EnableMouseCapture` (1000,
/// 1002, 1003, 1006, 1015), the alternate screen (1049), cursor visibility,
/// and text attributes. Mirrors `restore_terminal_best_effort`, which is the
/// in-process equivalent for panics.
///
/// Raw mode is intentionally not addressed: it is termios state the watchdog
/// process has no saved copy of, and interactive shells reset termios when
/// they print the next prompt. The visible breakage after a hard kill comes
/// from the terminal-side modes below.
pub const RESTORE_SEQUENCE: &[u8] =
    b"\x1b[?1000l\x1b[?1002l\x1b[?1003l\x1b[?1006l\x1b[?1015l\x1b[?1049l\x1b[?25h\x1b[0m";

/// What the watchdog loop ended up doing.
#[derive(Debug, PartialEq, Eq)]
enum WatchOutcome {
    /// Turbo cleaned up and disarmed the watchdog; nothing was written.
    Disarmed,
    /// The pipe reached EOF; the restore sequence was written.
    Restored,
    /// The pipe reached EOF but the output is not a terminal; nothing was
    /// written.
    SkippedNotTty,
}

/// Core watchdog loop: block on `input` until either [`DISARM_BYTE`] arrives
/// (clean shutdown) or EOF (turbo died with the terminal possibly still in
/// TUI modes). Best-effort by design — write/flush errors are ignored, like
/// `restore_terminal_best_effort`.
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
            // Treat unexpected read errors like EOF: restoring is harmless,
            // while failing to restore is the bug this process exists to
            // prevent.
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

/// Which stage of the two-stage watchdog spawn this helper invocation is.
#[derive(Debug, PartialEq, Eq)]
pub enum Stage {
    /// First stage: re-spawn the real watchdog detached and exit immediately,
    /// orphaning it so it is reparented to init and escapes both
    /// process-tree walks and process-group signals aimed at turbo.
    Detach,
    /// Second stage: the long-lived watchdog itself.
    Run,
}

/// Entrypoint for `turbo __internal_terminal_watchdog` invocations. Returns
/// the process exit code.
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

/// Re-spawn the watchdog proper and exit. The watchdog inherits stdin (the
/// pipe from turbo) and stdout (the tty), and gets its own process group so
/// signals aimed at turbo's group cannot take it down together with turbo.
/// Exiting without waiting is the point: the orphaned watchdog is reparented
/// to init, out of turbo's process tree.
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

/// Arming handle held by the TUI for the lifetime of the run: keeps the write
/// end of the watchdog's pipe open. Dropping it without [`disarm`] closes the
/// pipe, which the watchdog treats as turbo dying — it then restores the
/// terminal, which is harmless if cleanup already ran.
///
/// [`disarm`]: TerminalWatchdog::disarm
#[cfg(unix)]
pub struct TerminalWatchdog {
    pipe: std::process::ChildStdin,
}

#[cfg(unix)]
impl TerminalWatchdog {
    /// Spawn the detached watchdog helper. Best-effort: returns `None` when
    /// any step fails — the TUI works without a watchdog, it just loses the
    /// hard-kill safety net.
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
        // Reap the short-lived intermediate off the render thread; it exits
        // as soon as it has re-spawned the watchdog.
        let reaper = std::thread::Builder::new()
            .name("turbo-watchdog-reaper".into())
            .spawn(move || {
                let _ = intermediate.wait();
            });
        if reaper.is_err() {
            // Without a reaper the intermediate would linger as a zombie.
            // Stand the watchdog down instead of leaking; a plain drop of
            // `pipe` would read as turbo dying and trigger a restore right
            // as the TUI starts up.
            let _ = pipe.write_all(&[DISARM_BYTE]);
            return None;
        }
        Some(Self { pipe })
    }

    /// Stand the watchdog down after normal cleanup has restored the
    /// terminal.
    pub fn disarm(mut self) {
        let _ = self.pipe.write_all(&[DISARM_BYTE]);
        let _ = self.pipe.flush();
    }
}

#[cfg(not(unix))]
pub struct TerminalWatchdog {}

#[cfg(not(unix))]
impl TerminalWatchdog {
    /// The watchdog is Unix-only; on other platforms the TUI runs without a
    /// hard-kill safety net, as before.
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
        // Only DISARM_BYTE disarms; anything else is noise and the watchdog
        // keeps waiting, restoring on the eventual EOF.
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
        // crossterm's EnableMouseCapture sets 1000h/1002h/1003h/1006h/1015h;
        // the TUI additionally enters the alternate screen (1049h) and hides
        // the cursor (25l). Every one of those must be reverted.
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
