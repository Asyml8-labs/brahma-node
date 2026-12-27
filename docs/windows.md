# Brahma on Windows

Status: the node has a Windows port (work package 4 of the Mybrahma app plan).
It has run on Windows Server 2022 x64 on EC2: the suite, `install.ps1`, the login task and a chat
(see "What has been checked" below). CI runs the suite on a fresh Windows Server 2022 instance for every
pull request (the `windows` check, `scripts/windows_ci.ps1`). Target:
Windows 10 and 11 on x64 (arm64 should work the same way and is untested).

## Install (developers and testers)

From a checkout, in PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File install.ps1
```

`install.ps1` mirrors `install.sh` and takes the same options with PowerShell names: `-Model NAME`,
`-Lan`, `-NoService`, `-Editable`, `-Report`, `-Invite CODE`. It installs a pinned,
checksum-verified uv, a Python 3.12 virtualenv, every dependency hash-checked from
`requirements.lock` (torch's CPU build from the PyTorch CPU index), Brahma itself, and Brahma's Rust
data plane: `brahma-expertd.exe` (copied into `venv\Scripts`, where the node looks for it) and the
`brahma._native` module. Every expert call between machines goes through them, so, as with
`install.sh`, a failed Rust install or build stops the install. Rust on Windows links with the
Microsoft C++ Build Tools (workload "Desktop development with C++"); install them first. The `brahma` command is
`%LOCALAPPDATA%\Brahma\bin\brahma.cmd`; add that folder to your PATH.

## Where things live

The data directory is `%LOCALAPPDATA%\Brahma` (`BRAHMA_HOME` still overrides it), with the same
layout as `~/.brahma` on macOS and Linux: `config.json`, `models\`, `data\`, `logs\node.log`,
`chats.json`, `settings.json`, the node key. Windows has no POSIX mode bits: files Brahma writes
as 0600 on macOS and Linux are private on Windows through the access list of the user's profile
folder, which `%LOCALAPPDATA%` inherits (the user, SYSTEM and Administrators). A `BRAHMA_HOME`
elsewhere would inherit its parent's list instead, so `install.ps1` resets that folder's list to the
same three (`icacls /inheritance:r`); it does this for any folder it creates and for any home that is
not the default. An existing folder may also list other accounts itself: `install.ps1` removes Users,
Everyone and Authenticated Users, and stops with their names if any other account is listed explicitly, or
if the folder's owner is another account (an owner can always change the list); those checks come before any
change, so a folder it refuses keeps its list.
Installed without `install.ps1`, a custom home keeps its parent's list, so every file that holds a secret
(`privatefile.write_private`: the identity key, `config.json` with the mesh key, tokens, sessions) is written
to a temporary file in `.private\` beside it, a folder that has the list a 0600 file has elsewhere (this user,
SYSTEM and Administrators) before it takes its name, and whose new files inherit it, so no other account can
open the temporary file even for a moment (Windows checks access only when a file is opened). The temporary
file also gets that list as its own, nothing inherited, before the secret is written, and is then renamed into
place (`whoami /user` once for the user's SID, then `icacls /inheritance:r /grant:r`, both by their
`%SystemRoot%\System32` path, never found in the current folder). The HTTPS key goes the same way. The secret is not
written if that fails. Files under `%LOCALAPPDATA%` skip it, since that folder is the user's alone.

Other Windows limits: the attachment parser has no rlimits, so the node puts each parser process in a job
object that caps its committed memory at the parser limit (`native/media/src/parser/limits.rs`);
and a node's `ports.json` pid counts as a running node only if that process is this user's and its image is
`python` or `brahma` (`osplat.win_brahma_process`), so a leftover file whose pid now belongs to another
program does not stop the node from starting.

Brahma's text files are UTF-8. On Windows the `brahma` command runs itself in Python's UTF-8 mode
(`-X utf8`), and `install.ps1` and the login task set `PYTHONUTF8=1`, so files are read and
written as UTF-8 and not in the ANSI code page.

## Running at login

`brahma service install` registers a Task Scheduler task, `BrahmaNode`, that starts at logon of
this user with least privilege and no admin rights. `brahma start`, `brahma stop`,
`brahma service restart` and `brahma service uninstall` work as on the other platforms, and
`brahma logs` follows `logs\node.log` (`brahma/winservice.py`).

The task runs `pythonw.exe -m brahma.winservice <home>`, a small supervisor with no console window.
`<home>` is the absolute path, quoted by Windows' rules (a drive root such as `D:\` works).
It runs `python -m brahma.cli run`, appends its output to `logs\node.log`, starts it again 20 s
after a failed exit (as systemd's `Restart=on-failure` and launchd's `KeepAlive` do), and at once
when the node asks to restart (the chat switched models). The node runs in a job object, so
ending the task ends the node.

Differences from macOS and Linux:

* `brahma stop` stops the node at once, not gracefully: Windows has no SIGTERM for another
  process. Peers notice when its leases lapse, as after a power cut.
* brahma-expertd runs as on macOS and Linux: the node talks to it over loopback TCP with a
  per-start secret (docs/architecture.md, "The control channel"), and it exits when the node does,
  because it watches the stdin the node holds open (no job object needed). Windows Firewall may
  ask once about `brahma-expertd.exe` when the node listens on the LAN (`-Lan`), as it does for
  `python.exe`. Until it has been run on real Windows, see "What has been checked".
* Ctrl+C in a terminal running `brahma run` stops the node gracefully, as elsewhere.

## Not available on Windows yet

| Feature | Why | What happens |
|---|---|---|
| qkern's compiled INT8 C kernel | its build line is POSIX (`cc`, `-fPIC`, pthreads) | the Rust kernels, or the torch fallback, serve INT8 |
| `brahma senses build` | builds the macOS speech helper | macOS only |
| Bit-identical replies across batching | without qkern's C kernel the math falls back to torch's MKL, which can round the last bit of a row differently in a batch than alone, even in its strict mode (`MKL_CBWR`, set by `brahma/__init__.py`) | a reply can differ very slightly depending on how it was batched; the four exact-output tests (`test_decode_batch`, `test_speculate`, `test_stagger`, `test_prefill_wire`) are expected failures on Windows until the kernel is ported |

## Profiling

`brahma/profiler.py` reads its test file with `FILE_FLAG_NO_BUFFERING` on Windows, so the disk
rate is the disk's and not the file cache's, as `O_DIRECT` (Linux) and `F_NOCACHE` (macOS) do.
When that open fails, it reads through the cache instead and the profile says so with
`"disk_read_cached": true`; the rate is then likely too high. RAM comes from
`GlobalMemoryStatusEx`, the CPU and device names from the registry, and the time zone (for the
node's coarse place on the globe) from the Windows time zone id, mapped to an IANA name for the
common zones (`osplat.WINDOWS_TZ`); an unlisted zone gives no place.

## What has been checked

On Windows Server 2022 Datacenter, x64 (EC2 m6i.2xlarge: 8 vCPUs, 32 GB), Python 3.12.10, the
dependencies of `requirements-ci.lock`, Rust 1.100.0 with the Visual Studio 2022 Build Tools, on
2026-11-22:

* The kernel crate's tests pass (13, with detected features and with `BRAHMA_NATIVE_DISABLE=all`),
  and so do brahma-dataplane's (17; its mesh tests then needed the Unix control socket and were Unix
  only. They now run on Windows too, over the loopback control channel, and CI runs them; that and
  brahma-expertd serving a Windows node have not been run on Windows yet).
  maturin builds `brahma_native-0.1.0-cp311-abi3-win_amd64.whl`; its self-check passes
  (fp32, fp16 and bf16 on AVX2/FMA, int8 generic).
* The Python suite, run from an elevated session with the native module: 1265 passed, 109 skipped,
  3 failed (fixed after that run, see below). The first run, before the fixes in this port's second
  commit, had 38 failures: telemetry used the `resource` module, the attachment parser could not
  start, a torn K/V snapshot could not be deleted while mapped, release file keys used backslashes,
  and more (CHANGELOG.md).
* The Python suite run as a standard user (not an administrator), with the native module, after
  the fixes: 1265 passed, 111 skipped, 1 failed. With `BRAHMA_RUST_KERNELS=on`,
  `tests/test_native_kernels.py` and `tests/test_kernels.py`: 61 passed, 10 skipped. The failure,
  `tests/test_devices.py::test_generation_is_the_same_with_a_device_attached`, gave the same text
  with the device attached, but 6 of its 56 expert calls fell back to the node instead of the
  device; it passed in the elevated run, and in this run the installed node was running beside the
  suite. It is open: the device timeout's 25 ms floor is close to Windows' ~16 ms timer tick.
* `install.ps1`, run by a standard user in an interactive session: it installed uv, the
  virtualenv, the locked dependencies, a rustup in `%LOCALAPPDATA%\Brahma`, the native kernels and
  Granite (downloaded and converted), wrote the config and registered and started the `BrahmaNode`
  task. `brahma status` then showed the node up with the FP16 native kernels.
* A chat through the node's `/api/chat`: "What is the capital of France? Answer in one word." gave
  "Paris." and a one-sentence request gave a full sentence (40 tokens), at about 4.5 tokens/s with
  a first token in 2.3-3.0 s once warm (the first chat after start took 23 s while the node was
  still loading). This is one measurement on one EC2 instance, not compared with other platforms.
* `brahma stop` ended the task and the node with it (4 Python processes before, 0 after), and
  `brahma start` brought it back. After a reboot, the node started on its own at the user's logon.

Not checked: Windows 10 or 11 desktops, arm64, a model switch
from the chat (the restart path), and more than one Windows node in a mesh. Tests that cannot run on
Windows skip with the reason in the skip message.
