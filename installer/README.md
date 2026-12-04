# TRACE offline Windows installer

One `TRACE-Setup.exe` contains embedded CPython 3.12.10 x64, the exact CPU
dependency closure from `.demo-venv`, all frozen model assets, and the matching
FFmpeg/FFprobe. Setup needs no network, pip, Git, global Python or global FFmpeg.
Requires Windows 10/11 x64 with the built-in .NET Framework 4.x.

The installer defaults to `%LOCALAPPDATA%\Programs\TRACE`, creates a desktop
shortcut and Start menu entries, and registers an uninstaller. It runs a local
environment/weights check after extraction. Launching at the end is optional
and unchecked. No system PATH changes, services, autostart or firewall rules.

`TRACE.exe` is a small C# tray host. A named mutex prevents duplicate installed
instances; another click signals the existing host to open the browser. It picks
a free loopback port without touching a source-checkout server, waits for that
installation's health response, then opens the browser. The tray owns the Python
child's stdin; an exit request closes it and requests Uvicorn shutdown. A busy
analysis may be interrupted when the user explicitly chooses to exit.

Mutable data, videos and logs go to `%LOCALAPPDATA%\TRACE`; uninstall preserves
them. Source-checkout behavior still defaults to `demo_runtime`. Do not point
both installed and source servers at the same data directory. Existing histories
are not automatically migrated.

## Build

1. Use `setup-demo.cmd` and a verified complete local `tools` pair. Build requires
   full frozen files in `demo_weights`; Git LFS pointers are rejected.
2. Download the official archive to `releases/installer-tools/`:
   https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip
   SHA-256: `4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3`.
   This digest was compared against the official `.sigstore` message digest.
3. Install the signed Inno Setup compiler from https://jrsoftware.org/isdl.php.
   The tested compiler is Inno Setup 7.1.1 x64, publisher Pyrsys B.V.
4. Run from the repository root (use a fresh payload path for each new build):

```powershell
.\.demo-venv\Scripts\python.exe -B installer/build.py `
  --python-zip releases/installer-tools/python-3.12.10-embed-amd64.zip `
  --compiler releases/installer-tools/inno/ISCC.exe
```

The builder copies only selected project code/assets and the installed runtime
dependency closure, including package licenses. Never copy the virtualenv's
`python.exe` or `pyvenv.cfg`: they depend on the development computer's Python.
Release VC14 CRT DLLs from System32 are copied application-local (no debug DLLs),
with distribution information in THIRD-PARTY.txt. Keep these runtime components
current and check applicable Microsoft redistributable terms when distributing.

The build checks all three models using the private Python and exercises the
native torchvision operator. It creates a per-file SHA-256 inventory, exact
runtime package list and final installer checksum. No web server is launched.
Intermediate files stay in ignored `releases/` and are not source-control assets.

## Installation verification without launching TRACE

```powershell
.\releases\TRACE-Setup.exe /VERYSILENT /SUPPRESSMSGBOXES /NORESTART `
  /QA=1 /DIR="C:\path\to\QA установка\TRACE" /LOG="C:\path\qa-install.log"
.\.demo-venv\Scripts\python.exe -B installer/verify.py `
  "C:\path\to\QA установка\TRACE" --result releases/qa-install-result.json
```

`/QA=1` deliberately skips desktop/Start menu shortcuts, uninstaller registration
and post-install app launch. It still extracts the same payload and runs its
environment check. It must target a dedicated empty directory, not a normal
installation. The verifier checks every payload hash, resource relocation,
isolated imports despite invalid global Python paths, CPU native operators,
application-local Microsoft CRT loading, data isolation and launcher self-test.
It does not start an HTTP listener or browser.

A clean Windows machine/VM installation and normal interactive launch should
also be validated before public distribution. This local build is unsigned;
no code-signing certificate is configured.
