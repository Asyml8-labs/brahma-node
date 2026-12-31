# Install a Brahma node on this Windows machine (x64 or arm64, no GPU needed): the Windows
# counterpart of install.sh, for developers and testers working from a checkout.
#
#   powershell -ExecutionPolicy Bypass -File install.ps1                from a checkout of the repository
#   powershell -ExecutionPolicy Bypass -File install.ps1 -Model NAME    another library model; default minicpm5-15b (10.5 GB download),
#                                                                        or marco-nano (8.9 GB) with under 16 GB of memory
#     -LocalOnly       this machine only: no LAN port, no automatic LAN mesh (the default listens on the LAN)
#     -NoService       install the CLI only; run with: brahma run
#     -Editable        developer install: the node runs this checkout's code
#     -Report          tell asyml8.com this install worked (opt-in; also BRAHMA_REPORT_INSTALL=1): sends a random
#                      install id, OS, CPU type, model preset, Brahma version and timezone name (not with BRAHMA_GEO=off). Never your
#                      IP-derived location, files or prompts.
#     -Invite CODE     the invite code from your beta approval email: sends the same report, with the code
#
# What it does, all inside %LOCALAPPDATA%\Brahma (or BRAHMA_HOME; nothing system-wide, no admin rights):
#   1. installs uv (a pinned, checksum-verified version) if missing, and a Python 3.12 virtualenv in <home>\venv
#   2. installs Brahma and its dependencies into that virtualenv, hash-checked against requirements-voice.lock,
#      and builds its Rust data plane (brahma-expertd and the native module), with a pinned,
#      checksum-verified rustup in <home> if needed (Rust on Windows also needs the Microsoft C++ Build Tools)
#   3. puts a `mybrahma` command in <home>\bin, also as `brahma`
#   4. downloads the model from the Brahma model library if it is not here yet
#   5. writes <home>\config.json and starts the node as a login task (Task Scheduler, task BrahmaNode)
[CmdletBinding()]
param(
  [string]$Model = "",
  [switch]$Lan,                # the default now; kept for old scripts
  [switch]$LocalOnly,
  [switch]$NoService,
  [switch]$Editable,
  [string]$Source = "",
  [switch]$Report,
  [string]$Invite = $env:BRAHMA_INVITE
)
$ErrorActionPreference = "Stop"
# (not a param default: Windows PowerShell 5.1 leaves $PSScriptRoot empty there)
if (-not $Source) { $Source = Split-Path -Parent $MyInvocation.MyCommand.Path }
$ProgressPreference = "SilentlyContinue"            # Invoke-WebRequest is many times slower with the bar
if ($env:BRAHMA_REPORT_INSTALL) { $Report = $true }
if ($Invite) { $Report = $true }

$BrahmaHome = if ($env:BRAHMA_HOME) { $env:BRAHMA_HOME } else { Join-Path $env:LOCALAPPDATA "Brahma" }
# absolute: a relative BRAHMA_HOME would point somewhere else after Push-Location $BrahmaHome below
$BrahmaHome = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($BrahmaHome)
$env:BRAHMA_HOME = $BrahmaHome
$env:PYTHONUTF8 = "1"                                # Brahma's text files are UTF-8 (docs/windows.md)
function Say([string]$m) { Write-Host "==> $m" -ForegroundColor Yellow }
function Check([string]$what) { if ($LASTEXITCODE -ne 0) { throw "$what failed (exit code $LASTEXITCODE)" } }
function Sha256([string]$path) { (Get-FileHash -Algorithm SHA256 -LiteralPath $path).Hash.ToLower() }

# Rust links the data plane with the Microsoft C++ linker, which a fresh Windows does not have. Checked
# before anything is downloaded, with vswhere (installed with every Visual Studio and the Build Tools), which is
# how Rust finds the linker too. A link.exe on PATH proves nothing: Git's Unix tools ship a GNU one.
$VsWhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
$HasCpp = (Test-Path -LiteralPath $VsWhere) -and
  [bool](& $VsWhere -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath)
if (-not $HasCpp) {
  Write-Host "Brahma needs the Microsoft C++ Build Tools first. Run this, then .\install.ps1 again:"
  Write-Host ""
  Write-Host '    winget install --id Microsoft.VisualStudio.2022.BuildTools --override "--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"'
  exit 1
}

$NewHome = -not (Test-Path -LiteralPath $BrahmaHome)
New-Item -ItemType Directory -Force -Path $BrahmaHome, (Join-Path $BrahmaHome "bin") | Out-Null
# The home holds the node's identity key and config. A custom BRAHMA_HOME would inherit its parent's ACL, so
# keep it to this user, SYSTEM and Administrators (by SID: the group names are localized). An existing folder
# may also carry explicit grants: the broad groups (Users, Everyone, Authenticated Users) are removed, and any
# other account still listed stops the install rather than leave the key readable to it, as does an owner other
# than this user, SYSTEM or Administrators (an owner can always change the ACL back). Those checks run first, so
# a folder the install refuses keeps its ACL as it was.
if ($NewHome -or $BrahmaHome -ne (Join-Path $env:LOCALAPPDATA "Brahma")) {
  $Me = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value
  # explicit entries only (the inherited ones go with /inheritance:r); kept, or removed by the icacls below
  $Keep = @($Me, "S-1-5-18", "S-1-5-32-544", "S-1-5-32-545", "S-1-1-0", "S-1-5-11")
  $Acl = Get-Acl -LiteralPath $BrahmaHome
  $Owner = $Acl.GetOwner([Security.Principal.SecurityIdentifier]).Value
  if (@($Me, "S-1-5-18", "S-1-5-32-544") -notcontains $Owner) {
    throw "$BrahmaHome is owned by $Owner, who could give itself access again. Choose a BRAHMA_HOME you created, or take ownership (takeown /f `"$BrahmaHome`"), then run install.ps1 again."
  }
  $Others = @($Acl.GetAccessRules($true, $false, [Security.Principal.SecurityIdentifier]) |
    Where-Object { $_.AccessControlType -eq "Allow" -and $Keep -notcontains $_.IdentityReference.Value } |
    ForEach-Object { $_.IdentityReference.Value })
  if ($Others) {
    throw "$BrahmaHome also gives access to $($Others -join ', '). Remove those entries (icacls $BrahmaHome /remove:g *SID) or choose another BRAHMA_HOME, then run install.ps1 again."
  }
  & icacls $BrahmaHome /inheritance:r /grant:r "*${Me}:(OI)(CI)F" "*S-1-5-18:(OI)(CI)F" "*S-1-5-32-544:(OI)(CI)F" | Out-Null
  Check "Restricting access to $BrahmaHome (icacls)"
  & icacls $BrahmaHome /remove:g "*S-1-5-32-545" "*S-1-1-0" "*S-1-5-11" | Out-Null
  Check "Removing Users, Everyone and Authenticated Users from $BrahmaHome (icacls)"
}

# A pinned uv, its installer checked against the digest of the reviewed copy before it runs. It installs
# into %USERPROFILE%\.local\bin and, with UV_NO_MODIFY_PATH, leaves your PATH alone.
$UvVersion = "0.12.23"
$UvInstallerSha256 = "536e6ebe00d41efc96b0ab1121bf6f969b0e9cbd88d1e19cfd09e63722e96160"
$UvDir = Join-Path $env:USERPROFILE ".local\bin"
$uv = (Get-Command uv -ErrorAction SilentlyContinue).Source
if (-not $uv -and (Test-Path -LiteralPath (Join-Path $UvDir "uv.exe"))) { $uv = Join-Path $UvDir "uv.exe" }
if (-not $uv) {
  Say "Installing uv $UvVersion (Python package manager) into $UvDir"
  $ps1 = Join-Path ([IO.Path]::GetTempPath()) "uv-install-$UvVersion.ps1"
  Invoke-WebRequest -UseBasicParsing "https://astral.sh/uv/$UvVersion/install.ps1" -OutFile $ps1
  if ((Sha256 $ps1) -ne $UvInstallerSha256) {
    Remove-Item -LiteralPath $ps1
    throw "The uv $UvVersion installer does not match the expected checksum; not running it. Install uv yourself (https://docs.astral.sh/uv/) and run install.ps1 again."
  }
  $env:UV_NO_MODIFY_PATH = "1"; $env:UV_INSTALL_DIR = $UvDir
  & powershell -NoProfile -ExecutionPolicy Bypass -File $ps1; Check "the uv installer"
  Remove-Item -LiteralPath $ps1
  $uv = Join-Path $UvDir "uv.exe"
}

Say "Creating Python 3.12 environment in $BrahmaHome\venv"
& $uv venv --quiet --allow-existing --python 3.12 (Join-Path $BrahmaHome "venv"); Check "uv venv"
$Py = Join-Path $BrahmaHome "venv\Scripts\python.exe"

Say "Installing Brahma from $Source"
# The lock pins torch's CPU build for every platform but macOS, from the PyTorch CPU index.
$Extra = @("--extra-index-url", "https://download.pytorch.org/whl/cpu", "--index-strategy", "unsafe-best-match")
$EditArg = @(); if ($Editable) { $EditArg = @("-e") }
# Every dependency at the version and hash the release was tested with, so a package published after
# the release, or a swapped file on an index, is never installed. requirements-voice.lock is
# requirements.lock plus the `voice` extra, so the chat's microphone and speaker work on a fresh install.
& $uv pip install --quiet --python $Py --no-deps --require-hashes @Extra -r (Join-Path $Source "requirements-voice.lock"); Check "installing requirements-voice.lock"
# Brahma itself is built without build isolation, with the hash-checked setuptools the lock installed.
& $uv pip install --quiet --python $Py --no-deps --no-build-isolation --reinstall-package brahma-mesh @EditArg $Source; Check "installing Brahma"

# Brahma's Rust data plane (native/), as install.sh builds it: brahma-expertd, which serves this node's experts
# to the mesh, and brahma._native, which sends this node's expert calls and holds its native kernels. Every
# expert call between machines goes through them, so the install stops if they do not build. Where no Rust
# toolchain is found, a pinned rustup-init (checksum-verified) installs one inside <home>, without touching
# your PATH; the toolchain version is native\rust-toolchain.toml's. brahma-expertd.exe is copied into the
# virtualenv's Scripts folder, where the node looks for it (controlclient.find_binary). maturin (the Rust-to-Python
# wheel builder) is installed hash-checked from native\maturin.lock into a throwaway virtualenv, used once
# and removed.
$RustupVersion = "1.29.3"
$RustupSha256 = @{
  "x86_64-pc-windows-msvc"  = "38027d51d69a5d05493627a0634dbea52d6cd793c8f072d2373d3f4163eec7db"
  "aarch64-pc-windows-msvc" = "407e0d72f81d26a01f9d032b8317908cbb2917ba22765474b682b41390792ad9"
}
function Install-Rust {
  $triple = if ($env:PROCESSOR_ARCHITECTURE -eq "ARM64") { "aarch64-pc-windows-msvc" } else { "x86_64-pc-windows-msvc" }
  $dir = Join-Path ([IO.Path]::GetTempPath()) ("rustup-" + [guid]::NewGuid())
  New-Item -ItemType Directory -Path $dir | Out-Null
  $init = Join-Path $dir "rustup-init.exe"
  try {
    Invoke-WebRequest -UseBasicParsing "https://static.rust-lang.org/rustup/archive/$RustupVersion/$triple/rustup-init.exe" -OutFile $init
    if ((Sha256 $init) -ne $RustupSha256[$triple]) { Write-Host "    rustup-init $RustupVersion does not match the expected checksum; not running it."; return $false }
    & $init -y --quiet --profile minimal --default-toolchain none --no-modify-path | Out-Host   # keep its output out of the return value
    return ($LASTEXITCODE -eq 0)
  } catch { Write-Host "    $_"; return $false } finally { Remove-Item -LiteralPath $dir -Recurse -Force -ErrorAction SilentlyContinue }
}
if (-not $env:RUSTUP_HOME) { $env:RUSTUP_HOME = Join-Path $BrahmaHome "rustup" }
if (-not $env:CARGO_HOME) { $env:CARGO_HOME = Join-Path $BrahmaHome "cargo" }
$cargoBin = Join-Path $env:CARGO_HOME "bin"
if (-not (Get-Command cargo -ErrorAction SilentlyContinue) -and -not (Test-Path -LiteralPath (Join-Path $cargoBin "cargo.exe"))) {
  Say "Installing Rust (rustup $RustupVersion, checksum-verified) into $BrahmaHome for the data plane"
  if (-not (Install-Rust)) { throw "Rust did not install, and Brahma's data plane needs it. Install Rust (https://rustup.rs) and run install.ps1 again." }
}
if (Test-Path -LiteralPath (Join-Path $cargoBin "cargo.exe")) { $env:PATH = "$cargoBin;$env:PATH" }
$BuildHint = "(see the cargo output above; Rust on Windows needs the Microsoft C++ Build Tools: https://visualstudio.microsoft.com/visual-cpp-build-tools/, workload 'Desktop development with C++')"
Say "Building Brahma's Rust data plane"
Push-Location -LiteralPath (Join-Path $Source "native")
try {
  & cargo build --quiet --release -p brahma-dataplane --bin brahma-expertd
  if ($LASTEXITCODE -ne 0) { throw "brahma-expertd did not build $BuildHint" }
} finally { Pop-Location }
$Target = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $Source "native\target" }
# where controlclient.find_binary looks: the interpreter's own folder (venv\Scripts)
Copy-Item -Force -LiteralPath (Join-Path $Target "release\brahma-expertd.exe") -Destination (Join-Path (Split-Path -Parent $Py) "brahma-expertd.exe")
$wheels = Join-Path ([IO.Path]::GetTempPath()) ("brahma-wheels-" + [guid]::NewGuid())
try {
  & $uv venv --quiet --python $Py (Join-Path $wheels "maturin-venv"); Check "creating the maturin virtualenv"
  $mpy = Join-Path $wheels "maturin-venv\Scripts\python.exe"
  & $uv pip install --quiet --python $mpy --require-hashes -r (Join-Path $Source "native\maturin.lock"); Check "installing maturin (native\maturin.lock)"
  Push-Location -LiteralPath (Join-Path $Source "native")
  try {
    $env:PYO3_PYTHON = $Py
    & (Join-Path $wheels "maturin-venv\Scripts\maturin.exe") build --quiet --release -m (Join-Path $Source "native\py\Cargo.toml") -i $Py -o $wheels
    if ($LASTEXITCODE -ne 0) { throw "brahma._native did not build $BuildHint" }
  } finally { Pop-Location }
  $whl = Get-ChildItem -LiteralPath $wheels -Filter "brahma_native-*.whl" | Select-Object -First 1
  if (-not $whl) { throw "brahma._native did not build: maturin left no wheel $BuildHint" }
  & $uv pip install --quiet --python $Py --no-deps --reinstall $whl.FullName; Check "installing brahma._native"
  if ($Editable) {
    # an editable install imports brahma from the checkout, so the module goes next to it there
    & $Py -c "import sys, zipfile; z = zipfile.ZipFile(sys.argv[1]); [z.extract(n, sys.argv[2]) for n in z.namelist() if n.startswith('brahma/_native')]" $whl.FullName $Source
    Check "copying brahma._native into the checkout"
  }
} finally { Remove-Item -LiteralPath $wheels -Recurse -Force -ErrorAction SilentlyContinue }
# -I: not the checkout's brahma (the current directory), the one just installed
& $Py -I -c "from brahma import _native; ok, msg = _native.self_check(); print('    native kernels:', msg)"

# The command: <home>\bin\mybrahma.cmd runs the virtualenv's mybrahma.exe (no Python on your PATH), and so does
# brahma.cmd, the name the help texts and docs still give.
$Brahma = Join-Path $BrahmaHome "venv\Scripts\mybrahma.exe"
foreach ($name in "mybrahma", "brahma") {
  Set-Content -Encoding ascii -LiteralPath (Join-Path $BrahmaHome "bin\$name.cmd") -Value "@`"$Brahma`" %*"
}

if (-not $Model) { $Model = & $Py -c "from brahma.cli import default_model; print(default_model())" }
Say "Checking the model ($Model)"
# (no double quotes inside python -c: Windows PowerShell 5.1 strips them from native arguments)
$Dir = & $Py -c "import sys; from brahma.cli import PRESETS; print(PRESETS.get(sys.argv[1], {}).get('dir', ''))" $Model
if ($Dir -and -not (Test-Path -LiteralPath (Join-Path $BrahmaHome "models\$Dir\arch.json"))) {
  $converted = Join-Path $Source "models\converted\$Dir"
  if (Test-Path -LiteralPath (Join-Path $converted "arch.json")) {
    Say "Copying the converted model from the checkout"
    New-Item -ItemType Directory -Force -Path (Join-Path $BrahmaHome "models") | Out-Null
    Copy-Item -LiteralPath $converted -Destination (Join-Path $BrahmaHome "models") -Recurse -Force
  } else {
    Say "Downloading $Model from the Brahma model library (a few minutes)"
    & $Brahma models add $Model; Check "brahma models add"
  }
}

Push-Location -LiteralPath $BrahmaHome
try {
  $initArgs = @("init", "--model", $Model); if ($LocalOnly) { $initArgs += "--local-only" } elseif ($Lan) { $initArgs += "--lan" }
  & $Brahma @initArgs; Check "brahma init"
} finally { Pop-Location }

if (-not $NoService) {
  & $Brahma service install; Check "brahma service install"
  Say "Waiting for the node to start (it profiles this machine first)"
  for ($i = 0; $i -lt 90; $i++) {
    & $Brahma status *> $null
    if ($LASTEXITCODE -eq 0) { break }
    Start-Sleep -Seconds 2
  }
  & $Brahma status
}

# Opt-in install report (supabase/analytics.sql, public.record_install). Only with -Report.
$ReportUrl = "https://objcclsdpubwjwmkltsr.supabase.co/rest/v1/rpc/record_install"
$ReportKey = "sb_publishable_CENphzjLZjXgnANvi3qr1Q_jQo4VIpy"
if ($Report) {
  $idFile = Join-Path $BrahmaHome "install_id"
  $evt = "install"
  if (Test-Path -LiteralPath $idFile) { $evt = "upgrade" } else { & $Py -c "import uuid; print(uuid.uuid4())" | Set-Content -Encoding ascii -LiteralPath $idFile }
  $reportPy = Join-Path ([IO.Path]::GetTempPath()) ("brahma-report-" + [guid]::NewGuid() + ".py")
  Set-Content -Encoding utf8 -LiteralPath $reportPy -Value @'
import json, platform, sys
from brahma import version
from brahma.netmap import shared_timezone
event, model, iid, invite = sys.argv[1:5]
p = {"install_id": iid, "event": event, "os": platform.system(), "arch": platform.machine(),
     "model": model, "version": version.__version__, "tz": shared_timezone() or ""}
if invite.strip():
    p["invite"] = invite.strip()[:32]
print(json.dumps({"p": p}))
'@
  $body = & $Py $reportPy $evt $Model (Get-Content -LiteralPath $idFile -Raw).Trim() "$Invite "   # the space keeps an empty code an argument
  Remove-Item -LiteralPath $reportPy
  Say "Reporting this install to asyml8.com: $body"
  try {
    Invoke-RestMethod -Method Post -TimeoutSec 6 -Uri $ReportUrl -Headers @{ apikey = $ReportKey } -ContentType "application/json" -Body $body | Out-Null
    Say "Thanks: install reported."
  } catch { Say "Couldn't report the install (offline?); nothing else was affected." }
}

$binDir = Join-Path $BrahmaHome "bin"
if (-not (($env:PATH -split ";") -contains $binDir)) {
  Say "Add $binDir to your PATH to use the brahma command (Settings > System > About > Advanced system settings > Environment Variables)."
}
Say "Done. Chat: brahma open    Explorer: brahma open explore    Help: brahma --help"
