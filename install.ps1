# Tlav installer for Windows.
#
#   irm https://www.tlav.online/install.ps1 | iex
#
# Works in Windows PowerShell 5.1 and PowerShell 7, needs no git, and is not blocked by the
# default "running scripts is disabled" policy when run this way. Creates %USERPROFILE%\.tlav\venv
# and puts `tlav` on your PATH (in this window too, so you can type `tlav` straight away).
# Run it again any time: when Tlav is already installed it only updates (if there's a newer version).
$ErrorActionPreference = "Stop"
try { [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12 } catch {}

$TlavHome = if ($env:TLAV_HOME) { $env:TLAV_HOME } else { Join-Path $HOME ".tlav" }
$Source = if ($env:TLAV_SOURCE) { $env:TLAV_SOURCE } else { "https://github.com/ArhaanDev24/Tlav/archive/refs/heads/main.zip" }
$VersionUrl = if ($env:TLAV_VERSION_URL) { $env:TLAV_VERSION_URL } else { "https://raw.githubusercontent.com/ArhaanDev24/Tlav/main/tlav/__init__.py" }

function Say($text, $color = "Gray") { Write-Host $text -ForegroundColor $color }
function Fail($text) { Write-Host ""; Write-Host "  $text" -ForegroundColor Red; Write-Host ""; throw "Tlav was not installed." }

# A real Python 3.8+ (not the Microsoft Store shortcut, which only opens the Store).
function Find-Python {
  foreach ($cmd in @(@("py", "-3"), @("python"), @("python3"))) {
    if (-not (Get-Command $cmd[0] -ErrorAction SilentlyContinue)) { continue }
    $pre = @($cmd | Select-Object -Skip 1)
    try { $ok = & $cmd[0] @pre -c "import sys; print('ok' if sys.version_info >= (3, 8) else 'old')" 2>$null } catch { $ok = $null }
    if ($ok -eq "ok") { return ,$cmd }
  }
  return $null
}

function Scripts-Dir($venv) {
  if (Test-Path (Join-Path $venv "Scripts")) { Join-Path $venv "Scripts" } else { Join-Path $venv "bin" }
}

function First-Existing($dir, $names) {
  $names | ForEach-Object { Join-Path $dir $_ } | Where-Object { Test-Path $_ } | Select-Object -First 1
}

# `tlav` on PATH for new windows, and for this one right now.
function Add-ToPath($scripts) {
  try {
    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if (-not $userPath) { $userPath = "" }
    if (($userPath -split ";") -notcontains $scripts) {
      [Environment]::SetEnvironmentVariable("Path", (($userPath.TrimEnd(";") + ";" + $scripts).TrimStart(";")), "User")
    }
  } catch {}
  $now = [Environment]::GetEnvironmentVariable("PATH")
  if (($now -split [IO.Path]::PathSeparator) -notcontains $scripts) {
    [Environment]::SetEnvironmentVariable("PATH", $scripts + [IO.Path]::PathSeparator + $now)
  }
}

function Latest-Version {
  try {
    $text = (Invoke-WebRequest -UseBasicParsing -Uri $VersionUrl -TimeoutSec 10).Content
    if ($text -match '__version__\s*=\s*"([0-9][0-9.]*)"') { return $Matches[1] }
  } catch {}
  return $null
}

function Install-Tlav {
  Say ""
  $venv = Join-Path $TlavHome "venv"
  $scripts = Scripts-Dir $venv
  $here = if ($PSScriptRoot) { $PSScriptRoot } else { "" }
  $target = if ($here -and (Test-Path (Join-Path $here "pyproject.toml"))) { $here } else { $Source }

  # Already installed? Say so, and only download when there's a newer version.
  $updating = $false
  $vpy = First-Existing $scripts @("python.exe", "python")
  if ($vpy -and $target -eq $Source) {
    $have = $null
    try { $have = (& $vpy -c "import tlav; print(tlav.__version__)" 2>$null) } catch {}
    if ($LASTEXITCODE -eq 0 -and $have) {
      Say "  Tlav $have is already installed. Checking for updates..." "White"
      $latest = Latest-Version
      Add-ToPath $scripts
      if (-not $latest) {
        Say "  Couldn't check for updates right now (no internet?). Your Tlav still works: just type  tlav"
        return
      }
      if ([version]$latest -le [version]$have) {
        Say "  That's the newest version. Just type  tlav" "White"
        return
      }
      Say "  Tlav $latest is out. Updating..." "White"
      $updating = $true
    }
  }

  if (-not $updating) {
    Say "  Tlav: old PCs, new minds. Installing..." "White"
    $py = Find-Python
    if (-not $py -and (Get-Command winget -ErrorAction SilentlyContinue)) {
      Say "  Tlav needs Python 3.8 or newer, and it isn't installed yet."
      $answer = Read-Host "  Install Python 3.12 now with winget? [Y/n]"
      if ($answer -eq "" -or $answer -match "^[Yy]") {
        winget install -e --id Python.Python.3.12 --scope user --accept-package-agreements --accept-source-agreements
        $env:Path = [Environment]::GetEnvironmentVariable("Path", "User") + ";" + [Environment]::GetEnvironmentVariable("Path", "Machine")
        $py = Find-Python
      }
    }
    if (-not $py) {
      Fail ("Python 3.8+ is required. Get it from https://www.python.org/downloads/windows/`n" +
            "  (tick 'Add python.exe to PATH' in the installer), then run this command again.")
    }
    $pyExe = $py[0]; $pyPre = @($py | Select-Object -Skip 1)
    Say ("  Python:  " + (& $pyExe @pyPre -c "import sys; print(sys.version.split()[0])"))
    New-Item -ItemType Directory -Force -Path $TlavHome | Out-Null
    & $pyExe @pyPre -m venv $venv
    if ($LASTEXITCODE -ne 0) { Fail "Could not create Tlav's Python environment in $venv." }
    $scripts = Scripts-Dir $venv
    $vpy = First-Existing $scripts @("python.exe", "python")
  }

  Say "  Getting Tlav..."
  & $vpy -m pip install --quiet --disable-pip-version-check --upgrade --force-reinstall $target
  if ($LASTEXITCODE -ne 0) {
    if ($updating) {
      Fail ("The update didn't finish. If Tlav is open in another window, close it (and run  tlav stop ),`n" +
            "  then run this command again. Otherwise check your internet connection.")
    }
    Fail "Downloading or installing Tlav failed (see the message above). Check your internet connection and try again."
  }

  $tlav = First-Existing $scripts @("tlav.exe", "tlav")
  if (-not $tlav) { Fail "Tlav installed, but its command was not found in $scripts." }
  Add-ToPath $scripts

  Say ""
  if ($updating) {
    # the new version may use another AI engine build (computers in a cluster must match)
    & $tlav install-runtime --if-changed
    $now = (& $vpy -c "import tlav; print(tlav.__version__)")
    Say "  Updated to Tlav $now. Your models and settings are kept. Just type  tlav" "White"
    return
  }
  & $tlav welcome
  if ($LASTEXITCODE -ne 0) { Say "  Tlav is installed. Next, type:  tlav" "White" }
}

Install-Tlav
