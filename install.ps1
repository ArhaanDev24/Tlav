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

# `stable` is the newest version that passed every test on Linux, macOS and Windows
$TlavHome = if ($env:TLAV_HOME) { $env:TLAV_HOME } else { Join-Path $HOME ".tlav" }
$Source = if ($env:TLAV_SOURCE) { $env:TLAV_SOURCE } else { "https://github.com/ArhaanDev24/Tlav/archive/refs/heads/stable.zip" }
$VersionUrl = if ($env:TLAV_VERSION_URL) { $env:TLAV_VERSION_URL } else { "https://raw.githubusercontent.com/ArhaanDev24/Tlav/stable/tlav/__init__.py" }

function Say($text, $color = "Gray") { Write-Host $text -ForegroundColor $color }
function Fail($text) { Write-Host ""; Write-Host "  $text" -ForegroundColor Red; Write-Host ""; throw "Tlav was not installed." }

# Tlav's look: an orange square that moves while it works, a green one when a step is done.
# (Characters built from their codes, so the way this script is downloaded can't garble them.)
$Log = Join-Path ([IO.Path]::GetTempPath()) "tlav-install.log"
$Square = [string][char]0x25A0
$Frames = @([string][char]0x259D, [string][char]0x2597, [string][char]0x2596, [string][char]0x2598)
$Fancy = $true
try { if ([Console]::IsOutputRedirected) { $Fancy = $false } } catch {}

function Clear-Line {
  if (-not $Fancy) { return }
  $w = 80
  try { $w = [Math]::Max(20, [Console]::WindowWidth - 1) } catch {}
  Write-Host ("`r" + (" " * $w) + "`r") -NoNewline
}

function Done($label, $note) {
  Clear-Line
  Write-Host "  " -NoNewline
  Write-Host $Square -ForegroundColor Green -NoNewline
  Write-Host (" " + $label.PadRight(18) + " ") -NoNewline
  Write-Host $note -ForegroundColor Gray
}

function Quote-Arg([string]$a) {
  if ($a -match '[\s"]') { return '"' + ($a -replace '"', '\"') + '"' }
  return $a
}

# Run a program quietly (its output goes to the log) while a square moves and the seconds count.
# Returns the program's exit code.
function Run-Step($label, $note, [string]$file, [string[]]$arguments) {
  $psi = New-Object System.Diagnostics.ProcessStartInfo
  $psi.FileName = $file
  $psi.Arguments = (($arguments | ForEach-Object { Quote-Arg $_ }) -join " ")
  $psi.UseShellExecute = $false
  $psi.RedirectStandardOutput = $true
  $psi.RedirectStandardError = $true
  $psi.CreateNoWindow = $true
  if (-not $Fancy) { Say "  ${label}: $note..." }
  $p = [System.Diagnostics.Process]::Start($psi)
  $out = $p.StandardOutput.ReadToEndAsync()
  $err = $p.StandardError.ReadToEndAsync()
  $sw = [System.Diagnostics.Stopwatch]::StartNew()
  $i = 0
  while (-not $p.HasExited) {
    if ($Fancy) {
      Write-Host "`r  " -NoNewline
      Write-Host $Frames[$i % 4] -ForegroundColor DarkYellow -NoNewline
      Write-Host (" " + $label.PadRight(18) + " ") -NoNewline
      Write-Host ("$note  " + [int]$sw.Elapsed.TotalSeconds + "s   ") -ForegroundColor DarkGray -NoNewline
    }
    Start-Sleep -Milliseconds 140
    $i++
  }
  $p.WaitForExit()
  try { Add-Content -Path $Log -Value ($out.Result + $err.Result) } catch {}
  Clear-Line
  if ($p.ExitCode -ne 0) {
    try { Get-Content -Path $Log -Tail 15 | ForEach-Object { Write-Host "    $_" -ForegroundColor DarkGray } } catch {}
  }
  return $p.ExitCode
}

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
  try { Set-Content -Path $Log -Value "" } catch {}
  Say ""
  Write-Host "  " -NoNewline
  Write-Host $Square -ForegroundColor DarkYellow -NoNewline
  Write-Host " Tlav" -ForegroundColor White -NoNewline
  Write-Host "  old PCs, new minds" -ForegroundColor DarkGray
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
      Done "Installed" "Tlav $have"
      $latest = Latest-Version
      # (on a PC that blocks unsigned programs, `tlav` is Tlav's own tlav.cmd: see below)
      if (Test-Path (Join-Path $TlavHome "bin\tlav.cmd")) { Add-ToPath (Join-Path $TlavHome "bin") } else { Add-ToPath $scripts }
      if (-not $latest) {
        Say "  Couldn't check for updates right now (no internet?). Your Tlav still works: just type  tlav"
        return
      }
      if ([version]$latest -le [version]$have) {
        Done "Up to date" "that's the newest version. Just type  tlav"
        return
      }
      $updating = $true
    }
  }

  if (-not $updating) {
    # AI models need a 64-bit Windows
    if ($env:PROCESSOR_ARCHITECTURE -eq "x86" -and -not $env:PROCESSOR_ARCHITEW6432) {
      Fail "This computer runs a 32-bit Windows. AI models need a 64-bit Windows (most PCs from 2008 on can run one)."
    }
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
      $win7 = [Environment]::OSVersion.Version -lt [version]"6.2"
      Fail ("Python 3.8+ is required. Get it from https://www.python.org/downloads/windows/`n" +
            $(if ($win7) { "  (Windows 7: Python 3.8.10 is the newest that runs on it)`n" } else { "" }) +
            "  (tick 'Add python.exe to PATH' in the installer), then run this command again.")
    }
    $pyExe = $py[0]; $pyPre = @($py | Select-Object -Skip 1)
    Done "Python" (& $pyExe @pyPre -c "import sys; print(sys.version.split()[0])")
    New-Item -ItemType Directory -Force -Path $TlavHome | Out-Null
    $code = Run-Step "Tlav's space" "making a private Python environment" $pyExe (@($pyPre) + @("-m", "venv", $venv))
    if ($code -ne 0) { Fail "Could not create Tlav's Python environment in $venv (details: $Log)." }
    Done "Tlav's space" $TlavHome
    $scripts = Scripts-Dir $venv
    $vpy = First-Existing $scripts @("python.exe", "python")
  }

  $what = if ($updating) { "updating to $latest" } else { "downloading and installing" }
  $code = Run-Step "Getting Tlav" $what $vpy @("-m", "pip", "install", "--quiet", "--disable-pip-version-check", "--upgrade", "--force-reinstall", $target)
  if ($code -ne 0) {
    if ($updating) {
      Fail ("The update didn't finish. If Tlav is open in another window, close it (and run  tlav stop ),`n" +
            "  then run this command again. Otherwise check your internet connection.")
    }
    Fail "Downloading or installing Tlav failed (details: $Log). Check your internet connection and try again."
  }
  Done "Getting Tlav" ("Tlav " + (& $vpy -c "import tlav; print(tlav.__version__)"))

  # The `tlav` command. pip makes a small tlav.exe for it, but that program isn't signed, and Windows
  # with Smart App Control (or a company's app-control policy) refuses to start unsigned programs:
  # "An Application Control policy has blocked this file". Python itself is signed, so on such a PC
  # `tlav` becomes a tiny tlav.cmd that starts Tlav through Python instead.
  $bin = Join-Path $TlavHome "bin"
  $shim = Join-Path $bin "tlav.cmd"
  $tlav = First-Existing $scripts @("tlav.exe", "tlav")
  $blocked = Test-Path $shim                     # chosen by an earlier install: keep it
  if (-not $blocked) {
    if (-not $tlav) { $blocked = $true }
    else {
      try { & $tlav --version *> $null; if ($LASTEXITCODE -ne 0) { $blocked = $true } } catch { $blocked = $true }
    }
  }
  if ($blocked) {
    New-Item -ItemType Directory -Force -Path $bin | Out-Null
    # (the path from the script's own folder, %~dp0: a user folder like C:\Users\José can't be written in ASCII)
    $fromBin = $vpy.Substring($TlavHome.TrimEnd("\", "/").Length).TrimStart("\", "/")
    Set-Content -Path $shim -Encoding ASCII -Value ("@`"%~dp0..\" + $fromBin + "`" -m tlav %*")
    # tlav.cmd must be found before the blocked tlav.exe: Tlav's bin folder on PATH, its Scripts folder off it
    try {
      $userPath = [Environment]::GetEnvironmentVariable("Path", "User"); if (-not $userPath) { $userPath = "" }
      $parts = @($userPath -split ";" | Where-Object { $_ -and $_ -ne $scripts -and $_ -ne $bin })
      [Environment]::SetEnvironmentVariable("Path", ((@($bin) + $parts) -join ";"), "User")
    } catch {}
    $nowParts = @($env:PATH -split [IO.Path]::PathSeparator | Where-Object { $_ -and $_ -ne $scripts -and $_ -ne $bin })
    $env:PATH = ((@($bin) + $nowParts) -join [IO.Path]::PathSeparator)
    Done "Command" "tlav, started through Python (this PC only runs signed programs)"
    Say "  Windows on this PC blocks programs that aren't signed (Smart App Control, or your" "DarkGray"
    Say "  organisation's policy). Tlav itself works. If its AI engine is blocked too, Tlav will say so." "DarkGray"
  } else {
    Add-ToPath $scripts
    Done "Command" "tlav is ready in this window and in new ones"
  }

  # Next steps go through Python, which runs wherever pip just did
  Say ""
  if ($updating) {
    # the new version may use another AI engine build (computers in a cluster must match)
    & $vpy -m tlav install-runtime --if-changed
    Done "Updated" "your models and settings are kept. Just type  tlav"
    return
  }
  & $vpy -m tlav welcome
  if ($LASTEXITCODE -ne 0) { Say "  Tlav is installed. Next, type:  tlav" "White" }
}

Install-Tlav
