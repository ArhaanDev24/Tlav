"""The person's real folder windows: Hands opens them side by side, finds the file in them, and the hand goes there.

The moving itself is done by files.py; this only shows it where it happens. Every system does it its own way (Windows:
Explorer through PowerShell, macOS: Finder through AppleScript, Linux: the desktop's file manager), and whatever a
system doesn't tell (where exactly a file's icon is, say) is simply left out: the job goes on all the same.
"""
import json
import os
import platform
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional


# ------------------------------------------------------------------ Windows

WINDOWS = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Add-Type -Namespace T -Name U -MemberDefinition '[DllImport("user32.dll")] public static extern bool SetProcessDPIAware(); [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h); [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr h, int n); [DllImport("user32.dll")] public static extern bool MoveWindow(IntPtr h, int x, int y, int w, int t, bool r);'
[void][T.U]::SetProcessDPIAware()
Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes, System.Windows.Forms
$sh = New-Object -ComObject Shell.Application
function Win($p) { foreach ($w in $sh.Windows()) { try { if ($w.Document.Folder.Self.Path -eq $p) { return $w } } catch {} } }
function Rect($h) { $r = [Windows.Automation.AutomationElement]::FromHandle([IntPtr]$h).Current.BoundingRectangle; @([int]$r.X, [int]$r.Y, [int]$r.Width, [int]$r.Height) }
[Console]::Out.WriteLine('{"ready":true}')
while ($null -ne ($line = [Console]::In.ReadLine())) {
  $out = @{}
  try {
    $q = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($line)) | ConvertFrom-Json
    $w = Win $q.folder
    if ($q.do -eq 'show') {
      if (-not $w) { $sh.Open($q.folder); $out.new = $true; for ($i = 0; $i -lt 60 -and -not $w; $i++) { Start-Sleep -Milliseconds 100; $w = Win $q.folder } }
      if ($w) { $h = [IntPtr]$w.HWND; $a = [Windows.Forms.Screen]::PrimaryScreen.WorkingArea; $n = [int]($a.Width / 2)
        [void][T.U]::ShowWindow($h, 9); $x = $a.X; if ($q.side) { $x += $n }; [void][T.U]::MoveWindow($h, $x + 20, $a.Y + 40, $n - 40, [int]($a.Height * .68), $true); [void][T.U]::SetForegroundWindow($h); $out.rect = Rect $w.HWND }
    } elseif ($q.do -eq 'spot' -and $w) {
      $it = $w.Document.Folder.ParseName($q.name)
      if ($it) { $w.Document.SelectItem($it, 1 + 4 + 8 + 16); Start-Sleep -Milliseconds 120
        $root = [Windows.Automation.AutomationElement]::FromHandle([IntPtr]$w.HWND)
        $kind = New-Object Windows.Automation.PropertyCondition([Windows.Automation.AutomationElement]::ControlTypeProperty, [Windows.Automation.ControlType]::ListItem)
        foreach ($e in $root.FindAll([Windows.Automation.TreeScope]::Descendants, $kind)) { if ($e.Current.Name -eq $q.name -or $e.Current.Name -eq $it.Name) { $r = $e.Current.BoundingRectangle
          if ($r.Width -gt 0) { $out.at = @([int]($r.X + [Math]::Min($r.Width / 2, 60)), [int]($r.Y + $r.Height / 2)) }; break } } }
      $out.rect = Rect $w.HWND
    } elseif ($q.do -eq 'close' -and $w) { $w.Quit() }
  } catch { $out.error = "$_" }
  [Console]::Out.WriteLine((ConvertTo-Json $out -Compress))
}
"""

LINUX = Path(__file__).with_name("desk_linux.py")            # run by the system's own Python, which knows the desktop

# ------------------------------------------------------------------ macOS

MAC_SHOW = '''on run a
  set p to POSIX file (item 1 of a) as alias
  tell application "Finder"
    set w to missing value
    repeat with v in Finder windows
      try
        if (target of v as alias) is p then set w to v
      end try
    end repeat
    set fresh to "0"
    if w is missing value then
      set w to make new Finder window to p
      set fresh to "1"
    end if
    set b to bounds of window of desktop
    set n to (item 3 of b) div 2
    set x to n * ((item 2 of a) as integer)
    set bounds of w to {x + 20, 60, x + n - 20, 60 + ((item 4 of b) * 0.66 as integer)}
    set index of w to 1
    activate
    set r to bounds of w
    return fresh & "," & (item 1 of r) & "," & (item 2 of r) & "," & ((item 3 of r) - (item 1 of r)) & "," & ((item 4 of r) - (item 2 of r))
  end tell
end run'''
MAC_SPOT = '''on run a
  tell application "Finder"
    select (POSIX file (item 1 of a) as alias)
    set r to bounds of Finder window 1
    set v to (current view of Finder window 1) as text
    set o to "0," & (item 1 of r) & "," & (item 2 of r) & "," & ((item 3 of r) - (item 1 of r)) & "," & ((item 4 of r) - (item 2 of r))
    try
      if v is "icon view" then
        set q to position of (POSIX file (item 1 of a) as alias)
        set o to o & "," & (item 1 of q) & "," & (item 2 of q)
      end if
    end try
    return o
  end tell
end run'''
MAC_CLOSE = '''on run a
  tell application "Finder" to close (every Finder window whose target is (POSIX file (item 1 of a) as alias))
end run'''


PATIENCE = 6                                          # seconds a job waits for the helper to wake up, once


class Desk:
    """show() opens a folder's real window; spot() says where a file is in it. Both give None when it can't be said."""

    def __init__(self):
        self.system, self.p, self.lines = platform.system(), None, queue.Queue()
        self.opened: List[str] = []
        self.off = self.late = self.ended = False
        self.skip = 0
        self.waking: Optional[threading.Thread] = None
        self.ready = threading.Event()
        self.stopped: Callable[[], bool] = lambda: False              # the job says when the person pressed Stop

    def warm(self) -> "Desk":
        """Wake the helper up now, in the background: on a slow PC PowerShell takes many seconds."""
        if self.system != "Darwin" and not self.off and not self.waking:
            self.waking = threading.Thread(target=self._wake, daemon=True)
            self.waking.start()
        return self

    def _wake(self) -> None:
        kw = {"creationflags": 0x08000000} if os.name == "nt" else {}
        if self.system == "Windows":
            cmd = ["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", WINDOWS]
        else:
            if not os.environ.get("DISPLAY") or os.environ.get("XDG_SESSION_TYPE") == "wayland":
                self.off = True                       # Wayland doesn't say where windows are
                return
            own = next((p for p in ("/usr/bin/python3.12", "/usr/bin/python3") if os.path.exists(p) and subprocess.run([p, "-c", "import gi"], stderr=subprocess.DEVNULL).returncode == 0), sys.executable)
            cmd = [own, str(LINUX)]
        try:
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, universal_newlines=True, encoding="utf-8", **kw)
        except OSError:
            self.off = True
            return
        self.p = p
        if self.ended:                                # the job was over before it woke up
            return self._end()
        for line in p.stdout:
            if not self.ready.is_set() and '"ready"' in line:
                self.ready.set()
            else:
                self.lines.put(line)
        self.off = True
        self.lines.put(None)

    def _answer(self, seconds: float) -> Optional[dict]:
        end = time.time() + seconds
        while time.time() < end and not self.stopped():
            try:
                line = self.lines.get(timeout=.1)
                if line and self.skip:
                    self.skip -= 1                    # an answer from before Stop
                    continue
                return json.loads(line) if line else None
            except queue.Empty:
                continue
            except ValueError:
                return None
        return None

    def _call(self, **q) -> dict:
        import base64
        self.warm()
        end = time.time() + (0 if self.late else PATIENCE)
        while not self.ready.is_set() and not self.off and time.time() < end and not self.stopped():
            self.ready.wait(.1)
        if self.off or not self.ready.is_set():
            self.late = True                          # not awake yet: this step goes on without it, a later one may have it
            return {}
        try:
            self.p.stdin.write(base64.b64encode(json.dumps(q).encode()).decode() + "\n")
            self.p.stdin.flush()
            got = self._answer(12)
        except (OSError, ValueError, AttributeError):
            got = None
        if got is None and self.stopped():
            self.skip += 1
        elif got is None:
            self.off = True                           # it hangs or is gone: on without it
            self._end()
        return got or {}

    def _mac(self, script: str, *a) -> Dict:
        try:
            r = subprocess.run(["osascript", "-e", script] + [str(x) for x in a], capture_output=True, text=True, timeout=20)
            n = [int(float(x)) for x in r.stdout.strip().split(",")] if r.returncode == 0 and r.stdout.strip() else []
        except (OSError, ValueError, subprocess.TimeoutExpired):
            n = []
        if not n:
            if script == MAC_SHOW:
                self.off = True                       # the person didn't allow Tlav to ask Finder: fine
            return {}
        out: Dict = {"new": n[0] == 1, "rect": n[1:5]}
        if len(n) == 7:                               # counted from inside the window
            out["at"] = [n[1] + n[5], n[2] + n[6] + 52]
        return out

    def show(self, folder: Path, right: bool = False) -> Optional[dict]:
        """Open the folder's window on the left or right half of the screen. Returns where its middle is."""
        if self.off:
            return None
        f = str(folder)
        got = self._mac(MAC_SHOW, f, int(right)) if self.system == "Darwin" else self._call(do="show", folder=f, side=int(right))
        if got.get("new"):
            self.opened.append(f)
        return self._middle(got)

    def spot(self, file: Path) -> Optional[dict]:
        """Where a file is on the screen: its icon when the system says, else the middle of its folder's window."""
        if self.off:
            return None
        got = self._mac(MAC_SPOT, file) if self.system == "Darwin" else self._call(do="spot", folder=str(file.parent), name=file.name)
        if got.get("at"):
            return {"sx": got["at"][0], "sy": got["at"][1], "d": 1, "sure": True}
        return self._middle(got)

    @staticmethod
    def _middle(got: dict) -> Optional[dict]:
        r = got.get("rect")
        return {"sx": r[0] + r[2] // 2, "sy": r[1] + r[3] // 2, "d": 1} if r and r[2] > 0 else None

    def close(self, keep: Optional[Path] = None) -> None:
        """Close the windows Hands opened, except the one with the result."""
        self.stopped = lambda: False                  # (also after Stop: its own windows are closed)
        for f in self.opened:
            if keep is None or f != str(keep):
                self._mac(MAC_CLOSE, f) if self.system == "Darwin" else self._call(do="close", folder=f)
        self.opened = []
        self._end()

    def _end(self) -> None:
        self.ended, p, self.p = True, self.p, None
        if p:
            try:
                p.stdin.close()
                p.wait(2)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                p.kill()


