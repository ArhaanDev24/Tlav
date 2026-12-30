"""Start Tlav automatically at login, turning an old PC into an always-on AI box.

macOS: a launchd agent in ~/Library/LaunchAgents
Linux: a systemd --user unit (+ `loginctl enable-linger` hint to run without login)
Windows: a Task Scheduler task that runs at logon
"""

import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

LABEL = "com.tlav.{role}"


def _command(role: str, host: Optional[str], port: Optional[int], far: bool = False) -> List[str]:
    base = [sys.executable, "-m", "tlav"]
    if role == "flows":           # Tlav Workflows, without a window (pythonw has none on Windows)
        quiet = Path(sys.executable).with_name("pythonw.exe")
        return [str(quiet) if os.name == "nt" and quiet.exists() else sys.executable, "-m", "tlav", "workflows", "--no-browser"]
    if role == "worker":
        return base + ["worker"] + (["--remote"] if far else []) + (["--port", str(port)] if port else [])
    if far:       # the private network's address is looked up at each start
        return base + ["run", "--no-browser", "--foreground", "--remote", "--port", str(port)]
    return base + ["run", "--no-browser", "--foreground", "--host", host, "--port", str(port)]


def _paths(role: str) -> dict:
    home = Path.home()
    return {
        "Darwin": home / "Library" / "LaunchAgents" / f"{LABEL.format(role=role)}.plist",
        "Linux": home / ".config" / "systemd" / "user" / f"tlav-{role}.service",
    }


def launchd_plist(role: str, cmd: List[str], log_dir: Path) -> str:
    from xml.sax.saxutils import escape   # a path with & or < would make the file unreadable
    args = "\n".join(f"    <string>{escape(a)}</string>" for a in cmd)
    env = "".join(f"    <key>{k}</key><string>{escape(v)}</string>\n" for k, v in os.environ.items()
                  if v and k in ("TLAV_HOME", "HF_TOKEN", "PATH"))
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>{LABEL.format(role=role)}</string>
  <key>ProgramArguments</key>
  <array>
{args}
  </array>
  <key>EnvironmentVariables</key>
  <dict>
{env}  </dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict>
  <key>ThrottleInterval</key><integer>10</integer>
  <key>StandardOutPath</key><string>{escape(str(log_dir / f'service-{role}.log'))}</string>
  <key>StandardErrorPath</key><string>{escape(str(log_dir / f'service-{role}.log'))}</string>
</dict>
</plist>
"""


def refresh() -> None:
    """A login item made by an older Tlav started the model again right after `tlav stop`, for ever: bring
    its file up to date (macOS reads it at the next login)."""
    if platform.system() != "Darwin":
        return
    for role in ("server", "worker"):
        path = _paths(role)["Darwin"]
        try:
            text = path.read_text(encoding="utf-8")
            new = text.replace("<key>KeepAlive</key><true/>",
                               "<key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict>")
            if new != text:
                _write_private(path, new)
        except OSError:
            continue


def _systemd_quote(arg: str) -> str:
    """systemd splits ExecStart on spaces: quote paths like '/home/me/My Files/...'. A % is written twice (one
    alone means something to systemd)."""
    arg = arg.replace("%", "%%")
    if arg and not any(c in arg for c in ' "\\\t'):
        return arg
    return '"' + arg.replace("\\", "\\\\").replace('"', '\\"') + '"'


def systemd_unit(role: str, cmd: List[str]) -> str:
    # quoted, so a folder like "/home/me/My Files" stays one value
    env = "".join(f"Environment={_systemd_quote(f'{k}={v}')}\n" for k, v in os.environ.items()
                  if v and k in ("TLAV_HOME", "HF_TOKEN"))
    return f"""[Unit]
Description=Tlav local AI ({role})
After=network-online.target

[Service]
ExecStart={' '.join(_systemd_quote(a.replace('$', '$$')) for a in cmd)}
{env}Restart=on-failure
RestartSec=10

[Install]
WantedBy=default.target
"""


def install(role: str = "server", host: str = "127.0.0.1", port: Optional[int] = None, far: bool = False, start: bool = True) -> str:
    """`start`: also now, not only at the next login."""
    from . import config
    if role == "server":
        port = port or config.default_port()
    cmd = _command(role, host, port, far)
    system = platform.system()
    if system == "Darwin":
        path = _paths(role)["Darwin"]
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_private(path, launchd_plist(role, cmd, config.home()))
        if not start:
            return f"Installed launchd agent {path}"         # (macOS reads the folder at the next login)
        subprocess.run(["launchctl", "unload", str(path)], capture_output=True)
        try:
            subprocess.run(["launchctl", "load", "-w", str(path)], check=True, capture_output=True)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"macOS refused to load the login item ({(e.stderr or b'').decode()[:120].strip()}). "
                               f"The file is at {path}.") from None
        return f"Installed launchd agent {path}"
    if system == "Linux":
        path = _paths(role)["Linux"]
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_private(path, systemd_unit(role, cmd))     # it can hold HF_TOKEN: this user only
        try:
            # restart: one installed before (another port, --remote) would go on running as it was
            for step in (["daemon-reload"], ["enable", path.name]) + ((["restart", path.name],) if start else ()):
                subprocess.run(["systemctl", "--user"] + step, check=True, capture_output=True, text=True, errors="replace")
        except (subprocess.CalledProcessError, FileNotFoundError):
            raise RuntimeError(
                f"Saved the service file ({path}), but this system has no user service manager running "
                "(common on WSL, containers and minimal installs), so it can't start at login here. "
                "Add `tlav " + {"worker": "worker", "flows": "workflows --no-browser"}.get(role, "run --detach") + "` to your startup "
                "programs instead, or just type `tlav` when you need it.") from None
        return (f"Installed systemd user service {path.name}. To keep it running when nobody is logged in: "
                f"sudo loginctl enable-linger {os.environ.get('USER', '$USER')}")
    if system == "Windows":
        task = f"Tlav-{role}"
        quoted = " ".join(f'"{c}"' if " " in c else c for c in cmd)
        # From a task description: a plain /SC ONLOGON task gets Windows' defaults, which stop it after
        # 3 days and never start it on battery (and stop it when the charger is pulled): no always-on box
        import tempfile
        xml = Path(tempfile.gettempdir()) / f"tlav-{role}-task.xml"
        try:
            xml.write_text(windows_task_xml(cmd), encoding="utf-16")
            subprocess.run(["schtasks", "/Create", "/F", "/TN", task, "/XML", str(xml)], check=True, capture_output=True)
        except (subprocess.CalledProcessError, FileNotFoundError, OSError):
            try:            # an older Windows that won't take the description: the plain task, as before
                subprocess.run(["schtasks", "/Create", "/F", "/SC", "ONLOGON", "/TN", task, "/TR", quoted], check=True,
                               capture_output=True)
            except (subprocess.CalledProcessError, FileNotFoundError):
                raise RuntimeError("Windows refused to create the startup task (try a terminal opened with "
                                   "'Run as administrator').") from None
        finally:
            try:
                xml.unlink()
            except OSError:
                pass
        return f"Installed scheduled task {task} (starts at logon)"
    raise RuntimeError(f"Unsupported OS: {system}")


def _write_private(path: Path, text: str) -> None:
    """Write a file only this user can read (it can hold the Hugging Face token), whatever the umask."""
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    try:
        os.chmod(str(path), 0o600)         # an existing file keeps its old mode otherwise
    except OSError:
        pass


def windows_task_xml(cmd: List[str]) -> str:
    """A Task Scheduler description for 'start at logon': no time limit, runs on battery too."""
    from xml.sax.saxutils import escape
    user = "\\".join(x for x in (os.environ.get("USERDOMAIN"), os.environ.get("USERNAME")) if x)
    args = " ".join(f'"{c}"' if " " in c else c for c in cmd[1:])
    who = f"<UserId>{escape(user)}</UserId>" if user else ""
    return f"""<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <Triggers><LogonTrigger><Enabled>true</Enabled>{who}</LogonTrigger></Triggers>
  <Principals><Principal id="Author"><LogonType>InteractiveToken</LogonType><RunLevel>LeastPrivilege</RunLevel></Principal></Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>
    <Enabled>true</Enabled>
  </Settings>
  <Actions Context="Author"><Exec><Command>{escape(cmd[0])}</Command><Arguments>{escape(args)}</Arguments></Exec></Actions>
</Task>
"""


def installed(role: str) -> bool:
    """Does it start with this computer?"""
    if platform.system() == "Windows":
        try:
            return subprocess.run(["schtasks", "/Query", "/TN", f"Tlav-{role}"], capture_output=True, creationflags=0x08000000).returncode == 0
        except OSError:
            return False
    path = _paths(role).get(platform.system())
    return bool(path and path.exists())


def uninstall(role: str = "server", stop: bool = True) -> str:
    system = platform.system()
    none = f"Tlav {({'worker': 'worker', 'flows': 'Workflows'}).get(role, 'chat')} isn't set to start with this computer: nothing to remove."
    if system == "Darwin":
        path = _paths(role)["Darwin"]
        if not path.exists():
            return none
        if stop:
            subprocess.run(["launchctl", "unload", "-w", str(path)], capture_output=True)
        path.unlink(missing_ok=True)
        return f"Removed {path}"
    if system == "Linux":
        path = _paths(role)["Linux"]
        if not path.exists():
            return none
        subprocess.run(["systemctl", "--user", "disable"] + (["--now"] if stop else []) + [path.name], capture_output=True)
        path.unlink(missing_ok=True)
        subprocess.run(["systemctl", "--user", "daemon-reload"], capture_output=True)
        return f"Removed {path.name}"
    if system == "Windows":
        r = subprocess.run(["schtasks", "/Delete", "/F", "/TN", f"Tlav-{role}"], capture_output=True)
        if r.returncode:
            return none
        return f"Removed scheduled task Tlav-{role}"
    raise RuntimeError(f"Unsupported OS: {system}")
