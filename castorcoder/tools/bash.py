"""Shell execution with workspace scoping and destructive-command checks.

On Windows the original code sent almost every POSIX-looking command through
``powershell -Command``.  Starting PowerShell costs several hundred
milliseconds before the command itself runs, which made shell-heavy turns
noticeably slower than Claude Code.  When Git Bash is available we now run the
command through ``bash -c`` (a few tens of milliseconds), keep PowerShell for
cmdlet syntax, and keep cmd for Windows-native builtins.
"""

from __future__ import annotations

import locale
import os
import platform
import re
import shutil
import subprocess
from pathlib import Path

from .base import WorkspaceTool

_DANGEROUS_PATTERNS = [
    (r"\bmkfs\b", "format filesystem"),
    (r"\bdd\s+.*of=/dev/", "raw disk write"),
    (r">\s*/dev/sd[a-z]", "overwrite block device"),
    (r"\bchmod\s+(-R\s+)?777\s+/", "chmod 777 on root"),
    (r"(?i)\bfind\b.*\s-delete\b", "find -delete"),
    (r":\(\)\s*\{.*:\|:.*\}", "fork bomb"),
    (r"\bcurl\b.*\|\s*(sudo\s+)?bash", "pipe curl to bash"),
    (r"\bwget\b.*\|\s*(sudo\s+)?bash", "pipe wget to bash"),
    (r"(?i)\bRemove-Item\b.*\s-Recurse\b.*\s-Force\b", "forced recursive PowerShell delete"),
    (r"(?i)\bFormat-(Volume|Disk)\b", "format disk or volume"),
    (
        r"(?i)\b(Invoke-WebRequest|iwr)\b.*\|\s*(iex|Invoke-Expression)\b",
        "execute downloaded PowerShell",
    ),
]

_POWERSHELL_HINT = re.compile(
    r"(?i)(?:^|[;&|]\s*)("
    r"(?:Get|Set|New|Remove|Copy|Move|Test|Start|Stop|Select|Where|ForEach|"
    r"Invoke|Write|Out|Import|Export|ConvertTo|ConvertFrom|Measure|Sort|Group|"
    r"Join|Split|Rename|Resolve|Update|Install|Uninstall|Register|Unregister)-[A-Za-z]+"
    r"|\$env:|\$PSVersionTable|Get-ChildItem|Get-Content|Set-Location)"
)
_CMD_HINT = re.compile(
    r"(?i)^\s*(dir|type|copy|move|del|erase|rd|rmdir|md|mkdir|where|tasklist|"
    r"findstr|set|cls|ver|vol|attrib|xcopy|robocopy|fc|chkdsk)\b"
)
_WINDOWS_PATH = re.compile(r"(?i)[A-Za-z]:\\")
_UNIX_HINT = re.compile(
    r"(?i)^\s*(ls|cat|pwd|touch|cp|mv|rm|head|tail|which|sed|awk|grep|find|"
    r"chmod|chown|mkdir|rmdir|ln|du|df|wc|sort|uniq|diff|tar|curl|wget)\b"
)
_BASH_STATE: dict[str, object] = {}

# Git Bash on Windows can start (``echo`` works) while every external msys
# binary fails with a runtime error.  Retrying the same command through cmd or
# PowerShell keeps the turn moving instead of burning rounds on ``ls``.
_MSYS_FATAL = re.compile(
    r"(?i)(fatal error - |msys-2\.0|NtCreateDirectoryObject|cygheap|"
    r"fork: retry|0x[cC]0000142|0x[cC]0000022)"
)

_RM_COMMAND = re.compile(r"(?i)(?:^|[;&|(\n]|\s)rm\s+([^;&|\n]*)")
_ARG_TOKEN = re.compile(r'"([^"]*)"|\'([^\']*)\'|(\S+)')


def _rm_tokens(rest: str) -> list[str]:
    tokens: list[str] = []
    for match in _ARG_TOKEN.finditer(rest):
        tokens.append(next(group for group in match.groups() if group is not None))
    return tokens


def _rm_is_recursive(tokens: list[str]) -> bool:
    for token in tokens:
        if token == "--":
            break
        if not token.startswith("-"):
            break
        if token == "--recursive":
            return True
        if not token.startswith("--") and ("r" in token[1:] or "R" in token[1:]):
            return True
    return False


def _rm_targets(tokens: list[str]) -> list[str]:
    targets: list[str] = []
    options_done = False
    for token in tokens:
        if not options_done and token == "--":
            options_done = True
            continue
        if not options_done and token.startswith("-"):
            continue
        targets.append(token)
    return targets


def _unsafe_delete(token: str, root) -> str | None:
    """Reject recursive deletes that reach outside the workspace.

    ``rm -rf build`` and ``rm -rf node_modules`` are normal cleanup; the old
    blanket ban forced models to switch languages mid-task or give up.  Root,
    home, wildcards and paths escaping the workspace stay blocked.
    """

    raw = token.strip()
    if not raw:
        return "empty delete target"
    if raw in {"*", "/*", "/", "~", "~/", "$HOME", "$HOME/", "%USERPROFILE%"}:
        return f"recursive delete of {raw}"
    if any(char in raw for char in "*?["):
        return f"recursive delete with a wildcard ({raw})"
    if raw.startswith(("~", "$HOME", "%USERPROFILE%")):
        return f"recursive delete under the home directory ({raw})"
    if "$" in raw or "`" in raw or "%" in raw:
        # Shell expansion could point anywhere; refuse rather than guess.
        return f"recursive delete with an unexpanded variable ({raw})"
    candidate = Path(raw).expanduser()
    try:
        if not candidate.is_absolute():
            candidate = Path(root) / candidate
        resolved = candidate.resolve()
    except (OSError, RuntimeError):
        return f"could not resolve delete target {raw}"
    root_resolved = Path(root).resolve()
    if resolved == root_resolved:
        return "refusing to delete the workspace root"
    if root_resolved not in resolved.parents:
        return f"recursive delete outside the workspace ({raw})"
    return None


def _check_dangerous(command: str, root=None) -> str | None:
    for pattern, reason in _DANGEROUS_PATTERNS:
        if re.search(pattern, command):
            return reason
    for match in _RM_COMMAND.finditer(command):
        tokens = _rm_tokens(match.group(1))
        if not _rm_is_recursive(tokens):
            continue
        if root is None:
            # Without a workspace there is no safe boundary to delete inside.
            return "recursive delete requires a workspace scope"
        for target in _rm_targets(tokens):
            reason = _unsafe_delete(target, root)
            if reason:
                return reason
    return None


def _translate_for_cmd(command: str) -> str | None:
    """Translate a few POSIX reads to fast cmd builtins.

    ``powershell -Command ls`` costs well over a second on a cold start;
    ``cmd /c dir`` costs milliseconds.  Only unambiguous read-only one-liners
    are translated; anything else keeps the normal shell path.
    """

    stripped = command.strip()
    if "&&" in stripped and not any(
        token in stripped for token in ("||", "|", ";", ">", "<")
    ):
        parts = [part.strip() for part in stripped.split("&&")]
        translated = [_translate_simple(part) for part in parts]
        if all(translated):
            return " && ".join(translated)
        return None
    return _translate_simple(stripped)


def _cmd_path(value: str) -> str:
    """cmd builtins read ``/`` as an option marker; use backslashes."""

    quote = ""
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        quote, value = value[0], value[1:-1]
    return f"{quote}{value.replace('/', chr(92))}{quote}"


def _translate_simple(stripped: str) -> str | None:
    if not stripped or any(token in stripped for token in ("&&", "||", "|", ";", ">", "<")):
        return None
    if stripped == "pwd":
        return "cd"
    if stripped == "ls" or stripped.startswith("ls "):
        rest = stripped[2:].strip()
        paths = [token for token in rest.split() if not token.startswith("-")]
        if not paths:
            return "dir /a"
        return "dir " + " ".join(_cmd_path(path) for path in paths)
    if stripped.startswith("cat "):
        return "type " + _cmd_path(stripped[4:].strip())
    if stripped.startswith("which "):
        return "where " + stripped[6:].strip()
    if stripped.startswith("type "):
        return stripped
    # Common mutations.  PowerShell would interpret ``rm -rf`` as a
    # Remove-Item flag error, so translate the intent instead.
    rm = re.fullmatch(r"rm\s+((?:-[a-zA-Z]+\s+)+)(.+)", stripped)
    if rm:
        flags, target = rm.group(1), _cmd_path(rm.group(2).strip())
        if re.search(r"[rR]", flags):
            return f"rmdir /s /q {target}"
        return f"del /q {target}"
    if re.fullmatch(r"rm\s+.+", stripped):
        return "del /q " + _cmd_path(stripped[3:].strip())
    mkdir = re.fullmatch(r"mkdir\s+(?:-p\s+)?(.+)", stripped)
    if mkdir:
        return "mkdir " + _cmd_path(mkdir.group(1).strip())
    cp = re.fullmatch(r"cp\s+((?:-[a-zA-Z]+\s+)+)?(.+?)\s+(\S+)", stripped)
    if cp:
        flags = cp.group(1) or ""
        source, target = _cmd_path(cp.group(2)), _cmd_path(cp.group(3))
        if "r" in flags:
            return f"xcopy /e /i /y {source} {target}"
        return f"copy /y {source} {target}"
    mv = re.fullmatch(r"mv\s+(?:-f\s+)?(.+?)\s+(\S+)", stripped)
    if mv:
        return f"move /y {_cmd_path(mv.group(1))} {_cmd_path(mv.group(2))}"
    return None


_PS_TRANSLATIONS = [
    (re.compile(r"^head\s+-n\s*(\d+)\s+(.+)$"), r"Get-Content \2 -TotalCount \1"),
    (re.compile(r"^head\s+-(\d+)\s+(.+)$"), r"Get-Content \2 -TotalCount \1"),
    (re.compile(r"^head\s+(.+)$"), r"Get-Content \1 -TotalCount 10"),
    (re.compile(r"^tail\s+-n\s*(\d+)\s+(.+)$"), r"Get-Content \2 -Tail \1"),
    (re.compile(r"^tail\s+-(\d+)\s+(.+)$"), r"Get-Content \2 -Tail \1"),
    (re.compile(r"^tail\s+(.+)$"), r"Get-Content \1 -Tail 10"),
    (re.compile(r"^wc\s+-l\s+(.+)$"), r"@(Get-Content \1).Count"),
]


def _translate_for_powershell(command: str) -> str | None:
    """Give a handful of POSIX readers a PowerShell equivalent."""

    stripped = command.strip()
    if not stripped or any(token in stripped for token in ("&&", "||", "|", ";", ">", "<")):
        return None
    for pattern, template in _PS_TRANSLATIONS:
        match = pattern.match(stripped)
        if match:
            return match.expand(template)
    return None


def _bash_usable() -> bool:
    """Probe Git Bash once; some Windows sandboxes ship it but deny it."""

    if "ok" in _BASH_STATE:
        return bool(_BASH_STATE["ok"])
    bash = shutil.which("bash")
    if not bash:
        _BASH_STATE["ok"] = False
        return False
    try:
        probe = subprocess.run(
            [bash, "-c", "echo __castor_ok__"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8,
            shell=False,
        )
        ok = probe.returncode == 0 and "__castor_ok__" in (probe.stdout or "")
    except (OSError, subprocess.SubprocessError):
        ok = False
    _BASH_STATE["ok"] = ok
    return ok


def _note_bash_failure() -> None:
    """Count Git Bash runtime failures for diagnostics."""

    _BASH_STATE["fatal"] = int(_BASH_STATE.get("fatal", 0) or 0) + 1


class BashTool(WorkspaceTool):
    name = "bash"
    description = (
        "Execute a shell command inside the workspace. Returns stdout, stderr, "
        "and exit code. Use for tests, builds, and git inspection."
    )
    risk = "execute"
    parallel_safe = False
    parameters = {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "The shell command to run"},
            "timeout": {
                "type": "integer",
                "description": "Timeout in seconds (default 120, max 3600)",
            },
        },
        "required": ["command"],
        "additionalProperties": False,
    }

    def __init__(self, workspace):
        super().__init__(workspace)
        self.cwd = workspace.root

    def execute(self, command: str, timeout: int = 120) -> str:
        warning = _check_dangerous(command, self.workspace.root)
        if warning:
            return (
                f"Blocked: {warning}\nCommand: {command}\n"
                "Use a narrower, reviewable command."
            )

        timeout = max(1, min(int(timeout), 3600))
        argv, use_shell, encoding = self._shell_for(command)
        try:
            proc = self._run(command, argv, use_shell, encoding, timeout)
            note = ""
            if (
                platform.system() == "Windows"
                and argv
                and "bash" in os.path.basename(argv[0]).lower()
                and proc.returncode != 0
                and _MSYS_FATAL.search(proc.stderr or "")
            ):
                # The shell runtime itself failed, not the command.  Retry
                # through a native shell so a broken msys install does not
                # stall the whole task.
                _note_bash_failure()
                fallback = self._fallback_shell(command)
                if fallback is not None:
                    argv2, shell2, encoding2 = fallback
                    proc = self._run(command, argv2, shell2, encoding2, timeout)
                    note = (
                        "\n[note: Git Bash failed to start its runtime "
                        "(msys error); the command was retried with a native "
                        "shell, so output formatting may differ.]"
                    )
            if proc.returncode == 0:
                self._update_cwd(command)
            output = proc.stdout or ""
            if proc.stderr:
                output += f"\n[stderr]\n{proc.stderr}"
            if proc.returncode != 0:
                output += f"\n[exit code: {proc.returncode}]"
            output += note
            if len(output) > 15_000:
                output = (
                    output[:9_000]
                    + f"\n\n... truncated ({len(output)} chars total) ...\n\n"
                    + output[-3_000:]
                )
            return output.strip() or "(no output)"
        except subprocess.TimeoutExpired:
            return (
                f"Error: Command timed out after {timeout}s. If running a script, "
                "check whether it has an infinite loop or is waiting for interactive input."
            )
        except FileNotFoundError as exc:
            return f"Error: shell or command not found: {exc}"
        except Exception as exc:
            return f"Error running command: {exc}"

    def _run(self, command, argv, use_shell, encoding, timeout):
        environment = dict(os.environ)
        if platform.system() == "Windows" and encoding == "utf-8":
            # Only force UTF-8 when we decode the pipe as UTF-8 (the bash
            # path).  cmd/PowerShell emit the OEM code page and are decoded
            # with it, so forcing UTF-8 there would create mojibake.
            environment.setdefault("PYTHONIOENCODING", "utf-8")
            environment.setdefault("PYTHONUTF8", "1")
        if (
            platform.system() == "Windows"
            and argv
            and "bash" in os.path.basename(argv[0]).lower()
        ):
            environment.setdefault("LANG", "C.UTF-8")
            environment.setdefault("LC_ALL", "C.UTF-8")
        return subprocess.run(
            argv if argv is not None else command,
            shell=use_shell,
            capture_output=True,
            text=True,
            encoding=encoding,
            errors="replace",
            timeout=timeout,
            # Nothing can answer an interactive prompt; fail fast instead of
            # blocking the turn until the timeout.
            stdin=subprocess.DEVNULL,
            cwd=str(self.cwd),
            env=environment,
        )

    @staticmethod
    def _fallback_shell(command: str):
        if platform.system() != "Windows":
            return None
        translated = _translate_for_cmd(command)
        encoding = locale.getpreferredencoding(False) or None
        if translated is not None:
            return (
                [os.environ.get("COMSPEC", "cmd.exe"), "/c", translated],
                False,
                encoding,
            )
        return (
            [
                "powershell",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                _translate_for_powershell(command) or command,
            ],
            False,
            encoding,
        )

    @staticmethod
    def _shell_for(command: str) -> tuple[list[str] | None, bool, str | None]:
        """Choose an interpreter, a shell flag, and an output encoding.

        Returns ``(argv, use_shell, encoding)``.  ``argv`` is None when the
        command is handed to the platform shell through ``shell=True``.
        """

        if platform.system() != "Windows":
            return None, True, None

        if _POWERSHELL_HINT.search(command):
            return (
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
                False,
                locale.getpreferredencoding(False) or None,
            )
        # Translate simple POSIX one-liners before the native-cmd check:
        # ``mkdir -p x`` also starts with a cmd keyword but cmd cannot parse
        # its flag, and ``ls`` fails outright when the msys runtime is broken.
        translated = _translate_for_cmd(command)
        if translated is not None:
            return (
                [os.environ.get("COMSPEC", "cmd.exe"), "/c", translated],
                False,
                locale.getpreferredencoding(False) or None,
            )
        if _CMD_HINT.search(command) or _WINDOWS_PATH.search(command):
            return None, True, locale.getpreferredencoding(False) or None

        bash = shutil.which("bash")
        if bash and _bash_usable():
            return [bash, "-c", command], False, "utf-8"
        # Git Bash is present but unusable (common in restricted Windows
        # sandboxes); PowerShell is the slow last resort.
        if _UNIX_HINT.search(command) or " | " in command:
            ps_command = _translate_for_powershell(command) or command
            return (
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_command],
                False,
                locale.getpreferredencoding(False) or None,
            )
        return None, True, locale.getpreferredencoding(False) or None

    def _update_cwd(self, command: str) -> None:
        # A deliberately conservative heuristic. Compound command state is not
        # inherited from a child shell, so only explicit cd segments are kept.
        for part in command.split("&&"):
            part = part.strip()
            if not part.lower().startswith("cd "):
                continue
            target = part[3:].strip().strip("'\"")
            if not target:
                continue
            try:
                candidate = self.workspace.resolve(self.cwd / target)
            except Exception:
                continue
            if candidate.is_dir():
                self.cwd = candidate
