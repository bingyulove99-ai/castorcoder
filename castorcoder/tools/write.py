"""File creation / overwrite."""

from ..fsutil import atomic_write_text
from .base import WorkspaceTool
from .edit import _DEFAULT_TRACKER, ChangeTracker, _changed_files


class WriteFileTool(WorkspaceTool):
    name = "write_file"
    description = (
        "Create a new file or completely overwrite an existing one. "
        "For small edits to existing files, prefer edit_file instead. "
        "For long content, write the first chunk here and append the rest "
        "with append_file so one reply cannot exceed the output-token limit."
    )
    parameters = {
        "type": "object",
        "properties": {
            "file_path": {
                "type": "string",
                "description": "Path for the file",
            },
            "content": {
                "type": "string",
                "description": "Full file content to write",
            },
        },
        "required": ["file_path", "content"],
        "additionalProperties": False,
    }
    risk = "write"
    parallel_safe = False
    timeout_s = 30.0

    def __init__(self, workspace, tracker: ChangeTracker | None = None):
        super().__init__(workspace)
        self.tracker = tracker or _DEFAULT_TRACKER

    def execute(self, file_path: str, content: str) -> str:
        try:
            p = self.workspace.resolve(file_path)
            before = None
            if p.is_file():
                # Preserve CRLF and non-UTF-8 bytes so /undo restores the
                # original file exactly.
                with p.open(
                    "r", encoding="utf-8", errors="surrogateescape", newline=""
                ) as handle:
                    before = handle.read()
            atomic_write_text(p, content, errors="surrogateescape")
            self.tracker.record(p, before, content)
            _changed_files.add(str(p))
            n_lines = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
            return f"Wrote {n_lines} lines to {file_path}"
        except Exception as e:
            return f"Error: {e}"


class AppendFileTool(WorkspaceTool):
    """Append text to a file so large outputs can be produced in chunks.

    A single assistant reply is capped by the model's output-token budget.  A
    long stylesheet (or any generated artifact) can exceed that cap, which
    truncates the ``write_file`` JSON arguments mid-string and loses the whole
    write.  Splitting the work across ``write_file`` + ``append_file`` keeps
    every reply small enough to serialize correctly.
    """

    name = "append_file"
    description = (
        "Append text to the end of a file, creating it when absent. Use it "
        "after write_file to add the remaining chunks of a large file; keep "
        "each call to roughly 100-200 lines."
    )
    parameters = {
        "type": "object",
        "properties": {
            "file_path": {
                "type": "string",
                "description": "Path for the file",
            },
            "content": {
                "type": "string",
                "description": "Text to append to the end of the file",
            },
        },
        "required": ["file_path", "content"],
        "additionalProperties": False,
    }
    risk = "write"
    parallel_safe = False
    timeout_s = 30.0

    def __init__(self, workspace, tracker: ChangeTracker | None = None):
        super().__init__(workspace)
        self.tracker = tracker or _DEFAULT_TRACKER

    def execute(self, file_path: str, content: str) -> str:
        try:
            p = self.workspace.resolve(file_path)
            before = None
            if p.is_file():
                try:
                    with p.open("r", encoding="utf-8", newline="") as handle:
                        before = handle.read()
                except UnicodeDecodeError:
                    # Rewriting with replacement characters would corrupt the
                    # existing bytes; refuse instead of silently damaging it.
                    return (
                        f"Error: {file_path} is not valid UTF-8; refusing to "
                        "append. Use write_file to replace it explicitly."
                    )
            # Match the existing file's line endings instead of mixing CRLF
            # and LF in the middle of the artifact.
            if before and "\r\n" in before:
                content = content.replace("\r\n", "\n").replace("\n", "\r\n")
            after = (before or "") + content
            atomic_write_text(p, after)
            self.tracker.record(p, before, after)
            _changed_files.add(str(p))
            added = content.count("\n") + (
                1 if content and not content.endswith("\n") else 0
            )
            total = after.count("\n") + (
                1 if after and not after.endswith("\n") else 0
            )
            return f"Appended {added} lines to {file_path} (total {total} lines)"
        except Exception as e:
            return f"Error: {e}"
