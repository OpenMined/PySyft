"""Copies what a running job prints into its log files."""

import codecs
import io
import os
import selectors
import subprocess
import time
from typing import IO, TextIO

LOG_ENCODING = "utf-8"
READ_SIZE = 64 * 1024
# The most a pipe holds on Linux without extra privileges. Reading this much after
# the job exited gets everything it printed, and still ends when a process it left
# in the background keeps printing.
MAX_PIPE_SIZE = 1024 * 1024
# How long to wait for output before checking the job and its timeout again.
POLL_SECONDS = 0.1


class JobLogCopier:
    """Copies one output pipe of a job into a log file, and optionally the console.

    The pipe is read as bytes, without blocking, so a partial line can't stall the
    timeout. A character can arrive in two reads, so the decoder keeps the first
    part. Bytes that are not UTF-8 become U+FFFD. As in a pipe opened as text,
    "\\r\\n" and "\\r" become "\\n".
    """

    def __init__(
        self,
        pipe: IO[bytes],
        log_file: TextIO,
        console_prefix: str,
        print_to_console: bool,
    ):
        """Args:
        pipe: stdout or stderr of the job's process.
        log_file: The open log file to write to.
        console_prefix: Printed before each line on the console.
        print_to_console: Whether to also print the output.
        """
        self.pipe = pipe
        self.log_file = log_file
        self.console_prefix = console_prefix
        self.print_to_console = print_to_console
        # True once every process that holds the pipe closed it.
        self.at_end = False
        utf8_decoder = codecs.getincrementaldecoder(LOG_ENCODING)(errors="replace")
        self._decoder = io.IncrementalNewlineDecoder(utf8_decoder, translate=True)
        os.set_blocking(pipe.fileno(), False)

    def copy_available(self) -> int:
        """Copy up to ``READ_SIZE`` bytes that wait in the pipe; return how many."""
        try:
            chunk = os.read(self.pipe.fileno(), READ_SIZE)
        except BlockingIOError:
            return 0
        self.at_end = not chunk
        self._write(self._decoder.decode(chunk))
        return len(chunk)

    def copy_rest(self) -> None:
        """Copy what is left in the pipe, once the job exited."""
        n_copied = 0
        while n_copied < MAX_PIPE_SIZE:
            n_bytes = self.copy_available()
            if n_bytes == 0:
                break
            n_copied += n_bytes
        self._write(self._decoder.decode(b"", final=True))

    def _write(self, text: str) -> None:
        self.log_file.write(text)
        if self.print_to_console:
            for line in text.splitlines(keepends=True):
                print(f"{self.console_prefix} {line}", end="", flush=True)


def copy_logs_until_exit(
    process: subprocess.Popen, log_copiers: list[JobLogCopier], timeout: float
) -> bool:
    """Copy the logs while ``process`` runs; False if it still runs after ``timeout`` seconds."""
    deadline = time.monotonic() + timeout
    with selectors.DefaultSelector() as selector:
        for log_copier in log_copiers:
            selector.register(log_copier.pipe, selectors.EVENT_READ, log_copier)
        while process.poll() is None:
            if time.monotonic() > deadline:
                return False
            for key, _ in selector.select(timeout=POLL_SECONDS):
                key.data.copy_available()
                if key.data.at_end:
                    selector.unregister(key.fileobj)
    return True
