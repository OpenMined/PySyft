from pydantic import BaseModel
from typing import Dict, List, Callable
from pathlib import Path


class FileWriter(BaseModel):
    base_path: Path
    callbacks: Dict[str, List[Callable]] = {}

    def add_callback(self, on: str, callback: Callable):
        if on not in self.callbacks:
            self.callbacks[on] = []
        self.callbacks[on].append(callback)

    def write_file(self, path: str | Path, content: str):
        """Write ``content`` to ``path`` in ``base_path``, then call each
        ``write_file`` callback with ``path``."""
        file_path = self.base_path / path
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content)

        for callback in self.callbacks.get("write_file", []):
            callback(path)
