"""Exercise the video dropdown without loading ComfyUI or a GPU."""

import importlib.util
import os
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


class InputVideoTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        folder_paths = SimpleNamespace(
            get_input_directory=lambda: str(self.root),
            get_annotated_filepath=lambda name: str(self.root / name),
            filter_files_content_types=lambda files, types: [name for name in files if name.endswith(".mp4")],
        )
        spec = importlib.util.spec_from_file_location("test_video_input_node", Path(__file__).resolve().parents[1] / "nodes/file_input.py")
        self.module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, folder_paths=folder_paths):
            spec.loader.exec_module(self.module)
        self.node = self.module.LightX2VInputVideoPath()

    def options(self):
        return self.node.INPUT_TYPES()["required"]["video"][0]

    def test_nested_paths_cache_and_expiry(self):
        (self.root / "nested").mkdir()
        saved = self.root / "nested" / "z.mp4"
        saved.touch()
        (self.root / "folder.mp4").mkdir()
        (self.root / "a.mp4").touch()
        with patch.object(self.module.time, "monotonic", return_value=0) as clock:
            with patch.object(self.module.os, "scandir", wraps=os.scandir) as scan:
                self.assertEqual(self.options(), ["a.mp4"])
                scan.assert_called_once_with(str(self.root))
            (self.root / "new.mp4").touch()
            with patch.object(self.module.os, "scandir", side_effect=AssertionError("unexpected rescan")):
                self.options().clear()
                self.assertEqual(self.options(), ["a.mp4"])
                self.assertIs(self.node.VALIDATE_INPUTS("nested/z.mp4"), True)
                self.assertEqual(self.node.resolve("nested/z.mp4"), (str(saved),))
            clock.return_value = self.module._CACHE_SECONDS + 1
            self.assertEqual(self.options(), ["a.mp4", "new.mp4"])

    def test_entry_budget_counts_nonvideos(self):
        for n in range(30):
            (self.root / f"{n}.txt").touch()
        visited = []
        scandir = os.scandir

        @contextmanager
        def counted(path):
            with scandir(path) as entries:

                def visit():
                    for entry in entries:
                        visited.append(entry.name)
                        yield entry

                yield visit()

        with patch.object(self.module, "_MAX_SCAN_ENTRIES", 7), patch.object(self.module.os, "scandir", counted):
            self.assertEqual(self.options(), [])
        self.assertEqual(len(visited), 7)

    def test_valid_saved_path_outside_dropdown_still_runs(self):
        videos = {f"{n}.mp4" for n in range(5)}
        for name in videos:
            (self.root / name).touch()
        with patch.object(self.module, "_MAX_VIDEO_OPTIONS", 2):
            options = self.options()
        self.assertEqual(len(options), 2)
        saved = next(iter(videos.difference(options)))
        self.assertIs(self.node.VALIDATE_INPUTS(saved), True)
        self.assertEqual(self.node.resolve(saved), (str(self.root / saved),))

    def test_scan_stops_at_time_budget(self):
        (self.root / "a.mp4").touch()
        (self.root / "b.mp4").touch()
        with patch.object(self.module.time, "monotonic", side_effect=[0, self.module._SCAN_SECONDS]):
            self.assertEqual(len(self.module._scan_video_options(self.root)), 1)


if __name__ == "__main__":
    unittest.main()
