"""Rebuilding OS Skills must preserve a hard-linked copy of the last release."""

import errno
import os
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "packaging/raw/package.py"


class RawSnapshotTests(unittest.TestCase):
    def test_rebuild_preserves_hard_linked_snapshot(self):
        with (ROOT / "component.toml").open("rb") as manifest:
            version = tomllib.load(manifest)["component"]["version"]

        def build(output, epoch):
            result = subprocess.run(
                [
                    sys.executable,
                    str(PACKAGE),
                    "--output-dir", str(output),
                    "--version", version,
                    "--target-arch", "x86_64",
                    "--epoch", str(epoch),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            return {path.name: path.read_bytes() for path in output.iterdir()}

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            current, saved = root / "current", root / "saved"
            before = build(current, 1700000000)
            archive = f"os-skills-{version}-linux-x86_64.tar.gz"
            suffixes = ("", ".sha256", ".cdx.json", ".cdx.json.sha256")
            self.assertEqual(set(before), {archive + suffix for suffix in suffixes})

            saved.mkdir()
            for name in before:
                try:
                    os.link(current / name, saved / name)
                except OSError as error:
                    if error.errno in (errno.ENOSYS, errno.ENOTSUP) or getattr(
                        error, "winerror", None
                    ) in (1, 50):
                        self.skipTest(f"Hard links are unavailable: {error}")
                    raise

            rebuilt = build(current, 1700000030)
            clean = build(root / "clean", 1700000030)
            self.assertEqual(rebuilt, clean)
            for name, data in before.items():
                with self.subTest(name=name):
                    self.assertNotEqual(data, clean[name])
                    self.assertEqual((saved / name).read_bytes(), data)


if __name__ == "__main__":
    unittest.main()
