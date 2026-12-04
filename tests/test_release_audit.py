import shutil
import subprocess
import sys
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import release_audit


class ReleaseAuditTest(unittest.TestCase):
    def temporary_release(self, *, full=False):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name) / "fixture"
        root.mkdir()
        if full:
            for source in [*release_audit.release_files(), ROOT / "MANIFEST.sha256"]:
                target = root / source.relative_to(ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
        context = patch.object(release_audit, "ROOT", root)
        context.start()
        self.addCleanup(context.stop)
        return root

    def test_private_ip_pattern_distinguishes_versions_from_ipv4(self):
        pattern = release_audit.PATTERNS["private-ip"]
        for harmless in ("Python 3.10.12", "MediaPipe 0.10.35", "limit 10.0"):
            self.assertIsNone(pattern.search(harmless), harmless)
        addresses = (
            "10" + ".1.2.3",
            "192" + ".168.60.128",
            "172" + ".16.0.1",
        )
        for address in addresses:
            self.assertIsNotNone(pattern.search(address), address)

    def test_linux_home_pattern_does_not_match_its_own_source(self):
        pattern = release_audit.PATTERNS["linux-home-path"]
        source = (ROOT / "tools/release_audit.py").read_text(encoding="utf-8")
        self.assertIsNone(pattern.search(source))
        sample = "runtime path: /" + "home/researcher/workspace"
        self.assertIsNotNone(pattern.search(sample))

    def test_current_release_passes(self):
        self.assertEqual(release_audit.audit(), [])

    def test_forbidden_model_fixture_is_rejected(self):
        root = self.temporary_release(full=True)
        (root / "hand_landmarker.task").write_bytes(b"test fixture")
        self.assertIn("forbidden path: hand_landmarker.task", release_audit.audit())

    def test_manifest_excludes_git_and_itself_and_uses_lf(self):
        root = self.temporary_release()
        (root / ".git").mkdir()
        (root / ".git/config").write_bytes(b"untracked metadata")
        (root / "an exhibit.txt").write_bytes(b"evidence")
        release_audit.write_manifest()
        path = root / "MANIFEST.sha256"
        before = path.read_bytes()
        release_audit.write_manifest()
        self.assertEqual(path.read_bytes(), before)
        self.assertNotIn(b".git/", before)
        self.assertNotIn(b"MANIFEST.sha256", before)
        self.assertNotIn(b"\r\n", before)
        self.assertTrue(before.endswith(b"  an exhibit.txt\n"))
        self.assertEqual(release_audit.check_manifest(), [])

    def test_manifest_reports_tampering_missing_and_extra_without_rewriting(self):
        root = self.temporary_release()
        (root / "altered.txt").write_bytes(b"original")
        (root / "deleted.txt").write_bytes(b"original")
        release_audit.write_manifest()
        manifest = root / "MANIFEST.sha256"
        before = manifest.read_bytes()
        (root / "altered.txt").write_bytes(b"modified")
        (root / "deleted.txt").unlink()
        (root / "unlisted.txt").write_bytes(b"extra")
        self.assertEqual(
            release_audit.check_manifest(),
            [
                "missing from release: deleted.txt",
                "not listed in manifest: unlisted.txt",
                "SHA-256 mismatch: altered.txt",
            ],
        )
        self.assertEqual(manifest.read_bytes(), before)

    def test_manifest_reports_malformed_duplicate_and_unsafe_rows(self):
        root = self.temporary_release()
        (root / "evidence.txt").write_bytes(b"original")
        release_audit.write_manifest()
        manifest = root / "MANIFEST.sha256"
        row = manifest.read_text(encoding="utf-8").strip()
        manifest.write_text(
            f"{row}\n{row}\nnot a manifest row\n{'0' * 64}  ../outside.txt\n",
            encoding="utf-8",
        )
        self.assertEqual(
            release_audit.check_manifest(),
            [
                "duplicate manifest entry: evidence.txt",
                "malformed manifest line 3",
                "invalid manifest path on line 4",
            ],
        )

    def test_manifest_rejects_symlinks_before_reading_them(self):
        root = self.temporary_release()
        release_audit.write_manifest()
        link = root / "link.txt"
        try:
            link.symlink_to(root / "missing-target")
        except OSError as err:
            self.skipTest(f"symlinks unavailable: {err}")
        self.assertEqual(release_audit.check_manifest(), ["symlink in release: link.txt"])
        self.assertEqual(release_audit.audit(), ["symlink in release: link.txt"])

    def test_crlf_text_fixture_is_rejected(self):
        root = self.temporary_release(full=True)
        (root / "crlf_fixture.md").write_bytes(b"first\r\nsecond\r\n")
        self.assertIn("crlf-text: crlf_fixture.md", release_audit.audit())

    def test_cli_checks_manifest_read_only_and_fails_on_stale_release(self):
        root = self.temporary_release(full=True)
        manifest = root / "MANIFEST.sha256"
        original = manifest.read_bytes()
        command = [sys.executable, str(root / "tools/release_audit.py"), "--check"]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("RELEASE_AUDIT_OK", result.stdout)
        (root / "README.md").write_bytes(b"changed")
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("SHA-256 mismatch: README.md", result.stdout)
        self.assertEqual(manifest.read_bytes(), original)

    def test_release_file_list_excludes_python_caches(self):
        paths = [path.relative_to(ROOT).as_posix() for path in release_audit.release_files()]
        self.assertFalse(any("__pycache__" in path for path in paths))
        self.assertFalse(any(path.endswith(".pyc") for path in paths))


if __name__ == "__main__":
    unittest.main()
