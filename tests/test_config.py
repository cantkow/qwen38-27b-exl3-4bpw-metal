"""Unit tests for mac.config and mac.launchd (no GPU or network required)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from mac import config, launchd


class TestConfig(unittest.TestCase):
    def test_defaults_validate_cleanly(self) -> None:
        s = config.load(environ={})
        self.assertEqual(config.validate(s), [])
        args = s.serve_args()
        self.assertIn("--vision", args)
        self.assertIn("--drafter", args)
        self.assertNotIn("--no-drafts", args)
        self.assertIn("--instruct-sampling", args)
        self.assertIn("card", args)
        self.assertIn("--no-thinking", args)
        self.assertIn("65536", args)

    def test_drafter_none_and_reference_profile(self) -> None:
        s_none = config.load(environ={"DRAFTER": "none"})
        self.assertEqual(config.validate(s_none), [])
        self.assertFalse(s_none.effective_drafts)
        self.assertIn("--no-drafts", s_none.serve_args())
        self.assertNotIn("--drafter", s_none.serve_args())

        s_ref = config.load(environ={"PROFILE": "reference"})
        self.assertEqual(config.validate(s_ref), [])
        self.assertFalse(s_ref.effective_drafts)
        self.assertIn("--no-drafts", s_ref.serve_args())

    def test_instruct_sampling_off_omits_flag(self) -> None:
        s = config.load(environ={"INSTRUCT_SAMPLING": "off", "VISION": "false", "THINKING": "true"})
        self.assertEqual(config.validate(s), [])
        args = s.serve_args()
        self.assertNotIn("--instruct-sampling", args)
        self.assertNotIn("--vision", args)
        self.assertIn("--thinking", args)

    def test_lib_dir_wires_dylib_env(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "libtfgrammar.dylib").write_bytes(b"")
            (p / "libturbojpeg.0.dylib").write_bytes(b"")
            (p / "libwebpdecoder.3.dylib").write_bytes(b"")
            s = config.load(environ={"LIB_DIR": td})
            env = s.serve_env()
            self.assertEqual(env["TENSORFOLD_LIBTFGRAMMAR"], str(p / "libtfgrammar.dylib"))
            self.assertEqual(env["TENSORFOLD_LIBTURBOJPEG"], str(p / "libturbojpeg.0.dylib"))
            self.assertEqual(env["TENSORFOLD_LIBWEBP"], str(p / "libwebpdecoder.3.dylib"))

    def test_launchd_plist_renders(self) -> None:
        s = config.load(environ={"DRAFTER": "none"})
        xml = launchd.render(s, host="127.0.0.1", port=30005)
        self.assertIn(launchd.LABEL, xml)
        self.assertIn("30005", xml)
        self.assertIn("DRAFTER", xml)

    def test_validation_rejects_bad_values(self) -> None:
        s = config.load(environ={"DRAFTER": "invalid", "CONTEXT": "0", "PORT": "70000"})
        problems = config.validate(s)
        self.assertGreaterEqual(len(problems), 3)


if __name__ == "__main__":
    unittest.main()
