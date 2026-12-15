"""CPU-only launcher checks with a simulated nvidia-smi inventory."""
import contextlib
import io
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import gpu_policy
import run_on_card


def uuid(index):
    return f"GPU-01234567-89ab-cdef-0123-{index:012x}"


INVENTORY = "".join(f"{i}, {uuid(i)}, {100+i}\n" for i in (0, 2, 3, 6, 12))


class LauncherTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(os.environ, CUDA_VISIBLE_DEVICES="6"))
        stack.enter_context(patch.object(gpu_policy.select, "active", False, create=True))
        self.query = stack.enter_context(patch("subprocess.check_output", return_value=INVENTORY))
        self.run = stack.enter_context(patch("runpy.run_path"))
        stack.enter_context(contextlib.redirect_stderr(io.StringIO()))

    def launch(self, index, script=__file__):
        args = ["run_on_card.py", index, script, "--seed", "42"]
        with patch.object(sys, "argv", args), patch.object(sys, "path", sys.path.copy()):
            run_on_card.main()
            self.assertEqual(sys.argv[1:], ["--seed", "42"])

    def test_explicit_index_pins_uuid_across_second_select(self):
        self.launch("3")
        self.run.assert_called_once_with(str(Path(__file__).resolve()), run_name="__main__")
        gpu_policy.select()
        self.query.assert_called_once()
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], uuid(3))

    def test_other_indices(self):
        for i in (0, 2, 6, 12):
            with self.subTest(i=i), patch.object(gpu_policy.select, "active", False):
                self.launch(str(i))
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], uuid(i))

    def test_bad_arguments_fail_before_query(self):
        for value in ("-1", "3,6", "03", "+3", " 3", "3.0", "3_0", "", uuid(3)):
            with self.subTest(value=value), self.assertRaises(SystemExit):
                self.launch(value)
        with self.assertRaises(SystemExit):
            self.launch("3", str(Path(__file__).parents[2] / "verify_results.py"))
        self.query.assert_not_called()
        self.run.assert_not_called()

    def test_missing_or_ambiguous_gpu(self):
        for listing in ("", INVENTORY, "1, GPU-invalid, 1", f"1, {uuid(3)}, 1\n"+INVENTORY,
                        f"1, {uuid(1)}, 1\n1, {uuid(2)}, 2"):
            self.query.return_value = listing
            with self.subTest(listing=listing), self.assertRaises(SystemExit):
                self.launch("1")
        self.run.assert_not_called()
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "6")

    def test_default_still_restricted(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = "3"
        with self.assertRaises(RuntimeError):
            gpu_policy.select()
        del os.environ["CUDA_VISIBLE_DEVICES"]
        gpu_policy.select()
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], uuid(6))


if __name__ == "__main__":
    unittest.main()
