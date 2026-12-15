"""CPU-only dispatch tests. No model, CUDA, or subprocess is used."""
from collections import deque
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

if __package__:
    from . import dispatch as d
else:
    import dispatch as d


class DispatchTest(unittest.TestCase):
    def simulate(self, fail=False):
        clock = 0
        active = {}
        jobs = []
        state = {}
        queues = {"train": deque("ABCD"), "dev": deque()}

        def tick(_):
            nonlocal clock
            clock += 1

        def launch(task, step, card):
            self.assertNotIn(card, active)
            active[card] = task
            jobs.append((clock, task, step, card))
            end = clock + (4 if task == "A" and step == "train" else 1)

            def poll():
                if clock < end:
                    return None
                active.pop(card, None)
                state[task] = "dev" if step == "train" else "done"
                return int(fail and task == "B")

            return SimpleNamespace(poll=poll, wait=lambda: active.pop(card))

        with patch.object(d.time, "sleep", tick), redirect_stdout(io.StringIO()):
            if fail:
                with self.assertRaisesRegex(ValueError, "exited"):
                    d.schedule(queues, launch, state.get)
            else:
                d.schedule(queues, launch, state.get)
        self.assertFalse(active)
        return jobs

    def test_dynamic_refill_and_dev_priority(self):
        jobs = self.simulate()
        self.assertEqual(len(jobs), 8)
        self.assertEqual([(t, a) for t, a, s, c in jobs if c == 3], [(0, "B"), (1, "C"), (2, "D")])
        self.assertEqual([a for _, a, s, c in jobs if s == "dev" and c == 2], list("BCDA"))

    def test_failure_drains_peer_without_launching_work(self):
        self.assertEqual(len(self.simulate(True)), 2)

    def test_verified_resume_and_partial_rejection(self):
        args = SimpleNamespace(run_id="trial", micro_scale=1)
        task = ("E4", 43)
        with TemporaryDirectory() as temp, patch.object(d.report, "ATT_DIR", Path(temp)):
            self.assertEqual(d.state(args, task), "train")
            path = Path(temp) / "trial/E4/s43"
            path.mkdir(parents=True)
            common = dict(run_id="trial", arm="E4", seed=43, params=596062208, new_params=12288)
            digest = d.report._file_sha256(d.report.INDEX)
            budgets = [1, 2, 3, 4]

            def write(name, **fields):
                (path / name).write_text(json.dumps(dict(common, **fields)))

            write("config.json", smoke=False, budgets=budgets, selection_budget=3,
                  hyperparameters=dict(epochs=3, micro_scale=1), new_param_names=["cond"],
                  data=dict(manifest=dict(eval_index_sha256=digest)))
            with self.assertRaises(FileNotFoundError):
                d.state(args, task)
            with zipfile.ZipFile(path / "best.pt", "w") as checkpoint:
                checkpoint.writestr("model/data.pkl", b"stub")
            write("train.json", smoke=False, updates=801, device="cuda", selection_k=3, chosen=2,
                  micro_scale=1, new_param_delta={"cond": 1e-5},
                  history=[dict(epoch=i, selected=i <= 2) for i in range(1, 4)])
            self.assertEqual(d.state(args, task), "dev")
            rows = d.report.index_rows("dev")
            np.savez(path / "dev.npz", ids=[r["example_id"] for r in rows],
                     gold=[r["answer"] for r in rows], logits=np.zeros((len(rows), 4, 4)))
            with self.assertRaises(FileNotFoundError):
                d.state(args, task)
            write("eval_dev.json", split="dev", device="cuda", n=len(rows), budgets=budgets,
                  checkpoint_sha256=d.report._file_sha256(path / "best.pt"), eval_index_sha256=digest)
            self.assertEqual(d.state(args, task), "done")
            args.micro_scale = 0.5
            with self.assertRaises(ValueError):
                d.state(args, task)


if __name__ == "__main__":
    unittest.main()
