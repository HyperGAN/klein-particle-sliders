"""Allocation-free policy/CLI checks; no native/framework dependency required."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from klein_sliders.cli import main
from klein_sliders.contracts import WEIGHT_POLICY, INITIALIZATION_POLICY, validate_options, validate_weight_policy, validate_source_profile, rate_overrides


class RawWeightPolicy(unittest.TestCase):
    def test_only_none_or_omitted_decay_is_allowed(self):
        for options in ({}, {"ema_decay": None}):
            validate_weight_policy(options)
        for value in (0., .9, .995, False, True, "none", [], {}, float("nan")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "ema_decay=None"):
                validate_weight_policy({"ema_decay": value})

    def test_options_refuse_ema_before_filesystem_or_model_requirements(self):
        with self.assertRaisesRegex(ValueError, "RAW weights"):
            validate_options({"ema_decay": .995, "model_dir": "absent", "cache_dir": "absent"})

    def test_plan_and_train_refuse_historical_ema_before_runtime_import(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = root / "historical.json"
            config.write_text(json.dumps(dict(backend="flux2_klein", cohort="historical-EMA",
                options=dict(ema_decay=.995, model_dir="absent", cache_dir="absent"))))
            with patch.dict(sys.modules, {"particle_sliders.lifecycle": None}):
                for command in (["plan", "--config", str(config)],
                                ["train", "--config", str(config), "--output", str(root / "run")]):
                    with self.subTest(command=command[0]), self.assertRaisesRegex(ValueError, "RAW weights"):
                        main(command)
            self.assertFalse((root / "run").exists())

    def test_raw_plan_declares_policy_without_allocating(self):
        from klein_sliders.formulation import BACKEND, PROFILE
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            # Archived explicit-cohort configs are resume-only; fresh plans use the built-in recipe.
            archived = root / "archived.json"
            archived.write_text(json.dumps(dict(backend="flux2_klein", cohort="fresh-RAW",
                options=dict(ema_decay=None, model_dir=str(root / "model"), cache_dir=str(root / "cache"), pg_version="0.18.1", pg_source_profile="release-0.18.1", initialization_policy=INITIALIZATION_POLICY))))
            with patch.dict(sys.modules, {"particle_sliders.lifecycle": None, "torch": None}):
                with self.assertRaisesRegex(ValueError, "resume an archived training checkpoint"):
                    main(["plan", "--config", str(archived)])
                config = root / "raw.json"
                config.write_text(json.dumps(dict(backend="flux2_klein", cohort="fresh-RAW",
                    options=dict(ema_decay=None, model_dir=str(root / "model"), cache_dir=str(root / "cache")))))
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    main(["plan", "--config", str(config)])
            plan = json.loads(output.getvalue())
            self.assertEqual(plan["selection"], "raw")
            self.assertIsNone(plan["ema_decay"])
            self.assertEqual(plan["formulation"], PROFILE)
            self.assertEqual(plan["config"]["backend"], BACKEND)
            self.assertFalse(plan["pretrained_qualified"])

    def test_cli_passes_raw_selection_to_export(self):
        # Explicit CLI stub: this does not train, construct a game or export a native artifact.
        exports = []
        class Config:
            @classmethod
            def from_dict(cls, value):
                item = cls(); item.value = value; item.backend = value["backend"]; return item
            def as_dict(self):
                return self.value
        class Session:
            def __enter__(self): return self
            def __exit__(self, *unused): pass
            def train(self, **unused): pass
            def checkpoint(self, path): pass
            def export_inference(self, path, *, selection): exports.append(selection)
        shared = ModuleType("particle_sliders.lifecycle")
        shared.SessionConfig = Config
        shared.read_packet = lambda path: None
        # Fresh configs route to the built-in paired recipe backend.
        product = ModuleType("klein_sliders.joint2")
        product.open_training = lambda config, resume=None: Session()
        worker = ModuleType("particle_sliders.execution.session_worker")
        worker.export_policy = lambda requested, resume: requested or "paired-up-v2"
        worker.receipt_path = lambda path: Path(str(path) + ".export-v2.json")
        worker.save_checkpoint = lambda run, path, policy: run.checkpoint(path)
        def deliver(run, path, *, checkpoint, selection, policy):
            self.assertEqual(policy, "paired-up-v2")
            run.export_inference(path, selection=selection)
        worker.deliver_native = deliver
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); config = root / "raw.json"
            config.write_text(json.dumps(dict(backend="flux2_klein", cohort="fresh-RAW",
                                               options=dict(ema_decay=None))))
            with patch.dict(sys.modules, {"particle_sliders.lifecycle": shared,
                                          "particle_sliders.execution.session_worker": worker,
                                          "klein_sliders.joint2": product}), contextlib.redirect_stdout(io.StringIO()):
                main(["train", "--config", str(config), "--output", str(root / "run")])
        self.assertEqual(exports, ["raw"])

    def test_resume_keeps_committed_unterminated_line_and_rejects_incomplete_prefix(self):
        from klein_sliders.cli import _discard_uncheckpointed_metrics

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "metrics.jsonl"
            committed = b'{"step":8}\n{"step":9}'
            path.write_bytes(committed)
            _discard_uncheckpointed_metrics(path, 9)
            self.assertEqual(path.read_bytes(), committed + b"\n")
            for invalid in (b'{"step":7}\n{"step":9}\n', b'{"step":8}\n', b'{"step":8}\n{"step":8}\n'):
                path.write_bytes(invalid)
                with self.assertRaisesRegex(ValueError, "FULL step"):
                    _discard_uncheckpointed_metrics(path, 9)
                self.assertEqual(path.read_bytes(), invalid)

    def test_new_cohort_policy_is_explicit_before_filesystem_or_native_import(self):
        for options in ({}, {"pg_version": "99.0.0"},
                        {"pg_version": "0.18.1", "pg_source_profile": "release-0.18.1"}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "new ParticleGAN 0.18.1"):
                validate_source_profile(options)
        validate_source_profile(dict(pg_version="0.18.1", pg_source_profile="release-0.18.1",
                                     initialization_policy=INITIALIZATION_POLICY, ema_decay=None))

    def test_exact_common_rate_literals_and_omission(self):
        wanted = dict(lr=.004, d_lr_mult=4.500000000000001, prior_lr_mult=7.499999999999999)
        self.assertEqual(rate_overrides(wanted), wanted)
        self.assertEqual({key: value.hex() for key, value in rate_overrides(wanted).items()},
                         {key: value.hex() for key, value in wanted.items()})
        self.assertEqual(rate_overrides({}), {})
        for key in wanted:
            for value in (0, -1, True, False, None, "0.004", float("nan"), float("inf")):
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, "finite positive"):
                    rate_overrides({key: value})
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); cache = root / "index.json"; cache.write_text("{}")
            from klein_sliders.contracts import file_hash
            options = dict(model_dir=str(root), cache_dir=str(root), cache_index_sha256=file_hash(cache),
                           pg_version="0.18.1", pg_source_profile="release-0.18.1",
                           initialization_policy=INITIALIZATION_POLICY, **wanted)
            validate_options(options)  # Real full option validator, no native imports.


if __name__ == "__main__":
    unittest.main()
