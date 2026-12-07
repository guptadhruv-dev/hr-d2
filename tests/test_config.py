import shutil
import tempfile
import unittest
from pathlib import Path

from helpers import CONFIG

from ibot.config import REPO_ROOT, ConfigError, load_config, settings_with


class ConfigTest(unittest.TestCase):
    def test_default_config_loads_and_resolves_paths(self) -> None:
        self.assertTrue(CONFIG.paths.questions_dir.is_absolute())
        self.assertIsInstance(CONFIG.metrics.target_answer_s, tuple)
        self.assertIsInstance(CONFIG.metrics.target_answer_s[0], float)

    def test_unknown_key_fails(self) -> None:
        with self.assertRaisesRegex(ConfigError, "unknown key"):
            load_config(overrides={"interview": {"question_cnt": 3}})

    def test_wrong_type_fails(self) -> None:
        with self.assertRaisesRegex(ConfigError, "expected an integer"):
            load_config(overrides={"interview": {"question_count": "5"}})
        with self.assertRaisesRegex(ConfigError, "expected an integer"):
            load_config(overrides={"interview": {"question_count": True}})

    def test_literal_and_range_validation(self) -> None:
        with self.assertRaisesRegex(ConfigError, "must be one of"):
            settings_with(CONFIG.interview, {"tone": "rude"})
        with self.assertRaisesRegex(ConfigError, "1–12"):
            settings_with(CONFIG.interview, {"question_count": 40})

    def test_local_toml_overrides_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config").mkdir()
            shutil.copy(REPO_ROOT / "config" / "default.toml", root / "config")
            (root / "config" / "local.toml").write_text('[interview]\ntone = "formal"\n')
            config = load_config(root)
        self.assertEqual(config.interview.tone, "formal")
        self.assertEqual(config.interview.question_count, CONFIG.interview.question_count)


if __name__ == "__main__":
    unittest.main()
