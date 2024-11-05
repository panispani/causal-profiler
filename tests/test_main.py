import json
import unittest
from unittest.mock import patch
from main import load_args, Args
import tempfile


class TestArgsLoader(unittest.TestCase):
    def setUp(self):
        self.default_args = Args(arg1="default_value1", arg2=0, arg3=False)

    def create_config_file(self, config_data):
        # Create a temporary JSON config file in text mode
        temp_config = tempfile.NamedTemporaryFile(
            delete=False, mode="w+", suffix=".json"
        )
        json.dump(config_data, temp_config)
        temp_config.seek(0)  # Go back to the start for reading if needed
        return temp_config

    def test_load_args_from_config_file(self):
        config_data = {"arg1": "config_value1", "arg2": 42, "arg3": True}
        with self.create_config_file(config_data) as config_file:
            with patch(
                "sys.argv", ["test_args_loader.py", f"--config={config_file.name}"]
            ):
                args = load_args()
        self.assertEqual(args.arg1, "config_value1")
        self.assertEqual(args.arg2, 42)
        self.assertTrue(args.arg3)

    def test_load_args_from_command_line(self):
        with patch(
            "sys.argv",
            ["test_args_loader.py", "--arg1=cli_value", "--arg2=99", "--arg3"],
        ):
            args = load_args()
        self.assertEqual(args.arg1, "cli_value")
        self.assertEqual(args.arg2, 99)
        self.assertTrue(args.arg3)

    def test_load_args_with_config_override(self):
        config_data = {"arg1": "config_value1", "arg2": 42, "arg3": True}
        with self.create_config_file(config_data) as config_file:
            with patch(
                "sys.argv",
                [
                    "test_args_loader.py",
                    f"--config={config_file.name}",
                    "--arg1=override_value",
                ],
            ):
                args = load_args()
        self.assertEqual(
            args.arg1, "override_value"
        )  # Command line should override config
        self.assertEqual(args.arg2, 42)  # From config file
        self.assertTrue(args.arg3)  # From config file

    def test_load_args_no_config(self):
        with patch("sys.argv", ["test_args_loader.py"]):
            args = load_args()
        self.assertEqual(args.arg1, self.default_args.arg1)
        self.assertEqual(args.arg2, self.default_args.arg2)
        self.assertEqual(args.arg3, self.default_args.arg3)


if __name__ == "__main__":
    unittest.main()
