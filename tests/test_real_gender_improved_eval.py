"""Regression tests: Real_Gender_improved_Fail must evaluate with dropout off.

The script downloads a FastText model, trains and reads a CSV at import
time, so it cannot be imported in a test. These tests parse it with ``ast``
(stdlib only) and check the wiring statically:

- the network really contains Dropout layers (the premise of the bug);
- ``net.eval()`` is called before the test forward pass, so the reported
  test accuracy is not measured with dropout (p=0.5, twice) still active;
- ``net.eval()`` comes after the training loop, not before it.
"""

import ast
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "Model" / "Real_Gender_improved_Fail.py"


def parse_script():
    return ast.parse(SCRIPT.read_text(encoding="utf-8"))


def call_lines(tree, attr):
    """Line numbers of ``net.<attr>()`` calls, in source order."""
    lines = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == attr
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "net"
        ):
            lines.append(node.lineno)
    return sorted(lines)


class TestEvalMode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tree = parse_script()

    def test_network_has_dropout_layers(self):
        dropouts = [
            node
            for node in ast.walk(self.tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "Dropout"
        ]
        self.assertEqual(len(dropouts), 2)
        for node in dropouts:
            self.assertEqual(ast.literal_eval(node.args[0]), 0.5)

    def test_eval_called_before_test_forward(self):
        eval_lines = call_lines(self.tree, "eval")
        self.assertTrue(eval_lines, "net.eval() is never called: dropout stays on at test time")
        # Line of the test forward pass: y_pred = net(X_test_tensor)
        forward_lines = [
            node.lineno
            for node in ast.walk(self.tree)
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "y_pred" for t in node.targets)
        ]
        self.assertEqual(len(forward_lines), 1)
        self.assertLess(min(eval_lines), forward_lines[0])

    def test_eval_after_training_loop(self):
        eval_lines = call_lines(self.tree, "eval")
        self.assertTrue(eval_lines, "net.eval() is never called")
        # Training loop: for epoch in range(num_epochs)
        train_lines = [
            node.lineno
            for node in ast.walk(self.tree)
            if isinstance(node, ast.For)
            and isinstance(node.target, ast.Name)
            and node.target.id == "epoch"
        ]
        self.assertEqual(len(train_lines), 1)
        self.assertGreater(min(eval_lines), train_lines[0])

    def test_script_compiles(self):
        compile(SCRIPT.read_text(encoding="utf-8"), str(SCRIPT), "exec")


if __name__ == "__main__":
    unittest.main()
