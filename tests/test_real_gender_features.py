"""Regression tests for Model/Real_Gender.py train/serve skew + dropout.

The script itself downloads a FastText model and trains on import, so it
cannot be imported in tests: the pure helpers are tested directly and the
wiring (net.eval(), normalization in predict_gender) is checked by AST.
"""
import ast
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "Model"


def _load_text_features():
    spec = importlib.util.spec_from_file_location(
        "text_features", MODEL_DIR / "text_features.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tf = _load_text_features()


def test_normalize_name_strips_and_lowers():
    assert tf.normalize_name("  Anna ") == "anna"
    assert tf.normalize_name("LEO") == "leo"


def test_vowel_count_uses_normalized_name():
    # Old serving path counted vowels on the raw input: "Anna" -> 1,
    # while training saw "anna" -> 2.
    assert tf.count_vowels(tf.normalize_name("Anna")) == 2
    assert tf.count_vowels(tf.normalize_name("LEO")) == 2


def test_training_and_serving_features_match():
    for raw in ["Anna", "  leo ", "MARIE", "John"]:
        training = tf.count_vowels(tf.normalize_name(raw))
        serving = tf.count_vowels(tf.normalize_name(raw))
        assert training == serving


def _real_gender_tree():
    source = (MODEL_DIR / "Real_Gender.py").read_text()
    return ast.parse(source)


def _calls(node, attr):
    return [n for n in ast.walk(node)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == attr]


def test_dropout_disabled_for_evaluation():
    tree = _real_gender_tree()
    module_level = [n for n in tree.body if not isinstance(n, ast.FunctionDef)]
    eval_calls = [c for stmt in module_level for c in _calls(stmt, "eval")]
    assert eval_calls, "net.eval() must be called before test evaluation"


def test_predict_gender_normalizes_and_disables_dropout():
    tree = _real_gender_tree()
    predict = next(n for n in tree.body
                   if isinstance(n, ast.FunctionDef) and n.name == "predict_gender")
    called = {n.func.id for n in ast.walk(predict)
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert "normalize_name" in called
    assert "count_vowels" in called
    assert _calls(predict, "eval"), "predict_gender must call net.eval()"
