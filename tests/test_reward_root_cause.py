"""Root cause of the unscorable GRPO samples: math-verify finds no expression in Boolean gold answers.

TRL v0.26.2 ``accuracy_reward`` calls ``math_verify.parse(gold)`` with the default LaTeX and
expression extractors and returns ``None`` when the result is empty
(https://github.com/huggingface/trl/blob/v0.26.2/trl/rewards/accuracy_rewards.py#L57-L75).
"""
import pytest

mv = pytest.importorskip("math_verify")

# parsing_timeout=None skips math-verify's timeout wrapper: signal.alarm on POSIX, a multiprocessing
# fallback on Windows (math_verify/utils.py) that returned [] for every input when tried here.


@pytest.mark.parametrize("gold", ["Yes", "No", "True", "False"])
def test_boolean_gold_answers_are_unparseable(gold):
    assert mv.parse(gold, parsing_timeout=None) == []


@pytest.mark.parametrize("gold", ["3", r"\frac{1}{2}"])
def test_numeric_gold_answers_parse(gold):  # control: the parser itself works
    assert mv.parse(gold, parsing_timeout=None) != []
