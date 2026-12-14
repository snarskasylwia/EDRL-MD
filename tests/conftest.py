"""Shared test data: 5 credit-g clients.

    client   duration   purpose     class
    0        6          radio/tv    good
    1        48         radio/tv    bad
    2        12         education   good
    3        24         new car     bad
    4        60         education   good
"""

import numpy as np
import pytest

from edrl_md.rule import Attribute, Rule

PURPOSE_VALUES = ["new car", "radio/tv", "education"]  # position in the list = number in X


@pytest.fixture
def example():
    """Dictionary with the example data: X, y, is_positive (class good) and column descriptions."""
    X = np.array([[6, 1], [48, 1], [12, 2], [24, 0], [60, 2]], dtype=float)
    y = np.array(["good", "bad", "good", "bad", "good"])
    duration = Attribute("duration", thresholds=[-np.inf, 18, 54, np.inf])
    purpose = Attribute("purpose", values=PURPOSE_VALUES)
    return {"X": X, "y": y, "is_positive": y == "good", "attributes": [duration, purpose]}


def make_rule(attributes, target_class="good", lower=None, upper=None, purpose=None):
    """Rule on the example: lower/upper – duration threshold numbers, purpose – allowed values.

    EXAMPLE:  make_rule(attributes, upper=1)               -> duration < 18
              make_rule(attributes, purpose=["education"]) -> purpose = education
    """
    rule = Rule(attributes, target_class)
    if lower is not None:
        rule.lower[0] = lower
    if upper is not None:
        rule.upper[0] = upper
    if purpose is not None:
        rule.flags[1] = [value in purpose for value in PURPOSE_VALUES]
    return rule
