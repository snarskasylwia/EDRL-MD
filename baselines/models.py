"""The set of baseline classifiers (library default settings, no tuning)."""

from baselines.classifiers import RandomClassifier
from baselines.rule_learners import CartClassifier, FigsClassifier, RipperClassifier


def make_baseline_models(names, nominal_values, random_state):
    """Dictionary {name: classifier} – all baseline methods except EDRL-MD."""
    return {
        "Random": RandomClassifier(random_state=random_state),
        "CART": CartClassifier(nominal_values=nominal_values, feature_names=names,
                               random_state=random_state),
        "RIPPER": RipperClassifier(nominal_values=nominal_values, feature_names=names,
                                   random_state=random_state),
        "FIGS": FigsClassifier(nominal_values=nominal_values, feature_names=names,
                               random_state=random_state),
    }
