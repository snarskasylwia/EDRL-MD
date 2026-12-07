"""Zestaw klasyfikatorów porównawczych (ustawienia domyślne bibliotek, bez dostrajania)."""

from baselines.classifiers import RandomClassifier
from baselines.rule_learners import CartClassifier, FigsClassifier, RipperClassifier


def make_baseline_models(names, nominal_values, random_state):
    """Słownik {nazwa: klasyfikator} – wszystkie metody porównawcze poza EDRL-MD."""
    return {
        "Losowy": RandomClassifier(random_state=random_state),
        "CART": CartClassifier(nominal_values=nominal_values, feature_names=names,
                               random_state=random_state),
        "RIPPER": RipperClassifier(nominal_values=nominal_values, feature_names=names,
                                   random_state=random_state),
        "FIGS": FigsClassifier(nominal_values=nominal_values, feature_names=names,
                               random_state=random_state),
    }
