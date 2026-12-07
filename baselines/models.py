"""Zestaw klasyfikatorów porównawczych (ustawienia domyślne bibliotek, bez dostrajania)."""

from baselines.classifiers import MajorityClassifier, RandomClassifier
from baselines.rule_learners import CartClassifier, FigsClassifier, RipperClassifier


def make_baseline_models(names, nominal_values, random_state):
    """Słownik {nazwa: klasyfikator} – wszystkie metody porównawcze poza EDRL-MD."""
    return {
        "Większościowy": MajorityClassifier(),
        "Losowy (równe szanse)": RandomClassifier(random_state=random_state),
        "Losowy (proporcjonalny)": RandomClassifier(proportional=True, random_state=random_state),
        "CART (drzewo)": CartClassifier(nominal_values=nominal_values, feature_names=names,
                                        random_state=random_state),
        "CART (głębokość ≤ 4)": CartClassifier(nominal_values=nominal_values, feature_names=names,
                                               max_depth=4, random_state=random_state),
        "RIPPER": RipperClassifier(nominal_values=nominal_values, feature_names=names,
                                   random_state=random_state),
        "FIGS": FigsClassifier(nominal_values=nominal_values, feature_names=names,
                               random_state=random_state),
    }
