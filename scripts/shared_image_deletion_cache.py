"""Reuse identical per-AP terms while enumerating deletions from one state.

J(A, B) = J_A(A) + J_B(B) + C(A, B). A singleton and a paired deletion can
contain exactly the same A (or B) state. Only that independent term is reused;
the joint image term is evaluated anew for every complete trial state.
"""

import numpy as np


class DeletionCache:
    def __init__(self, models, parameters, aps, image):
        self.models = models
        self.parameters = {ap: parameters[ap].copy() for ap in aps}
        self.aps = aps
        self.image = image
        self.values = {ap: {} for ap in aps}
        self.range_evaluations = 0

    def __call__(self, removed):
        assert set(removed).issubset(self.aps)
        trial = {}
        values = []
        for ap in self.aps:
            key = tuple(removed.get(ap, ()))
            trial[ap] = np.delete(self.parameters[ap], key, axis=0)
            if key not in self.values[ap]:
                self.values[ap][key] = self.models[ap].objective(trial[ap])[0]
                self.range_evaluations += 1
            values.append(self.values[ap][key])
        return sum(values) + self.image(trial)[0], trial
