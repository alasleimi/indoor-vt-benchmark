"""Recover an inconsistent numerical objective without changing its model.

Only the existing terminal consistency assertion triggers this policy. Continue
from the last accepted source state with successively tighter matching solves
(1e-7, 1e-9, then the existing strict-reference tolerance, 1e-11). The objective,
source moves, gradient checks and acceptance thresholds stay unchanged. Neither
truth nor reconstruction metrics enter this decision.
"""

from functools import wraps
import time


POLICY = "terminal_precision_v1"
STRICT_TOLERANCE = 1e-11
RECOVERY_TOLERANCES = (1e-7, 1e-9, STRICT_TOLERANCE)


def recover_terminal_precision(fit_once):
    @wraps(fit_once)
    def fit(*args, engines=None, checkpoint=None, initial_state=None, **kwargs):
        started = time.perf_counter()
        previous_seconds = 0.0 if initial_state is None else initial_state["seconds"]
        latest = initial_state
        events = []
        original = {
            ap: engine.tolerance
            for ap, engine in (engines or {}).items()
            if hasattr(engine, "tolerance") and isinstance(getattr(engine, "warm", None), dict)
        }

        def with_events(state):
            audit = list(state["numerical_audit"])
            audit.extend(event for event in events if event not in audit)
            return dict(state, numerical_audit=audit)

        def save(state):
            nonlocal latest
            latest = with_events(state) if events else state
            if checkpoint is not None:
                checkpoint(latest)

        try:
            if latest is not None:
                prior_events = [
                    row
                    for row in latest["numerical_audit"]
                    if row.get("kind") == "terminal_precision" and row.get("policy") == POLICY
                ]
                if prior_events:
                    effective = prior_events[-1]["tolerance"]
                    assert set(effective) == set(original)
                    for ap, value in effective.items():
                        assert STRICT_TOLERANCE <= value <= original[ap]
                        engines[ap].tolerance = value
                        engines[ap].warm.clear()
            while True:
                try:
                    result = fit_once(
                        *args, engines=engines, checkpoint=save, initial_state=latest, **kwargs
                    )
                    if events:
                        result = with_events(result)
                        result["seconds"] = previous_seconds + time.perf_counter() - started
                    return result
                except AssertionError as error:
                    if (
                        error.args != ("Joint terminal objective differs",)
                        or not original
                        or len(original) != len(engines)
                        or all(engine.tolerance <= STRICT_TOLERANCE for engine in engines.values())
                    ):
                        raise
                    before = {ap: engine.tolerance for ap, engine in engines.items()}
                    after = {
                        ap: next((level for level in RECOVERY_TOLERANCES if level < value), value)
                        for ap, value in before.items()
                    }
                    events.append(
                        dict(
                            kind="terminal_precision",
                            policy=POLICY,
                            reason=str(error),
                            previous_tolerance=before,
                            tolerance=after,
                            completed_steps=0 if latest is None else latest["completed_steps"],
                            model_changed=False,
                            acceptance_thresholds_changed=False,
                        )
                    )
                    for ap, engine in engines.items():
                        engine.tolerance = after[ap]
                        engine.warm.clear()
                    if latest is not None:
                        latest = with_events(latest)
                        latest["seconds"] = previous_seconds + time.perf_counter() - started
                        if checkpoint is not None:
                            checkpoint(latest)
        finally:
            for ap, value in original.items():
                engines[ap].tolerance = value

    return fit
