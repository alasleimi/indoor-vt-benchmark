"""Construct the recorded source-set model without discarding search options."""

from bernoulli_range_finisher import CalibratedBandwidthSettings
from shared_image_likelihood_finisher import (
    SharedImageSettings,
    SharedImageReplacementSettings,
    SharedImagePrescreenSettings,
)


def settings_from_parameters(parameters):
    fields = {k: v for k, v in parameters.items() if k != "numerics"}
    fields["model"] = CalibratedBandwidthSettings(**fields["model"])
    cls = SharedImageSettings
    if "replacement_evaluations" in fields:
        budget = fields["replacement_evaluations"]
        assert isinstance(budget, int) and not isinstance(budget, bool) and budget >= 0
        cls = SharedImageReplacementSettings
    if "prescreen_before_refinement" in fields:
        assert "replacement_evaluations" in fields
        assert isinstance(fields["prescreen_before_refinement"], bool)
        cls = SharedImagePrescreenSettings
    return cls(**fields)


def reuse_deletion_terms(numerics):
    """Execution-only reuse; omitted means the unchanged historical path."""
    enabled = numerics.get("reuse_deletion_terms", False)
    assert isinstance(enabled, bool)
    return enabled
