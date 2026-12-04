"""Literal dependency-injected construction of the viewer's frozen pipelines."""

from dataclasses import dataclass
from functools import partial
import numpy as np
from indoor_vt.science.models import SourceMap, Prediction
from indoor_vt.science.grouping import (
    nearest_neighborhoods,
    NeighborhoodPairs,
    StarGrouper,
    group_within_scopes,
)
from indoor_vt.science.matching import MPUrgeMatcher, FullRangeHungarianMatcher
from indoor_vt.science.estimation import Multilateration3D
from indoor_vt.science.reconstruction import match_pairs
from indoor_vt.science.ral import RangeAssignmentLocalizer, ConstantScaleRangeAssignmentLocalizer
from indoor_vt.science.localization import SmartLEA
from indoor_vt.execution.reconstruction import fit_groups
from indoor_vt.execution.presets import mpurge_map, smart_lea


@dataclass(frozen=True)
class LocalStarProposals:
    neighborhoods: object
    matcher: object
    grouper: object
    estimator: object

    def generate(self, survey):
        pairs = NeighborhoodPairs(self.neighborhoods)(survey.xyz)
        scopes = self.neighborhoods(survey.xyz)
        graphs = match_pairs(survey, pairs, self.matcher)
        return {
            ap: fit_groups(
                survey.xyz,
                rows,
                group_within_scopes(graphs[ap], scopes, self.grouper),
                self.estimator,
            )["xyz"]
            for ap, rows in survey.channels.items()
        }


@dataclass(frozen=True)
class SharedImageReconstructor:
    proposer: LocalStarProposals
    parameters: dict

    def fit(self, survey):
        from shared_image_configuration import settings_from_parameters, reuse_deletion_terms
        from shared_image_likelihood_finisher import fit
        from likelihood_gpu_reductions import GPUInference

        p = self.parameters
        return fit(
            survey.xyz,
            survey.channels,
            self.proposer.generate(survey),
            settings_from_parameters(p),
            engines={
                ap: GPUInference(
                    p["numerics"]["tolerance"], raw_pointers=True, packed_transfers=False
                )
                for ap in survey.channels
            },
            coordinate_scaling=p["numerics"]["coordinate_scaling"],
            image_aware_ranking=p["numerics"]["image_aware_ranking"],
            proposal_backend=p["numerics"]["proposal_backend"],
            reuse_deletion_terms=reuse_deletion_terms(p["numerics"]),
        )


@dataclass(frozen=True)
class RangeLocalizationPipeline:
    reconstructor: SharedImageReconstructor
    initializer: object
    refiner: object = None

    def predict(self, queries, survey, reconstruction, calibration_xyz):
        sources = reconstruction["xyz"]
        if isinstance(self.initializer, ConstantScaleRangeAssignmentLocalizer):
            initial, audit = self.initializer.predict(
                queries, survey_xyz=survey.xyz, sources=sources, calibration_xyz=calibration_xyz
            )
        elif isinstance(self.initializer, RangeAssignmentLocalizer):
            initial, audit = self.initializer.predict(
                queries,
                survey_xyz=survey.xyz,
                sources=sources,
                estimated_noise={ap: n["sigma_m"] for ap, n in reconstruction["noise"].items()},
                calibration_xyz=calibration_xyz,
            )
        else:
            fitted = self.initializer.fit(survey)
            initial = np.array([fitted.predict(q).xyz for q in queries])
            audit = {"initializer": "mpurge_map"}
        if self.refiner is None:
            return initial, audit
        source_map = SourceMap(sources)
        return np.array(
            [
                self.refiner.predict(q, Prediction(x), source_map).xyz
                for q, x in zip(queries, initial)
            ]
        ), audit


def star_likelihood_reconstructor(generator, finisher):
    return SharedImageReconstructor(
        proposer=LocalStarProposals(
            neighborhoods=partial(nearest_neighborhoods, size=generator["neighbors"]),
            matcher=MPUrgeMatcher(
                half_window=generator["half_window"],
                alpha=generator["alpha"],
                size_unification_norm=None,
            ),
            grouper=StarGrouper(),
            estimator=Multilateration3D(),
        ),
        parameters=finisher,
    )


def star_finisher_ral(generator, finisher, ral):
    return RangeLocalizationPipeline(
        reconstructor=star_likelihood_reconstructor(generator, finisher),
        initializer=RangeAssignmentLocalizer(**ral),
    )


def star_finisher_ral_smartlea(generator, finisher, ral, lea):
    return RangeLocalizationPipeline(
        reconstructor=star_likelihood_reconstructor(generator, finisher),
        initializer=RangeAssignmentLocalizer(**ral),
        refiner=smart_lea(lea, unify=lea["unify"]),
    )


def star_finisher_smartlea(generator, finisher, map_parameters, lea):
    return RangeLocalizationPipeline(
        reconstructor=star_likelihood_reconstructor(generator, finisher),
        initializer=mpurge_map(map_parameters, unify=map_parameters["unify"]),
        refiner=smart_lea(lea, unify=lea["unify"]),
    )


def star_finisher_range_smartlea(generator, finisher, map_parameters, iterations):
    return RangeLocalizationPipeline(
        reconstructor=star_likelihood_reconstructor(generator, finisher),
        initializer=mpurge_map(map_parameters, unify=map_parameters["unify"]),
        refiner=SmartLEA(
            matcher=FullRangeHungarianMatcher(),
            estimator=Multilateration3D(),
            iterations=iterations,
        ),
    )


def star_finisher_constant_ral(generator, finisher, ral):
    return RangeLocalizationPipeline(
        reconstructor=star_likelihood_reconstructor(generator, finisher),
        initializer=ConstantScaleRangeAssignmentLocalizer(**ral),
    )
