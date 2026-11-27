"""Evaluate the actual SMART-LEA update at user-selected starting positions."""

from functools import lru_cache
import numpy as np
from shapely.geometry import Point, Polygon
from .artifacts import read_npz
from .presets import smart_lea
from ..science.models import SourceMap


def lea_parameters(receipt):
    method = receipt["method"]
    if method in ("smart_lea", "smart_lea_truth") or method.endswith("_lea"):
        return receipt["parameters"]
    if method == "joint" or method.endswith("_joint"):
        return receipt["parameters"]["lea"]
    raise ValueError("This result does not contain SMART-LEA refinement")


def update_evidence(lea, query, point, sources):
    point = np.asarray(point, float)
    result = lea.step(query, point, sources)
    associations = result.evidence.get("associations", [])
    gradient = np.zeros(3)
    before = []
    after = []
    for ap, a, b, _ in associations:
        anchor = sources.by_ap[ap][b]
        delta = point - anchor
        length = np.linalg.norm(delta)
        error = length - query[ap][a]
        before.append(error)
        after.append(np.linalg.norm(result.xyz - anchor) - query[ap][a])
        if length > 0:
            gradient += error * delta / length
    if associations:
        gradient /= len(associations)
    return dict(
        point=np.asarray(point),
        updated=result.xyz,
        displacement=result.xyz - point,
        negative_gradient=-gradient,
        status=result.status,
        matches=len(associations),
        range_rmse_before=float(np.sqrt(np.mean(np.square(before)))) if before else None,
        range_rmse_after=float(np.sqrt(np.mean(np.square(after)))) if after else None,
        associations=associations,
        fit=result.evidence.get("fit"),
    )


class LEAFields:
    def __init__(self, studies):
        self.studies = studies

    @lru_cache(maxsize=8)
    def saved(self, trial):
        owner = self.studies.owner(trial)
        receipt = owner.receipt(trial)
        lea_parameters(receipt)
        if not receipt.get("outcome"):
            raise ValueError("Choose a saved evaluated result")
        return owner, receipt, read_npz(owner.run_root / receipt["outcome"])[0]

    def request(
        self,
        trial,
        case="0",
        query="0",
        ap="A+B",
        height="",
        resolution="15",
        focus="room",
        radius="0.5",
        **kwargs,
    ):
        owner, receipt, detail = self.saved(trial)
        records = detail["queries"]
        ci = int(case)
        qi = int(query)
        n = int(resolution)
        if not 5 <= n <= 25:
            raise ValueError("Grid resolution must be between 5 and 25")
        if ap not in ("A", "B", "A+B"):
            raise ValueError("Unknown AP")
        if not 0 <= ci < len(records):
            raise ValueError("Unknown saved query case")
        record = records[ci]
        if not 0 <= qi < len(record["query_ids"]):
            raise ValueError("Unknown query index")
        room = owner.rooms[record["room"]]
        layout = next(x for x in room["layouts"] if x["id"] == record["layout"])
        observation = owner.observations.queries(
            room, layout, receipt["level"], record["repetition"], receipt["split"]
        )
        np.testing.assert_array_equal(observation.position_ids, record["query_ids"])
        truth = observation.xyz[qi]
        z = float(height) if height != "" else float(truth[2])
        if not np.isfinite(z) or not 0 <= z <= room["ceiling_m"]:
            raise ValueError("Slice height must be inside room height")
        if receipt["method"] == "smart_lea_truth":
            by_ap = owner.truths[record["room"]].by_ap
            source_label = "Ground-truth VTs (diagnostic control)"
        else:
            source = next(
                r
                for r in detail["sources"]
                if r["room"] == record["room"] and r["repetition"] == record["repetition"]
            )
            by_ap = source["by_ap"]
            source_label = "Saved reconstructed VTs"
        sources = SourceMap({a: np.asarray(by_ap[a]) for a in ap.split("+")})
        measured = {a: observation.channels[a][qi] for a in sources.by_ap}
        lea = smart_lea(lea_parameters(receipt), unify=receipt["unify"])
        polygon = Polygon(room["polygon_xy"])
        xmin, ymin, xmax, ymax = polygon.bounds
        if focus not in ("room", "query", "initial"):
            raise ValueError("Unknown field extent")
        if focus != "room":
            radius = float(radius)
            if not np.isfinite(radius) or radius <= 0:
                raise ValueError("Field radius must be positive")
            center = truth if focus == "query" else record["initial_xyz"][qi]
            xmin, ymin = max(xmin, center[0] - radius), max(ymin, center[1] - radius)
            xmax, ymax = min(xmax, center[0] + radius), min(ymax, center[1] + radius)
            if xmin >= xmax or ymin >= ymax:
                raise ValueError("Selected field extent is outside the room")
        points = [
            np.array([x, y, z])
            for y in np.linspace(ymin, ymax, n)
            for x in np.linspace(xmin, xmax, n)
            if polygon.covers(Point(x, y))
        ]
        vectors = []
        for point in points:
            v = update_evidence(lea, measured, point, sources)
            v.pop("associations")
            v["position_error_before"] = float(np.linalg.norm(point - truth))
            v["position_error_after"] = float(np.linalg.norm(v["updated"] - truth))
            vectors.append(v)
        initial = record["initial_xyz"][qi]
        point = initial.copy()
        trajectory = [point.copy()]
        trace = []
        for _ in range(lea.iterations):
            v = update_evidence(lea, measured, point, sources)
            trace.append(v)
            if v["status"] != "ok":
                trajectory.append(initial.copy())
                break
            point = v["updated"]
            trajectory.append(point.copy())
        full_ap = ap == "A+B"
        parity = float(np.linalg.norm(trajectory[-1] - record["xyz"][qi])) if full_ap else None
        return dict(
            trial=trial,
            method=receipt["label"],
            parameters=lea_parameters(receipt),
            unify=receipt["unify"],
            sigma=receipt["level"],
            ap=ap,
            case=ci,
            query=qi,
            query_id=int(record["query_ids"][qi]),
            height=z,
            focus=focus,
            bounds_xy=[xmin, ymin, xmax, ymax],
            cases=[
                dict(
                    index=i,
                    room=r["room"],
                    layout=r["layout"],
                    repetition=r["repetition"],
                    queries=len(r["query_ids"]),
                    realization=owner.config["observations"][
                        receipt["split"] + "_repetitions"
                    ].index(r["repetition"])
                    + 1,
                    obstacles=next(
                        candidate["box_count"]
                        for candidate in owner.rooms[r["room"]]["layouts"]
                        if candidate["id"] == r["layout"]
                    ),
                )
                for i, r in enumerate(records)
            ],
            query_ids=record["query_ids"],
            vectors=vectors,
            truth=truth,
            initial=initial,
            saved_final=record["xyz"][qi] if full_ap else None,
            trajectory=trajectory,
            trace=trace,
            saved_endpoint_difference_m=parity,
            source_label=source_label,
            source_counts={a: len(x) for a, x in sources.by_ap.items()},
            scene=dict(
                polygon_xy=room["polygon_xy"],
                ceiling_m=room["ceiling_m"],
                obstacles=layout.get("boxes", []),
            ),
            definition="Each arrow is one actual SMART-LEA step T(x)-x for a fixed noisy query and fixed saved VT map. Associations are recomputed at each grid point. The gradient holds those associations fixed and differentiates mean squared range error / 2. Arrows show XY projection; Z updates remain in the hover values. Truth is used for diagnostics and display only.",
        )
