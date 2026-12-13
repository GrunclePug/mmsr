"""Generate or check the v1 PCA fixtures with NumPy's exact float64 SVD."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def normalized(rows: list[list[float]]) -> np.ndarray:
    matrix = np.asarray(rows, dtype=np.float64)
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)


def relative_residual(centered: np.ndarray, default_pcs: np.ndarray) -> float:
    residual = centered - (centered @ default_pcs) @ default_pcs.T
    total_energy = np.einsum("ij,ij->i", centered, centered)
    residual_energy = np.einsum("ij,ij->i", residual, residual)
    return float(np.mean(residual_energy / np.maximum(total_energy, 1e-12)))


def fit_reference(fixture: dict) -> dict:
    vectors = normalized(fixture["vectors"])
    mean = vectors.mean(axis=0)
    centered = vectors - mean
    _, singular_values, v_t = np.linalg.svd(centered, full_matrices=False)
    rank = int(np.count_nonzero(singular_values > max(1e-6 * singular_values[0], 1e-9)))
    retained = min(rank, 32)
    components = v_t[:retained].T.copy()
    for column in components.T:
        max_abs = np.max(np.abs(column))
        pivot = np.flatnonzero(np.abs(column) >= max_abs - 1e-6)[0]
        if column[pivot] < 0:
            column *= -1
    variance_ratio = singular_values[:retained] ** 2
    if rank:
        variance_ratio /= np.sum(singular_values**2)

    expected = {
        "mean": mean.tolist(),
        "rank": rank,
        "singular_values": singular_values[:retained].tolist(),
        "explained_variance_ratio": variance_ratio.tolist(),
    }
    if "projector_blocks" in fixture:
        derived_blocks: list[list[int]] = []
        sv = singular_values[:retained]
        start_idx = 0
        while start_idx < len(sv):
            end_idx = start_idx + 1
            while end_idx < len(sv) and (sv[end_idx - 1] - sv[end_idx]) / max(float(sv[end_idx - 1]), 1e-12) <= 1e-4:
                end_idx += 1
            derived_blocks.append([start_idx, end_idx])
            start_idx = end_idx
        assert fixture["projector_blocks"] == derived_blocks, (
            f"projector_blocks {fixture['projector_blocks']} != tie-rule blocks {derived_blocks}"
        )
        expected["projectors"] = [
            (components[:, start:stop] @ components[:, start:stop].T).tolist()
            for start, stop in fixture["projector_blocks"]
        ]
        return expected

    default_pcs = components[:, :3]
    scores = centered @ default_pcs
    radius = float(np.quantile(np.linalg.norm(scores, axis=1), 0.95, method="linear"))
    scale = 12.0 / radius if rank and radius >= 1e-9 else 1.0
    baseline = relative_residual(centered, default_pcs)

    def project_3d(rows: np.ndarray) -> list[list[float]]:
        coordinates = (rows @ default_pcs) * scale
        return np.pad(coordinates, ((0, 0), (0, 3 - default_pcs.shape[1]))).tolist()

    expected.update(
        components=components.tolist(),
        scale=scale,
        fit_baseline_residual=baseline,
        coordinates=project_3d(centered),
    )
    if "selected_axes" in fixture:
        selected_pcs = components[:, fixture["selected_axes"]]
        expected["out_of_sample"] = {}
        for name, rows in fixture["out_of_sample"].items():
            new_centered = normalized(rows) - mean
            energy = relative_residual(new_centered, default_pcs)
            expected["out_of_sample"][name] = {
                "coordinates": project_3d(new_centered),
                "selected_coordinates": ((new_centered @ selected_pcs) * scale).tolist(),
                "residual_energy": energy,
                "refit_recommended": 1 - baseline > 1e-6 and 1 - energy < 0.75 * (1 - baseline),
            }
    return expected


def fixture_cases() -> dict:
    def cohort(rows: list[list[float]], **options: object) -> dict:
        return {
            "version": 1,
            "layout_space_id": {"model_id": "synthetic-layout-v1", "dim": len(rows[0])},
            "vectors": rows,
            **options,
        }

    def signed_basis(counts: list[int]) -> list[list[float]]:
        axes = [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]]
        return [
            [sign * value for value in axis]
            for axis, count in zip(axes, counts, strict=True)
            for _ in range(count)
            for sign in (1, -1)
        ]

    drift_rows = [
        [sign * weight for sign, weight in zip(signs, [4, 3, 2, 1], strict=True)]
        for signs in product((-1, 1), repeat=4)
    ]
    drift_rows.append(drift_rows[-1])
    return {
        "full_rank": cohort([[3, 1, 0], [-4, 2, 0], [1, 2, 2], [0, -3, 1], [0, 2, -4], [1, 0, -1]]),
        "rank_2": cohort([[4, 0, 3, 0], [-4, 0, 3, 0], [0, 4, 3, 0], [0, -4, 3, 0], [8, 0, 6, 0]]),
        "rank_1": cohort([[5, 0], [-2, 0], [3, 0], [0, 0]]),
        "rank_0_identical": cohort([[2, -3, 6]] * 4),
        "internal_tie_s2_s3": cohort(signed_basis([3, 2, 2, 1]), projector_blocks=[[0, 1], [1, 3], [3, 4]]),
        "cutoff_tie_s3_s4": cohort(signed_basis([3, 2, 1, 1]), projector_blocks=[[0, 1], [1, 2], [2, 4]]),
        "sign_near_tie": cohort([[-0.9999995, 1, 0], [1.999999, -2, 0], [-2.9999985, 3, 0]]),
        "quantile_type7": {
            "version": 1,
            "probability": 0.95,
            "samples": [
                [1, 0, 7, 2],
                [7, 4, 12, 15, 1],
                [12, 3, 0, 8, 4, 6, 1, 15, 2, 7, 9, 5, 10, 21, 13, 11],
            ],
        },
        "transform_and_drift": cohort(
            drift_rows,
            selected_axes=[0, 2, 3],
            out_of_sample={
                "near": [[8, 6, 4, 2], [-3, -2, 0, 0]],
                "drifted": [[0, 0, 0, 7], [0, 0, 0, -2], [0, 0, 1, 5]],
            },
        ),
    }


def expected_values(fixture: dict) -> dict:
    if "samples" in fixture:
        return {
            "quantiles": [
                float(np.quantile(sample, fixture["probability"], method="linear")) for sample in fixture["samples"]
            ]
        }
    return fit_reference(fixture)


def assert_matches(actual: object, expected: object, field: str) -> None:
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and actual.keys() == expected.keys(), field
        for key, value in expected.items():
            assert_matches(actual[key], value, f"{field}.{key}")
    elif isinstance(expected, (float, list)):
        np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=0, err_msg=field)
    else:
        assert type(actual) is type(expected) and actual == expected, field


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare existing JSON with the NumPy reference")
    args = parser.parse_args()
    for name, fixture in fixture_cases().items():
        path = ROOT / f"{name}.json"
        if args.check:
            stored = json.loads(path.read_text(encoding="utf-8"))
            expected = stored.pop("expected")
            assert stored == fixture, f"{name}: fixture inputs differ"
            assert_matches(expected_values(stored), expected, name)
            print(f"PASS {path.name}")
        else:
            fixture["expected"] = expected_values(fixture)
            path.write_text(json.dumps(fixture, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
