"""断网整数工位系数包的正确性回归测试（纯标准库 + NumPy，不依赖数据库）。

运行：python -m tests.test_workstation
"""

import itertools
import random
import sys
from decimal import Decimal
from fractions import Fraction

from src.domain.fixtures import demo_rows
from src.domain.project import analyze
from src.domain.records import normalize_rows, predictors
from src.domain.workstation import (
    NEIGHBORHOOD_RADIUS, affine_structure, calibration_span, choose_package,
    evaluate_package, package_payload, reference_affine,
)
from src.domain.workstation_rules import default_rules


def test_affine_structure_extrema():
    rng = random.Random(21)
    for _ in range(500):
        m = rng.randint(1, 6)
        weights = tuple(rng.randint(-10, 10) for _ in range(m))
        bounds = tuple(rng.randint(1, 8) for _ in range(m))
        constant = rng.randint(-40, 40)
        values = {constant}
        for weight, bound in zip(weights, bounds):
            values = {v + weight * u for v in values for u in range(bound + 1)}
        _, s_plus, s_minus = affine_structure(constant, weights, bounds)
        assert min(values) == constant - s_minus
        assert max(values) == constant + s_plus


def _demo_artifacts():
    rows = normalize_rows(demo_rows())
    result = analyze(rows, {})
    frozen = next(t for t in result["tables"] if t["key"] == "frozen_calibration")
    target_mean = result["metrics"]["训练抗折均值（MPa）"]
    rules = default_rules()
    affine = reference_affine(frozen["rows"], target_mean, rules)
    span = calibration_span(frozen["rows"], rules)
    x = predictors(rows)
    registered = [
        tuple(channel.to_tick(x[i, j]).numerator
              for j, channel in enumerate(rules.channels))
        for i in range(len(rows))
    ]
    return rows, rules, affine, span, registered


def test_reference_matches_float_model():
    rows, rules, affine, _, _ = _demo_artifacts()
    result = analyze(rows, {})
    frozen = next(t for t in result["tables"] if t["key"] == "frozen_calibration")
    target_mean = result["metrics"]["训练抗折均值（MPa）"]
    x = predictors(rows)
    worst = 0.0
    for i in range(len(rows)):
        ticks = tuple(rules.channels[j].to_tick(x[i, j]).numerator
                      for j in range(len(rules.channels)))
        rational = float(affine.value(ticks))
        float_y = target_mean + sum(
            row["coefficient_mpa"] * (x[i, j] - row["train_mean"])
            for j, row in enumerate(frozen["rows"]))
        worst = max(worst, abs(rational - float_y))
    assert worst < 1e-14


def test_package_selection_and_capacity():
    _, rules, affine, span, registered = _demo_artifacts()
    best, candidates = choose_package(affine, span, rules, registered, int_bits=64)
    assert best is not None
    assert best.feasible
    assert best.capacity.fits
    assert best.capacity.max_abs_running < 2 ** 31
    assert best.decision.registered_consistent
    assert best.decision.neighborhood_proven
    # 误差最小者入选。
    valid = [c for c in candidates if c.feasible]
    assert best.error_bound_mpa == min(c.error_bound_mpa for c in valid)


def test_narrow_width_rejected():
    _, rules, affine, span, registered = _demo_artifacts()
    best, _ = choose_package(affine, span, rules, registered, int_bits=16)
    assert best is None  # 16 位容量不足，全部拒绝。


def test_registered_decisions_match_reference():
    rows, rules, affine, span, registered = _demo_artifacts()
    best, _ = choose_package(affine, span, rules, registered, int_bits=64)
    payload = package_payload(best, rules, span, 1, 64)
    threshold = Fraction(Decimal("4.2"))
    for row in rows:
        readings = {channel.feature: row[channel.feature]
                    for channel in rules.channels}
        out = evaluate_package(payload, readings)
        ticks = tuple(out["ticks"])
        inside = all(
            item["lower_tick"] <= tick <= item["upper_tick"]
            for tick, item in zip(ticks, payload["calibration_span"]))
        if inside:
            assert (affine.value(ticks) < threshold) == out["below_screening_line"]


def test_neighborhood_enumeration_exhaustive_radius_one():
    """独立实现的半径 1 邻域穷举，与选包结论互相印证。"""
    _, rules, affine, span, registered = _demo_artifacts()
    best, _ = choose_package(affine, span, rules, registered, int_bits=64)
    threshold = Fraction(Decimal("4.2"))
    q = best.strength_step
    for tick in registered:
        local = tuple(u - lo for u, lo in zip(tick, span.lower_ticks))
        if any(v < 0 or v > w for v, w in zip(local, span.widths)):
            continue
        ranges = [range(max(0, v - 1), min(w, v + 1) + 1)
                  for v, w in zip(local, span.widths)]
        for point in itertools.product(*ranges):
            physical = tuple(v + lo for v, lo in zip(point, span.lower_ticks))
            ref = affine.value(physical)
            word = best.offset + sum(
                b * u for b, u in zip(best.coefficients, physical))
            assert (ref < threshold) == (word < best.threshold_word)
    assert NEIGHBORHOOD_RADIUS >= 1
    assert q > 0


def main():
    tests = [obj for name, obj in sorted(globals().items())
             if name.startswith("test_") and callable(obj)]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"\n全部 {len(tests)} 项测试通过。")


if __name__ == "__main__":
    sys.exit(main())
