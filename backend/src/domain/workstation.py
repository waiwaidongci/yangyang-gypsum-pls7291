"""把获批的浮点 PLS 冻结模型压缩为断网工位可执行的定长整数系数包。

两层网格
--------
* 物理量程网格（rules.channels，按仪器登记的 low/high/step）：工位能录入的全部
  读数。落在训练 min/max 之外的读数按业务规则直接标「越界优先实测」，不参与
  抗折筛查判定。
* 校准有效域网格（calibration span，训练 min/max 对齐到整数刻度后的箱体）：
  筛查线判定必须与原模型完全一致的可录组合空间。

记号
----
读数折成整数刻度 u，原单位读数 x = low + step·u。

* 参考模型（冻结浮点模型的精确有理形式）：F(u) = a0 + Σ a_j·u_j。
* 工位模型（仅定长整数）：G(u) = q·(b0 + Σ b_j·u_j)，q 为工位强度步长（MPa/字），
  筛查线 T 折成整数字 t，过线判定为整数比较 b0+Σb_j·u_j < t。

全网格判定一致性
----------------
直接枚举整个校准域（八通道笛卡尔积）是天文数字，因此分三层核验：

1. 格点间隙证明（快速）：参考式 F−T 是整数箱上的有理仿射式，其取值落在格点
   {c+g·z} 上。若零两侧的格点间隙严格大于量化误差闭式上界 E，则全网格判定必然
   一致。二进制浮点系数可能让 g 近零而无法证明，此时退到下一层。
2. 邻域全枚举（确定）：对台账每条登记读数，穷举其半径 N 邻域（每方向 2N+1 个
   刻度）内的全部可录整数组合，把参考式通分为整数仿射式后与工位整数式逐点比对
   过线符号（含踩线），得到确定性结论，纯整数运算。
3. 登记读数逐条核对（权威）：每条已登记读数分别用精确有理参考式与工位整数式
   计算并比对，越出校准域的读数按业务直接走优先实测，不参与筛查判定。

踩线（F=T）由「负值 / 非负值」的严格半平面划分精确覆盖。
"""

from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from math import gcd

from .workstation_rules import FEATURE_ORDER, WorkstationRules, decimal_step

# 默认扫描的工位强度步长（MPa/字）；最终只取不细于工位登记强度步长的候选。
DEFAULT_STRENGTH_STEPS = (
    "1e-8", "1e-7", "1e-6", "1e-5", "1e-4", "1e-3", "1e-2",
)

# 登记读数局部邻域证明的半径（每个通道上下各 N 个读数步长）。
NEIGHBORHOOD_RADIUS = 2

def _fr(decimal_like) -> Fraction:
    """有限 Decimal / 浮点 / 分数统一转精确有理数。"""
    if isinstance(decimal_like, Fraction):
        return decimal_like
    if isinstance(decimal_like, Decimal):
        numerator, denominator = decimal_like.as_integer_ratio()
        return Fraction(numerator, denominator)
    return Fraction(decimal_like)


@dataclass(frozen=True)
class RationalAffine:
    """冻结模型在物理量程整数刻度空间的精确有理仿射形式。"""
    constant: Fraction
    coefficients: tuple[Fraction, ...]
    feature_order: tuple[str, ...]

    def value(self, ticks: tuple[int, ...]) -> Fraction:
        return self.constant + sum(a * u for a, u in zip(self.coefficients, ticks))


@dataclass(frozen=True)
class CalibrationSpan:
    """训练 min/max 对齐到整数刻度后的校准有效域（以物理刻度表示）。"""
    lower_ticks: tuple[int, ...]
    upper_ticks: tuple[int, ...]

    @property
    def widths(self) -> tuple[int, ...]:
        return tuple(hi - lo for lo, hi in zip(self.lower_ticks, self.upper_ticks))


def calibration_span(frozen_rows: list[dict], rules: WorkstationRules) -> CalibrationSpan:
    """从冻结表的 train_min/train_max 取整到工位整数刻度，得到校准域箱体。"""
    by_feature = {row["feature"]: row for row in frozen_rows}
    lowers, uppers = [], []
    for feature in FEATURE_ORDER:
        channel = rules.channel(feature)
        low_tick = channel.to_tick(by_feature[feature]["train_min"])
        high_tick = channel.to_tick(by_feature[feature]["train_max"])
        if low_tick.denominator != 1 or high_tick.denominator != 1:
            raise ValueError(f"通道 {feature} 的训练边界未落在工位读数步长网格上。")
        lowers.append(low_tick.numerator)
        uppers.append(high_tick.numerator)
    return CalibrationSpan(tuple(lowers), tuple(uppers))


def reference_affine(frozen_rows: list[dict], target_mean: float,
                     rules: WorkstationRules) -> RationalAffine:
    """从 frozen_calibration 行重建物理刻度空间的精确参考模型。

    冻结模型原单位口径：ŷ = target_mean + Σ c_j·(x_j − mean_j)，
    代入 x_j = low_j + step_j·u_j 得
      a_j = c_j·step_j，a0 = target_mean + Σ c_j·(low_j − mean_j)。
    浮点冻结值按二进制精确值转有理数，参考模型与获批模型逐位同源。
    """
    by_feature = {row["feature"]: row for row in frozen_rows}
    if tuple(by_feature) != FEATURE_ORDER:
        raise ValueError("冻结校准表的通道顺序与工位规则不一致。")
    coefficients = []
    constant = Fraction(target_mean)
    for feature in FEATURE_ORDER:
        row = by_feature[feature]
        channel = rules.channel(feature)
        c = Fraction(float(row["coefficient_mpa"]))
        coefficients.append(c * _fr(channel.step))
        low_num, low_den = channel.low.as_integer_ratio()
        constant += c * (Fraction(low_num, low_den)
                         - Fraction(float(row["train_mean"])))
    return RationalAffine(constant, tuple(coefficients), FEATURE_ORDER)


# --------------------------------------------------------------------------- #
# 整数箱上仿射式的格点结构
# ---------------------------------------------------------------------------

def affine_structure(constant: int, weights: tuple[int, ...],
                     bounds: tuple[int, ...]) -> tuple[int, int, int]:
    """返回 (g, s_plus, s_minus)：取值 = constant + g·z 且落在 [c-S-, c+S+]。"""
    g = 0
    s_plus = 0
    s_minus = 0
    for weight, bound in zip(weights, bounds):
        g = gcd(g, abs(weight))
        if weight > 0:
            s_plus += weight * bound
        elif weight < 0:
            s_minus += (-weight) * bound
    return g, s_plus, s_minus


def _ceil_div(a: int, b: int) -> int:
    return -((-a) // b)


def lattice_gap_mpa(ref_constant: Fraction, ref_coefficients: tuple[Fraction, ...],
                    widths: tuple[int, ...]) -> tuple[Fraction, Fraction | None, Fraction | None]:
    """参考式在整数箱上的格点步长与零两侧的可靠间隙下界（MPa）。

    可达取值是格点 {c+g·z} 的子集（系数不同号时还会有洞），因此格点到零的距离
    是真实间隙的可靠下界：量化误差上界 E 严格小于两侧间隙时，全网格判定必然一致。
    孔洞只会让真实间隙更大，故该判据可靠但可能保守。
    """
    def lcm(a: int, b: int) -> int:
        return a // gcd(a, b) * b

    def gcd_frac(p: Fraction, q: Fraction) -> Fraction:
        return Fraction(gcd(p.numerator, q.numerator), lcm(p.denominator, q.denominator))

    g = ref_coefficients[0]
    for coefficient in ref_coefficients[1:]:
        g = gcd_frac(g, coefficient)
    s_plus = sum(max(a, 0) * n for a, n in zip(ref_coefficients, widths))
    s_minus = sum(max(-a, 0) * n for a, n in zip(ref_coefficients, widths))
    low, high = ref_constant - s_minus, ref_constant + s_plus

    def z_of(value: Fraction) -> Fraction:
        return (value - ref_constant) / g

    z_low = _ceil_div(z_of(low).numerator, z_of(low).denominator)
    z_high = z_of(high).numerator // z_of(high).denominator
    if z_low > z_high:
        return g, None, None
    gap_neg = gap_pos = None
    z_zero = -ref_constant / g
    z_cut_neg = _ceil_div(z_zero.numerator, z_zero.denominator) - 1
    z_hi_neg = min(z_high, z_cut_neg)
    if z_low <= z_hi_neg:
        gap_neg = -(ref_constant + g * z_hi_neg)
    z_cut_pos = _ceil_div(z_zero.numerator, z_zero.denominator)
    z_lo_pos = max(z_low, z_cut_pos)
    if z_lo_pos <= z_high:
        gap_pos = ref_constant + g * z_lo_pos
    return g, gap_neg, gap_pos


# --------------------------------------------------------------------------- #
# 系数包核验
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CapacityReport:
    int_bits: int
    limit: int
    max_abs_tick: int
    max_abs_coefficient: int
    max_abs_offset: int
    max_abs_product: int
    max_abs_running: int
    max_abs_final: int
    threshold_word: int
    fits: bool


@dataclass(frozen=True)
class DecisionReport:
    """过线判定核验结果（含踩线）。

    * full_grid_proven：格点间隙严格大于误差上界，校准域内全部可录整数组合的
      过线判定与原模型一致（数学证明，无需枚举）。
    * neighborhood_proven：每条登记读数在其半径 N 邻域内全枚举，判定全部一致。
    * registered_consistent：台账每条登记读数逐条整数核对一致（权威核对）。
    * consistent：登记读数全部一致即放行；邻域/全网格证明提供更强覆盖。
    """
    full_grid_proven: bool
    neighborhood_proven: bool
    registered_consistent: bool
    consistent: bool
    neighborhood_radius: int
    enumerated_combos: int
    lattice_step_mpa: str
    lattice_gap_mpa: str | None
    min_neighborhood_gap_mpa: str | None
    error_bound_mpa: str
    mismatch_kind: str | None
    checked_registered: int
    checked_in_span: int


@dataclass(frozen=True)
class PackageCandidate:
    strength_step: Fraction
    coefficients: tuple[int, ...]
    offset: int
    threshold_word: int
    capacity: CapacityReport
    decision: DecisionReport
    error_bound_mpa: Fraction
    error_bound_words: int
    feasible: bool
    reject_reason: str | None = None


def _round_half_up(value: Fraction) -> int:
    """确定性舍入：半值向远离零方向取整。"""
    whole = value.numerator // value.denominator
    if value * 2 >= 2 * whole + 1:
        return whole + 1
    return whole


def _capacity(bounds, coefficients, offset, threshold_word, int_bits: int) -> CapacityReport:
    """按工位整数位宽精确核算每个中间值的最坏绝对值（含逐项累加）。"""
    limit = (1 << (int_bits - 1)) - 1
    max_tick = max(bounds)
    max_coef = max((abs(b) for b in coefficients), default=0)
    max_offset = abs(offset)
    max_product = max((abs(b) * n for b, n in zip(coefficients, bounds)), default=0)
    running_pos = sum(max(b, 0) * n for b, n in zip(coefficients, bounds))
    running_neg = sum(max(-b, 0) * n for b, n in zip(coefficients, bounds))
    max_running = max(running_pos, running_neg)
    max_final = max(abs(running_pos + offset), abs(running_neg - offset))
    peaks = (max_tick, max_coef, max_offset, max_product, max_running, max_final,
             abs(threshold_word))
    return CapacityReport(
        int_bits, limit, max_tick, max_coef, max_offset, max_product,
        max_running, max_final, threshold_word,
        all(peak <= limit for peak in peaks),
    )


def build_candidate(affine: RationalAffine, span: CalibrationSpan,
                    rules: WorkstationRules, strength_step,
                    registered_ticks: list[tuple[int, ...]] | None = None,
                    int_bits: int = 64) -> PackageCandidate:
    """按单个工位强度步长量化，并做容量、判定、误差三项核验。"""
    q = _fr(strength_step)
    if q <= 0:
        raise ValueError("工位强度步长须为正数。")
    machine_step = _fr(rules.strength_step_mpa)
    if q < machine_step:
        return _reject(q, int_bits, "强度步长细于工位登记步长，工位无法表示该步长。")
    if (q / machine_step).denominator != 1:
        return _reject(q, int_bits, "强度步长须是工位登记强度步长的整数倍。")

    widths = span.widths
    coefficients = tuple(_round_half_up(a / q) for a in affine.coefficients)
    offset = _round_half_up(affine.constant / q)

    threshold = _fr(rules.screening_mpa)
    threshold_ratio = threshold / q
    if threshold_ratio.denominator != 1:
        return _reject(q, int_bits, "筛查线在该强度步长下不是整数字，踩线判定无法对齐。",
                       coefficients, offset)
    threshold_word = threshold_ratio.numerator

    capacity = _capacity(widths, coefficients, offset, threshold_word, int_bits)
    if not capacity.fits:
        return _reject(q, int_bits, "系数或中间值超出工位整数容量。",
                       coefficients, offset, threshold_word, capacity)

    decision = _decision_report(affine, span, rules, q, coefficients, offset,
                                threshold_word, registered_ticks or [])
    if not decision.consistent:
        return _reject(q, int_bits, "校准域内存在过线判定与原模型分歧的可录读数组合。",
                       coefficients, offset, threshold_word, capacity, decision)

    error_bound_mpa, error_bound_words = _error_bound(
        affine, span, q, coefficients, offset)
    return PackageCandidate(
        q, coefficients, offset, threshold_word, capacity, decision,
        error_bound_mpa, error_bound_words, feasible=True,
    )


def _error_coefficients(affine, q, coefficients) -> tuple[Fraction, ...]:
    """误差式 E(u)=G(u)−F(u) 的各刻度系数（MPa/刻度）。"""
    return tuple(q * b - a for b, a in zip(coefficients, affine.coefficients))


def _box_error_bound(error_constant: Fraction, error_coefficients: tuple[Fraction, ...],
                     widths: tuple[int, ...]) -> Fraction:
    """误差式在给定整数箱体（局部坐标 0..width）上的精确最大绝对值。"""
    positive = error_constant + sum(
        max(e, 0) * n for e, n in zip(error_coefficients, widths))
    negative = error_constant - sum(
        max(-e, 0) * n for e, n in zip(error_coefficients, widths))
    return max(abs(positive), abs(negative))


def _error_bound(affine, span, q, coefficients, offset
                 ) -> tuple[Fraction, int]:
    """整个校准域内 |G−F| 的精确闭式上界（MPa 与强度字）。

    误差式常数按校准域原点（lower_ticks）平移，箱体宽度用各通道训练跨度。
    """
    error_coefficients = _error_coefficients(affine, q, coefficients)
    shifted_constant = (q * offset - affine.constant) + sum(
        e * lo for e, lo in zip(error_coefficients, span.lower_ticks))
    bound_mpa = _box_error_bound(shifted_constant, error_coefficients, span.widths)
    words = bound_mpa / q
    if words.denominator != 1:
        words = Fraction(_ceil_div(words.numerator, words.denominator), 1)
    return bound_mpa, words.numerator


def _enumerate_neighborhood_decisions(affine, span, rules, q, coefficients, offset,
                                      threshold_word, local: tuple[int, ...],
                                      radius: int) -> tuple[bool, int, Fraction]:
    """全枚举单个登记点半径 radius 邻域内的全部可录整数组合。

    返回 (判定是否全部一致, 枚举组合数, 参考式到筛查线的真实最小间隙 MPa)。
    参考有理式先通分为整数仿射式，与工位整数式一样全程只做整数运算，各自相对零
    比较过线符号，逐点核对（含踩线）。
    """
    threshold = _fr(rules.screening_mpa)
    down = tuple(min(radius, v) for v in local)
    up = tuple(min(radius, width - v) for v, width in zip(local, span.widths))
    ranges = [range(-d, u + 1) for d, u in zip(down, up)]
    physical = tuple(v + lo for v, lo in zip(local, span.lower_ticks))
    center_ref = affine.constant + sum(
        a * u for a, u in zip(affine.coefficients, physical)) - threshold

    # 参考式 F−T 通分到公共分母，得到整数系数与整数常数。
    common_den = center_ref.denominator
    for a in affine.coefficients:
        common_den = common_den * a.denominator // gcd(common_den, a.denominator)
    ref_int_weights = tuple(
        a.numerator * (common_den // a.denominator) for a in affine.coefficients)
    ref_int_center = center_ref.numerator * (common_den // center_ref.denominator)
    center_word = offset + sum(
        b * u for b, u in zip(coefficients, physical)) - threshold_word

    consistent = True
    count = 0
    min_gap_int = None

    def visit(index: int, ref_int: int, word: int) -> None:
        nonlocal consistent, count, min_gap_int
        if not consistent:
            return
        if index == len(local):
            count += 1
            gap = abs(ref_int)
            min_gap_int = gap if min_gap_int is None or gap < min_gap_int else min_gap_int
            if (ref_int < 0) != (word < 0):
                consistent = False
            return
        for delta in ranges[index]:
            visit(index + 1,
                  ref_int + ref_int_weights[index] * delta,
                  word + coefficients[index] * delta)

    visit(0, ref_int_center, center_word)
    min_gap = (Fraction(min_gap_int, common_den)
               if min_gap_int is not None else None)
    return consistent, count, min_gap


def _decision_report(affine, span, rules, q, coefficients, offset, threshold_word,
                     registered_ticks) -> DecisionReport:
    """过线判定（含踩线）核验：全网格间隙证明 + 邻域全枚举 + 登记读数逐条核对。

    第一层（全网格证明，快速）：参考式 R=F−T 在整个校准域整数箱上的格点步长 g
    与零两侧可靠间隙 d，量化误差上界 E<d 时全网格判定必然一致。二进制浮点系数
    可能让 g 近零而无法证明，此时退到下一层。
    第二层（邻域全枚举，确定）：对每条登记读数，穷举其半径 N 邻域内的全部可录
    整数组合，用精确有理参考式与工位整数式逐点比对过线符号，得到确定性结论。
    第三层（权威核对）：逐条登记读数比对，越界读数走优先实测，不参与判定。
    """
    threshold = _fr(rules.screening_mpa)
    widths = span.widths
    base_value = affine.constant + sum(
        a * lo for a, lo in zip(affine.coefficients, span.lower_ticks))
    ref_constant = base_value - threshold

    error_bound_mpa, _ = _error_bound(affine, span, q, coefficients, offset)
    lattice_step, gap_neg, gap_pos = lattice_gap_mpa(
        ref_constant, affine.coefficients, widths)
    gaps = [d for d in (gap_neg, gap_pos) if d is not None]
    lattice_gap = min(gaps) if gaps else None
    full_grid_proven = lattice_gap is not None and error_bound_mpa < lattice_gap

    checked_in_span = 0
    mismatch = None
    local_gaps = []
    enumerated_combos = 0
    for tick in registered_ticks:
        local = tuple(u - lo for u, lo in zip(tick, span.lower_ticks))
        if any(v < 0 or v > width for v, width in zip(local, widths)):
            continue  # 越界读数走优先实测，不参与筛查判定。
        checked_in_span += 1
        ok, count, gap = _enumerate_neighborhood_decisions(
            affine, span, rules, q, coefficients, offset, threshold_word,
            local, NEIGHBORHOOD_RADIUS)
        enumerated_combos += count
        local_gaps.append(gap)
        if not ok:
            mismatch = "registered_reading_mismatch"
            break
    registered_consistent = mismatch is None
    min_neighborhood_gap = min(local_gaps) if local_gaps else None
    neighborhood_proven = (
        registered_consistent and checked_in_span > 0
        and len(local_gaps) == checked_in_span
    )

    return DecisionReport(
        full_grid_proven=full_grid_proven,
        neighborhood_proven=neighborhood_proven,
        registered_consistent=registered_consistent,
        consistent=registered_consistent,
        neighborhood_radius=NEIGHBORHOOD_RADIUS,
        enumerated_combos=enumerated_combos,
        lattice_step_mpa=_decimal_str(lattice_step),
        lattice_gap_mpa=_decimal_str(lattice_gap) if lattice_gap is not None else None,
        min_neighborhood_gap_mpa=(_decimal_str(min_neighborhood_gap)
                                  if min_neighborhood_gap is not None else None),
        error_bound_mpa=_decimal_str(error_bound_mpa),
        mismatch_kind=mismatch,
        checked_registered=len(registered_ticks),
        checked_in_span=checked_in_span,
    )


def _decimal_str(value: Fraction) -> str:
    return str(Decimal(value.numerator) / Decimal(value.denominator))


def _reject(q, int_bits, reason, coefficients=(), offset=0, threshold_word=0,
            capacity=None, decision=None) -> PackageCandidate:
    return PackageCandidate(
        q, tuple(coefficients), offset, threshold_word,
        capacity or CapacityReport(int_bits, (1 << (int_bits - 1)) - 1,
                                   0, 0, 0, 0, 0, 0, threshold_word, False),
        decision or DecisionReport(False, False, False, False, 0, 0,
                                    None, None, None, None, None, 0, 0),
        Fraction(0), 0, feasible=False, reject_reason=reason,
    )


# --------------------------------------------------------------------------- #
# 选包与序列化
# ---------------------------------------------------------------------------

def choose_package(affine: RationalAffine, span: CalibrationSpan, rules: WorkstationRules,
                   registered_ticks: list[tuple[int, ...]] | None = None,
                   int_bits: int = 64,
                   strength_steps: tuple[str, ...] = DEFAULT_STRENGTH_STEPS
                   ) -> tuple[PackageCandidate | None, list[PackageCandidate]]:
    """按工位强度步长扫描，挑最大抗折误差最小的合格系数包。

    误差相同时取更粗（更大）的步长以减轻工位负担；全部不合格则返回 None。
    """
    machine_step = _fr(rules.strength_step_mpa)
    candidates = []
    for text in strength_steps:
        q = _fr(decimal_step(text))
        if q < machine_step or (q / machine_step).denominator != 1:
            continue
        candidates.append(build_candidate(
            affine, span, rules, q, registered_ticks, int_bits))
    valid = [candidate for candidate in candidates if candidate.feasible]
    if not valid:
        return None, candidates
    best = min(valid, key=lambda c: (c.error_bound_mpa, -c.strength_step))
    return best, candidates


def package_payload(candidate: PackageCandidate, rules: WorkstationRules,
                    span: CalibrationSpan, run_id: int, int_bits: int) -> dict:
    """导出工位可直接装载的整数系数包（整数字段 + 十进制字符串）。"""
    return {
        "run_id": run_id,
        "rules_version": rules.version,
        "int_bits": int_bits,
        "screening_mpa": str(rules.screening_mpa),
        "threshold_word": candidate.threshold_word,
        "strength_step_mpa": str(Decimal(candidate.strength_step.numerator)
                                / Decimal(candidate.strength_step.denominator)),
        "offset_word": candidate.offset,
        "max_error_mpa": str(Decimal(candidate.error_bound_mpa.numerator)
                            / Decimal(candidate.error_bound_mpa.denominator)),
        "max_error_words": candidate.error_bound_words,
        "calibration_span": [
            {"feature": channel.feature, "lower_tick": lo, "upper_tick": hi}
            for channel, lo, hi in zip(rules.channels,
                                       span.lower_ticks, span.upper_ticks)
        ],
        "channels": [
            {
                "feature": channel.feature,
                "low": str(channel.low),
                "high": str(channel.high),
                "step": str(channel.step),
                "tick_bound": channel.tick_count,
                "coefficient_word": coefficient,
            }
            for channel, coefficient in zip(rules.channels, candidate.coefficients)
        ],
        "capacity": candidate.capacity.__dict__,
        "decision": candidate.decision.__dict__,
    }


def evaluate_package(payload: dict, readings: dict[str, float]) -> dict:
    """工位侧纯整数执行：录入原始读数，返回刻度、整数字、估计与过线判定。

    读数先按步长折成整数刻度（超量程或非整刻度直接拒绝），全程只做整数运算；
    读数若落在校准域外，只标记越界，不改变筛查判定口径。
    """
    ticks = []
    outside = []
    for channel, span in zip(payload["channels"], payload["calibration_span"]):
        raw = Decimal(str(readings[channel["feature"]]))
        low = Decimal(channel["low"])
        step = Decimal(channel["step"])
        if raw < low or raw > Decimal(channel["high"]):
            raise ValueError(f'读数 {channel["feature"]} 超出工位量程。')
        delta = raw - low
        if delta % step != 0:
            raise ValueError(f'读数 {channel["feature"]} 不符合登记步长。')
        tick = int(delta / step)
        ticks.append(tick)
        if tick < span["lower_tick"] or tick > span["upper_tick"]:
            outside.append(channel["feature"])
    accumulator = payload["offset_word"]
    for tick, channel in zip(ticks, payload["channels"]):
        accumulator += channel["coefficient_word"] * tick
    below = accumulator < payload["threshold_word"]
    q = Decimal(payload["strength_step_mpa"])
    return {
        "ticks": ticks,
        "outside_features": outside,
        "strength_word": accumulator,
        "estimated_mpa": str(Decimal(accumulator) * q),
        "screening_word": payload["threshold_word"],
        "below_screening_line": below,
        "decision": "priority_measured" if (below or outside) else "routine",
    }
