"""断网整数工位的读数步长、量程规则。

工位只处理定长整数，因此每个测量通道都登记一个十进制读数步长（本工位可录入的
最小增量）和闭区间量程。规则带版本号：工位量程规则更新后会产生新版本，按旧版本
冻结的整数系数包随即失效，必须按新版本重新核验。
"""

from dataclasses import dataclass
from decimal import Decimal, getcontext
from fractions import Fraction

getcontext().prec = 40

FEATURE_ORDER = (
    "nir_1200", "nir_1450", "nir_1550", "nir_1720", "nir_1940", "nir_2100",
    "density_kg_m3", "thickness_mm",
)


def decimal_step(step) -> Decimal:
    """读数步长必须是正的有限十进制数，工位据此把读数折成整数刻度。"""
    dec = Decimal(str(step))
    if not dec.is_finite() or dec <= 0:
        raise ValueError("读数步长须为正的有限十进制数。")
    return dec


def decimal_bound(value, label: str) -> Decimal:
    dec = Decimal(str(value))
    if not dec.is_finite():
        raise ValueError(f"{label}须为有限十进制数。")
    return dec


@dataclass(frozen=True)
class ChannelRule:
    feature: str
    low: Decimal
    high: Decimal
    step: Decimal

    def __post_init__(self):
        if self.high <= self.low:
            raise ValueError(f"通道 {self.feature} 的量程上界须大于下界。")
        if (self.high - self.low) % self.step != 0:
            raise ValueError(f"通道 {self.feature} 的量程宽度须是读数步长的整数倍。")

    @property
    def tick_count(self) -> int:
        """从量程下界到上界的间隔数，可录整数刻度 u 取 0..tick_count。"""
        return int((self.high - self.low) / self.step)

    def to_tick(self, value) -> Fraction:
        """把一个原始单位读数折算成整数刻度（有理数，合法读数结果必为整数）。"""
        numerator, denominator = (Decimal(str(value)) - self.low).as_integer_ratio()
        step_num, step_den = self.step.as_integer_ratio()
        return Fraction(numerator, denominator) / Fraction(step_num, step_den)

    def as_dict(self) -> dict:
        return {"feature": self.feature, "low": str(self.low), "high": str(self.high),
                "step": str(self.step), "tick_count": self.tick_count}


@dataclass(frozen=True)
class WorkstationRules:
    version: int
    screening_mpa: Decimal
    strength_step_mpa: Decimal
    channels: tuple[ChannelRule, ...]
    active: bool = True

    def __post_init__(self):
        if self.screening_mpa <= 0:
            raise ValueError("筛查线须为正数。")
        if self.strength_step_mpa <= 0:
            raise ValueError("工位强度步长须为正数。")
        names = tuple(channel.feature for channel in self.channels)
        if names != FEATURE_ORDER:
            raise ValueError("工位规则的通道顺序须与冻结校准的八个测量字段一致。")

    def channel(self, feature: str) -> ChannelRule:
        for rule in self.channels:
            if rule.feature == feature:
                return rule
        raise KeyError(feature)

    def as_dict(self) -> dict:
        return {
            "version": self.version,
            "active": self.active,
            "screening_mpa": str(self.screening_mpa),
            "strength_step_mpa": str(self.strength_step_mpa),
            "channels": [channel.as_dict() for channel in self.channels],
        }


def _nir_channels() -> dict:
    # 吸光度登记到 0.00001，仪器允许 -0.2 至 5。
    return {name: ChannelRule(name, Decimal("-0.2"), Decimal("5.0"), Decimal("0.00001"))
            for name in FEATURE_ORDER[:6]}


def default_rules(version: int = 1, active: bool = True) -> WorkstationRules:
    """当前登记的工位规则：按 BUSINESS.md 的仪器边界与演示读数精度登记。"""
    channels = _nir_channels()
    channels["density_kg_m3"] = ChannelRule(
        "density_kg_m3", Decimal("200"), Decimal("2500"), Decimal("0.01"))
    channels["thickness_mm"] = ChannelRule(
        "thickness_mm", Decimal("1.0"), Decimal("60.0"), Decimal("0.001"))
    return WorkstationRules(
        version=version, active=active,
        screening_mpa=Decimal("4.2"),
        strength_step_mpa=Decimal("0.00000001"),
        channels=tuple(channels[name] for name in FEATURE_ORDER),
    )


def rules_from_payload(payload: dict, version: int, active: bool = True) -> WorkstationRules:
    """从 API/持久化的 JSON 重建一份规则，全部以十进制字符串保真。"""
    screening = decimal_bound(payload.get("screening_mpa", "4.2"), "筛查线")
    strength_step = decimal_step(payload.get("strength_step_mpa", "0.000001"))
    raw_channels = payload.get("channels")
    if not isinstance(raw_channels, list) or len(raw_channels) != len(FEATURE_ORDER):
        raise ValueError("规则须包含全部八个测量通道。")
    channels = []
    for item in raw_channels:
        channels.append(ChannelRule(
            item["feature"],
            decimal_bound(item["low"], "量程下界"),
            decimal_bound(item["high"], "量程上界"),
            decimal_step(item["step"]),
        ))
    return WorkstationRules(version=version, active=active, screening_mpa=screening,
                            strength_step_mpa=strength_step, channels=tuple(channels))
