"""工位量程规则版本与整数系数包的业务编排。

关键规则：
* 量程规则按版本登记；发布新版本时旧版本连同其系数包一并失效。
* 系数包只能从已批准（approved）运行的冻结模型构建，且必须通过容量、判定、误差
  三项核验；任一不过即拒绝，不产出可下载包。
* 下载时校验系数包绑定的规则版本仍是当前激活版本，否则拒绝并要求重新核验。
"""

from decimal import Decimal

from fastapi import HTTPException
from sqlalchemy import select, update

from src.constants.workflow import Decision
from src.domain.records import predictors
from src.domain.workstation import (
    calibration_span, choose_package, package_payload, reference_affine,
)
from src.domain.workstation_rules import (
    FEATURE_ORDER, WorkstationRules, default_rules, rules_from_payload,
)
from src.models.dataset import Dataset
from src.models.review import Review
from src.models.run import Run
from src.models.workstation import WorkstationPackage, WorkstationRuleVersion
from src.services.audit import record


def _registered_ticks(session, run: Run, rules: WorkstationRules) -> list[tuple[int, ...]]:
    """从运行来源台账提取每条读数的整数物理刻度（非法步长直接报错）。"""
    dataset = session.get(Dataset, run.dataset_id)
    if dataset is None:
        raise LookupError("找不到运行来源台账。")
    ticks = []
    x = predictors(dataset.rows)
    for row_index, row in enumerate(dataset.rows):
        point = []
        for column, channel in enumerate(rules.channels):
            tick = channel.to_tick(x[row_index, column])
            if tick.denominator != 1:
                raise ValueError(
                    f"读数 {row.get('id')} 的 {channel.feature} "
                    "未落在工位登记步长网格上，无法折成整数刻度。")
            point.append(tick.numerator)
        ticks.append(tuple(point))
    return ticks


def active_rules(session) -> WorkstationRules:
    """读取当前激活的规则版本；不存在时用登记默认值初始化第一版。"""
    row = session.scalar(
        select(WorkstationRuleVersion).where(WorkstationRuleVersion.active.is_(True))
        .order_by(WorkstationRuleVersion.version.desc()).limit(1))
    if row is None:
        rules = default_rules(version=1)
        session.add(WorkstationRuleVersion(
            version=1, active=True, payload=rules.as_dict()))
        session.flush()
        return rules
    return rules_from_payload(row.payload, row.version, active=True)


def publish_rules(session, payload: dict, actor) -> WorkstationRules:
    """发布一版新工位规则，并让旧版本及其系数包失效。"""
    current = session.scalar(
        select(WorkstationRuleVersion).order_by(
            WorkstationRuleVersion.version.desc()).limit(1))
    next_version = 1 if current is None else current.version + 1
    rules = rules_from_payload(payload, next_version, active=True)
    if current is not None:
        session.execute(update(WorkstationRuleVersion)
                        .where(WorkstationRuleVersion.active.is_(True))
                        .values(active=False))
    session.add(WorkstationRuleVersion(
        version=next_version, active=True, payload=rules.as_dict()))
    # 旧规则版本上的系数包随规则失效。
    session.execute(update(WorkstationPackage).values(feasible=False))
    record(session, "workstation.rules_published", next_version, actor.id)
    session.commit()
    return rules


def list_rule_versions(session) -> list[dict]:
    rows = session.scalars(
        select(WorkstationRuleVersion).order_by(WorkstationRuleVersion.version.desc()))
    return [{"version": row.version, "active": row.active, "payload": row.payload}
            for row in rows]


def _frozen_tables(run: Run):
    frozen = next(table for table in run.result["tables"]
                  if table["key"] == "frozen_calibration")
    if tuple(row["feature"] for row in frozen["rows"]) != FEATURE_ORDER:
        raise ValueError("冻结校准表缺少工位需要的八个测量通道。")
    target_mean = run.result["metrics"]["训练抗折均值（MPa）"]
    return frozen["rows"], target_mean


def build_package(session, run_id: int, int_bits: int, actor) -> dict:
    """为已批准运行按当前激活规则构建并冻结整数系数包。"""
    run = session.get(Run, run_id)
    review = session.get(Review, run_id)
    if run is None:
        raise LookupError("找不到校准运行。")
    if review is None or review.decision != Decision.APPROVED:
        raise HTTPException(409, "仅已复核批准的运行才能下发工位系数包。")
    if run.status != "completed" or not run.result:
        raise ValueError("运行尚未成功完成，无法构建系数包。")
    rules = active_rules(session)
    frozen_rows, target_mean = _frozen_tables(run)
    try:
        affine = reference_affine(frozen_rows, target_mean, rules)
        span = calibration_span(frozen_rows, rules)
        ticks = _registered_ticks(session, run, rules)
    except ValueError as error:
        # 新规则的步长/量程与冻结读数不兼容时，按规则拒绝该方案。
        raise ValueError(f"当前工位规则与冻结模型不兼容，无法构建系数包：{error}") from error

    best, candidates = choose_package(affine, span, rules, ticks, int_bits=int_bits)
    candidate_summary = [{
        "strength_step_mpa": str(Decimal(c.strength_step.numerator)
                                / Decimal(c.strength_step.denominator)),
        "feasible": c.feasible,
        "reject_reason": c.reject_reason,
        "max_error_mpa": str(Decimal(c.error_bound_mpa.numerator)
                            / Decimal(c.error_bound_mpa.denominator)),
        "capacity_fits": c.capacity.fits,
        "decision": c.decision.__dict__,
    } for c in candidates]

    existing = session.scalar(select(WorkstationPackage).where(
        WorkstationPackage.run_id == run_id,
        WorkstationPackage.rules_version == rules.version))
    if best is None:
        package = existing or WorkstationPackage(
            run_id=run_id, rules_version=rules.version, int_bits=int_bits)
        package.feasible = False
        package.payload = {}
        package.reject_reason = "所有候选强度步长均未通过核验，拒绝该方案。"
        package.candidates = candidate_summary
        if existing is None:
            session.add(package)
        record(session, "workstation.package_rejected", run_id, actor.id)
        session.commit()
        return {"feasible": False, "reject_reason": package.reject_reason,
                "candidates": candidate_summary}

    payload = package_payload(best, rules, span, run_id, int_bits)
    if existing is None:
        package = WorkstationPackage(
            run_id=run_id, rules_version=rules.version, int_bits=int_bits,
            feasible=True, payload=payload, reject_reason=None,
            candidates=candidate_summary)
        session.add(package)
    else:
        existing.feasible = True
        existing.payload = payload
        existing.reject_reason = None
        existing.candidates = candidate_summary
        package = existing
    record(session, "workstation.package_built", run_id, actor.id)
    session.commit()
    return {"feasible": True, "package": payload, "candidates": candidate_summary}


def get_downloadable_package(session, run_id: int, actor) -> dict:
    """取当前激活规则版本对应的可下载系数包；过期或未通过核验时拒绝。"""
    rules = active_rules(session)
    package = session.scalar(select(WorkstationPackage).where(
        WorkstationPackage.run_id == run_id,
        WorkstationPackage.rules_version == rules.version))
    if package is None:
        raise LookupError("当前规则版本下该运行尚未构建工位系数包。")
    if not package.feasible:
        raise HTTPException(
            409, "工位量程规则已更新，旧系数包失效；请按当前规则版本重新核验后下载。")
    record(session, "workstation.package_downloaded", run_id, actor.id)
    session.commit()
    return package.payload


def list_packages(session) -> list[dict]:
    rows = session.scalars(select(WorkstationPackage).order_by(
        WorkstationPackage.id.desc()))
    return [{"id": row.id, "run_id": row.run_id,
             "rules_version": row.rules_version, "feasible": row.feasible,
             "reject_reason": row.reject_reason} for row in rows]
