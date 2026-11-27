"""断网整数工位的量程规则版本与已冻结整数系数包持久化。"""

from sqlalchemy import JSON, Boolean, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from src.config.database import Base


class WorkstationRuleVersion(Base):
    """工位量程规则版本。

    每次工位更新读数步长/量程/筛查线都会新增一行并把旧版本置为 inactive；
    按旧版本冻结的系数包随即失效，必须按新版本重新核验后才能下载。
    """

    __tablename__ = "workstation_rule_versions"
    __table_args__ = (UniqueConstraint("version", name="uq_workstation_rule_version"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    version: Mapped[int] = mapped_column(Integer, index=True)
    active: Mapped[bool] = mapped_column(Boolean)
    payload: Mapped[dict] = mapped_column(JSON)


class WorkstationPackage(Base):
    """按某个规则版本核验、冻结给断网工位装载的整数系数包。"""

    __tablename__ = "workstation_packages"
    __table_args__ = (
        UniqueConstraint("run_id", "rules_version", name="uq_workstation_package_run_rule"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("analysis_runs.id"), index=True)
    rules_version: Mapped[int] = mapped_column(Integer, index=True)
    int_bits: Mapped[int] = mapped_column(Integer)
    feasible: Mapped[bool] = mapped_column(Boolean)
    payload: Mapped[dict] = mapped_column(JSON)
    reject_reason: Mapped[str | None] = mapped_column(String(255), nullable=True)
    candidates: Mapped[list] = mapped_column(JSON)
