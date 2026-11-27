from pydantic import BaseModel, ConfigDict, Field


class ChannelRuleInput(BaseModel):
    # 忽略 tick_count 等内部派生字段，只接收步长与量程四要素。
    model_config = ConfigDict(extra='ignore')

    feature: str = Field(min_length=1, max_length=40)
    low: str = Field(min_length=1, max_length=40)
    high: str = Field(min_length=1, max_length=40)
    step: str = Field(min_length=1, max_length=40)


class WorkstationRulesInput(BaseModel):
    # 忽略 version/active 等服务端派生字段。
    model_config = ConfigDict(extra='ignore')

    screening_mpa: str = Field(default="4.2", min_length=1, max_length=40)
    strength_step_mpa: str = Field(default="0.00000001", min_length=1, max_length=40)
    channels: list[ChannelRuleInput] = Field(min_length=8, max_length=8)


class BuildPackageInput(BaseModel):
    model_config = ConfigDict(extra='forbid')

    run_id: int = Field(gt=0)
    int_bits: int = Field(default=64, ge=8, le=256)
