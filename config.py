"""自主动机插件的强类型配置模型。"""

from typing import List

from pydantic import model_validator

from maibot_sdk import Field, PluginConfigBase


class PluginSectionConfig(PluginConfigBase):
    """插件基础开关。"""

    __ui_label__ = "基础设置"
    __ui_icon__ = "package"
    __ui_order__ = 0

    enabled: bool = Field(default=True, description="是否启用自主动机插件")
    config_version: str = Field(default="1.1.0", description="配置版本", json_schema_extra={"hidden": True})


class ScopeConfig(PluginConfigBase):
    """双层作用域与隐私边界配置。"""

    __ui_label__ = "作用域与隐私"
    __ui_icon__ = "shield"
    __ui_order__ = 1

    enable_group: bool = Field(default=True, description="是否从群聊中提炼与消费动机")
    enable_private: bool = Field(default=True, description="是否从私聊中提炼与消费动机")
    enable_global: bool = Field(default=True, description="是否启用麦麦全局兴趣动机池")
    allow_private_to_global: bool = Field(
        default=False,
        description="是否允许私聊内容沉淀或写入全局兴趣池（默认关闭以防隐私跨会话泄露）",
    )
    allow_cross_session_targeting: bool = Field(
        default=False,
        description=(
            "是否允许 LLM 工具通过 target_stream 跨会话枚举或操作其他群聊的局部动机"
            "（默认关闭以防跨会话信息泄露与提示词注入扩散；即便开启也严禁跨会话暴露或操作其他用户的私聊）"
        ),
    )
    cross_session_target_stream_ids: List[str] = Field(
        default_factory=list,
        description=(
            "允许跨会话定向的目标群聊 stream_id 白名单"
            "（仅在 allow_cross_session_targeting=true 时生效；留空表示允许所有未禁用的群聊，建议显式填写目标群 stream_id）"
        ),
    )
    max_active_per_session: int = Field(default=5, ge=1, le=20, description="每个聊天流最多保留的活跃局部动机数量")
    max_active_global: int = Field(default=5, ge=1, le=20, description="最多保留的活跃全局兴趣动机数量")
    allowed_stream_ids: List[str] = Field(
        default_factory=list,
        description="会话白名单（填入真实 stream_id，可在 WebUI 聊天流活跃度表查看；留空表示不限制）",
    )
    blocked_stream_ids: List[str] = Field(
        default_factory=list,
        description="会话黑名单（命中的真实 stream_id 不提取、不注入、不主动唤醒）",
    )


class ExtractionConfig(PluginConfigBase):
    """动机提炼与全局归纳节奏。"""

    __ui_label__ = "提炼节奏"
    __ui_icon__ = "sparkles"
    __ui_order__ = 2

    message_threshold: int = Field(default=12, ge=2, le=200, description="累计多少条新消息后触发一次异步提炼")
    min_extract_interval_seconds: int = Field(default=300, ge=30, le=86400, description="同一会话两次提炼的最小冷却秒数")
    periodic_extract_interval_seconds: int = Field(default=1800, ge=60, le=86400, description="后台定时巡检补提炼间隔秒数")
    min_periodic_messages: int = Field(default=4, ge=1, le=100, description="后台补提炼所需的最小待处理消息数")
    context_message_limit: int = Field(default=24, ge=6, le=100, description="提炼时读取的最近消息条数")
    global_synthesis_interval_minutes: int = Field(default=120, ge=10, le=1440, description="全局兴趣动机自动归纳间隔（分钟）")
    require_source_grounding: bool = Field(
        default=True,
        description="自动提炼新建会话动机时强制校验 source_excerpt 必须锚定到近期聊天原话，防止模型脑补",
    )


class InjectionConfig(PluginConfigBase):
    """Planner / Replyer 上下文注入配置。"""

    __ui_label__ = "对话注入"
    __ui_icon__ = "message-circle"
    __ui_order__ = 3

    inject_planner: bool = Field(default=True, description="是否将活跃动机注入 Planner 尾部上下文")
    inject_replyer: bool = Field(default=True, description="是否将活跃动机提示追加到 Replyer extra_prompt")
    max_session_items: int = Field(default=3, ge=0, le=10, description="每次最多注入的局部动机数量")
    max_global_items: int = Field(default=2, ge=0, le=10, description="每次最多注入的全局动机数量")
    min_inject_intensity: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description="注入所需的最低动机强度（建议不低于 expire_intensity_threshold）",
    )


class ProactiveConfig(PluginConfigBase):
    """主动唤醒发言策略。"""

    __ui_label__ = "主动唤醒"
    __ui_icon__ = "bell"
    __ui_order__ = 4

    enabled: bool = Field(default=True, description="是否允许基于高强度动机主动唤醒麦麦发言")
    min_proactive_intensity: float = Field(default=0.68, ge=0.0, le=1.0, description="主动唤醒所需的最低动机强度")
    min_proactive_urgency: float = Field(default=0.50, ge=0.0, le=1.0, description="主动唤醒所需的最低紧迫度")
    min_idle_minutes: int = Field(
        default=15,
        ge=1,
        le=1440,
        description="会话至少静默多少分钟后才允许主动唤醒（必须小于 max_idle_hours * 60）",
    )
    max_idle_hours: int = Field(
        default=48,
        ge=1,
        le=720,
        description="超过多少小时未互动的会话不再主动唤醒（必须大于 min_idle_minutes / 60）",
    )
    bot_silence_minutes: int = Field(default=30, ge=1, le=1440, description="麦麦自身至少沉默多少分钟后才允许主动唤醒")
    stream_cooldown_minutes: int = Field(default=90, ge=5, le=1440, description="同一会话两次主动唤醒的最小冷却分钟数")
    max_proactive_per_motivation: int = Field(default=2, ge=1, le=10, description="单条动机最多触发主动唤醒次数")
    max_daily_triggers: int = Field(default=6, ge=0, le=100, description="每日全局最多主动唤醒次数")
    quiet_hours_start: int = Field(
        default=23,
        ge=0,
        le=23,
        description="免打扰开始小时（0-23；与结束小时相同表示关闭免打扰）",
    )
    quiet_hours_end: int = Field(
        default=8,
        ge=0,
        le=23,
        description="免打扰结束小时（0-23；支持跨午夜，如 23 -> 8）",
    )

    @model_validator(mode="after")
    def _validate_idle_window(self) -> "ProactiveConfig":
        if self.min_idle_minutes >= self.max_idle_hours * 60:
            raise ValueError("min_idle_minutes 必须小于 max_idle_hours * 60，否则主动唤醒窗口为空")
        return self


class LifecycleConfig(PluginConfigBase):
    """衰减与过期生命周期配置。"""

    __ui_label__ = "生命周期"
    __ui_icon__ = "clock"
    __ui_order__ = 5

    tick_interval_seconds: int = Field(default=120, ge=30, le=3600, description="后台巡检间隔（秒）")
    decay_per_hour: float = Field(default=0.03, ge=0.0, le=0.5, description="每小时自然衰减的动机强度")
    expire_intensity_threshold: float = Field(
        default=0.15,
        ge=0.0,
        le=0.9,
        description="低于该强度后自动归档为过期（低于 min_inject_intensity 的部分会继续衰减直至归档）",
    )
    default_ttl_hours: int = Field(default=72, ge=1, le=720, description="会话局部动机默认存活小时数")
    global_ttl_hours: int = Field(default=168, ge=1, le=2160, description="全局兴趣动机默认存活小时数")
    enable_dormant_recall: bool = Field(
        default=True,
        description="是否启用沉睡动机关键词重燃（已淡忘动机在聊到相关话题时忽然想起）",
    )
    dormant_retention_days: int = Field(
        default=30,
        ge=1,
        le=365,
        description="已淡忘沉睡动机保留可被关键词重新想起的天数",
    )
    recall_revive_intensity: float = Field(
        default=0.48,
        ge=0.2,
        le=0.85,
        description="忽然想起时短暂恢复活跃的初始强度",
    )
    recall_ttl_hours: int = Field(
        default=24,
        ge=1,
        le=168,
        description="忽然想起后短暂保持活跃的小时数",
    )
    recall_cooldown_hours: int = Field(
        default=12,
        ge=1,
        le=168,
        description="同一条沉睡动机两次被忽然想起的最小冷却小时数",
    )


class LLMConfig(PluginConfigBase):
    """动机提炼与归纳使用的模型配置。"""

    __ui_label__ = "模型设置"
    __ui_icon__ = "cpu"
    __ui_order__ = 6

    task_name: str = Field(default="utils", description="宿主模型任务名（如 utils、fast_model、planner）")
    model_name: str = Field(default="", description="可选：显式指定具体模型名（留空按任务策略选择）")
    temperature: float = Field(default=0.3, ge=0.0, le=2.0, description="采样温度（结构化提炼建议 0.2~0.4）")
    max_tokens: int = Field(default=1200, ge=256, le=4096, description="最大输出 token 数")


class AutonomousMotivationConfig(PluginConfigBase):
    """自主动机插件根配置模型。"""

    plugin: PluginSectionConfig = Field(default_factory=PluginSectionConfig)
    scope: ScopeConfig = Field(default_factory=ScopeConfig)
    extraction: ExtractionConfig = Field(default_factory=ExtractionConfig)
    injection: InjectionConfig = Field(default_factory=InjectionConfig)
    proactive: ProactiveConfig = Field(default_factory=ProactiveConfig)
    lifecycle: LifecycleConfig = Field(default_factory=LifecycleConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
