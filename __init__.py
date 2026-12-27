"""自主动机插件：让麦麦从群聊与私聊中形成、演化并消费自己的动机。"""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .plugin import AutonomousMotivationPlugin, create_plugin

__all__ = ["AutonomousMotivationPlugin", "create_plugin"]


def __getattr__(name: str) -> Any:
    """延迟导入插件入口，避免独立测试 store/models 时强制依赖 maibot_sdk。"""
    if name in {"AutonomousMotivationPlugin", "create_plugin"}:
        from . import plugin

        return getattr(plugin, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
