# logger.py
import os
import sys
import logging
from logging.handlers import RotatingFileHandler

# 导入全局配置（注意：如果 config.py 中也导入 logger，需注意循环引用，一般不会）
from conf import app_config


# ============ 颜色定义 ============
class Colors:
    RESET = "\033[0m"
    CYAN_BRIGHT = "\033[96m"
    RED = "\033[31m"
    YELLOW = "\033[33m"
    GREEN = "\033[32m"
    WHITE = "\033[37m"


# ============ 自定义格式化器 ============
class VSCodeStyleFormatter(logging.Formatter):
    def __init__(self, use_color: bool = True):
        super().__init__()
        self.use_color = use_color and self._supports_color()

    @staticmethod
    def _supports_color() -> bool:
        if os.environ.get("NO_COLOR"):
            return False
        if os.environ.get("FORCE_COLOR"):
            return True
        return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()

    def format(self, record: logging.LogRecord) -> str:
        asctime = self.formatTime(record, datefmt="%Y-%m-%d %H:%M:%S")
        ms = f"{record.msecs:03.0f}"
        time_str = f"{asctime}.{ms}"
        loc_str = f"{record.name}:{record.funcName}:{record.lineno}"
        level_str = f"{record.levelname:<5}"

        if self.use_color:
            prefix = (
                f"{Colors.CYAN_BRIGHT}{time_str}{Colors.RESET} | "
                f"{Colors.CYAN_BRIGHT}{level_str}{Colors.RESET} | "
                f"{Colors.CYAN_BRIGHT}{loc_str}{Colors.RESET} - "
            )
        else:
            prefix = f"{time_str} | {level_str} | {loc_str} - "

        msg = record.getMessage()
        if record.exc_info:
            msg += "\n" + self.formatException(record.exc_info)
        return prefix + msg


# ============ 初始化 Logger ============
def get_logger(name: str = None):
    """
    获取 Logger 实例。
    如果传入了 name，则使用该名字；否则使用配置文件中的 log.name。
    """
    # 如果没有传入 name，默认使用配置文件中的 name
    logger_name = name or app_config.log.name
    logger = logging.getLogger(logger_name)

    # 转换字符串级别
    level_int = getattr(logging, app_config.log.level.upper(), logging.INFO)
    logger.setLevel(level_int)

    # 防止重复添加 handler
    if logger.handlers:
        return logger

    # ---- 1. 控制台 Handler ----
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(VSCodeStyleFormatter(use_color=True))
    logger.addHandler(console_handler)

    # ---- 2. 文件轮转 Handler ----
    if app_config.log.file.enabled:
        # 自动创建目录
        log_dir = os.path.dirname(os.path.abspath(app_config.log.file.filepath))
        if log_dir and not os.path.exists(log_dir):
            os.makedirs(log_dir, exist_ok=True)

        file_handler = RotatingFileHandler(
            filename=app_config.log.file.filepath,
            maxBytes=app_config.log.file.max_bytes,
            backupCount=app_config.log.file.backup_count,
            encoding="utf-8",
        )
        file_handler.setFormatter(VSCodeStyleFormatter(use_color=False))
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger


log = get_logger()
# ============ 测试 ============
if __name__ == "__main__":
    # 直接获取全局配置的 logger（名为 rag_app）
    log = get_logger()

    log.info("系统启动，当前日志名为: %s", app_config.log.name)
    log.debug("测试文件轮转，日志将写入: %s", app_config.log.file.filepath)
    log.error("发生了一个错误")
