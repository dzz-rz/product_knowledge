# logger.py
import os
import sys
import logging
import logging.handlers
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


# ============ 给 Logger 补 loguru 风格的 add / remove ============
def _parse_size(size) -> int:
    """把 '10 MB' / '10MB' / '1 GB' 等解析为字节数；纯数字直接当字节。"""
    if isinstance(size, int):
        return size
    if not size:
        raise ValueError("rotation 不能为空")
    s = str(size).strip().upper().replace(" ", "")
    units = {"B": 1, "KB": 1024, "MB": 1024**2, "GB": 1024**3, "TB": 1024**4}
    for unit in ("TB", "GB", "MB", "KB", "B"):
        if s.endswith(unit):
            num = float(s[: -len(unit)])
            return int(num * units[unit])
    return int(float(s))


def _parse_retention(retention) -> int:
    """把 '7 days' / '7 d' / '3' 解析为备份个数（近似：1 天 = 1 个备份）。"""
    if isinstance(retention, int):
        return retention
    if not retention:
        return 0
    s = str(retention).strip().lower().replace(" ", "")
    num_part = ""
    for ch in s:
        if ch.isdigit():
            num_part += ch
        else:
            break
    n = int(num_part) if num_part else 0
    # 单位只用于近似换算，RotatingFileHandler 只认个数
    if "day" in s or s.endswith("d"):
        return n
    if "hour" in s or s.endswith("h"):
        return max(1, n // 24)
    return n


def _patch_logger_add():
    """为 logging.Logger 注入 add/remove 方法（loguru 风格兼容）。"""
    if hasattr(logging.Logger, "add"):
        return

    def add(
        self,
        sink,
        level="INFO",
        format=None,
        rotation=None,
        retention=None,
        encoding="utf-8",
        **kwargs,
    ):
        """
        兼容 loguru 的 logger.add 的最小实现：
        - sink 为文件路径时：创建 RotatingFileHandler
        - sink 为 StreamHandler/Handler 时：直接使用
        返回 handler 的 id（整数），可用于 remove(id)。
        """
        level_int = getattr(logging, str(level).upper(), logging.INFO)

        if isinstance(sink, logging.Handler):
            handler = sink
        elif hasattr(sink, "write"):
            handler = logging.StreamHandler(sink)
        else:
            # 文件路径
            path = os.path.abspath(str(sink))
            log_dir = os.path.dirname(path)
            if log_dir and not os.path.exists(log_dir):
                os.makedirs(log_dir, exist_ok=True)

            max_bytes = _parse_size(rotation) if rotation else 0
            backup_count = _parse_retention(retention) if retention else 0

            if max_bytes > 0:
                handler = RotatingFileHandler(
                    filename=path,
                    maxBytes=max_bytes,
                    backupCount=backup_count,
                    encoding=encoding,
                )
            else:
                handler = logging.FileHandler(path, encoding=encoding)

        handler.setLevel(level_int)

        # format 兼容 loguru 占位符 -> 标准库占位符
        if format:
            fmt = (
                str(format)
                .replace("{time:YYYY-MM-DD HH:mm:ss.SSS}", "%(asctime)s.%(msecs)03d")
                .replace("{time}", "%(asctime)s")
                .replace("{level: <8}", "%(levelname)-8s")
                .replace("{level}", "%(levelname)s")
                .replace("{message}", "%(message)s")
                .replace("{name}", "%(name)s")
                .replace("{function}", "%(funcName)s")
                .replace("{line}", "%(lineno)d")
            )
            handler.setFormatter(
                logging.Formatter(fmt=fmt, datefmt="%Y-%m-%d %H:%M:%S")
            )
        else:
            handler.setFormatter(VSCodeStyleFormatter(use_color=False))

        self.addHandler(handler)
        return id(handler)

    def remove(self, handler_id=None):
        """移除由 add 返回 id 对应的 handler；不传则移除所有非控制台 handler。"""
        for h in list(self.handlers):
            if handler_id is None:
                if not isinstance(h, logging.StreamHandler) or isinstance(
                    h, logging.FileHandler
                ):
                    self.removeHandler(h)
            elif id(h) == handler_id:
                self.removeHandler(h)
                if hasattr(h, "close"):
                    h.close()

    logging.Logger.add = add
    logging.Logger.remove = remove


_patch_logger_add()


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

    # 测试 loguru 风格 add
    hid = log.add(
        sink="eval/eval.log",
        level="WARNING",
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {message}",
        rotation="10 MB",
        retention="7 days",
        encoding="utf-8",
    )
    log.warning("这条 WARNING 会写入 eval/eval.log")
    log.remove(hid)
