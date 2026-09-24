import logging
import subprocess
import sys
from pathlib import Path

TELEGRAM = 25
logging.addLevelName(TELEGRAM, "TELEGRAM")


class TelegramHandler(logging.Handler):
    def __init__(self, script_path: str, run_name: str):
        super().__init__(level=TELEGRAM)
        self.script_path = script_path
        self.run_name = run_name

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = self.format(record)

            # NOTE: telegram formatting may break if run_name contains special characters
            subprocess.Popen(
                [
                    str(self.script_path),
                    f"{self.run_name}\n{message}",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            self.handleError(record)


def fix_log_path(log_path: Path) -> Path:
    if not log_path.exists():
        return log_path

    i = 1
    while True:
        new_path = log_path.with_name(
            f"{log_path.stem}_{i}{log_path.suffix}"
        )
        if not new_path.exists():
            return new_path
        i += 1


def setup_logging(
    log_path: Path, run_name: str = "default",
    file=True, console=True, telegram=True,
) -> None:
    fixed_log_path = fix_log_path(log_path)
    fixed_log_path.parent.mkdir(parents=True, exist_ok=True)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(logging.INFO)

    log_format = (
        "%(asctime)s [%(filename)s:%(lineno)d] "
        "%(levelname)s: %(message)s"
    )
    formatter = logging.Formatter(log_format)

    if file:
        file_handler = logging.FileHandler(fixed_log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    if console:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)

    if telegram:
        telegram_handler = TelegramHandler("./tools/telepathy.sh", run_name=run_name)
        telegram_handler.setFormatter(logging.Formatter("%(message)s"))
        telegram_handler.addFilter(
            lambda record: record.levelno == TELEGRAM
        )
        root_logger.addHandler(telegram_handler)

    # Uncaught exceptions
    def handle_exception(exc_type, exc_value, exc_traceback):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
            return

        root_logger.error(
            "Uncaught exception",
            exc_info=(exc_type, exc_value, exc_traceback),
        )

        if telegram:
            root_logger.log(TELEGRAM, f"Uncaught exception: {exc_value}")

    sys.excepthook = handle_exception

    if fixed_log_path != log_path:
        root_logger.warning(
            f"Log file already exists. Using new log file: {fixed_log_path}"
        )
