"""把整数系数包渲染成断网工位可装载的 CSV 表（带 UTF-8 BOM）。"""

import csv
import io

from src.utils.csv_files import spreadsheet_cell

PACKAGE_COLUMNS = (
    "feature", "low", "high", "step", "tick_bound", "coefficient_word",
)
HEADER_COLUMNS = (
    "key", "value",
)
# 这些列承载的都是受控数值/整数字段，不做表格防注入转义，便于工位直接解析。
NUMERIC_PACKAGE_COLUMNS = frozenset(
    ("low", "high", "step", "tick_bound", "coefficient_word"))


def _write_numeric_table(columns: tuple[str, ...], rows: list[dict],
                         numeric_columns: frozenset) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        rendered = {}
        for key in columns:
            value = row[key]
            if key in numeric_columns:
                rendered[key] = value
            else:
                rendered[key] = spreadsheet_cell(value)
        writer.writerow(rendered)
    return "\ufeff" + buffer.getvalue()


def package_csv(payload: dict) -> str:
    header_rows = [
        {"key": "rules_version", "value": payload["rules_version"]},
        {"key": "int_bits", "value": payload["int_bits"]},
        {"key": "screening_mpa", "value": payload["screening_mpa"]},
        {"key": "threshold_word", "value": payload["threshold_word"]},
        {"key": "strength_step_mpa", "value": payload["strength_step_mpa"]},
        {"key": "offset_word", "value": payload["offset_word"]},
        {"key": "max_error_mpa", "value": payload["max_error_mpa"]},
        {"key": "max_error_words", "value": payload["max_error_words"]},
    ]
    channel_rows = [{key: channel[key] for key in PACKAGE_COLUMNS}
                    for channel in payload["channels"]]
    text = _write_numeric_table(HEADER_COLUMNS, header_rows, frozenset(("value",)))
    text += "\r\n"
    text += _write_numeric_table(PACKAGE_COLUMNS, channel_rows,
                                 NUMERIC_PACKAGE_COLUMNS)
    return text
