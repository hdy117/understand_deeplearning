"""模型配置生成器：基于 proto descriptor 的 PyQt6 UI。

表单由 ``model_config.proto`` 的 descriptor 动态生成，不维护手写字段清单。
改 proto 后重跑 ``cfg/generate_proto.sh``，UI 自动跟着变。

控件映射：
    int32 / int64   -> QSpinBox / QLineEdit
    float           -> QDoubleSpinBox
    bool            -> QCheckBox
    enum            -> QComboBox（显示枚举名，写回时转数值）
    string          -> QLineEdit
    optional        -> 前置复选框表示「未设置」（保留 field presence）

读写都在 ``cfg.config_serializer``，默认目录 ``transformer/cfg/``：
    <name>.json   人类可读配置
    <name>.bin    protobuf 二进制
保存时两份一起写；打开时按扩展名选解析器。

用法：
    python config_ui.py                   # 打开窗口，默认 cfg/default
    python config_ui.py mycfg             # 打开窗口，默认 cfg/mycfg.{json,bin}
    python -m cfg.config_serializer        # 命令行生成默认配置
    python config_ui.py --check           # 无界面自检（测试/CI 用）
"""

from __future__ import annotations

import sys
from pathlib import Path

from google.protobuf.descriptor import FieldDescriptor

from cfg import model_config_pb2 as config_pb2
from cfg.config_serializer import (
    CFG_DIR,
    DEFAULT_NAME,
    ensure_cfg_dir,
    from_json,
    load_binary,
    load_json,
    make_default,
    save_binary,
    save_json,
    to_json,
)
from utils import check_model_cfg, get_logger

logger = get_logger()

_FLOATS = (FieldDescriptor.TYPE_FLOAT, FieldDescriptor.TYPE_DOUBLE)
_INTS = (
    FieldDescriptor.TYPE_INT32,
    FieldDescriptor.TYPE_INT64,
    FieldDescriptor.TYPE_UINT32,
    FieldDescriptor.TYPE_UINT64,
    FieldDescriptor.TYPE_SINT32,
    FieldDescriptor.TYPE_SINT64,
)
_SCALARS = _FLOATS + _INTS + (FieldDescriptor.TYPE_BOOL,)


# ---------------------------------------------------------------------------
# 字段行
# ---------------------------------------------------------------------------


class FieldRow:
    """一个 proto 字段 = 一行：标签 + 控件（optional 字段多一个「设」勾选）。"""

    def __init__(self, layout, row: int, field: FieldDescriptor, config) -> None:
        from PyQt6.QtWidgets import (
            QCheckBox,
            QComboBox,
            QHBoxLayout,
            QLabel,
            QLineEdit,
            QWidget,
        )

        self.field = field
        self.name = field.name
        self.optional = field.has_presence and field.type in _SCALARS

        label = QLabel(field.name)
        label.setMinimumWidth(180)
        layout.addWidget(label, row, 1)

        value = getattr(config, self.name)

        if field.type == FieldDescriptor.TYPE_ENUM:
            self.widget = QComboBox()
            for enum_value in field.enum_type.values:
                self.widget.addItem(enum_value.name, enum_value.number)
            current = next(
                (
                    i
                    for i in range(self.widget.count())
                    if self.widget.itemData(i) == value
                ),
                0,
            )
            self.widget.setCurrentIndex(current)
        elif field.type == FieldDescriptor.TYPE_BOOL:
            self.widget = QCheckBox()
            self.widget.setChecked(bool(value))
        elif field.type in _FLOATS:
            self.widget = QLineEdit(_fmt_float(value))
            self.widget.setMaximumWidth(180)
        elif field.type in _INTS:
            self.widget = QLineEdit(str(value))
            self.widget.setMaximumWidth(180)
        else:
            self.widget = QLineEdit(str(value))

        # optional 字段：勾选框紧贴控件，勾上才写回，未勾则 ClearField
        self.set_check: QCheckBox | None = None
        if self.optional:
            self.set_check = QCheckBox("设")
            self.set_check.setChecked(config.HasField(field.name))
            self.set_check.toggled.connect(self._sync_state)
            container = QWidget()
            hbox = QHBoxLayout(container)
            hbox.setContentsMargins(0, 0, 0, 0)
            hbox.addWidget(self.set_check)
            hbox.addWidget(self.widget)
            hbox.addStretch(1)
            layout.addWidget(container, row, 2)
        else:
            layout.addWidget(self.widget, row, 2)

        self.widget.setEnabled(self.set_check is None or self.set_check.isChecked())

        hint = _type_hint(field)
        hint_label = QLabel(hint)
        hint_label.setStyleSheet("color: #888;")
        layout.addWidget(hint_label, row, 3)

    def _sync_state(self, checked: bool) -> None:
        self.widget.setEnabled(checked)

    def apply(self, config) -> str | None:
        """把控件值写回 config；格式错误返回错误文本，成功返回 None。"""
        from PyQt6.QtWidgets import QCheckBox, QComboBox, QLineEdit

        if self.optional and not self.set_check.isChecked():
            config.ClearField(self.name)
            return None

        try:
            if self.field.type == FieldDescriptor.TYPE_ENUM:
                config_value = self.widget.currentData()
            elif self.field.type == FieldDescriptor.TYPE_BOOL:
                config_value = self.widget.isChecked()
            elif self.field.type in _FLOATS:
                config_value = float(self.widget.text())
            elif self.field.type in _INTS:
                config_value = int(self.widget.text())
            else:
                config_value = self.widget.text()
        except (ValueError, TypeError) as exc:
            return f"{self.name}: {exc}"

        setattr(config, self.name, config_value)
        return None


def _fmt_float(value: float) -> str:
    # proto 的 float 是 32 位，repr 会把 0.1 显示成 0.10000000149…；
    # 用 7 位有效数字还原成人写的值。
    return f"{value:.7g}"


def _type_hint(field: FieldDescriptor) -> str:
    from google.protobuf.descriptor_pb2 import FieldDescriptorProto

    if field.type == FieldDescriptor.TYPE_ENUM:
        return f"enum {field.enum_type.name}"
    return FieldDescriptorProto.Type.Name(field.type)[5:].lower()


# ---------------------------------------------------------------------------
# 主窗口
# ---------------------------------------------------------------------------


class ConfigWindow:
    def __init__(self, name: str = DEFAULT_NAME) -> None:
        from PyQt6.QtWidgets import (
            QGroupBox,
            QGridLayout,
            QHBoxLayout,
            QLabel,
            QMainWindow,
            QPlainTextEdit,
            QPushButton,
            QScrollArea,
            QVBoxLayout,
            QWidget,
        )

        ensure_cfg_dir()
        self.name = name
        self.json_path: Path = CFG_DIR / f"{name}.json"
        self.bin_path: Path = CFG_DIR / f"{name}.bin"
        self.rows: list[FieldRow] = []

        self.window = QMainWindow()
        self.window.setWindowTitle(f"ModelConfig —— {name}")

        central = QWidget()
        outer = QVBoxLayout(central)
        self.window.setCentralWidget(central)

        # ---- 表单（可滚动）----
        group = QGroupBox("ModelConfig（字段由 model_config.proto 生成）")
        form = QGridLayout(group)
        form.setColumnStretch(2, 1)

        config = make_default()
        for row_index, field in enumerate(config_pb2.ModelConfig.DESCRIPTOR.fields):
            self.rows.append(FieldRow(form, row_index, field, config))

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(group)
        outer.addWidget(scroll, stretch=1)

        # ---- 按钮行 ----
        buttons = QHBoxLayout()
        for label, slot in (
            ("校验", self.on_validate),
            ("保存 JSON + BIN", self.on_save),
            ("加载 JSON", self.on_load_json),
            ("加载 BIN", self.on_load_bin),
            ("恢复默认", self.on_reset),
            ("导出 JSON 文本", self.on_show_json),
        ):
            button = QPushButton(label)
            button.clicked.connect(slot)
            buttons.addWidget(button)
        buttons.addStretch(1)
        outer.addLayout(buttons)

        # ---- 路径与输出 ----
        self.path_label = QLabel(f"配置目录：{CFG_DIR}")
        outer.addWidget(self.path_label)

        self.status = QPlainTextEdit()
        self.status.setReadOnly(True)
        self.status.setFixedHeight(150)
        outer.addWidget(self.status)

        self.log(f"配置文件将保存到 {self.json_path.name} 和 {self.bin_path.name}。")

    # ------------------------------------------------------------------
    def log(self, message: str) -> None:
        self.status.appendPlainText(message)

    def collect(self) -> tuple[config_pb2.ModelConfig | None, list[str]]:
        config = config_pb2.ModelConfig()
        errors = [e for row in self.rows if (e := row.apply(config))]
        return (None if errors else config), errors

    def validate(self) -> config_pb2.ModelConfig | None:
        self.status.clear()
        config, format_errors = self.collect()
        if format_errors:
            self.log("格式错误（无法转换类型）：")
            for error in format_errors:
                self.log(f"  • {error}")
            logger.warning("UI input format error: {}", "; ".join(format_errors))
            return None

        errors = check_model_cfg(config)
        if errors:
            self.log(f"配置不自洽（{len(errors)} 个问题）：")
            for error in errors:
                self.log(f"  • {error}")
            logger.warning("UI config validation failed:\n{}", "\n".join(errors))
            return None

        return config

    # ---- 槽函数 ----
    def on_validate(self) -> None:
        config = self.validate()
        if config is not None:
            self.log("✓ 配置有效。")

    def on_save(self) -> None:
        config = self.validate()
        if config is None:
            return
        save_json(config, self.json_path)
        save_binary(config, self.bin_path)
        self.log(f"已保存：{self.json_path}")
        self.log(f"已保存：{self.bin_path}")
        logger.info("saved ModelConfig to {} and {}", self.json_path, self.bin_path)

    def on_load_json(self) -> None:
        if not self.json_path.exists():
            self.log(f"文件不存在：{self.json_path}")
            return
        self._apply_config(load_json(self.json_path), self.json_path)

    def on_load_bin(self) -> None:
        if not self.bin_path.exists():
            self.log(f"文件不存在：{self.bin_path}")
            return
        self._apply_config(load_binary(self.bin_path), self.bin_path)

    def on_reset(self) -> None:
        self._apply_config(make_default(), None)
        self.log("已恢复默认配置。")

    def on_show_json(self) -> None:
        config = self.validate()
        if config is None:
            return
        self.log("---- JSON ----")
        for line in to_json(config).splitlines():
            self.log(line)

    # ------------------------------------------------------------------
    def _apply_config(self, config, source: Path | None) -> None:
        """把 config 的值回填到控件（不重建行，只改控件值）。"""
        from PyQt6.QtWidgets import QCheckBox, QComboBox, QLineEdit

        for row in self.rows:
            value = getattr(config, row.name)

            if row.optional:
                present = config.HasField(row.name)
                row.set_check.blockSignals(True)
                row.set_check.setChecked(present)
                row.set_check.blockSignals(False)
                row.widget.setEnabled(present)

            if isinstance(row.widget, QComboBox):
                index = next(
                    (
                        i
                        for i in range(row.widget.count())
                        if row.widget.itemData(i) == value
                    ),
                    0,
                )
                row.widget.setCurrentIndex(index)
            elif isinstance(row.widget, QCheckBox):
                row.widget.setChecked(bool(value))
            elif isinstance(row.widget, QLineEdit):
                if row.field.type in _FLOATS:
                    row.widget.setText(_fmt_float(value))
                else:
                    row.widget.setText(str(value))

        where = f"来自 {source.name}" if source else "默认值"
        self.log(f"已载入配置（{where}）。")

    def show(self) -> None:
        from PyQt6.QtWidgets import QApplication

        self.window.resize(900, 720)
        self.window.show()


def main(argv: list[str]) -> int:
    if "--check" in argv:
        return _self_check()

    from PyQt6.QtWidgets import QApplication

    args = [a for a in argv if not a.startswith("-")]
    name = args[0] if args else DEFAULT_NAME

    app = QApplication(sys.argv[:1])
    window = ConfigWindow(name)
    window.show()
    return app.exec()


def _self_check() -> int:
    """不打开窗口：默认配置必须通过校验，JSON/二进制 roundtrip 无损。"""
    config = make_default()
    errors = check_model_cfg(config)
    if errors:
        print("default config is invalid:")
        for error in errors:
            print("  -", error)
        return 1
    if from_json(to_json(config)) != config:
        print("JSON roundtrip mismatch")
        return 1
    if config_pb2.ModelConfig.FromString(config.SerializeToString()) != config:
        print("binary roundtrip mismatch")
        return 1
    print("config_ui self-check OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
