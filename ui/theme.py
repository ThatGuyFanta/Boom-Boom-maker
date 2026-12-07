"""Dark theme: black and dark grey, neon purple and electric blue accents."""

STYLESHEET = """
QWidget {
    background-color: #0b0b0f;
    color: #e6e6f0;
    font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
    font-size: 12px;
}
QLabel#title {
    color: #b44cff;
    font-size: 30px;
    font-weight: 800;
    letter-spacing: 4px;
}
QLabel#subtitle {
    color: #3ec5ff;
    font-size: 12px;
    margin-bottom: 6px;
}
QLabel#knobTitle {
    color: #b9b9cc;
    font-size: 10px;
    font-weight: 600;
}
QLabel#knobValue {
    color: #3ec5ff;
    font-size: 10px;
}
QTabWidget::pane {
    border: 1px solid #2a1f3d;
    border-radius: 8px;
    background: #0f0f15;
}
QTabBar::tab {
    background: #15151d;
    color: #9a9aaa;
    padding: 9px 18px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    margin-right: 2px;
    font-weight: 600;
}
QTabBar::tab:selected {
    color: #ffffff;
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #3a1a5c, stop:1 #15151d);
    border-bottom: 2px solid #b44cff;
}
QTabBar::tab:hover:!selected {
    color: #3ec5ff;
}
QGroupBox {
    border: 1px solid #2a2a38;
    border-radius: 8px;
    margin-top: 14px;
    padding: 10px;
    font-weight: 600;
    color: #b44cff;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}
QPushButton {
    background: #17171f;
    border: 1px solid #3a3a4a;
    border-radius: 6px;
    padding: 8px 14px;
    font-weight: 600;
    color: #e6e6f0;
}
QPushButton:hover {
    border-color: #3ec5ff;
    color: #3ec5ff;
}
QPushButton:pressed {
    background: #241733;
}
QPushButton#accent {
    border: 1px solid #b44cff;
    color: #ffffff;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #6a1fb0, stop:1 #1f6fb0);
}
QPushButton#accent:hover {
    border-color: #3ec5ff;
}
QComboBox, QSpinBox, QTableWidget {
    background: #15151d;
    border: 1px solid #2f2f3d;
    border-radius: 5px;
    padding: 4px;
    selection-background-color: #5a22a0;
}
QComboBox QAbstractItemView {
    background: #15151d;
    selection-background-color: #5a22a0;
}
QHeaderView::section {
    background: #15151d;
    color: #9a9aaa;
    border: 1px solid #2a2a38;
    padding: 4px;
}
QSlider::groove:horizontal {
    height: 6px;
    background: #22222c;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #b44cff, stop:1 #3ec5ff);
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #ffffff;
    width: 14px;
    margin: -5px 0;
    border-radius: 7px;
}
QDial {
    background: transparent;
}
QStatusBar {
    color: #3ec5ff;
    border-top: 1px solid #2a1f3d;
}
QMessageBox {
    background: #0b0b0f;
}
"""
