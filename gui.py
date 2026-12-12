"""
Vibe coded gui:
Circuit editor GUI (PySide6).

Run from the project root (next to circuit.py):   python gui.py

Tools (toolbar or keys):
  S  Select   - drag nodes around, click to select, double-click an element to edit
  N  Add node - click empty canvas to drop a node
  C  Connect  - click node A, then node B, then choose element type and value
  Del         - delete selected nodes/elements (ground cannot be deleted)
  Bode plot   - toolbar button: frequency response from a source to any node

Element direction is drawn as an arrow n1 -> n2 (the click order). For a voltage
source, the + terminal is at n1 (marked with a "+").

The GUI only builds a plain data model; Scene.to_circuit() converts it into the
core engine's Circuit, so no circuit math lives in this file.
"""
from __future__ import annotations

import math
import sys

import numpy as np
from matplotlib.backends.backend_qtagg import (FigureCanvasQTAgg,
                                               NavigationToolbar2QT)
from matplotlib.figure import Figure
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (QAction, QActionGroup, QBrush, QColor, QFont,
                           QKeySequence, QPainter, QPainterPath,
                           QPainterPathStroker, QPen, QPolygonF)
from PySide6.QtWidgets import (QApplication, QComboBox, QDialog,
                               QDialogButtonBox, QFormLayout,
                               QGraphicsEllipseItem, QGraphicsLineItem,
                               QGraphicsPathItem, QGraphicsPolygonItem,
                               QGraphicsScene, QGraphicsSimpleTextItem,
                               QGraphicsView, QHBoxLayout, QLabel, QLineEdit,
                               QMainWindow, QPushButton, QVBoxLayout, QWidget,
                               QMessageBox, QStyle, QToolBar)

from circuit import (GROUND, Capacitor, Circuit, CircuitError, Inductor,
                     Resistor, VoltageSource)

# kind name -> (name prefix, engine class, unit, colour)
KINDS = {
    "Resistor":       ("R", Resistor,      "Ω", "#c92a2a"),
    "Inductor":       ("L", Inductor,      "H", "#1864ab"),
    "Capacitor":      ("C", Capacitor,     "F", "#2b8a3e"),
    "Voltage source": ("V", VoltageSource, "V", "#862e9c"),
}

# --------------------------------------------------------------------------- #
# Engineering-notation helpers ("4.7k", "10m", "1u" ...)
# --------------------------------------------------------------------------- #
_PREFIX = {"p": 1e-12, "n": 1e-9, "u": 1e-6, "µ": 1e-6, "m": 1e-3,
           "k": 1e3, "M": 1e6, "G": 1e9}


def parse_si(text: str) -> float:
    t = text.strip().replace(" ", "")
    for unit in ("ohm", "Ω", "F", "H", "V"):
        if t.endswith(unit):
            t = t[: -len(unit)]
            break
    if t.lower().endswith("meg"):
        return float(t[:-3]) * 1e6
    if t and t[-1] in _PREFIX:
        return float(t[:-1]) * _PREFIX[t[-1]]
    return float(t)


def format_si(v: float, unit: str) -> str:
    if v == 0:
        return f"0 {unit}"
    for p, m in (("G", 1e9), ("M", 1e6), ("k", 1e3), ("", 1.0), ("m", 1e-3),
                 ("µ", 1e-6), ("n", 1e-9), ("p", 1e-12)):
        if abs(v) >= m * 0.9999999:
            return f"{v / m:g} {p}{unit}"
    return f"{v:g} {unit}"


# --------------------------------------------------------------------------- #
# Dialog for choosing / editing an element
# --------------------------------------------------------------------------- #
class ElementDialog(QDialog):
    def __init__(self, parent=None, kind="Resistor", value=None, lock_kind=False):
        super().__init__(parent)
        self.setWindowTitle("Element")
        self.kind_box = QComboBox()
        self.kind_box.addItems(list(KINDS))
        self.kind_box.setCurrentText(kind)
        self.kind_box.setEnabled(not lock_kind)
        self.value_edit = QLineEdit("" if value is None else f"{value:g}")
        self.unit_label = QLabel()
        self.hint = QLabel("Examples: 100, 4.7k, 10m, 1u, 2.2meg")
        self.hint.setStyleSheet("color: gray")

        form = QFormLayout(self)
        form.addRow("Type", self.kind_box)
        form.addRow("Value", self.value_edit)
        form.addRow("", self.unit_label)
        form.addRow("", self.hint)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

        self.kind_box.currentTextChanged.connect(self._kind_changed)
        self._kind_changed(kind)
        self.value_edit.setFocus()

    def _kind_changed(self, kind):
        self.unit_label.setText(f"unit: {KINDS[kind][2]}")

    def _accept(self):
        try:
            v = parse_si(self.value_edit.text())
        except ValueError:
            QMessageBox.warning(self, "Invalid value", "Could not read that number.")
            return
        if self.kind() != "Voltage source" and v <= 0:
            QMessageBox.warning(self, "Invalid value", "Value must be positive.")
            return
        self._value = v
        self.accept()

    def kind(self) -> str:
        return self.kind_box.currentText()

    def value(self) -> float:
        return self._value


# --------------------------------------------------------------------------- #
# Graphics items
# --------------------------------------------------------------------------- #
class NodeItem(QGraphicsEllipseItem):
    R = 13

    def __init__(self, node_id: int, pos: QPointF):
        super().__init__(-self.R, -self.R, 2 * self.R, 2 * self.R)
        self.node_id = node_id
        self.edges: list[EdgeItem] = []
        self.is_ground = node_id == GROUND
        self.setPos(pos)
        self.setZValue(2)
        self.setFlags(QGraphicsEllipseItem.ItemIsMovable
                      | QGraphicsEllipseItem.ItemIsSelectable
                      | QGraphicsEllipseItem.ItemSendsGeometryChanges)
        self._pending = False
        self._style()

        text = "GND" if self.is_ground else f"n{node_id}"
        label = QGraphicsSimpleTextItem(text, self)
        label.setFont(QFont("Sans", 9, QFont.Bold))
        label.setPos(self.R * 0.8, -self.R * 1.9)

        if self.is_ground:                       # little ground symbol below
            for k, half in enumerate((11, 7, 3)):
                y = self.R + 6 + k * 5
                QGraphicsLineItem(-half, y, half, y, self).setPen(QPen(QColor("#333"), 2))
            QGraphicsLineItem(0, self.R, 0, self.R + 6, self).setPen(QPen(QColor("#333"), 2))

    def _style(self):
        if self._pending:
            pen, width = QColor("#f08c00"), 3.5
        elif self.isSelected():
            pen, width = QColor("#e8590c"), 3
        else:
            pen, width = QColor("#333333"), 2
        self.setPen(QPen(pen, width))
        self.setBrush(QBrush(QColor("#495057") if self.is_ground else QColor("#a5d8ff")))

    def set_pending(self, on: bool):
        self._pending = on
        self._style()

    def itemChange(self, change, value):
        if change == QGraphicsEllipseItem.ItemPositionHasChanged:
            for e in self.edges:
                e.update_geometry()
        elif change == QGraphicsEllipseItem.ItemSelectedHasChanged:
            self._style()
        return super().itemChange(change, value)

    def paint(self, painter, option, widget=None):
        option.state &= ~QStyle.State_Selected        # we draw selection ourselves
        super().paint(painter, option, widget)


class EdgeItem(QGraphicsPathItem):
    def __init__(self, name, kind, value, n1: NodeItem, n2: NodeItem, offset=0.0):
        super().__init__()
        self.name, self.kind, self.value = name, kind, value
        self.n1, self.n2, self.offset = n1, n2, offset
        self.colour = QColor(KINDS[kind][3])
        self.setZValue(1)
        self.setFlag(QGraphicsPathItem.ItemIsSelectable)

        self.label = QGraphicsSimpleTextItem(self)
        self.label.setFont(QFont("Sans", 9))
        self.label.setBrush(QBrush(self.colour))
        self.arrow = QGraphicsPolygonItem(self)
        self.arrow.setBrush(QBrush(self.colour))
        self.arrow.setPen(QPen(Qt.NoPen))
        self.plus = QGraphicsSimpleTextItem("+", self)
        self.plus.setFont(QFont("Sans", 12, QFont.Bold))
        self.plus.setBrush(QBrush(self.colour))
        self.plus.setVisible(kind == "Voltage source")

        n1.edges.append(self)
        n2.edges.append(self)
        self._style()
        self.refresh_label()
        self.update_geometry()

    def refresh_label(self):
        unit = KINDS[self.kind][2]
        self.label.setText(f"{self.name}  {format_si(self.value, unit)}")

    def _style(self):
        sel = self.isSelected()
        self.setPen(QPen(self.colour.darker(130) if sel else self.colour,
                         5 if sel else 3, Qt.SolidLine, Qt.RoundCap))

    def update_geometry(self):
        p1, p2 = self.n1.pos(), self.n2.pos()
        d = p2 - p1
        length = math.hypot(d.x(), d.y())
        if length < 1e-6:
            t, nrm = QPointF(1, 0), QPointF(0, -1)
        else:
            t = QPointF(d.x() / length, d.y() / length)
            nrm = QPointF(-t.y(), t.x())
        mid = (p1 + p2) / 2
        ctrl = mid + nrm * (self.offset * 2)               # curve passes mid + nrm*offset
        path = QPainterPath(p1)
        path.quadTo(ctrl, p2)
        self.setPath(path)

        centre = mid + nrm * self.offset                    # point at t = 0.5
        tip, base = centre + t * 9, centre - t * 9
        self.arrow.setPolygon(QPolygonF([tip, base + nrm * 6, base - nrm * 6]))
        side = 1 if self.offset >= 0 else -1
        br = self.label.boundingRect()                      # centre label beside the element
        half = abs(nrm.x()) * br.width() / 2 + abs(nrm.y()) * br.height() / 2
        spot = centre + nrm * ((half + 10) * side)
        self.label.setPos(spot - QPointF(br.width() / 2, br.height() / 2))
        self.plus.setPos(p1 + t * 26 + nrm * -18 - QPointF(5, 0))

    def shape(self):                                        # easier to click
        s = QPainterPathStroker()
        s.setWidth(14)
        return s.createStroke(self.path())

    def itemChange(self, change, value):
        if change == QGraphicsPathItem.ItemSelectedHasChanged:
            self._style()
        return super().itemChange(change, value)

    def paint(self, painter, option, widget=None):
        option.state &= ~QStyle.State_Selected
        super().paint(painter, option, widget)


# --------------------------------------------------------------------------- #
# Scene: owns the model and the editing modes
# --------------------------------------------------------------------------- #
class CircuitScene(QGraphicsScene):
    message = Signal(str)

    def __init__(self):
        super().__init__()
        self.setSceneRect(-1500, -1000, 3000, 2000)
        self.mode = "select"
        self.nodes: dict[int, NodeItem] = {}
        self.edges: list[EdgeItem] = []
        self._next_node = 1
        self._counters = {k[0]: 0 for k in KINDS.values()}
        self._pending: NodeItem | None = None
        self.ground = self._make_node(GROUND, QPointF(0, 180))

    # -- model editing ------------------------------------------------------ #
    def _make_node(self, node_id, pos):
        n = NodeItem(node_id, pos)
        self.addItem(n)
        self.nodes[node_id] = n
        return n

    def add_node(self, pos: QPointF) -> NodeItem:
        n = self._make_node(self._next_node, pos)
        self._next_node += 1
        return n

    def add_edge(self, a: NodeItem, b: NodeItem, kind: str, value: float) -> EdgeItem:
        prefix = KINDS[kind][0]
        self._counters[prefix] += 1
        name = f"{prefix}{self._counters[prefix]}"
        # fan out parallel elements between the same node pair
        parallel = [e for e in self.edges if {e.n1, e.n2} == {a, b}]
        offset = 0.0 if not parallel else 28 * ((len(parallel) + 1) // 2) * (1 if len(parallel) % 2 else -1)
        e = EdgeItem(name, kind, value, a, b, offset)
        self.addItem(e)
        self.edges.append(e)
        return e

    def remove_edge(self, e: EdgeItem):
        e.n1.edges.remove(e)
        e.n2.edges.remove(e)
        self.edges.remove(e)
        self.removeItem(e)

    def remove_node(self, n: NodeItem):
        if n.is_ground:
            return
        for e in list(n.edges):
            self.remove_edge(e)
        del self.nodes[n.node_id]
        self.removeItem(n)

    def delete_selected(self):
        for it in self.selectedItems():
            if isinstance(it, EdgeItem) and it in self.edges:
                self.remove_edge(it)
        for it in self.selectedItems():
            if isinstance(it, NodeItem):
                if it.is_ground:
                    self.message.emit("The ground node cannot be deleted.")
                else:
                    self.remove_node(it)

    def to_circuit(self) -> Circuit:
        c = Circuit()
        for e in self.edges:
            cls = KINDS[e.kind][1]
            c.add(cls(e.name, e.n1.node_id, e.n2.node_id, e.value))
        return c

    # -- modes -------------------------------------------------------------- #
    HINTS = {
        "select": "Select: drag nodes, double-click an element to edit it, Del to delete.",
        "add_node": "Add node: click on empty canvas to place a node.",
        "connect": "Connect: click the first node, then the second node.",
    }

    def set_mode(self, mode: str):
        self.mode = mode
        self._clear_pending()
        self.message.emit(self.HINTS[mode])

    def _clear_pending(self):
        if self._pending:
            self._pending.set_pending(False)
        self._pending = None

    # -- mouse handling ----------------------------------------------------- #
    def _item_of_type(self, pos, cls):
        for it in self.items(pos):
            while it is not None:
                if isinstance(it, cls):
                    return it
                it = it.parentItem()
        return None

    def _dialog_parent(self):
        return self.views()[0] if self.views() else None

    def mousePressEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            node = self._item_of_type(ev.scenePos(), NodeItem)
            if self.mode == "add_node" and node is None:
                self.add_node(ev.scenePos())
                ev.accept()
                return
            if self.mode == "connect":
                if node is not None:
                    self._connect_click(node)
                ev.accept()
                return
        super().mousePressEvent(ev)

    def _connect_click(self, node: NodeItem):
        if self._pending is None:
            self._pending = node
            node.set_pending(True)
            self.message.emit("Now click the second node (click the same node to cancel).")
            return
        a = self._pending
        self._clear_pending()
        if node is a:
            self.message.emit(self.HINTS["connect"])
            return
        dlg = ElementDialog(self._dialog_parent())
        if dlg.exec() == QDialog.Accepted:
            e = self.add_edge(a, node, dlg.kind(), dlg.value())
            self.message.emit(f"Added {e.name} from {a.node_id} to {node.node_id}.")
        else:
            self.message.emit(self.HINTS["connect"])

    def mouseDoubleClickEvent(self, ev):
        if self.mode == "select" and ev.button() == Qt.LeftButton:
            e = self._item_of_type(ev.scenePos(), EdgeItem)
            if e is not None:
                dlg = ElementDialog(self._dialog_parent(), e.kind, e.value, lock_kind=True)
                if dlg.exec() == QDialog.Accepted:
                    e.value = dlg.value()
                    e.refresh_label()
                return
        super().mouseDoubleClickEvent(ev)

    def drawBackground(self, painter, rect):
        painter.fillRect(rect, QColor("#fafafa"))
        step = 40
        painter.setPen(QPen(QColor("#d0d0d0"), 2))
        x0 = int(math.floor(rect.left() / step)) * step
        y0 = int(math.floor(rect.top() / step)) * step
        y = y0
        while y < rect.bottom():
            x = x0
            while x < rect.right():
                painter.drawPoint(QPointF(x, y))
                x += step
            y += step


class CircuitView(QGraphicsView):
    def __init__(self, scene):
        super().__init__(scene)
        self.setRenderHint(QPainter.Antialiasing)
        self.setDragMode(QGraphicsView.RubberBandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)

    def wheelEvent(self, ev):                       # zoom with the wheel
        factor = 1.15 if ev.angleDelta().y() > 0 else 1 / 1.15
        self.scale(factor, factor)


# --------------------------------------------------------------------------- #
# Bode plot window
# --------------------------------------------------------------------------- #
def parse_freq(text: str) -> float:
    t = text.strip().replace(" ", "")
    if t.lower().endswith("hz"):
        t = t[:-2]
    return parse_si(t)


class BodeDialog(QDialog):
    """H(jw) = V(output node) / V(chosen source), all other sources set to 0."""

    def __init__(self, scene: CircuitScene, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Bode plot")
        self.resize(820, 680)
        self.scene = scene
        self.freqs = self.H = None

        self.source_box = QComboBox()
        self.node_box = QComboBox()
        circuit = scene.to_circuit()
        for src in circuit.sources:
            self.source_box.addItem(src.name)
        for n in circuit.nodes:
            if n != GROUND:
                self.node_box.addItem(f"n{n}", n)
        self.node_box.setCurrentIndex(self.node_box.count() - 1)
        self.fmin, self.fmax, self.npts = QLineEdit("10"), QLineEdit("100k"), QLineEdit("400")
        for e in (self.fmin, self.fmax):
            e.setMaximumWidth(80)
        self.npts.setMaximumWidth(60)
        button = QPushButton("Plot")
        button.setDefault(True)
        button.clicked.connect(self.plot)

        row = QHBoxLayout()
        for text, w in (("Input source", self.source_box), ("Output node", self.node_box),
                        ("f min (Hz)", self.fmin), ("f max (Hz)", self.fmax),
                        ("Points", self.npts)):
            row.addWidget(QLabel(text))
            row.addWidget(w)
        row.addWidget(button)
        row.addStretch()

        self.fig = Figure(figsize=(7, 6), tight_layout=True)
        self.ax_mag, self.ax_ph = self.fig.subplots(2, 1, sharex=True)
        self.canvas = FigureCanvasQTAgg(self.fig)
        layout = QVBoxLayout(self)
        layout.addLayout(row)
        layout.addWidget(NavigationToolbar2QT(self.canvas, self))
        layout.addWidget(self.canvas)
        self.plot()

    def plot(self):
        try:
            f0, f1, n = parse_freq(self.fmin.text()), parse_freq(self.fmax.text()), int(self.npts.text())
            if not (0 < f0 < f1) or n < 2:
                raise ValueError
        except ValueError:
            QMessageBox.warning(self, "Invalid range", "Need 0 < f min < f max and at least 2 points.")
            return
        src, node = self.source_box.currentText(), self.node_box.currentData()
        try:
            circuit = self.scene.to_circuit()      # re-read: the drawing may have changed
            circuit.build()
            f = np.logspace(np.log10(f0), np.log10(f1), n)
            H = circuit.frequency_response(node, src, 2 * np.pi * f)
        except CircuitError as err:
            QMessageBox.warning(self, "Cannot plot", str(err))
            return
        except KeyError:
            QMessageBox.warning(self, "Cannot plot", "That node or source no longer exists in the drawing.")
            return
        self.freqs, self.H = f, H

        mag = 20 * np.log10(np.maximum(np.abs(H), 1e-300))
        phase = np.degrees(np.unwrap(np.angle(H)))
        for ax in (self.ax_mag, self.ax_ph):
            ax.clear()
        self.ax_mag.semilogx(f, mag)
        self.ax_ph.semilogx(f, phase)
        self.ax_mag.set_ylabel("Magnitude (dB)")
        self.ax_ph.set_ylabel("Phase (deg)")
        self.ax_ph.set_xlabel("Frequency (Hz)")
        self.ax_mag.set_title(f"{self.node_box.currentText()} / {src}")
        for ax in (self.ax_mag, self.ax_ph):
            ax.grid(True, which="both", alpha=0.4)
        self.canvas.draw()


# --------------------------------------------------------------------------- #
# Main window
# --------------------------------------------------------------------------- #
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Circuit editor")
        self.scene = CircuitScene()
        self.view = CircuitView(self.scene)
        self.setCentralWidget(self.view)
        self.view.centerOn(0, 0)
        self.scene.message.connect(self.statusBar().showMessage)

        bar = QToolBar("Tools")
        self.addToolBar(bar)
        group = QActionGroup(self)
        group.setExclusive(True)
        for text, key, mode in (("Select", "S", "select"),
                                ("Add node", "N", "add_node"),
                                ("Connect", "C", "connect")):
            act = QAction(f"{text} ({key})", self, checkable=True)
            act.setShortcut(QKeySequence(key))
            act.triggered.connect(lambda _=False, m=mode: self.scene.set_mode(m))
            group.addAction(act)
            bar.addAction(act)
            if mode == "select":
                act.setChecked(True)
        bar.addSeparator()
        delete = QAction("Delete (Del)", self)
        delete.setShortcut(QKeySequence.Delete)
        delete.triggered.connect(self.scene.delete_selected)
        bar.addAction(delete)
        bar.addSeparator()
        bode = QAction("Bode plot", self)
        bode.triggered.connect(self.show_bode)
        bar.addAction(bode)
        check = QAction("Check circuit", self)
        check.triggered.connect(self.check_circuit)
        bar.addAction(check)

        self.scene.set_mode("select")

    def show_bode(self):
        try:
            c = self.scene.to_circuit()
            c.build()
        except CircuitError as err:
            QMessageBox.warning(self, "Circuit problem", str(err))
            return
        if not c.sources:
            QMessageBox.information(self, "Bode plot", "Add a voltage source first: it is the input.")
            return
        if len(c.nodes) < 2:
            QMessageBox.information(self, "Bode plot", "Add at least one node besides ground.")
            return
        self._bode = BodeDialog(self.scene, self)     # keep a reference
        self._bode.show()

    def check_circuit(self):
        try:
            c = self.scene.to_circuit()
            G, _, _, _ = c.build()
        except CircuitError as err:
            QMessageBox.warning(self, "Circuit problem", str(err))
            return
        QMessageBox.information(
            self, "Circuit OK",
            f"{len(c.elements)} elements, {len(c.nodes)} nodes (including ground), "
            f"{G.shape[0]} MNA unknowns.")


def main():
    app = QApplication(sys.argv)
    win = MainWindow()
    win.resize(1100, 700)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()