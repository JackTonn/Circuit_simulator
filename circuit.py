"""
Generic linear RLC + voltage-source circuit engine (modified nodal analysis).

Key idea: every element "stamps" itself into two real matrices G and C, so that
the circuit is the matrix pencil

        (G + s*C) x = B u          x = [node voltages ; branch currents]

Nothing in the solver knows about specific element types. To support a new
element, subclass Element and write its stamp().

Current convention: positive current flows n1 -> n2 *through* the element.
Voltage source: v(n1) - v(n2) = value. Its current is also n1 -> n2 through
the source, so it is NEGATIVE when the source delivers power to the circuit.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Hashable, List, Optional, Sequence

import numpy as np
import scipy.linalg as sla

GROUND = 0


class CircuitError(Exception):
    """Raised for malformed or unsolvable circuits."""

class Builder:
    """Holds G, C, B while elements stamp themselves into them."""

    def __init__(self, node_index: Dict[Hashable, int], size: int, n_inputs: int):
        self.node_index = node_index          # node id -> row (ground absent)
        self.G = np.zeros((size, size))
        self.C = np.zeros((size, size))
        self.B = np.zeros((size, n_inputs))

    def idx(self, node) -> Optional[int]:
        return self.node_index.get(node)      # None for ground

    def add(self, M: np.ndarray, i: Optional[int], j: Optional[int], v: float):
        if i is not None and j is not None:   # ground rows/cols are dropped
            M[i, j] += v

    def two_terminal(self, M, n1, n2, y):
        """Stamp admittance-like value y between n1 and n2 into matrix M."""
        i, j = self.idx(n1), self.idx(n2)
        self.add(M, i, i, y)
        self.add(M, j, j, y)
        self.add(M, i, j, -y)
        self.add(M, j, i, -y)

    def branch_kcl_and_kvl(self, n1, n2, k):
        """Branch current k leaves n1, enters n2; row k holds v1 - v2 = ..."""
        i, j = self.idx(n1), self.idx(n2)
        self.add(self.G, i, k, 1.0)
        self.add(self.G, j, k, -1.0)
        self.add(self.G, k, i, 1.0)
        self.add(self.G, k, j, -1.0)


class Element(ABC):
    n_branches = 0        # extra current unknowns this element introduces

    def __init__(self, name: str, n1, n2, value: float):
        if value <= 0 and not isinstance(self, VoltageSource):
            raise CircuitError(f"{name}: value must be positive")
        self.name, self.n1, self.n2, self.value = name, n1, n2, value
        self.branch: Optional[int] = None     # assigned by Circuit.build

    @abstractmethod
    def stamp(self, b: Builder) -> None: ...

    @abstractmethod
    def current(self, v1: complex, v2: complex, x: np.ndarray, s: complex) -> complex:
        """Current n1 -> n2 through the element, given the solution."""


class Resistor(Element):
    def stamp(self, b):
        b.two_terminal(b.G, self.n1, self.n2, 1.0 / self.value)

    def current(self, v1, v2, x, s):
        return (v1 - v2) / self.value


class Capacitor(Element):
    def stamp(self, b):
        b.two_terminal(b.C, self.n1, self.n2, self.value)   # admittance = s*C

    def current(self, v1, v2, x, s):
        return s * self.value * (v1 - v2)


class Inductor(Element):
    """Branch-current formulation: v1 - v2 - sL*i = 0 (well-posed at s = 0)."""
    n_branches = 1

    def stamp(self, b):
        b.branch_kcl_and_kvl(self.n1, self.n2, self.branch)
        b.C[self.branch, self.branch] -= self.value

    def current(self, v1, v2, x, s):
        return x[self.branch]


class VoltageSource(Element):
    n_branches = 1

    def __init__(self, name, n1, n2, value=1.0):
        super().__init__(name, n1, n2, value)
        self.input_col: Optional[int] = None

    def stamp(self, b):
        b.branch_kcl_and_kvl(self.n1, self.n2, self.branch)
        b.B[self.branch, self.input_col] = 1.0   # rhs = amplitude of this input

    def current(self, v1, v2, x, s):
        return x[self.branch]

@dataclass
class Solution:
    s: complex
    node_voltages: Dict[Hashable, complex]
    currents: Dict[str, complex]

    def v(self, node) -> complex:
        return self.node_voltages[node]

    def i(self, name: str) -> complex:
        return self.currents[name]


class Circuit:
    def __init__(self):
        self.elements: List[Element] = []

    def add(self, element: Element) -> Element:
        if any(e.name == element.name for e in self.elements):
            raise CircuitError(f"duplicate element name {element.name!r}")
        if element.n1 == element.n2:
            raise CircuitError(f"{element.name}: both terminals on the same node")
        self.elements.append(element)
        return element

    def remove(self, name: str) -> None:
        self.elements = [e for e in self.elements if e.name != name]

    @property
    def nodes(self) -> List[Hashable]:
        seen = []
        for e in self.elements:
            for n in (e.n1, e.n2):
                if n not in seen:
                    seen.append(n)
        return seen

    @property
    def sources(self) -> List[VoltageSource]:
        return [e for e in self.elements if isinstance(e, VoltageSource)]

    def build(self):
        """Assemble (G, C, B, labels). Re-run whenever the circuit changes."""
        nodes = self.nodes
        if GROUND not in nodes:
            raise CircuitError("no ground: some element must connect to node 0")
        unknown_nodes = [n for n in nodes if n != GROUND]
        node_index = {n: k for k, n in enumerate(unknown_nodes)}

        size = len(unknown_nodes)
        srcs = self.sources
        for col, src in enumerate(srcs):
            src.input_col = col
        for e in self.elements:
            if e.n_branches:
                e.branch = size
                size += e.n_branches

        b = Builder(node_index, size, max(len(srcs), 1))
        for e in self.elements:
            e.stamp(b)
        labels = [f"v({n})" for n in unknown_nodes] + \
                 [f"i({e.name})" for e in self.elements if e.n_branches]
        self._node_index = node_index
        return b.G, b.C, b.B, labels

    def solve(self, s: complex, inputs: Optional[Dict[str, complex]] = None) -> Solution:
        """Solve at complex frequency s. inputs maps source name -> amplitude
        (default: each source's own .value)."""
        G, C, B, _ = self.build()
        u = np.array([(inputs or {}).get(src.name, src.value) for src in self.sources]
                     or [0.0], dtype=complex)
        M = G + s * C
        try:
            if np.linalg.cond(M) > 1e13:
                raise np.linalg.LinAlgError
            x = np.linalg.solve(M, B @ u)
        except np.linalg.LinAlgError:
            raise CircuitError(
                "singular system: check for floating subcircuits, loops of "
                "voltage sources, or s sitting exactly on a pole") from None

        volts = {GROUND: 0j}
        volts.update({n: x[k] for n, k in self._node_index.items()})
        currents = {e.name: e.current(volts[e.n1], volts[e.n2], x, s)
                    for e in self.elements}
        return Solution(s, volts, currents)

    def frequency_response(self, out_node, source: str, omegas: Sequence[float]):
        """H(jw) = V(out_node) / source amplitude, other sources set to 0."""
        zeros = {src.name: 0.0 for src in self.sources}
        zeros[source] = 1.0
        return np.array([self.solve(1j * w, zeros).v(out_node) for w in omegas])

    def poles(self) -> np.ndarray:
        """Roots of det(G + sC) = 0: generalized eigenvalues of (G, -C)."""
        G, C, _, _ = self.build()
        lam = sla.eig(G, -C, right=False)
        return lam[np.isfinite(lam)]