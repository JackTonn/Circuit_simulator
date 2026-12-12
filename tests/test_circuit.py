import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
from circuit import (Circuit, Resistor, Capacitor, Inductor,
                          VoltageSource, CircuitError)

R, L, Cv = 100.0, 10e-3, 1e-6


def rlc():
    c = Circuit()
    c.add(VoltageSource("V1", 1, 0, 1.0))
    c.add(Resistor("R1", 1, 2, R))
    c.add(Inductor("L1", 2, 3, L))
    c.add(Capacitor("C1", 3, 0, Cv))
    return c


def D(s):
    return s**2 * L * Cv + s * R * Cv + 1


def test_rlc_matches_closed_form():
    s = 1j * 2 * np.pi * 1000
    sol = rlc().solve(s)
    assert np.isclose(sol.v(1), 1)
    assert np.isclose(sol.v(2), (1 + s**2 * L * Cv) / D(s))
    assert np.isclose(sol.v(3), 1 / D(s))
    I = s * Cv / D(s)
    for name in ("R1", "L1", "C1"):
        assert np.isclose(sol.i(name), I)
    # through-the-source current n1->n2 is negative when the source delivers power
    assert np.isclose(sol.i("V1"), -I)


def test_dc_works():                      # s = 0: inductor is a short, cap open
    sol = rlc().solve(0)
    assert np.isclose(sol.v(3), 1.0)
    assert np.isclose(sol.i("R1"), 0.0)


def test_poles_match_D():
    expected = np.sort_complex(np.roots([L * Cv, R * Cv, 1]))
    got = np.sort_complex(rlc().poles())
    assert np.allclose(got, expected)


def test_floating_voltage_source():       # source between nodes 1 and 2, not at ground
    c = Circuit()
    c.add(Resistor("Ra", 1, 0, 50.0))
    c.add(VoltageSource("V1", 2, 1, 5.0))
    c.add(Resistor("Rb", 2, 0, 150.0))
    sol = c.solve(0)
    assert np.isclose(sol.v(2) - sol.v(1), 5.0)
    assert np.isclose(sol.v(1), -5 * 50 / 200)      # series loop: i = 5/200 A


def test_superposition_two_sources():
    c = Circuit()
    c.add(VoltageSource("V1", 1, 0, 3.0))
    c.add(VoltageSource("V2", 3, 0, 6.0))
    c.add(Resistor("R1", 1, 2, 100.0))
    c.add(Resistor("R2", 2, 3, 100.0))
    assert np.isclose(c.solve(0).v(2), 4.5)
    only1 = c.solve(0, {"V1": 3.0, "V2": 0.0}).v(2)
    only2 = c.solve(0, {"V1": 0.0, "V2": 6.0}).v(2)
    assert np.isclose(only1 + only2, 4.5)


def test_frequency_response_shape():
    w = np.array([10.0, 1e4, 1e6])
    H = rlc().frequency_response(3, "V1", w)
    assert np.allclose(H, 1 / D(1j * w))


def test_errors():
    c = Circuit()
    c.add(VoltageSource("V1", 1, 2, 1.0))
    c.add(Resistor("R1", 1, 2, 10.0))
    with pytest.raises(CircuitError):               # no ground
        c.solve(0)
    c.add(VoltageSource("V2", 1, 0, 1.0))
    c.add(VoltageSource("V3", 1, 0, 2.0))
    with pytest.raises(CircuitError):               # parallel ideal sources
        c.solve(0)