import numpy as np

from text2model_forge.asset_language.skin_strain import relax_strain


def test_sparse_relaxation_matches_dense_when_stretch_spreads(monkeypatch):
    # The first edge pulls two initially satisfied neighbours out of bounds.
    # A separate component has a residual below the degree threshold.
    posed = np.zeros((64, 3))
    posed[:, 0] = np.arange(64)
    posed[:6, 0] = (0, 2, 3.34, 4.68, 6, 7.35000001)
    posed[1, 2] = .1
    mobility = np.ones(64)
    mobility[:6] = (0, 1, .65, 1, .5, .5)
    starts = np.r_[0, 1, 2, 4, 6:63]
    edges = np.column_stack((starts, starts + 1))
    calls, norm = [], np.linalg.norm

    def measure(vectors, axis):
        calls.append(len(vectors))
        return norm(vectors, axis=axis)

    monkeypatch.setattr(np.linalg, "norm", measure)
    result = relax_strain(posed, edges, np.ones(len(edges)), mobility, .4, iterations=8)
    # Frozen full-graph solution after eight anchored Jacobi steps.
    expected = posed.copy()
    expected[1:4, 0] = (1.601820021699665, 3.12093684725967, 4.520521570774714)
    expected[1:4, 2] = (.06188563419464374, .01065866500807476, .00078863793586272)
    expected[4:6, 0] = (6.000000004953296, 7.350000005046703)
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-13)
    # The unchanged tail should only be scanned on the first pass.
    assert calls[0] == len(edges)
    assert max(calls[1:]) <= 6
