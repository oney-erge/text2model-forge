from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image


ADAPTER = Path(__file__).resolve().parents[1] / "resources" / "adapters" / "triposg_worker.py"


def _load_adapter_namespace() -> dict:
    namespace = {"__name__": "triposg_contract_test"}
    exec(compile(ADAPTER.read_text(encoding="utf-8"), str(ADAPTER), "exec"), namespace)
    return namespace


def test_triposg_requires_meaningful_rgba_mask(tmp_path) -> None:
    valid = tmp_path / "valid.png"
    image = Image.new("RGBA", (20, 20), (255, 255, 255, 0))
    for x in range(5, 15):
        for y in range(5, 15):
            image.putpixel((x, y), (50, 150, 50, 255))
    image.save(valid)

    rgb = tmp_path / "rgb.png"
    Image.new("RGB", (20, 20), (255, 255, 255)).save(rgb)
    opaque = tmp_path / "opaque.png"
    Image.new("RGBA", (20, 20), (255, 255, 255, 255)).save(opaque)

    valid_alpha = _load_adapter_namespace()["_valid_alpha"]
    assert valid_alpha(valid) is True
    assert valid_alpha(rgb) is False
    assert valid_alpha(opaque) is False


def test_a_stage_gives_the_card_back_also_after_an_error(monkeypatch) -> None:
    """The next stage has to find the card empty. A forgotten model costs no error, only ten times the time."""
    card = set()

    class Weight:
        def __init__(self, name):
            self.data = self.kept = Data(name)

    class Data:
        def __init__(self, name):
            self.name = name

        def to(self, device):
            assert device == "cuda"
            card.add(self.name)
            return Data(self.name)

    class Model:
        def __init__(self, name):
            self.weights, self.extra = [Weight(name + ".weight")], [Weight(name + ".buffer")]

        def parameters(self):
            return iter(self.weights)

        def buffers(self):
            return iter(self.extra)

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(empty_cache=card.clear)))
    on_card, model = _load_adapter_namespace()["_on_card"], Model("a")
    with on_card(model):
        assert card == {"a.weight", "a.buffer"} and all(w.data is not w.kept for w in model.weights + model.extra)
    assert not card and all(w.data is w.kept for w in model.weights + model.extra)
    with pytest.raises(RuntimeError, match="out of memory"), on_card(model, Model("b")):
        raise RuntimeError("out of memory")
    assert not card and all(w.data is w.kept for w in model.weights + model.extra)


@pytest.mark.parametrize("steep", [400, 20000])
def test_a_coarse_start_finds_the_same_surface_as_a_full_grid(steep) -> None:
    """A slanted rod thinner than a cell of the first grid shows only here and there on it. It must come back whole,
    also when the field gives no hint a few cells away, as TripoSG's does."""
    torch = pytest.importorskip("torch")
    adapter = _load_adapter_namespace()

    def shape(points):
        x, y, z = points.float().T
        body = ((x * 1.8) ** 2 + (y * 0.8) ** 2 + (z * 2) ** 2).sqrt() - 0.5
        rod = torch.maximum(((x - 0.5) ** 2 + (z - 0.1 * y) ** 2).sqrt() - 0.012, y.abs() - 0.9)
        return (torch.minimum(body, rod) * steep).clamp(-12, 12).half()

    full, everything = adapter["_field"](shape, 7, 7, device="cpu")
    quick, asked = adapter["_field"](shape, 5, 7, device="cpu")
    shaping = adapter["_crossed"](full)
    assert torch.equal(full < 0, quick < 0) and torch.equal(full[shaping], quick[shaping])
    assert everything == [128**3] and sum(asked) < 0.2 * 128**3


def test_leaving_out_empty_space_changes_no_triangle() -> None:
    np = pytest.importorskip("numpy")
    measure = pytest.importorskip("skimage.measure")
    surface = _load_adapter_namespace()["_surface"]
    x, y, z = np.meshgrid(*[np.linspace(-1, 1, 64, dtype=np.float32)] * 3, indexing="ij")
    field = 20 * (np.sqrt((x * 3) ** 2 + y**2 + (z * 4) ** 2) - 0.7).astype(np.float32)
    points, faces, _, _ = measure.marching_cubes(field, 0, method="lewiner")
    made, triangles = surface(field)
    assert np.array_equal(faces, triangles) and np.allclose(made, points / 64 * 2.01 - 1.005, atol=1e-5)
    with pytest.raises(RuntimeError, match="no mesh"):
        surface(np.ones((8, 8, 8), np.float32))
