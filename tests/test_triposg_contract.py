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

    with monkeypatch.context() as patch:        # gone again before the test ends: whoever seeds torch between tests needs the real one
        patch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(empty_cache=card.clear)))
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


def test_the_picture_keeps_a_tenth_of_its_size_free_around_the_subject(tmp_path) -> None:
    np = pytest.importorskip("numpy")
    drawing = Image.new("RGBA", (300, 200), (10, 200, 10, 0))
    drawing.paste((255, 0, 0, 255), (40, 30, 90, 130))
    drawing.putpixel((40, 30), (255, 0, 0, 51))
    drawing.save(tmp_path / "drawing.png")
    made = np.asarray(_load_adapter_namespace()["_picture"](tmp_path / "drawing.png"))
    # 50 by 100 pixels get ten above and below, and the sides are filled up to a square.
    assert made.shape == (120, 120, 3) and made[0].min() == 255 and made[:, 34].min() == 255
    assert made[60, 60].tolist() == [255, 0, 0] and made[10, 35].tolist() in ([255, 204, 204], [255, 203, 203])


@pytest.fixture
def network(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(ADAPTER.parent))
    import triposg_network

    return triposg_network


def test_the_networks_have_a_place_for_every_weight_of_triposg(network) -> None:
    """The names, shapes and total size of the published weights. A layer that is missing or cut differently shows up here."""
    import torch

    with torch.device("meta"):
        flow, surface = network.Flow(64, 2048, 21, 16, 1024).state_dict(), network.Surface(64, 1024, 8, 16, 8).state_dict()
    assert sum(w.numel() for w in flow.values()) == 1_439_556_160 and sum(w.numel() for w in surface.values()) == 214_208_513
    assert [name for name in flow if name.endswith("skip_linear.weight")] == [f"blocks.{i}.skip_linear.weight" for i in range(11, 21)]
    shapes = {name: tuple(weight.shape) for name, weight in {**flow, **surface}.items()}
    assert shapes["blocks.20.attn2.to_k.weight"] == (2048, 1024) and shapes["blocks.0.attn1.norm_q.weight"] == (128,)
    assert shapes["time_proj.linear_1.weight"] == (8192, 2048) and shapes["decoder.proj_query.weight"] == (1024, 51)
    assert shapes["decoder.blocks.16.attn2.norm_cross.weight"] == (1024,) and "decoder.blocks.16.attn1.to_q.weight" not in shapes


def test_a_small_network_loads_and_answers_for_every_point(network, tmp_path) -> None:
    import json

    import torch
    from safetensors.torch import save_file

    torch.manual_seed(1)
    settings = {"latent_channels": 4, "width_decoder": 16, "num_attention_heads": 2, "num_layers_decoder": 2, "embed_frequency": 3}
    made = network.Surface(**settings)
    (tmp_path / "config.json").write_text(json.dumps({**settings, "width_encoder": 8}), encoding="utf-8")
    save_file({**made.state_dict(), "encoder.not_needed": torch.zeros(3)}, tmp_path / "diffusion_pytorch_model.safetensors")
    kept = network.load(network.Surface, tmp_path, torch.float32)
    points, shape = torch.rand(1, 7, 3), kept.shape(torch.randn(1, 5, 4))
    field = kept(points, shape)
    # A point's value depends on the shape and on nothing else that was asked with it.
    assert field.shape == (1, 7, 1) and torch.allclose(field[:, 2:3], kept(points[:, 2:3], shape), atol=1e-6)
    flow = network.Flow(4, 16, 3, 2, 6)
    assert flow(torch.randn(2, 5, 4), torch.tensor([900.0, 900.0]), torch.randn(2, 9, 6)).shape == (2, 5, 4)
