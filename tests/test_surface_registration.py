import numpy as np
import pytest
from PIL import Image, ImageDraw


def test_registration_finds_matching_view_and_keeps_concept_alpha():
    from text2model_forge.surface_registration import register_reference

    reference = Image.new("RGBA", (100, 100))
    draw = ImageDraw.Draw(reference)
    draw.rectangle((30, 20, 69, 79), fill=(200, 50, 20, 255))
    draw.rectangle((70, 30, 84, 45), fill=(200, 50, 20, 255))
    wrong = Image.new("RGBA", (100, 100))
    ImageDraw.Draw(wrong).ellipse((20, 20, 80, 80), fill="white")
    result = register_reference(reference, [wrong, reference], flatten="none")
    assert result.view_index == 1
    assert result.iou > 0.95
    assert np.asarray(result.image)[:, :, 3].max() == 255


def test_registration_refuses_an_opaque_reference():
    from text2model_forge.surface_registration import register_reference

    with pytest.raises(ValueError, match="alpha"):
        register_reference(Image.new("RGBA", (64, 64), "red"), [Image.new("RGBA", (64, 64))])
