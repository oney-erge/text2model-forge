import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from text2model_forge.sprites.core import approve_artifact, create_asset, init_workspace
from text2model_forge.sprites.exporter import export_asset
from text2model_forge.sprites.qa import validate_sheets


class QaAndExportTests(unittest.TestCase):
    def test_direction_comparison_uses_visible_pixels_across_the_whole_clip(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            colors = {"north": (180, 20, 20), "south": (20, 180, 20), "east": (20, 20, 180)}
            for direction, color in colors.items():
                # The ready pose is shared. South and east also share the last pose.
                sheet = Image.new("RGBA", (96, 32), (*color, 0))
                draw = ImageDraw.Draw(sheet)
                for index in range(3):
                    fill = color if index == 1 or (index == 2 and direction == "north") else (150, 100, 50)
                    x = 32 * index + 5 + index
                    draw.rectangle((x, 8, x + 10, 25), fill=(*fill, 255))
                sheet.save(root / f"{direction}.png")
            config = {"id": "fixture", "cell_size": [32, 32], "directions": list(colors),
                      "animations": {"idle": {"frames": 3}}, "output_path_pattern": "{direction}.png"}
            path = root / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            report = validate_sheets(path, root, root / "report.json")
            self.assertTrue(report["passed"], report["failures"])
            self.assertTrue(any("south / east" in msg and "[0, 2]" in msg for msg in report["warnings"]))

            # Identical visible footage must still fail the opposite-view check, even with different hidden RGB.
            with Image.open(root / "north.png") as source:
                south = Image.new("RGBA", source.size, (7, 8, 9, 0))
                south.paste(source, mask=source.getchannel("A"))
                south.save(root / "south.png")
            report = validate_sheets(path, root, root / "report.json")
            self.assertFalse(report["passed"])
            self.assertTrue(any("north / south" in msg for msg in report["failures"]))

    def test_side_facing_warning_is_advisory_and_allows_opposite_facings(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = {"id": "fixture", "cell_size": [32, 32], "directions": ["east", "west"],
                      "animations": {"idle": {"frames": 2}}, "output_path_pattern": "{direction}.png"}
            path = root / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            for mirror in (False, True):
                for direction in config["directions"]:
                    sheet = Image.new("RGBA", (64, 32))
                    for index in range(2):
                        cell = Image.new("RGBA", (32, 32))
                        draw = ImageDraw.Draw(cell)
                        x = 6 + index * 2
                        color = (205 if direction == "east" else 190, 120, 70, 255)
                        draw.rectangle((x, 5, x + 6, 26), fill=color)
                        draw.rectangle((x + 6, 7, x + 18, 12), fill=color)
                        if mirror and direction == "west":
                            cell = cell.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                        sheet.paste(cell, (index * 32, 0))
                    sheet.save(root / f"{direction}.png")
                report = validate_sheets(path, root, root / "qa.json")
                self.assertTrue(report["passed"], report["failures"])
                warnings = [msg for msg in report["warnings"] if "facing" in msg]
                self.assertEqual(bool(warnings), not mirror)

    def test_sheet_qa_and_approved_export(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sheets = root / "rendered"
            sheets.mkdir()
            directions = ["north", "south", "east", "west"]
            colors = [(70, 100, 140, 255), (130, 85, 55, 255), (60, 130, 80, 255), (140, 60, 70, 255)]
            for direction_index, direction in enumerate(directions):
                image = Image.new("RGBA", (128, 64), (0, 0, 0, 0))
                draw = ImageDraw.Draw(image)
                for frame in range(2):
                    x = frame * 64 + 19 + frame
                    draw.rectangle((x, 18, x + 23, 59), fill=colors[direction_index])
                    draw.point((x + direction_index, 22 + frame), fill=(255, 230, 170, 255))
                image.save(sheets / f"fixture_idle_{direction}.png")
            config = {
                "id": "fixture",
                "cell_size": [64, 64],
                "directions": directions,
                "animations": {"idle": {"actions": ["idle"], "frames": 2, "loop": True}},
                "output_path_pattern": str(sheets / "fixture_{animation}_{direction}.png"),
            }
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            report_path = root / "qa.json"
            contact_path = root / "contact.png"
            report = validate_sheets(config_path, root, report_path, contact_path)
            self.assertTrue(report["passed"], report["failures"])
            self.assertTrue(contact_path.is_file())

            workspace = root / "workspace"
            init_workspace(workspace, "test_export", "Test Export")
            create_asset(workspace, "fixture", "Fixture", "character", "test role")
            asset_sheets = workspace / "assets" / "fixture" / "sheets"
            for source in sheets.glob("*.png"):
                (asset_sheets / source.name).write_bytes(source.read_bytes())
            license_record = workspace / "assets" / "fixture" / "reports" / "license.json"
            license_record.write_text('{"passed":true}', encoding="utf-8")
            approve_artifact(workspace, "fixture", "sheets", report_path, "tester")
            approve_artifact(workspace, "fixture", "license", license_record, "tester")
            exported = export_asset(workspace, "fixture", root / "engine-assets", adapter="fixture")
            self.assertEqual(4, len(exported["files"]))
            self.assertTrue((root / "engine-assets" / "text2model-sprites-export.json").is_file())


if __name__ == "__main__":
    unittest.main()
