"""Real surfaces, things, skies and land from libraries that give all of their work away.

A program names what it wants with `scan PART surface|object|sky|land "LIBRARY:NAME"`, and `find` lists the names. This is
the only place of the language that talks to somebody outside. It asks a few sites, over HTTPS, and takes files only from
their own hosts. The size of a download is known before it starts, and its checksum is compared where the library
publishes one. A download is kept for all programs of this machine, so each is made once.

Every surface arrives in one form, whatever its library calls the files: `color`, `normal` (green points up, as in glTF
and OpenGL), `orm` (shadow in the pores, roughness and metal in red, green and blue) and `height`.
"""

from __future__ import annotations

import io
import json
import re
import shutil
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from urllib.parse import quote, unquote, urlsplit

import httpx
import numpy as np
from PIL import Image

from ..hashing import sha256_file, sha256_json
from ..model_installer import DownloadError, FileProgress, download_verified, tools_root
from .gltf_parts import Carrier, store
from .program import Piece, Scan
from .texture_regions import _array
from .timing import _pack_glb, _unpack_glb

MAPS = ("color", "normal", "orm", "height")
FORM = 2  # raise it when the files a scan becomes would come out differently, so kept ones are made again


@dataclass(frozen=True)
class File:
    name: str
    url: str
    size: int
    md5: str | None = None
    sha256: str | None = None


@dataclass(frozen=True)
class Asset:
    """What a library says about one thing, and the files that are needed for it."""

    source: str
    title: str
    page: str
    authors: list[str]
    metres: float | None  # width of a surface
    version: str
    files: dict[str, File] = field(default_factory=dict)
    centre: tuple[float, float] | None = None  # of a land, in the metres of its survey, to the east and to the north


def _get(client: httpx.Client, url: str) -> dict:
    try:
        answer = client.get(url)
        if answer.status_code == 404:
            raise ValueError("it has nothing of that name")
        answer.raise_for_status()
        return answer.json()
    except (httpx.HTTPError, ValueError) as reason:
        raise ValueError(f"{url}: {reason}") from reason


def _paint_of(mask: str, among) -> str | None:
    """The picture that a mask cuts out, by their names: `fern_alpha_2k.png` belongs to `fern_diff_2k.jpg`."""
    stem = PurePosixPath(urlsplit(mask).path).stem
    return next((path for path in among if "_alpha_" in stem and PurePosixPath(path).stem == stem.replace("_alpha_", "_diff_")), None)


class Library:
    """What all of them share. One licence holds for everything a library has, so no build weighs one."""

    licence = "CC0-1.0"

    def page(self, name: str) -> str:
        return f"{self.home}/a/{name}"

    def shelf(self, scan: Scan, name: str, fineness: str) -> tuple[str, str]:
        """The folder its downloads are kept in, and the file there that says what they are."""
        return f"{name}/{scan.use}-{fineness}", "about.json"


class PolyHaven(Library):
    """https://polyhaven.com. Its content is CC0, and its API is free for everyone who says which program asks."""

    title, home = "Poly Haven", "https://polyhaven.com"
    hosts = ("api.polyhaven.com", "dl.polyhaven.org")
    kinds = {"surface": "textures", "object": "models", "sky": "hdris"}

    def find(self, client, use: str, words: str) -> list[dict]:
        found = _get(client, f"https://api.polyhaven.com/assets?t={self.kinds[use]}")
        return [{
            "name": name, "title": about["name"], "words": " ".join([name, about["name"], *about.get("tags", ()), *about.get("categories", ())]),
            "liked": about.get("download_count", 0), "metres": self._metres(about), **({"triangles": about["polycount"]} if use == "object" and about.get("polycount") else {}),
        } for name, about in found.items()]

    @staticmethod
    def _metres(about) -> list[float] | None:
        return [round(side / 1000, 3) for side in about["dimensions"]] if about.get("dimensions") else None

    def asset(self, client, scan: Scan, name: str, resolution: str) -> Asset:
        about = _get(client, f"https://api.polyhaven.com/info/{quote(name)}")
        files = _get(client, f"https://api.polyhaven.com/files/{quote(name)}")
        kind = {"surface": 1, "object": 2, "sky": 0}
        if about.get("type") != kind[scan.use]:
            other = next((use for use, number in kind.items() if number == about.get("type")), "something else")
            raise ValueError(f"{name} is {other}, not {scan.use}")

        def at(entry, *ways) -> tuple[dict, str]:
            for way in ways:
                sizes = entry.get(way) or {}
                best = resolution if resolution in sizes else max((s for s in sizes if int(s[:-1]) <= int(resolution[:-1])), key=lambda s: int(s[:-1]), default=None)
                if best:
                    return sizes[best], best
            raise ValueError(f"{name} has no file of {resolution} for {ways[0]}")

        def file(entry, ending) -> File:
            return File(unquote(PurePosixPath(urlsplit(entry[ending]["url"]).path).name), entry[ending]["url"], entry[ending]["size"], entry[ending].get("md5"))

        wanted: dict[str, File] = {}
        if scan.use == "surface":
            wanted["color"], wanted["normal"] = file(at(files, "Diffuse", "diffuse", "col_01", "coll1")[0], "jpg"), file(at(files, "nor_gl")[0], "jpg")
            # Steps of an eighth of a bit per centimetre would show as terraces, so the relief is a PNG with 16 bits.
            wanted["height"] = file(at(files, "Displacement")[0], "png")
            if "arm" in files:
                wanted["orm"] = file(at(files, "arm")[0], "jpg")
            else:
                wanted["roughness"] = file(at(files, "Rough")[0], "jpg")
                if "AO" in files:
                    wanted["shadow"] = file(at(files, "AO")[0], "jpg")
        elif scan.use == "sky":
            wanted["sky"] = file(at(files, "hdri")[0], "hdr")
        else:
            entry, best = at(files, "gltf")
            model = entry["gltf"]
            wanted["model"] = File("model.gltf", model["url"], model["size"], model.get("md5"))
            for path, part in model["include"].items():
                wanted[path] = File(path, part["url"], part["size"], part.get("md5"))
            # Leaves are cards that a mask cuts out. The library has the masks, but its model does not mention them.
            for entry in files.values():
                mask = entry.get(best, {}).get("png") if isinstance(entry, dict) else None
                paint = mask and _paint_of(mask["url"], wanted)
                if paint:
                    wanted[f"mask of {paint}"] = File(f"{PurePosixPath(paint).parent}/{PurePosixPath(urlsplit(mask['url']).path).name}", mask["url"], mask["size"], mask.get("md5"))
        metres = self._metres(about)
        return Asset(f"polyhaven:{name}", about["name"], self.page(name), sorted(about.get("authors", {})),
                     metres[0] if metres and scan.use == "surface" else None, about.get("files_hash", ""), wanted)


class AmbientCG(Library):
    """https://ambientcg.com. Its content is CC0. One person runs it, so it is asked as little as possible."""

    title, home = "ambientCG", "https://ambientcg.com"
    hosts = ("ambientcg.com", "acg-download.struffelproductions.com")
    kinds = {"surface": "Material"}
    MAPS = {"color": "Color", "normal": "NormalGL", "height": "Displacement", "roughness": "Roughness", "shadow": "AmbientOcclusion", "metal": "Metalness"}

    def find(self, client, use: str, words: str) -> list[dict]:
        if use not in self.kinds:
            return []
        found = _get(client, f"{self.home}/api/v2/full_json?type={self.kinds[use]}&q={quote(words.replace(' ', ','))}&limit=60&include=displayData,tagData,dimensionsData")
        return [{"name": a["assetId"], "title": a["displayName"], "words": " ".join([a["displayName"], *a.get("tags", ())]), "liked": a.get("downloadCount", 0), "metres": self._metres(a)} for a in found["foundAssets"]]

    @staticmethod
    def _metres(about) -> list[float] | None:
        return [about["dimensionX"] / 100, about["dimensionY"] / 100] if about.get("dimensionX") else None  # it counts in centimetres

    def asset(self, client, scan: Scan, name: str, resolution: str) -> Asset:
        if scan.use not in self.kinds:
            raise ValueError(f"only surfaces are taken from {self.title}")
        found = _get(client, f"{self.home}/api/v2/full_json?id={quote(name)}&type=Material&include=downloadData,displayData,dimensionsData")["foundAssets"]
        about = next((a for a in found if a["assetId"] == name), None)
        if about is None:
            raise ValueError(f"{self.title} has no surface {name}")
        packed = {d["attribute"]: d for d in about["downloadFolders"]["default"]["downloadFiletypeCategories"]["zip"]["downloads"]}
        entry = packed.get(f"{resolution.upper()}-JPG")
        if entry is None:
            raise ValueError(f"{name} has no file of {resolution}; it has {', '.join(sorted(packed))}")
        metres = self._metres(about)
        return Asset(f"ambientcg:{name}", about["displayName"], self.page(name), [self.title], metres[0] if metres else None,
                     str(about.get("releaseDate", "")), {"zip": File(entry["fileName"], entry["downloadLink"], int(entry["size"]))})


class SwissTopo(Library):
    """https://www.swisstopo.admin.ch. The mapping office of Switzerland measured the whole country from the air. The bare
    ground is there in squares of a kilometre with a height every half metre, for every use, as long as the source is named."""

    title, home = "swisstopo", "https://www.swisstopo.admin.ch/en/height-model-swissalti3d"
    hosts = ("data.geo.admin.ch", "api3.geo.admin.ch")
    kinds = {"land": "ch.swisstopo.swissalti3d"}
    licence = "swisstopo open data, name the source: ©swisstopo"
    PLACE = re.compile(r"(\d{1,2}(?:\.\d{1,6})?),(\d{1,2}(?:\.\d{1,6})?)")

    def page(self, name: str) -> str:
        return self.home

    def shelf(self, scan: Scan, name: str, fineness: str) -> tuple[str, str]:
        # Lands that overlap share their squares.
        return f"land-{fineness}", f"{name}-{scan.size:g}.json"

    def find(self, client, use: str, words: str) -> list[dict]:
        found = _get(client, f"https://api3.geo.admin.ch/rest/services/api/SearchServer?searchText={quote(words)}&type=locations&limit=20")["results"]
        # It has already matched the words, also where they are written another way. It says how sure it is.
        return [{"name": f"{at['lat']:.4f},{at['lon']:.4f}", "title": re.sub("<[^>]*>", "", at["label"]).strip(), "words": words, "liked": row.get("weight", 0), "metres": None}
                for row in found if (at := row["attrs"]).get("lat")]

    @staticmethod
    def metres(lat: float, lon: float) -> tuple[float, float]:
        """East and north in the grid of the country, by the short formulas its mapping office publishes. They are right to a metre."""
        north, east = (lat * 3600 - 169028.66) / 10000, (lon * 3600 - 26782.5) / 10000
        return (2600072.37 + 211455.93 * east - 10938.51 * east * north - 0.36 * east * north**2 - 44.54 * east**3,
                1200147.07 + 308807.95 * north + 3745.25 * east**2 + 76.63 * north**2 - 194.56 * east**2 * north + 119.79 * north**3)

    def asset(self, client, scan: Scan, name: str, resolution: str) -> Asset:
        at = self.PLACE.fullmatch(name)
        if not at:
            raise ValueError(f"{name} is no place. Write its latitude and longitude as in swisstopo:46.4449,7.7264; program find land lists them")
        lat, lon = float(at[1]), float(at[2])
        east, north = self.metres(lat, lon)
        reach = scan.size / 2 + max(8.0, scan.size / 1000)  # a little more, so that the last points lie between two heights as well
        wanted = {(x, y) for x in range(int((east - reach) // 1000), int((east + reach) // 1000) + 1) for y in range(int((north - reach) // 1000), int((north + reach) // 1000) + 1)}
        # The catalogue is asked in degrees. A degree of latitude has 111 km everywhere and one of longitude 74 to 78 km here.
        up, side = (reach + 1000) / 111000, (reach + 1000) / 74000
        page, newest = f"https://data.geo.admin.ch/api/stac/v1/collections/{self.kinds['land']}/items?limit=100&bbox={lon - side:.4f},{lat - up:.4f},{lon + side:.4f},{lat + up:.4f}", {}
        while page:
            answer = _get(client, page)
            for item in answer["features"]:
                if (tile := re.fullmatch(r"swissalti3d_(\d{4})_(\d{4})-(\d{4})", item["id"])) and (key := (int(tile[2]), int(tile[3]))) in wanted and tile[1] > newest.get(key, ("",))[0]:
                    newest[key] = tile[1], item["assets"]
            page = next((link["href"] for link in answer.get("links", ()) if link["rel"] == "next"), None)
        if missing := len(wanted) - len(newest):
            raise ValueError(f"{self.title} has not measured all of this land: {missing} of {len(wanted)} squares of a kilometre are missing. Move the place, or take less")
        chosen = {}
        for key, (_, files) in sorted(newest.items()):
            ending = f"_{resolution[:-1]}_2056_5728.tif"
            chosen[key] = next((about for file, about in files.items() if file.endswith(ending)), None)
            if chosen[key] is None:
                raise ValueError(f"{self.title} has no height every {resolution[:-1]} metres; library.land.spacing can be 0.5 or 2")

        def size(about) -> int:
            answer = client.head(about["href"])
            answer.raise_for_status()
            return int(answer.headers["Content-Length"])

        try:
            with ThreadPoolExecutor(8) as several:
                sizes = list(several.map(size, chosen.values()))
        except (httpx.HTTPError, KeyError) as reason:
            raise ValueError(f"{self.title} does not say how large its files are: {reason}") from reason
        years = sorted({year for year, _ in newest.values()})
        files = {f"{x}-{y}": File(PurePosixPath(urlsplit(about["href"]).path).name, about["href"], length, sha256=(about.get("file:checksum") or "").lower().removeprefix("1220") or None)
                 for ((x, y), about), length in zip(chosen.items(), sizes)}
        return Asset(f"swisstopo:{name}", f"swissALTI3D at {name}", self.page(name), ["Federal Office of Topography swisstopo"], scan.size, "-".join(dict.fromkeys((years[0], years[-1]))), files, (east, north))


LIBRARIES = {"polyhaven": PolyHaven(), "ambientcg": AmbientCG(), "swisstopo": SwissTopo()}


@contextmanager
def _client(library, settings):
    """A connection that only goes to the hosts of this library, also when one of them sends it on."""
    def own(request: httpx.Request):
        if request.url.scheme != "https" or request.url.host not in library.hosts:
            raise httpx.UnsupportedProtocol(f"{request.url.host} does not belong to {library.title}")

    with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(settings.get("library.timeout_seconds")), headers={"User-Agent": settings.get("library.user_agent")}, event_hooks={"request": [own]}) as client:
        yield client


def _library(source: str):
    name, _, item = source.partition(":")
    if name not in LIBRARIES:
        raise ValueError(f"there is no library {name}; use {' or '.join(LIBRARIES)}")
    return LIBRARIES[name], item


def find(use: str, words: str, settings, limit: int = 12) -> list[dict]:
    """What the libraries have for these words, the best fit first and then what most people took."""
    asked, found = [w for w in words.lower().split() if w], []
    for name, library in LIBRARIES.items():
        if use not in library.kinds:
            continue
        with _client(library, settings) as client:
            for item in library.find(client, use, words):
                text = item.pop("words").lower()
                if hits := sum(word in text for word in asked):
                    found.append({"scan": f"{name}:{item.pop('name')}", "library": library.title, "fits": round(hits / len(asked), 2), **item})
    found.sort(key=lambda item: (-item["fits"], -item["liked"]))
    return [{key: value for key, value in item.items() if value is not None} | {"page": _library(item["scan"])[0].page(item["scan"].partition(":")[2])} for item in found[:limit]]


def _root(settings) -> Path:
    named = settings.get("library.folder")
    return Path(named).expanduser() if named else tools_root().parent / "library"


def _fineness(scan: Scan, settings) -> str:
    """How fine a scan is taken: pixels along a side, or the metres between two heights of a land."""
    return f"{settings.get('library.land.spacing'):g}m" if scan.use == "land" else settings.get("library.sky_resolution" if scan.use == "sky" else "library.resolution")


def _fetch(scan: Scan, settings) -> tuple[Path, dict]:
    """The files of a scan as the library has them, and what is known about them. Taken once, and compared with that ever after."""
    library, name = _library(scan.source)
    resolution = _fineness(scan, settings)
    place, note = library.shelf(scan, name, resolution)
    folder = _root(settings) / scan.source.partition(":")[0] / place
    receipt = folder / note
    if receipt.is_file():
        about = json.loads(receipt.read_text(encoding="utf-8"))
        if all((folder / file["name"]).is_file() and sha256_file(folder / file["name"]) == file["sha256"] for file in about["files"].values()):
            return folder, about
        receipt.unlink()
    with _client(library, settings) as client:
        asset = library.asset(client, scan, name, resolution)
        size, most = sum(file.size for file in asset.files.values()) / 1e6, settings.get("library.largest_mb")
        if size > most:
            raise ValueError(f"{scan.source} is {size:.0f} MB to download, more than library.largest_mb ({most}). Choose another, or raise the limit if you want this one")
        files = {}
        for role, file in asset.files.items():
            target = (folder / file.name).resolve()
            if not target.is_relative_to(folder.resolve()) or urlsplit(file.url).hostname not in library.hosts:
                raise ValueError(f"{scan.source} names a file that is not its own: {file.name}")
            try:
                # Another land may have brought this square. Without a checksum nobody can tell, so such a file is taken again.
                if not (file.sha256 and target.is_file() and sha256_file(target) == file.sha256):
                    download_verified(file.url, target, size=file.size, sha256=file.sha256, md5=file.md5, progress=FileProgress(file.name, file.size), cancel=threading.Event(), client=client)
            except DownloadError as reason:
                raise ValueError(f"{scan.source}: {file.name}: {reason}") from reason
            files[role] = {"name": file.name, "sha256": sha256_file(target), "size": file.size, "checked": "sha256 of the library" if file.sha256 else "md5 of the library" if file.md5 else "size only, the library publishes no checksum"}
    about = {
        "source": asset.source, "title": asset.title, "library": library.title, "page": asset.page, "authors": asset.authors, "licence": library.licence, "metres": asset.metres,
        **({"centre": asset.centre} if asset.centre else {}), "version": asset.version, "resolution": resolution, "taken": datetime.now(timezone.utc).isoformat(timespec="seconds"), "files": files,
    }
    receipt.write_text(json.dumps(about, indent=2) + "\n", encoding="utf-8")
    return folder, about


def _grey(data: bytes | Path | None, size=None, level: int = 0) -> Image.Image:
    if data is None:
        return Image.new("L", size, level)
    with Image.open(io.BytesIO(data) if isinstance(data, bytes) else data) as image:
        return image.convert("L")


def _surface(folder: Path, about: dict, out: Path) -> dict[str, str]:
    """The four maps of a surface. What the library already has in this form is copied and not compressed again."""
    files = {role: folder / file["name"] for role, file in about["files"].items()}
    if "zip" in files:
        with zipfile.ZipFile(files.pop("zip")) as bundle:
            for role, ending in AmbientCG.MAPS.items():
                name = next((n for n in bundle.namelist() if PurePosixPath(n).stem.endswith(f"_{ending}") and PurePosixPath(n).suffix.lower() in (".jpg", ".png")), None)
                if name and bundle.getinfo(name).file_size < 512e6:
                    files[role] = bundle.read(name)
    if missing := {"color", "normal"} - set(files):
        raise ValueError(f"{about['source']} has no {' and no '.join(sorted(missing))} map")
    made = {}
    for role in ("color", "normal", "orm", "height"):
        if role in files:
            data = files[role] if isinstance(files[role], bytes) else files[role].read_bytes()
            made[role] = f"{role}{'.png' if data[:4] == b'\x89PNG' else '.jpg'}"
            (out / made[role]).write_bytes(data)
    if "orm" not in made and "roughness" in files:
        rough = _grey(files["roughness"])
        Image.merge("RGB", (_grey(files.get("shadow"), rough.size, 255), rough, _grey(files.get("metal"), rough.size, 0))).save(out / "orm.jpg", quality=95, subsampling=0)
        made["orm"] = "orm.jpg"
    return made


def _whole(folder: Path, about: dict) -> tuple[dict, bytes]:
    """A glTF with its files beside it as one document and one binary, and every leaf with the mask that cuts it out."""
    doc = json.loads((folder / "model.gltf").read_text(encoding="utf-8"))

    def data(uri):
        path = (folder / unquote(uri)).resolve()
        if not path.is_relative_to(folder.resolve()):
            raise ValueError("the model names a file outside its folder")
        return path.read_bytes()

    blob, starts = bytearray(), []
    for buffer in doc["buffers"]:
        blob.extend(b"\0" * (-len(blob) % 4))
        starts.append(len(blob))
        blob.extend(data(buffer["uri"]))
    for view in doc["bufferViews"]:
        view["byteOffset"] = starts[view.pop("buffer", 0)] + view.get("byteOffset", 0)
        view["buffer"] = 0
    packed, cut = set(), set()
    for i, image in enumerate(doc.get("images", ())):
        if uri := image.pop("uri", None):
            content = data(uri)
            if mask := about["files"].get(f"mask of {unquote(uri)}"):
                whole = io.BytesIO()
                with Image.open(io.BytesIO(content)) as paint, Image.open(folder / mask["name"]) as opened:
                    # Such a mask may come with 16 bits.
                    holes = np.asarray(opened, float) if opened.mode in ("L", "I", "I;16") else np.asarray(opened.convert("L"), float)
                    holes = Image.fromarray((holes / (65535 if holes.max() > 255 else 255) * 255).round().astype(np.uint8)).resize(paint.size)
                    Image.merge("RGBA", (*paint.convert("RGB").split(), holes)).save(whole, "PNG")
                content = whole.getvalue()
                cut.add(i)
            blob.extend(b"\0" * (-len(blob) % 4))
            image.update(bufferView=len(doc["bufferViews"]), mimeType="image/png" if content[:4] == b"\x89PNG" else "image/jpeg")
            doc["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(content)})
            blob.extend(content)
            packed |= {i} if "_arm_" in uri else set()
    # Red of such a map is the shadow in the pores. The library's own file leaves that unsaid.
    for material in doc.get("materials", ()):
        gloss = material.get("pbrMetallicRoughness", {}).get("metallicRoughnessTexture")
        if gloss and "occlusionTexture" not in material and doc["textures"][gloss["index"]].get("source") in packed:
            material["occlusionTexture"] = json.loads(json.dumps(gloss))
        paint = material.get("pbrMetallicRoughness", {}).get("baseColorTexture")
        if paint and doc["textures"][paint["index"]].get("source") in cut:
            # A cut-out keeps its edge. Blended leaves would be drawn in the wrong order.
            material.update(alphaMode="MASK", alphaCutoff=material.get("alphaCutoff", 0.5))
    return doc, bytes(blob)


def _thing(folder: Path, about: dict, scan: Scan, out: Path) -> dict:
    """One object as a GLB of its own that stands on the ground at the origin."""
    from .rig_import import _world_matrices

    doc, blob = _whole(folder, about)
    nodes, (_, world) = doc["nodes"], _world_matrices(doc["nodes"])

    def below(i):
        return [i, *(k for child in nodes[i].get("children", ()) for k in below(child))]

    # The nearest version of each is enough. The forge makes the lighter ones itself.
    tops = [i for i in doc["scenes"][doc.get("scene", 0)]["nodes"] if any("mesh" in nodes[k] for k in below(i)) and not any(nodes[i].get("name", "").endswith(f"_LOD{n}") for n in range(1, 9))]
    if scan.piece is None and len(tops) > 1:
        raise ValueError(f"{about['source']} holds {len(tops)} things. Say which one with piece 1 to piece {len(tops)}: {', '.join(nodes[i].get('name', '-') for i in tops)}")
    if (scan.piece or 1) > len(tops):
        raise ValueError(f"{about['source']} holds {len(tops)} things, so there is no piece {scan.piece}")
    chosen = [k for k in below(tops[(scan.piece or 1) - 1]) if "mesh" in nodes[k]]
    made = {"asset": {"version": "2.0", "extras": {"source": about["source"], "licence": about["licence"]}}, "scene": 0, "scenes": [{"nodes": [0]}],
            "nodes": [{"name": "scan", "mesh": 0}], "meshes": [], "materials": [], "accessors": [], "bufferViews": []}
    binary, loose = bytearray(), []
    carrier = Carrier(doc, blob, made, binary)
    for k in chosen:
        turn, at = world[k][:3, :3], world[k][:3, 3]
        for primitive in doc["meshes"][nodes[k]["mesh"]]["primitives"]:
            if primitive.get("mode", 4) != 4 or primitive.get("targets") or "NORMAL" not in primitive["attributes"]:
                raise ValueError(f"{about['source']} is not made of plain triangles")
            has = primitive["attributes"]
            points, normals = (_array(doc, blob, has[name], 3).astype(float) for name in ("POSITION", "NORMAL"))
            faces = (_array(doc, blob, primitive["indices"], 1).ravel() if "indices" in primitive else np.arange(len(points))).reshape(-1, 3)
            normals = normals @ np.linalg.inv(turn)
            # Colours of points are hints for the wind of one renderer, and glTF would multiply the paint with them.
            loose.append((points @ turn.T + at, normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12), faces[:, ::-1] if np.linalg.det(turn) < 0 else faces,
                          {name: carrier.take("accessors", index) for name, index in has.items() if name.startswith("TEXCOORD_")}, carrier.take("materials", primitive["material"])))
    low, high = np.min([p.min(axis=0) for p, *_ in loose], axis=0), np.max([p.max(axis=0) for p, *_ in loose], axis=0)
    scale, foot = scan.size / (high[1] - low[1]) if scan.size else 1.0, np.array([(low[0] + high[0]) / 2, low[1], (low[2] + high[2]) / 2])
    made["meshes"].append({"name": "scan", "primitives": [{
        "attributes": {"POSITION": store(made, binary, scale * (points - foot), "VEC3", 34962), "NORMAL": store(made, binary, normals, "VEC3", 34962), **spots},
        "indices": store(made, binary, faces.ravel(), "SCALAR", 34963, 5125), "material": material,
    } for points, normals, faces, spots, material in loose]})
    made["buffers"] = [{"byteLength": len(binary)}]
    (out / "mesh.glb").write_bytes(_pack_glb(made, binary))
    return {"files": {"model": "mesh.glb"}, "box": [round(float(v), 4) for v in scale * (high - low)], "triangles": sum(len(faces) for _, _, faces, _, _ in loose)}


def bring(piece: Piece, out: Path, settings, *, dry_run: bool = False) -> dict:
    """Put a scan into the folder of its part, in the form the kits and the pack use. `scan.json` there says what it is."""
    scan, receipt = piece.scan, out / "scan.json"
    library, name = _library(scan.source)
    asked = {**scan.model_dump(mode="json"), "resolution": _fineness(scan, settings), **({"land": settings.get("library.land")} if scan.use == "land" else {})}
    recipe = sha256_json([FORM, asked])
    before = json.loads(receipt.read_text(encoding="utf-8")) if receipt.is_file() else {}
    if before.get("recipe") == recipe and all((out / file).is_file() and sha256_file(out / file) == before["sha256"][file] for file in before["files"].values()):
        return {**before, "reused": True}
    if dry_run:
        return {**asked, "page": library.page(name), "licence": library.licence, "status": "dry_run"}
    if scan.use not in library.kinds:
        raise ValueError(f"{library.title} has no {scan.use} for a program; it has {', '.join(library.kinds)}")
    folder, about = _fetch(scan, settings)
    about["metres"] = scan.size or about["metres"]
    if scan.use == "surface" and not about["metres"]:
        raise ValueError(f"{library.title} does not say how wide {name} is. Add its size in metres to the scan line")
    out.mkdir(parents=True, exist_ok=True)
    if scan.use == "surface":
        made = {"files": _surface(folder, about, out), "normal": "green points up"}
    elif scan.use == "sky":
        shutil.copyfile(folder / about["files"]["sky"]["name"], out / "sky.hdr")
        made = {"files": {"sky": "sky.hdr"}}
    elif scan.use == "land":
        from .land import lay

        made = lay([folder / file["name"] for file in about["files"].values()], about["centre"], scan.size, out, settings, scan.squares, scan.strewn)
    else:
        made = _thing(folder, about, scan, out)
    keep = {key: about[key] for key in ("source", "title", "library", "page", "authors", "licence", "version", "resolution", "taken") + (("metres",) if scan.use in ("surface", "land") else ())}
    report = {**keep, "use": scan.use, "recipe": recipe, **made, "sha256": {file: sha256_file(out / file) for file in made["files"].values()}}
    receipt.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def brought(folder: Path) -> dict:
    """What `bring` wrote down about the scan of a part."""
    receipt = folder / "scan.json"
    if not receipt.is_file():
        raise ValueError(f"the scan of {folder.name} is not here yet. Run program sculpt")
    return json.loads(receipt.read_text(encoding="utf-8"))


def thing(folder: Path) -> tuple[dict, bytes]:
    """The document and the binary of a scanned object."""
    return _unpack_glb((folder / "mesh.glb").read_bytes())
