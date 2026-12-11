"""Collect lightweight structural evidence without assigning a file's purpose."""
import csv
from itertools import islice
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from ecodata.models.cmaq_binding import control_prefix
from .scan import FORMATS, kind, safe

PAGE_SIZE = 60
PREFIX_BYTES = 4096
MAX_PROBES = 128
TEXT = {".md", ".rst", ".txt"}
TABLE = {".csv", ".tsv", ".pcp", ".tmp", ".hmd", ".slr", ".wnd"}
TEXT_PROBES = TEXT | TABLE
MAGIC_PROBES = {".nc", ".nc4", ".netcdf", ".cdf", ".hdf", ".hdf5", ".h5", ".tif", ".tiff", ".pdf"}
ORDER = ("engineering", "mixed", "data", "archive", "uncertain")


def describe(path, size, prefix=b""):
    suffix = Path(path).suffix.casefold()
    card = dict(path=path, bytes=size,
                format=FORMATS.get(suffix, suffix.lstrip(".") or None), basis="extension")
    signatures = (("NetCDF", (b"CDF\x01", b"CDF\x02", b"CDF\x05")),
                  ("HDF5", (b"\x89HDF\r\n\x1a\n",)),
                  ("GeoTIFF", (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")),
                  ("pdf", (b"%PDF-",)))
    observed = next((label for label, markers in signatures if prefix.startswith(markers)), None)
    if observed and observed != card["format"] and (observed, card["format"]) != ("HDF5","NetCDF"):
        card.update(basis="signature_extension_conflict", declared_format=card["format"],
                    observed_signature=observed, format=None)
    elif observed:
        card["basis"] = "file_signature"
    elif prefix and control_prefix(prefix):
        card.update(format='C-shell',basis='c_shell_declaration')
    elif prefix and suffix in TEXT_PROBES:
        from .scan import decode

        lines = decode(prefix).splitlines()
        if len(prefix) == PREFIX_BYTES and not prefix.endswith((b"\n", b"\r")):
            lines = lines[:-1]
        head = list(islice((line.strip() for line in lines if line.strip()), 4))
        delimiter = "\t" if suffix == ".tsv" or head and "\t" in head[0] else ","
        widths = [len(next(csv.reader([line], delimiter=delimiter))) for line in head[:3]]
        if len(widths) >= 2 and widths[0] >= 2 and len(set(widths)) == 1:
            card.update(basis="tabular_prefix", columns=widths[0])
            if suffix in {".csv", ".tsv"}:
                header = next(csv.reader([head[0]], delimiter=delimiter))
                following = next(csv.reader([head[1]], delimiter=delimiter))
                # A header claim requires both identifier-like labels and a numeric record below it.
                if (len(header) <= 64 and all(0 < len(label.strip()) <= 80
                        and any(ch.isalpha() for ch in label) for label in header)
                        and any(cell.strip().replace(".", "", 1).lstrip("+-").isdigit() for cell in following)):
                    card["data_profile"] = dict(fields=[label.strip() for label in header],
                                                basis="bounded_header_probe", coverage_continuity="unverified")
        elif any(line.startswith("# ") for line in head):
            card["basis"] = "heading_prefix"
    return card


def check_signature(name, prefix):
    card = describe(name, len(prefix), prefix)
    if card["basis"] == "signature_extension_conflict":
        raise ValueError(f"文件签名为 {card['observed_signature']}，与扩展名声明的 {card['declared_format']} 冲突")


def netcdf_header(path):
    """Read only declared variable and axis metadata from a directly accessible file."""
    from itertools import islice
    try:
        from netCDF4 import Dataset
        with Dataset(path) as header:
            attrs = header.__dict__
            def scalar(value):
                return value if value is None or isinstance(value, (str, int, float)) else str(value)
            fields = []
            for name, field in islice(header.variables.items(), 64):
                attrs_field = field.__dict__
                fields.append(dict(variable=name, dimensions=field.dimensions, shape=field.shape,
                                   unit=scalar(attrs_field.get("units")), standard_name=scalar(attrs_field.get("standard_name")),
                                   calendar=scalar(attrs_field.get("calendar")), statistics=scalar(attrs_field.get("cell_methods"))))
            return dict(basis="netcdf_header", dimensions={key: len(value)
                        for key, value in islice(header.dimensions.items(), 64)}, fields=fields,
                        declared_time_extent=[scalar(attrs.get(key)) for key in ("time_coverage_start", "time_coverage_end")],
                        declared_spatial_extent={axis: scalar(attrs.get(axis)) for axis in
                            ("geospatial_lat_min", "geospatial_lat_max", "geospatial_lon_min", "geospatial_lon_max")},
                        coverage_continuity="unverified")
    except (ImportError, OSError, RuntimeError, ValueError, TypeError):
        return None


def local_cards(root, signature, *, excluded=()):
    """Index every plain file and first-level ZIP member. Prefix bytes stay local."""
    from .file_tools import entries

    cards = []
    probes = 0
    blocked = {path.casefold() for path in excluded}

    def add(locator, name, size, opener=None, local_path=None):
        nonlocal probes
        from .csv_index import SUFFIX
        from .raster_reference import MANIFEST

        if (name.casefold() in blocked or locator.casefold() in blocked
                or Path(name).name == MANIFEST or name.endswith(SUFFIX)):
            return
        prefix = b""
        if opener is not None and probes < MAX_PROBES and Path(name).suffix.casefold() in TEXT_PROBES | MAGIC_PROBES | {'','.tcsh','.csh','.job','.sh'}:
            probes += 1
            try:
                with opener() as stream:
                    prefix = stream.read(PREFIX_BYTES)
            except (BadZipFile, OSError, RuntimeError, NotImplementedError):
                pass
        card = describe(name, size, prefix)
        if (local_path is not None and prefix and card["basis"] == "file_signature"
                and card["format"] == "NetCDF"):
            profile = netcdf_header(local_path)
            if profile is not None:
                card["data_profile"] = profile
        card["path"] = locator
        cards.append(card)

    for path, size, *_ in signature:
        locator = path.relative_to(root).as_posix() if root.is_dir() else ""
        if locator or not kind(path):
            add(locator, locator or path.name, size, lambda: path.open("rb"), local_path=path)
        if kind(path) == "zip":
            try:
                with ZipFile(path) as archive:
                    for info in archive.infolist():
                        if not info.is_dir() and safe(info.filename):
                            member = "!/".join(filter(None, (locator, info.filename)))
                            add(member, member, info.file_size, lambda: archive.open(info))
            except (BadZipFile, OSError):
                continue
        elif not locator and kind(path):
            for item in entries(path, ""):
                if not item["directory"]:
                    add(item["name"], item["name"], item["bytes"])
    return cards


def page(cards, offset=0):
    from itertools import zip_longest

    groups = ([card for card in cards if card["kind"] == category] for category in ORDER)
    ordered = [card for group in zip_longest(*groups) for card in group if card is not None]
    stop = offset + PAGE_SIZE
    return dict(entries=ordered[offset:stop], total=len(cards), next_offset=stop if stop < len(cards) else None)


CLASSIFICATION_LIMIT = PAGE_SIZE * 3


def classification_sample(files, limit=CLASSIFICATION_LIMIT):
    """Bound the first provider pass, retaining every file in the local inventory.

    Balance structural families, considering rare types before repeated shards.
    Never transfer an individual provider judgement to another file.
    """
    if len(files) <= limit:
        return files
    from collections import defaultdict, deque

    families = defaultdict(deque)
    for file in files:
        families[(file["format"], file["structure_hint"], file["columns"])].append(file)
    queue = deque(sorted(families.values(), key=len))
    chosen = []
    while queue and len(chosen) < limit:
        family = queue.popleft()
        chosen.append(family.popleft())
        if family:
            queue.append(family)
    return chosen
