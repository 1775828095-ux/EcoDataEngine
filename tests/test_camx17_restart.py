import struct

import pytest
from ecodata.interface import camx7_windows as camx


def _restart():
    """Single UTC−6 domain, two ozone layers and a second species."""
    def record(data):
        marker = struct.pack(">i", len(data))
        return marker + data + marker

    def name(text):
        return b"".join(bytes([char, 32, 32, 32]) for char in text.ljust(10))

    species = [name(b"O3"), name(b"NO")]
    stamp = struct.pack(">ifif", 19135, 0., 19135, .1)
    header = name(b"INSTANT") + bytes(240) + struct.pack(">ii", 6, len(species)) + stamp
    grid = bytes(28) + struct.pack(">iii", 3, 2, 2) + bytes(20)
    cells = struct.pack(">iiii", 1, 1, 3, 2)
    fields = [struct.pack(">i", 1) + label + bytes(3*2*4) for label in species for _ in range(2)]
    return [record(x) for x in (header, grid, cells, b"".join(species), stamp, *fields)]


@pytest.mark.parametrize("problem", ["valid", "header_only", "missing_layer", "time", "species", "marker"])
def test_camx_precheck_reads_beyond_compatible_instant_header(tmp_path, problem):
    parts = _restart()
    if problem == "header_only":
        parts = parts[:1]
    elif problem == "missing_layer":
        parts = parts[:-1]
    elif problem == "time":
        parts[4] = parts[4][:8] + struct.pack(">f", 1.) + parts[4][12:]
    elif problem == "species":
        parts[6], parts[7] = parts[7], parts[6]
    elif problem == "marker":
        parts[-1] = parts[-1][:-4] + struct.pack(">i", 1)
    (tmp_path / "input.inst").write_bytes(b"".join(parts))
    control = tmp_path / "CAMx.in"
    control.write_text("""&CAMx_Control
Time_Zone = 6,
Start_Date_Hour = 2019,05,15,0000,
End_Date_Hour = 2019,05,15,2400,
Restart = .true.,
Number_of_Grids = 1,
Master_Grid_Restart = 'input.inst',
Diagnostic_Error_Check = .false.,
Point_Emissions = .false.,
Gridded_Emissions = .false.,
/
""", encoding="ascii")
    report = camx.inspect_window(control, roots=[tmp_path])
    if problem == "valid":
        assert "Master_Grid_Restart" not in report["issues"]
    else:
        assert "Master_Grid_Restart" in report["issues"]
    assert not report["native_verified"]
