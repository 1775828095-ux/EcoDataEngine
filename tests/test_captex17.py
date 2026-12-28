"""Never substitute total cloud cover for CALMET's opaque tenths."""
import pytest
from tools.downstream import captex6_native as six, captex7_native as seven
from tools.downstream import captex8_native as eight, captex8_expand as canada


def sample(code="08075"):
    # ISD with 8 oktas total but only 7 opaque, and an independent station pressure.
    header = ("000072421093814198309261800C+39050-084667SY-SA+0265CVG  V0203105N00215021344EN"
              "0192005N1+01895+01225102685")
    extra = "ADDGF1" + code + "999001022501071991MA1102711099495MW1021"
    return f"{len(extra):04d}" + header[4:] + extra


@pytest.mark.parametrize("parse", [six.surface_value, lambda row: seven.surface_value(row, []),
                                   eight.surface_row, canada.surface_row])
@pytest.mark.parametrize("code, expected", [("08075", 9), ("08995", 9999), ("04045", 5)])
def test_opaque_is_the_second_gf1_pair(parse, code, expected):
    assert int(parse(sample(code)).split()[3]) == expected


def test_reader_retains_both_quantities():
    pytest.importorskip("ish_parser")
    import numpy as np
    from ecodata.io.raw_readers import NOAAISDReader
    ds = NOAAISDReader().read_bytes(sample().encode()).dataset
    assert ds.cloud_coverage.item() == 8
    assert ds.opaque_cover.item() == 9 and ds.opaque_cover.attrs["units"] == "tenths"
    ds = NOAAISDReader().read_bytes(sample("08995").encode()).dataset
    assert np.isnan(ds.opaque_cover.item()) and ds.cloud_coverage.item() == 8


def test_opaque_input_rejects_the_total_if_unavailable_or_contradictory():
    from ecodata.io.isd_sky import opaque_tenths
    assert opaque_tenths(sample("09065")) == 8
    assert opaque_tenths(sample("08001")) == 0
    for row in [sample("07085"), sample("09995"), sample("08072"), sample("08075")[:-35],
                sample().replace("ADDGF1","REMGF1"), sample()+"GF108065999001022501071991"]:
        assert opaque_tenths(row) is None


def test_midnight_window_uses_both_sides_and_respects_actual_release():
    from tools.downstream import captex17 as run
    import numpy as np
    day,nxt,_=run.periods(2)
    matrix=np.arange(48.0)[:,None]
    def calc(offset,hours):
        data={("1",day.start+offset*run.HOUR,hours):0}
        return next(run.concentration_rows(["1"],data,matrix,day,nxt))
    assert calc(18,6)["period"]=="first"
    assert calc(22,6)["period"]=="crossing"
    assert calc(22,6)["model_pg_m3"]==24.5
    assert calc(42,6)["period"]=="second"
    for offset,h in [(0,3),(43,6),(2,2),(4.5,3)]:
        with pytest.raises(ValueError):
            calc(offset,h)
    matrix[0,0] = np.nan
    with pytest.raises(ValueError):
        calc(3,3)


def test_restart_requires_zero_emission_and_the_matching_file():
    from tools.downstream import captex17 as run
    day,nxt,_=run.periods(2)
    text = ("! MRESTART = 0 !\n! IRLG = 24 !\n! IBMO = 9 !\n! IBDY = 25 !\n"
            "! IBHR = 18 !\n* RSTARTB=     *\n! SRCNAM = CAPTEX2 ! ! X = 0,0,18.6 !\n"
            "! IVARY = 1 ! ! PMCH = 1,1,1 !")
    updated = run.restart_control(text,nxt)
    assert "! X = 0,0,0.0 !" in updated and "! PMCH = "+",".join(["0"]*24)+" !" in updated
    log = updated+"\nmrestart=  1\nRESTARTB.DAT    3    CONT.DAT\nvolume source: CAPTEX2 number: 1 qvl1 = 0.0"
    run.check_restart(log,nxt)
    for bad in (log.replace("0.0","0.1"),log.replace("CONT.DAT","OTHER"),
                log.replace("PMCH = 0","PMCH = 1"),log.replace("mrestart=  1","mrestart=  2")):
        with pytest.raises(ValueError):
            run.check_restart(bad,nxt)
    with pytest.raises(ValueError):
        run.restart_control(text.replace("CAPTEX2","CAPTEX4"),nxt)


def test_corrected_first_release_matches_independent_short_check():
    import csv
    path=seven.ROOT/"captex17/short.csv"
    for name in six.CASES:
        with path.open(encoding="utf8") as stream:
            rows=[dict(station=r["station"],start_utc=r["start_utc"],hours=int(r["hours"]),
                       measured_pg_m3=float(r["measured_pg_m3"]),model_pg_m3=float(r[name]))
                  for r in csv.DictReader(stream)]
        rows[0]["model_pg_m3"] += 1
        with pytest.raises(ValueError,match="Changed original"):
            seven.review(name,rows,corrected=True)


def test_archived_windows_reproduce_all_event_metrics():
    import json
    import pandas as pd
    from tools.downstream import captex17 as run, captex17_audit as audit
    path=seven.ROOT/"captex17"
    data=pd.read_csv(path/"windows.csv",parse_dates=["start_utc"])
    assert data.groupby("period").size().to_dict()==dict(first=976, crossing=218, second=803)
    assert not data.duplicated(["station","start_utc","hours"]).any()
    for event,part in data.groupby("release"):
        _,nxt,_=run.periods(event)
        start=part.start_utc
        end=start+pd.to_timedelta(part.hours,unit="h")
        boundary=pd.Timestamp(nxt.start,tz="UTC")
        assert ((part.period=="crossing")==((start<boundary)&(end>boundary))).all()
        assert ((part.period=="second")==(start>=boundary)).all()
    summary, peaks = audit.summary(data,run.RELEASES)
    expected=pd.read_csv(path/"events.csv")
    pd.testing.assert_frame_equal(summary,expected,check_exact=False,atol=1e-9,rtol=1e-12)
    assert peaks.eligible.sum()==208 and peaks.common.sum()==127
    items=json.loads((path/"native.json").read_bytes())
    for item in items:
        assert item["hours"]==48 and len(item["runs"])==3
        for arm in item["runs"]:
            assert arm["restart_kg"]==0
            assert arm["sha256"]["first/CONT.DAT"]==arm["sha256"]["second/CONT.DAT"]
            assert arm["prior_cloud"]["pairs"]==len(data[(data.release==item["release"])&(data.period=="first")])
