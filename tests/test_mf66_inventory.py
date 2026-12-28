import json

import pytest

from tools.downstream import mf66_inventory as m


def fixture():
    site = {"id": "USGS-999", "geometry": {"coordinates": [-85, 34]},
            "properties": dict(altitude=740, altitude_accuracy=20, vertical_datum="NGVD29")}
    well = dict(link={"url": "https://example.com/?search_site_no=999&ok"},
                elevation=dict(value=740, scheme="NGVD29", unit="ft"),
                construction=[dict(type="screen",position=dict(unit="ft",coordinates=dict(start=11,end=72)))]*2)
    conversion = dict(srcVertDatum="NGVD29",destVertDatum="NAVD88",heightUnits="m",
                      srcOrthoht=225.552, destOrthoht=225.539, srcLon=-85, srcLat=34)
    return site, "window.wellLog = "+json.dumps(well)+";", conversion


def test_transform_before_interval_check():
    site, html, t = fixture()
    result = m.screen(html, site, t)
    assert result["high_m"] == pytest.approx(222.1862)
    assert result["low_m"] == pytest.approx(203.5934)
    with pytest.raises(ValueError):
        m.screen(html,site)
    with pytest.raises(ValueError):
        m.screen(html,site,{**t,"srcLat":34.1})


def test_daily_qc_coverage():
    site, _, _ = fixture()
    p = dict(monitoring_location_id=site["id"], statistic_id="00003", parameter_code="72019",
             time="1985-01-01", unit_of_measure="ft", approval_status="Approved", value="4.5")
    def row(**kw):
        return {"geometry":site["geometry"], "properties":{**p, **kw}}
    assert m.coverage([row(),row(time="1985-01-02"),row(time="1985-02-01",qualifier=["e"])],
                      site) == (2,1)
    with pytest.raises(ValueError):
        m.coverage([row(),row()],site)
    with pytest.raises(ValueError):
        m.coverage([row(unit_of_measure="m")],site)


def test_truncated_data_rejected():
    with pytest.raises(ValueError):
        m.features(dict(features=[],numberReturned=0,links=[{"rel":"next"}]))


def test_missing_test_values_are_not_hydraulic_conductivities():
    from tools.downstream.mf66_conductivity import positive
    assert positive("1.0")
    for v in ("-9999", "0", "nan", "inf"):
        assert not positive(v)
