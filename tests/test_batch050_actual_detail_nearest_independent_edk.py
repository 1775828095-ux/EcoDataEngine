from dataclasses import replace
import numpy as np, pandas as pd, pytest
from ecodata.core.schemas import EcoDataBundle
from ecodata.algorithms.spatiotemporal_detail import Reconstruction
from test_batch021_history_output_directions import graph,run,netcdf
from test_batch047_true_coarse_area_and_repair import coarse_native
from test_batch047_root_physical_pairs import log
DETAIL="fusion.spatiotemporal_detail";EDK="fusion.kriging_edk"

def _detail(start,n,*,instantaneous=True):
    d,o,c=coarse_native(start,n);v=c.variable
    d=d.drop_vars("time_bounds");o=o.drop_vars("time_bounds")
    for native in d,o:
        native.time.attrs.pop("bounds",None)
        native[v].attrs.update(temporal_semantics="instantaneous",
                physical_definition="Aerosol optical-depth cell mean at the original UTC instant")
    t=np.arange(n)[:,None,None]; y,x=np.indices((4,4));ry,rx=np.indices((2,2))
    d[v].values[:]=.23+.0028*t+.045*y+.053*x+.037*np.sin(.22*t+.1*x)
    o[v].values[:]=.33+.0031*t+.072*ry+.092*rx+.031*np.cos(.17*t-.1*rx)
    fine=d.copy(deep=True).assign_attrs(source_id="independent-native-fine-anchor-B48",source_role="measured")
    d[v].values[:]+=.074*np.sin((.22*t+.33)*(x+2*y))+.015*(x-y)
    fine[v].values[:]=.47+.072*x+.095*y+.044*np.sin(.34*t+.27*x*y)
    peer=d.copy(deep=True).assign_attrs(source_id=o.attrs['source_id'],source_role='model_estimate')
    peer[v].values[:]=np.repeat(np.repeat(o[v].values,2,axis=1),2,axis=2)
    recipe=Reconstruction(fine,o,dict(variable=v,target_lat=list(d.lat.values),
          target_lon=list(d.lon.values),target_times=list(map(str,d.time.values))))
    return d,o,replace(c,sources=(EcoDataBundle(d),EcoDataBundle(peer)),parameters=dict(reconstruction=recipe)),fine

def change(c,d):
    return replace(c,sources=(EcoDataBundle(d),*c.sources[1:]))

def test_083_detail_real_timestamp_nearest_and_independent_EDK_new_predictions():
    d,anchor,c,_=_detail("2025-01-01",12,instantaneous=True)
    v=c.variable
    epoch=pd.Timestamp(d.time.values[5])+pd.Timedelta(hours=6)
    yy,xx=np.meshgrid(np.linspace(float(d.lat[0])+.025,float(d.lat[-1])-.037,5),
                     np.linspace(float(d.lon[0])+.031,float(d.lon[-1])-.041,5),indexing="ij")
    val=.44+.055*yy+.15*xx+.12*np.sin((xx-110.)*1.29+(yy-31.)*.97)-(31*.055+110*.15)
    tab=pd.DataFrame(dict(latitude=yy.ravel(),longitude=xx.ravel(),value=val.ravel(),time=epoch,
       station_id=[f"separate-same-surface-AOD-station-{k}" for k in range(yy.size)],unit="1",
       variable=d[v].attrs["physical_variable"],temporal_semantics="instantaneous",source_role="measured",split="train",qc_flag="VALID"))
    tab.attrs.update(source_id="separate-current-surface-AOD-instruments-B50",source_role="measured",
                     temporal_semantics="instantaneous",time_basis="UTC",crs="EPSG:4326")
    c=replace(c,observations=tab,parameters=dict(c.parameters,observation_crs="EPSG:4326",raster_target_times=[str(epoch)]))
    a=("A",DETAIL,["source:0","source:1"],dict(fine_index=0,detail_strength=.8))
    s=("T","temporal.raster_nearest",["A"],{})
    b=("B",EDK,["T"],{})
    g=graph(a,s,b)
    original=run(c,graph(a)).data.dataset
    out=run(c,g).data.dataset
    assert out.time.ndim==0 and out.time.values==epoch.to_datetime64()
    d2=d.copy(deep=True);d2[v].values[5,2,2]+=.26
    moved=run(change(c,d2),g).data.dataset
    edk_obs=tab.copy(deep=True);edk_obs["value"]+=.049+np.linspace(-.003,.003,len(edk_obs))
    bonly=run(replace(c,observations=edk_obs),g).data.dataset
    delta=float(abs(moved[v]-out[v]).max());delta2=float(abs(bonly[v]-out[v]).max())
    assert delta>.0001 and delta2>.025 and out[v].attrs.get("spatial_semantics")!="cell_mean"
    with pytest.raises(ValueError,match="UTC|actual model"):
        run(replace(c,observations=tab.assign(time=tab.time+pd.Timedelta(minutes=8))),g)
    with pytest.raises(ValueError,match="protected"):
        run(replace(c,observations=tab.assign(split="holdout")),g)
    reused=tab.copy(deep=True);reused.attrs["source_id"]=anchor.attrs["source_id"]
    with pytest.raises(ValueError,match="distinct measured source"):
        run(replace(c,observations=reused),g)
    netcdf(out,v)
    log(case=83,verdict="N",true_native_actual_detail_frames=len(original.time),explicit_B_calculation_new_actual_clock=str(epoch),
        original_A_only_moves_B_AOD=delta,separate_measured_B_only_AOD=delta2,NC=True)

