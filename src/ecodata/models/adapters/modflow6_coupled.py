"""Build self-contained FloPy DIS/DISV flow, solute and heat simulations."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import flopy.mf6 as mf

from .modflow6_domain import require

SECONDS_PER_DAY = 86400.


def _base(sim, domain, key):
    kind = "gwt" if key in domain.species else key
    cls = getattr(mf, "Modflow"+kind.capitalize())
    model = cls(sim, modelname=key, save_flows=True)
    ims = mf.ModflowIms(sim, filename=key+".ims", complexity="COMPLEX", linear_acceleration="BICGSTAB",
                        outer_maximum=200, inner_maximum=200, outer_dvclose=1.e-10,
                        inner_dvclose=1.e-11, rcloserecord=1.e-8)
    sim.register_ims_package(ims, [key])
    a = domain.arrays
    if domain.disu:
        dis = getattr(mf, "Modflow"+kind.capitalize()+"disu")
        dis(model,length_units="METERS",top=a["top"],bot=a["bottom"],**domain.geometry)
    else:
        dis = getattr(mf, "Modflow"+kind.capitalize()+("disv" if domain.disv else "dis"))
        dis(model, length_units="METERS", nlay=domain.layers, top=a["top"], botm=a["bottom"],
            **domain.geometry)
    what, suffix = {"gwf":("head","hds"),"gwt":("concentration","ucn"),
                    "gwe":("temperature","bin")}[kind]
    tag = domain.species.get(key,{}).get("suffix","")
    getattr(mf, "Modflow"+kind.capitalize()+"ic")(model, strt=a["initial_"+what+tag])
    getattr(mf, "Modflow"+kind.capitalize()+"oc")(
        model,budget_filerecord=key+".cbc",budgetcsv_filerecord=key+"_budget.csv",
        saverecord=[(what.upper(),"ALL"),("BUDGET","ALL")],
        **{what+"_filerecord":key+"."+suffix})
    return model


def _lake(model, d):
    a = d.arrays
    initial = a["lake_initial_stage"] if d.active_lake else a["lake_stage"][0]
    packages, connections = [], []
    for i, stage in enumerate(initial):
        positions = np.argwhere(a["lake_id"]==i)
        packages.append((i,stage,len(positions)))
        for j, loc in enumerate(positions):
            # Horizontal-connection dimensions are unused for a vertical connection.
            cell = tuple(loc) if d.disu else (0,*loc)
            connections.append((i,j,cell,"VERTICAL",a["lake_leakance"][tuple(loc)],0.,0.,0.,0.))
    if d.active_lake:
        periods = {p:[(i,term.upper(),a["lake_"+term][p,i]) for i in range(len(initial))
                      for term in ("rainfall","evaporation","runoff","inflow","withdrawal")]
                   for p in range(d.periods)}
    else:
        periods = {p:[item for i,stage in enumerate(row)
                      for item in ((i,"STATUS","CONSTANT"),(i,"STAGE",stage))]
                   for p,row in enumerate(a["lake_stage"])}
    mf.ModflowGwflak(model, pname="LAK", nlakes=len(packages), noutlets=0, ntables=0,
                     packagedata=packages, connectiondata=connections, perioddata=periods,
                     budget_filerecord="lake.cbc",stage_filerecord="lake.bin",save_flows=True,
                     budgetcsv_filerecord="lake_budget.csv")


def _flow(sim,d):
    model = _base(sim,d,"gwf")
    a = d.arrays
    mf.ModflowGwfnpf(model,icelltype=a["convertible"],k=a["hydraulic_conductivity"],
                     k33=a["vertical_conductivity"],save_specific_discharge=True,
                     save_saturation=True,xt3doptions=True if d.disv or d.disu else None)
    if a["transient"].any():
        mf.ModflowGwfsto(model, iconvert=a["convertible"],ss=a["specific_storage"],
                         sy=a.get("specific_yield"),save_flows=True,
                         steady_state={i:True for i,v in enumerate(a["transient"]) if not v},
                         transient={i:True for i,v in enumerate(a["transient"]) if v})
    for key,columns in d.boundaries.items():
        data = {}
        for p in range(d.periods):
            values = [a[name][p] for name in columns]
            cells = np.argwhere(np.isfinite(values[0]))
            records = []
            for idx in map(tuple,cells):
                cell = (0,*idx) if key=="rch" and not d.disu else idx
                records.append((cell, *(v[idx] for v in values)))
            data[p] = records or []
        cls = getattr(mf,"ModflowGwf"+key)
        cls(model, pname=key.upper(), stress_period_data=data, save_flows=True,
            auxiliary=[n.upper() for n in d.aux] or None)
    if "lake_id" in a:
        _lake(model,d)


def _transport(sim,d,key):
    model = _base(sim,d,key)
    a = d.arrays
    solute = key in d.species
    tag = d.species.get(key,{}).get("suffix","")
    what = "concentration" if solute else "temperature"
    if solute:
        options = {}
        if d.species[key]["linear_sorption"]:
            options.update(sorption="LINEAR",bulk_density=a["bulk_density"],
                           distcoef=a["distribution_coefficient"+tag])
        if d.species[key]["first_order_decay"]:
            options.update(first_order_decay=True,decay=a["decay_rate"+tag],
                           decay_sorbed=a.get("sorbed_decay_rate"+tag))
        mf.ModflowGwtmst(model,porosity=a["porosity"],**options)
        mf.ModflowGwtadv(model,scheme="UPSTREAM")
        mf.ModflowGwtdsp(model,diffc=a["diffusion"+tag],alh=a["longitudinal_dispersivity"+tag],
                         ath1=a["transverse_dispersivity"+tag])
        exchange, mixing = mf.ModflowGwfgwt, mf.ModflowGwtssm
    else:
        mf.ModflowGweest(model,porosity=a["porosity"],density_solid=a["solid_density"],
                         heat_capacity_solid=a["solid_heat_capacity"])
        mf.ModflowGweadv(model,scheme="UPSTREAM")
        mf.ModflowGwecnd(model,ktw=a["water_thermal_conductivity"]*SECONDS_PER_DAY,
                        kts=a["solid_thermal_conductivity"]*SECONDS_PER_DAY)
        exchange, mixing = mf.ModflowGwfgwe, mf.ModflowGwessm
    mixing(model, sources=[(name.upper(),"AUX",what.upper()+tag) for name in d.boundaries])
    exchange(sim,exgmnamea="gwf",exgmnameb=key,filename="gwf_"+key+".exg")
    if "lake_id" in a:
        initial = a["lake_initial_"+what+tag] if d.active_lake else a["lake_"+what+tag][0]
        records = [(i,value) if solute else
                   (i,value,a["lakebed_thermal_conductivity"][i]*SECONDS_PER_DAY,a["lakebed_thickness"][i])
                   for i,value in enumerate(initial)]
        if d.active_lake:
            periods = {p:[(i,"EXT-INFLOW" if term=="inflow" else term.upper(),a["lake_"+term+"_"+what+tag][p,i])
                          for i in range(len(initial)) for term in ("rainfall","runoff","inflow")]
                       for p in range(d.periods)}
        else:
            periods = {p:[item for i,value in enumerate(row)
                          for item in ((i,"STATUS","CONSTANT"),(i,what.upper(),value))]
                       for p,row in enumerate(a["lake_"+what+tag])}
        cls = mf.ModflowGwtlkt if solute else mf.ModflowGwelke
        cls(model, flow_package_name="LAK", packagedata=records, lakeperioddata=periods,
            budget_filerecord=key+"_lake.cbc", save_flows=True,
            budgetcsv_filerecord=key+"_lake_budget.csv",
            **{what+"_filerecord":key+"_lake.bin"})


def _check_boundaries(gwf,d):
    for package,fields in d.boundaries.items():
        stress = getattr(gwf,package).stress_period_data
        for p in range(d.periods):
            records = stress.get_data(p)
            active = np.argwhere(np.isfinite(d.arrays[fields[0]][p]))
            require(len(active)==(0 if records is None else len(records)),
                    f"{package} 第 {p+1} 期记录数量不一致")
            if not len(active):
                continue
            expected = np.column_stack([np.zeros(len(active),dtype=int),active]) if package=="rch" and not d.disu else active
            require(np.array_equal(np.array(records["cellid"].tolist()).reshape(len(records),-1),expected),
                    f"{package} 第 {p+1} 期边界位置不一致")
            for field,key in zip(fields,records.dtype.names[1:],strict=True):
                values = d.arrays[field][p][tuple(active.T)]
                require(np.allclose(values,records[key],rtol=1.e-7,atol=0),
                        f"{field} 第 {p+1} 期工程回读值不一致")


def build(d):
    with TemporaryDirectory(prefix="ecodata-mf6-") as folder:
        sim = mf.MFSimulation(sim_name="ecodata",sim_ws=folder)
        sim.simulation_data.float_precision = 15
        mf.ModflowTdis(sim,time_units="DAYS",nper=d.periods,perioddata=d.perioddata)
        _flow(sim,d)
        for key in d.models[1:]:
            _transport(sim,d,key)
        sim.write_simulation(silent=True)
        check = mf.MFSimulation.load(sim_ws=folder,verbosity_level=0)
        require(set(check.model_names)==set(d.models) and check.tdis.nper.get_data()==d.periods,
                "模型或应力期回读不一致")
        for key in d.models:
            model = check.get_model(key)
            require(model.modelgrid.shape==d.arrays["bottom"].shape, f"{key} 网格回读失败")
        gwf = check.get_model("gwf")
        _check_boundaries(gwf,d)
        for i,period in enumerate(check.tdis.perioddata.array):
            require(np.allclose(list(period),d.perioddata[i],rtol=1.e-9,atol=0),
                    f"第 {i+1} 期时间设置不一致")
        initial = {key:"initial_concentration"+spec["suffix"] for key,spec in d.species.items()}
        initial["gwe"]="initial_temperature"
        for key,field in initial.items():
            if key in d.models:
                require(np.allclose(check.get_model(key).ic.strt.array,d.arrays[field],rtol=1.e-7,atol=0),
                        field+" 工程回读值不一致")
        for key,spec in d.species.items():
            mst = check.get_model(key).mst
            tag = spec["suffix"]
            for attr,field in (("distcoef","distribution_coefficient"+tag),("decay","decay_rate"+tag),
                               ("decay_sorbed","sorbed_decay_rate"+tag)):
                if field in d.arrays:
                    require(np.allclose(getattr(mst,attr).array,d.arrays[field],rtol=1e-7,atol=0),
                            field+" 工程回读值不一致")
        for name,value in (("hydraulic_conductivity",gwf.npf.k.array),
                           ("vertical_conductivity",gwf.npf.k33.array),("initial_head",gwf.ic.strt.array),
                           ("bottom",gwf.modelgrid.botm)):
            require(np.allclose(value,d.arrays[name],rtol=1e-7,atol=0),name+" 工程回读值不一致")
        return {p.name:p.read_bytes() for p in Path(folder).iterdir() if p.is_file()}
