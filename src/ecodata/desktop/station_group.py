"""Bind a declared primary grid, background grid and observation table to SpatialTask."""
import json
import numpy as np

from .holdout_plan import exposures, field_key
from .service import prepare


def bind(scan,refs,originals,details,model_id,charge):
    from .group_delivery import supported
    if len(refs)!=3 or not supported(model_id):
        raise ValueError('此入口可联合处理声明角色的主背景格点场、第二格点场和独立站点观测表。')
    selection={}
    for fid in refs:
        index,_,field=originals[fid]
        row=scan['rows'][index]
        if row['format']=='CSV' and field['name']=='value':
            role='observations'
            if exposures(scan,index,field):
                raise ValueError('站点观测数值已在前序步骤抽样，无法确认此三方任务的最终留出隔离。')
        elif row['format']=='NetCDF' and not field.get('axis'):
            declared=row.get('metadata',{}).get('source_role')
            role={'primary':'primary','background':'background','model_background':'background'}.get(declared)
        else:
            role=None
        if role is None or role in selection:
            raise ValueError('需要明确区分主背景、另一背景及标准站点观测表，才能确定目标网格和观测角色。')
        selection[role]=(index,field)
    if set(selection)!={'primary','background','observations'} or len({i for i,_ in selection.values()})!=3:
        raise ValueError('三种角色必须来自三份不同的输入。')
    primary=selection['primary'][1]
    from ecodata.models.scientific_schema import declared_quantity
    background=selection['background'][1]
    quantity=declared_quantity(primary['name'],primary)
    other=declared_quantity(background['name'],background)
    if primary['name']!=background['name'] and (not quantity or quantity!=other):
        raise ValueError('异名格点字段需要一致的物理量声明。')
    chosen=[(i,role) for role,(i,_) in selection.items()]
    charge(sum(scan['rows'][i]['bytes'] for i,_ in chosen))
    state,_=prepare(scan,chosen,'fusion',None,'','NetCDF',primary['name'],primary.get('unit'),
                    primary.get('temporal_semantics'),'',physical_quantity=quantity,
                    source_fields={r:f['name'] for r,(_,f) in selection.items() if r!='observations'},
                    verify_station_group=True)
    scan.setdefault('station_reserved_fields',set()).add(field_key(*selection['observations']))
    return dict(action='fusion',route='station_search',state=state,selection=chosen),dict(
        fields=refs,pair_details=[details[fid] for fid in refs],possible_actions=['fusion'],
        station_group=True,variable=state['request']['variable'])


def verify_inputs(parsed,task,variable):
    resources=dict(parsed)
    station=resources['observations']
    if not {'source_role','source_id'}<=set(station):
        raise ValueError('站点表须标明观测角色 source_role 和观测来源 source_id。')
    roles=set(station.source_role.values.tolist())
    ids=set(station.source_id.values.tolist())
    if not roles or not roles<={'observation','observations','station_observations'} or len(ids)!=1:
        raise ValueError('站点表的观测角色或来源不明确。')
    identifier=next(iter(ids))
    fields=task.fields
    grid_ids={d.attrs.get('source_id') for d in fields}
    if not isinstance(identifier,str) or not identifier.strip() or identifier in grid_ids:
        raise ValueError('站点观测需有区别于两份背景的来源标识。')
    def parents(raw):
        if isinstance(raw,str):
            try: raw=json.loads(raw)
            except json.JSONDecodeError: return {raw}
        return {raw} if isinstance(raw,str) else set(() if raw is None else raw)
    if (len(fields)!=2 or any(parents(d.attrs.get('derived_from')) & ({identifier}|grid_ids) for d in fields)
            or ('derived_from' in station and any(parents(value) & grid_ids for value in station['derived_from'].dropna().unique()))):
        raise ValueError('来源声明显示格点场已合并或三种输入之间存在派生关系。')
    if any(d[variable].dims!=('time','lat','lon') for d in fields):
        raise ValueError('此三方入口要求两个背景为带 time、lat、lon 坐标的格点场。')
    if fields[0][variable].equals(fields[1][variable]):
        raise ValueError('两个背景格点场坐标及数值完全相同，无法作为不同输入核验。')
    observations=task.observations
    common=(observations.time.isin(task.times) & observations.value.notna()).to_numpy(copy=True)
    for field in fields:
        common &= (observations.longitude.between(field.lon.min().item(),field.lon.max().item())
                   & observations.latitude.between(field.lat.min().item(),field.lat.max().item())
                   & observations.time.isin(field.time.values)).to_numpy()
    if not np.any(common):
        raise ValueError('两份背景与有值站点之间没有共同的时空覆盖。')
    return dict(observed_rows=len(observations),within_both_extents=int(common.sum()),
                stations_in_both_extents=observations.loc[common,'station_id'].nunique(),
                independence='输入角色、来源标识和已声明的派生关系已核验，上游同化是否使用此站网仍未知。',
                policy='保留完整站表；搜索沿用原版固定评价队列和覆盖门槛。')
