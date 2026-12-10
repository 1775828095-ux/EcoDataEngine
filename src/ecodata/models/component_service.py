"""Portable model task contracts over the existing native component writers.

The catalog selects scientific operations, never a case, machine or algorithm
winner. All source paths resolve inside the uploaded resource set.
"""
from contextlib import ExitStack
from pathlib import Path
import hashlib
import io
import json
import zipfile

import pandas as pd
import xarray as xr

from ecodata.models.project_binding import ProjectFiles, safe_name


# (model, task) -> existing implementation and its documented data interface.
CATALOG = {
    ('swat_plus','precipitation'): ('swat_plus_precipitation','export_precipitation','bytes'),
    ('swat_plus','weather'): ('swat_plus_upload','export_uploaded_weather','bytes'),
    ('swat_plus','soil'): ('swat_plus_soil','export_soils','bytes'),
    ('swat_plus','landuse'): ('swat_plus_landuse','export_landuse','bytes'),
    ('swat_plus','wgn'): ('swat_plus_wgn','export_wgn','bytes'),
    ('swat_plus','hru_attributes'): ('swat_plus_hru','export_hru_bundle','bytes'),
    ('swat_plus','aquifer_parameters'): ('swat_plus_aquifer','export_aquifer_bundle','bytes'),
    ('swat_plus','connections'): ('swat_plus_connections','export_connections','bytes'),
    ('swat_plus','spatial_landuse'): ('swat_plus_spatial_landuse','export_spatial_landuse','bytes'),
    ('swat_plus','management_schedule'): ('swat_plus_management','export_management','bytes'),
    ('camx','emissions'): ('camx_emissions','export_gridded_emissions','table'),
    ('camx','initial_conditions'): ('camx_initial','export_initial','table'),
    ('camx','boundary_conditions'): ('camx_boundary','export_boundary','table'),
    ('cmaq','emissions'): ('cmaq_gridded_emissions','export_gridded_emissions','dataset'),
    ('cmaq','boundary_conditions'): ('cmaq_boundary','export_boundary','dataset'),
    ('cmaq','bcon_profile'): ('cmaq_bcon_profile','export_bcon_profile','bytes'),
    ('calpuff','surface_meteorology'): ('calmet_surface','export_surface','table'),
    ('calpuff','precipitation'): ('calmet_precipitation','export_precipitation','table'),
    ('calpuff','upper_air'): ('calmet_upper_air','export_upper_air','table'),
    ('calpuff','geography'): ('calmet_geography','export_geography','dataset'),
    ('calpuff','receptors'): ('calpuff_receptors','export_receptors','bytes'),
    ('calpuff','point_sources'): ('calpuff_point_sources','export_points','bytes'),
    ('camx','update_field'): ('native_netcdf_update','update_variable','native_update'),
    ('cmaq','update_field'): ('native_netcdf_update','update_variable','native_update'),
    ('wrf','sst'): ('wps_sst','export_sst','bytes'),
    ('wrf','update_project'): ('native_netcdf_update','update_variable','native_update'),
    ('camx','update_project'): ('native_netcdf_update','update_variable','native_update'),
    ('cmaq','update_project'): ('native_netcdf_update','update_variable','native_update'),
}

TASK_MODES = {'weather':None,'sst':None,'landuse':'landuse_database','surface_meteorology':None,
              'emissions':'gridded_emissions','initial_conditions':'initial_concentrations',
              'boundary_conditions':'boundary_concentrations','point_sources':'constant_points'}


def capabilities(model):
    return [dict(task=task,backend=module+'.'+function,input_kind=kind)
            for (name,task),(module,function,kind) in sorted(CATALOG.items()) if name==model]


def generic_requirements(model):
    return dict(schema='ecodata.converter.requirements.v1',model_id=model,
        role='component',fields=[],coordinates={},dependencies=[],
        component_dispatch=True,components=capabilities(model),
        scope='Uploaded task/resource contracts; no default station, period or engineering case',
        minimum_inputs=({
            'precipitation':dict(required=['precipitation','time','units=mm','daily accumulation interval=86400s',
                'time_basis','EPSG:4326 station latitude/longitude/elevation'],
                automatic=['output labels','date coverage from input','pcp.cli from actual output filenames'],
                not_required=['file.cio','soil','landuse','temperature','complete watershed engineering'],
                scope='Component conversion only; not a runnable watershed')
        } if model=='swat_plus' else {}))


def unsupported_conversion(manifest_path, output_dir):
    """Normalised data are not permission to attach an unrelated old project."""
    manifest=json.loads(Path(manifest_path).read_text(encoding='utf8'))
    raise ValueError('数据已准备，但尚缺本次原生任务/工程契约；请声明任务及上传的目标资源。支持：'+
                     ', '.join(row['task'] for row in capabilities(manifest['model_id'])))


def _weather_input_view(ds, failed):
    """Remove failed fields and any field whose CF dependencies lead to them."""
    from ecodata.models.scientific_schema import field_dependencies
    from ecodata.models.adapters.swat_plus import ADDITIONAL_WEATHER

    if not failed:
        return ds
    if failed - set(ds.variables):
        raise ValueError('无法确定未放行字段在原生文件中的身份：'+'、'.join(sorted(failed-set(ds.variables))))
    station_coords={'lat','latitude','lon','longitude','elevation','elevation_m'} & set(ds.coords)
    for name in station_coords | ({'time'} & set(ds.coords)):
        if failed & field_dependencies(ds,name):
            raise ValueError('站点位置或时间轴依赖未通过复检的字段：'+name)
    weather={'precipitation','air_temperature_max','air_temperature_min',*ADDITIONAL_WEATHER}
    blocked=failed | {name for name in weather & set(ds.data_vars) if failed & field_dependencies(ds,name)}
    return ds.drop_vars(sorted(blocked))


def _auto_weather(files, admission=None):
    """Unambiguous complete daily weather can be exported without a sidecar."""
    candidates=[]
    skipped=[]
    needed={'precipitation','air_temperature_max','air_temperature_min'}
    for name in sorted(files.files):
        if not files.prefix(name,8).startswith((b'CDF',b'\x89HDF')):continue
        with files.netcdf(name) as opened:
            from ecodata.core.recovery import recover,documents,coordinate_value,coordinate_conflicts
            from pyproj import CRS
            if admission:
                failed={field for resource,field in admission['failed'] if resource==name}
                try:
                    opened=_weather_input_view(opened,failed)
                except ValueError as exc:
                    skipped.append(name+'：'+str(exc))
                    continue
                if failed and 'precipitation' not in opened:
                    skipped.append(name+'：降水组件依赖未通过复检的字段：'+'、'.join(sorted(failed)))
                    continue
            ds,_=recover(opened,name,docs=documents(files,name),fill=False)
            if 'precipitation' not in ds:continue
            crs=coordinate_value(ds,'precipitation','crs')
            conflicts=coordinate_conflicts(ds,'precipitation')
            if conflicts or not crs or CRS.from_user_input(crs)!=CRS.from_epsg(4326):
                reason='定义冲突：'+'、'.join(conflicts) if conflicts else '缺少明确的EPSG:4326站点坐标基准'
                skipped.append(name+' / precipitation：'+reason)
                continue
            coordinates={}
            for key,aliases in [('latitude',('lat','latitude')),('longitude',('lon','longitude')),('elevation',('elevation','elevation_m'))]:
                found=[n for n in aliases if n in ds.coords and ds[n].size==1]
                if len(found)==1:coordinates[key]=float(ds[found[0]].values.reshape(-1)[0])
                elif key in ds.attrs:coordinates[key]=float(ds.attrs[key])
            if len(coordinates)!=3:
                skipped.append(name+'：缺少站点属性 '+', '.join(sorted({'latitude','longitude','elevation'}-set(coordinates))))
                continue
            if 'time' not in ds.coords:
                skipped.append(name+'：缺少降水时间坐标')
                continue
            times=pd.DatetimeIndex(ds.time.values)
            if not len(times) or not (times[1:]-times[:-1]==pd.Timedelta(days=1)).all():
                skipped.append(name+'：SWAT+天气需明确逐日序列，小时处理需先声明聚合任务')
                continue
            # Common minimum-input resolver supplies traceable labels/range
            # from the actual source, including for automatic requests.
            configuration={}
            available={n for n in ds.data_vars if not coordinate_conflicts(ds,n)}
            if not needed<=available and not coordinate_value(ds,'precipitation','time_basis'):
                skipped.append(name+' / precipitation：缺少原始日统计时间基准')
                continue
            additional=[n for n in ('solar_radiation','relative_humidity','wind_speed') if n in available]
            if additional:
                if ds.attrs.get('target_model_version')!='62.0.0':
                    skipped.append(name+'：未声明target_model_version=62.0.0，跳过可选天气扩展量')
                else:configuration.update(additional_weather=additional,target_model_version='62.0.0')
            candidates.append(dict(operation='weather' if needed<=available else 'precipitation',input=name,configuration=configuration))
    if len(candidates)>1:raise ValueError('多个完整天气来源需先完成融合/选择，不能猜选写出来源')
    if skipped:
        if not candidates:raise ValueError('；'.join(skipped))
        candidates[0]['auto_weather_skipped']=skipped
    return candidates[0] if candidates else None


def declaration_key(doc, resolve):
    """Identify a task including the resources its relative references denote."""
    key=dict(doc)
    if key.get('type')=='model_component':key.pop('type')
    for field in ('input','weather_station_index'):
        if isinstance(key.get(field),str):key[field]=resolve(key[field])
    config=key.get('configuration')
    if isinstance(config,dict) and isinstance(config.get('target'),str):
        key['configuration']=dict(config,target=resolve(config['target']))
    return json.dumps(key,sort_keys=True,ensure_ascii=False)


def prepare_components(uploads, model_id, folder, *, task=None, progress=None, admission=None):
    """Public page/toolkit route, accepting goals and scientific metadata only.

An optional JSON sidecar uses ecodata.model-task.v1. It cannot select a callable,
execute scripts or access a host pathname. Algorithms stay in the public service.
"""
    folder=Path(folder)
    with ExitStack() as stack:
        files=ProjectFiles(uploads,stack)
        declarations=[]
        skipped_declarations=[]
        for name in sorted(files.files):
            if not name.lower().endswith('.json'):continue
            with files.files[name][0]() as stream:
                try:document=json.load(stream)
                except (ValueError,UnicodeError):continue
            if isinstance(document,dict) and document.get('schema')=='ecodata.model-task.v1':
                if document.get('model_id') in {model for model,_ in CATALOG} and document['model_id']!=model_id:
                    skipped_declarations.append(dict(file=name,reason='other_model'))
                    continue
                declarations.append((name,document))
        if task and task.get('type')=='model_component':
            declarations.append(('',dict(task,schema='ecodata.model-task.v1',model_id=model_id)))
        if not declarations and skipped_declarations:
            raise ValueError('原生任务声明均属于其他目标模型')
        if len(declarations)>1:
            # Identical relative text can bind to different resources in two directories.
            def resolved_request(name,doc):
                return declaration_key(doc,lambda ref:files.resolve(name or 'request.json',ref)[0])
            first=resolved_request(*declarations[0])
            for name,doc in declarations[1:]:
                if resolved_request(name,doc)!=first:
                    raise ValueError('多个不同原生任务声明，不能自动选择')
                skipped_declarations.append(dict(file=name,reason='equivalent_bound_request'))
            declarations=declarations[:1]
        if declarations:
            declaration_name,request=declarations[0]
            if request.get('model_id')!=model_id:raise ValueError('原生任务目标模型与页面不一致')
            if {'algorithm','callable','python','command','winner'} & set(request):
                raise ValueError('任务声明不能指定算法赢家或执行程序')
        else:
            if admission is not None and (model_id!='swat_plus' or admission['unknown_failure']):return None
            products=[]
            if model_id in {'wrf','camx','cmaq'}:
                for name in sorted(files.files):
                    if not files.prefix(name,8).startswith((b'CDF',b'\x89HDF')):continue
                    attrs=files.netcdf_attributes(name,('engineering_role','native_reference_sha256'))
                    if attrs.get('engineering_role')=='processed_product' and attrs.get('native_reference_sha256'):
                        products.append(name)
            if len(products)>1:raise ValueError('多个工程处理产品，须明确本次目标资源；不猜选')
            request=dict(operation='update_project',input=products[0],configuration={}) if products else (_auto_weather(files,admission) if model_id=='swat_plus' else None)
            if request is None:return None
            declaration_name=''
        operation=request.get('operation');key=(model_id,operation)
        if key not in CATALOG:
            raise ValueError('未实现此原生组件任务：'+str(key)+'；支持：'+', '.join(r['task'] for r in capabilities(model_id)))
        source_name=request.get('input')
        if not isinstance(source_name,str):raise ValueError('原生任务需要明确输入资源身份')
        if (model_id=='swat_plus' and operation in {'aquifer_parameters','landuse','hru_attributes','connections',
                                               'spatial_landuse','management_schedule'} and source_name.lower().endswith('.zip')):
            files=files.with_compound_input(declaration_name or 'request.json',source_name)
        if declaration_name:
            source_name,_=files.resolve(declaration_name,source_name)
        elif source_name not in files.files:raise ValueError('输入资源不在本次上传资料内')
        failed_fields=set()
        if admission is not None:
            dependencies={declaration_name} if declaration_name else set()
            dependencies.update(row['file'] for row in skipped_declarations if row['reason']=='equivalent_bound_request')
            if request.get('weather_station_index'):
                dependencies.add(files.resolve(declaration_name or 'request.json',request['weather_station_index'])[0])
            failed_fields={field for path,field in admission['failed'] if path==source_name}
            if failed_fields and key not in {('swat_plus','precipitation'),('swat_plus','weather')}:
                dependencies.add(source_name)
            if admission['unknown_failure'] or any(path in dependencies for path,_ in admission['failed']):
                raise ValueError('原生组件输入与未通过复检的来源重叠或无法证明独立：'+source_name)
            if CATALOG[key][2]=='native_update':
                raise ValueError('原生更新还依赖目标工程；当前复检范围无法独立验收这些依赖')
        source_identity=files.identity(source_name)
        if request.get('input_sha256') and source_identity['sha256']!=request['input_sha256']:
            raise ValueError('原生任务输入指纹不一致')
        with files.files[source_name][0]() as stream:raw=stream.read()
        if failed_fields and not raw.startswith((b'CDF',b'\x89HDF')):
            raise ValueError('当前组件无法确认与未放行字段的独立性：'+source_name)
        module,function,kind=CATALOG[key]
        recovery_report=None
        configuration=request.get('configuration')
        if not isinstance(configuration,dict):raise ValueError('缺少本次任务的单位、时间、网格等科学配置')
        # External process dependencies are not accepted as arbitrary task data.
        if {'python','command','executable','legacy_source','legacy_python'} & set(configuration):
            raise ValueError('原生任务配置不能启动外部程序')
        if kind!='native_update' and raw.startswith((b'CDF',b'\x89HDF')):
            from ecodata.core.recovery import recover,documents,configuration_document,serialize,coordinate_conflicts
            with xr.open_dataset(io.BytesIO(raw)) as opened:
                if failed_fields:
                    opened=_weather_input_view(opened,failed_fields)
                    needed={'precipitation'}
                    if operation=='weather':
                        needed.update(('air_temperature_max','air_temperature_min'))
                        needed.update(configuration.get('additional_weather',[]))
                    if missing:=needed-set(opened.data_vars):
                        raise ValueError('原生组件所需字段与未通过复检的输入重叠：'+'、'.join(sorted(missing)))
                repaired,recovery_report=recover(opened.load(),source_name,
                    docs=[*documents(files,source_name),configuration_document(configuration,opened)])
            if failed_fields:recovery_report['runtime_excluded_fields']=sorted(failed_fields)
            # Give the writer a usable view. Its own required field contract
            # still applies; unrelated conflicting fields cannot affect output.
            conflicts={n:keys for n in repaired.data_vars if (keys:=coordinate_conflicts(repaired,n))}
            blocked=set(conflicts)
            blocked |= {name for name,field in repaired.data_vars.items()
                        if blocked.intersection(str(field.attrs.get('ancillary_variables','')).split())}
            if blocked:
                reason='坐标或时间定义冲突，已隔离字段：'+'、'.join(n+' ('+', '.join(conflicts.get(n,['ancillary_variables']))+')' for n in sorted(blocked))
                if progress:progress(reason)
                if not set(repaired.data_vars)-blocked:raise ValueError(reason)
                repaired=repaired.drop_vars(sorted(blocked))
                recovery_report['excluded_fields']=sorted(blocked)
                recovery_report['field_exclusion_reason']=reason
            if failed_fields or blocked or recovery_report.get('repairs') or any(r.get('action')=='AUTO_COMPLETED' for r in recovery_report.get('metadata',[])):
                raw=serialize(repaired)
        if kind=='table' and source_name.lower().endswith('.csv'):
            import csv
            encoding=configuration.get('encoding','utf-8-sig')
            header=next(csv.reader(io.StringIO(raw.decode(encoding))))
            if len(header)==len(set(header)):
                from ecodata.core.recovery import recover_table,documents
                frame=pd.read_csv(io.BytesIO(raw),encoding=encoding,float_precision='round_trip',
                    na_values=configuration.get('missing_values',[]))
                frame,table_recovery=recover_table(frame,configuration,source_name,docs=documents(files,source_name))
                if table_recovery:
                    raw=frame.to_csv(index=False).encode(encoding);recovery_report=table_recovery
        from ecodata.models.minimum_inputs import complete_configuration
        configuration,completion=complete_configuration(model_id,operation,raw,configuration)
        if progress:
            for entry in completion:
                progress('自动补齐非关键配置 · '+entry['field']+'='+str(entry['value'])+'；依据：'+entry['basis'])
        destination=folder/'components';destination.mkdir(exist_ok=False)
        context=None
        if kind=='native_update':
            if operation=='update_project':
                from ecodata.models.engineering.native import bind_native_product,bind_control_context
                if progress:progress('匹配本次工程来源、网格时间与字段语义')
                configuration,context=bind_native_product(files,model_id,raw,configuration)
                bind_control_context(uploads,model_id,configuration,context)
            if progress:progress('执行原生字段写回、质量门和独立回读')
            generated,validation=_update_field(files,'' if context is not None else declaration_name,raw,configuration,destination)
        else:
            from ecodata.round1 import convert
            expected_mode=TASK_MODES.get(operation,operation)
            if configuration.get('mode',expected_mode)!=expected_mode:
                raise ValueError('任务语义与转换配置mode冲突')
            configuration=dict(configuration)
            if expected_mode is not None:configuration['mode']=expected_mode
            if progress:progress('调用已有原生组件写出器：'+model_id+' / '+operation)
            station_index=None
            if request.get('weather_station_index'):
                index_name,_=files.resolve(declaration_name or 'request.json',request['weather_station_index'])
                with files.files[index_name][0]() as stream:station_index=stream.read()
            from ecodata.core.exceptions import EcoDataError
            try:
                if operation=='precipitation' and model_id=='swat_plus':
                    from ecodata.models.adapters.swat_plus_precipitation import export_precipitation
                    generated,validation=export_precipitation(raw,configuration)
                else:
                    generated,validation=convert(model_id,raw,configuration,weather_station_index=station_index)
            except (ValueError,EcoDataError) as exc:
                reason=(recovery_report or {}).get('field_exclusion_reason')
                if reason:raise ValueError(str(exc)+'；'+reason) from exc
                raise
        inventory=[]
        for name,payload in generated.items():
            name=safe_name(name);path=destination/name;path.parent.mkdir(parents=True,exist_ok=True)
            if not isinstance(payload,bytes) or not payload:raise ValueError('写出器未返回非空真实文件')
            path.write_bytes(payload)
            if path.read_bytes()!=payload:raise ValueError('写出产品回读不一致')
            inventory.append(dict(path=path.relative_to(folder).as_posix(),bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest()))
        from ecodata.models.engineering.native import finish_project
        validation=dict(validation,source_resource=source_identity,auto_completion=completion,automatic_recovery=recovery_report)
        if skipped_declarations:validation['skipped_declarations']=skipped_declarations
        if not declarations and request.get('auto_weather_skipped'):
            validation['auto_weather_skipped']=request['auto_weather_skipped']
        if progress:progress('核对工程引用并生成经过校验的工程副本')
        from ecodata.core.continuation import decision,receipt
        events=[decision('configuration',entry['field'],entry['basis'],required=False,
            recovery=dict(action='AUTO_COMPLETED',verified=True),evidence=[entry]) for entry in completion]
        try:
            attached=None
            if admission is None:
                attached=finish_project(uploads,model_id,folder,operation,generated,configuration,validation,context=context)
            else:
                events.append(decision('project_attachment','project_writeback','已独立验收声明的组件，完整工程的依赖尚未单独放行',required=False))
        except ValueError as exc:
            # The writer and component readback already succeeded. Do not claim
            # project writeback, but do not discard these independent products.
            events.append(decision('project_attachment','project_writeback',str(exc)))
            if progress:progress('组件已生成；仅工程绑定步骤未通过，保留组件及具体原因：'+str(exc))
            attached=None
        if attached is not None:return attached
        manifest=dict(protocol='ecodata.converter.v1',model_id=model_id,status='COMPONENT_EXPORTED',native_ready=False,
            component_format_generated=True,native_model_executed=False,complete_model_input=False,
            preparation=dict(route='model_component_service_v1',tasks=[dict(operation=operation,backend=module+'.'+function,
                source=source_identity,configuration=configuration,validation=validation)]),
            output_inventory=inventory,continuation=receipt(events,['component_conversion','component_readback']),
            note='真实模型组件文件；不等于全部工程齐备或原生模型已读取运行')
        path=folder/'handoff.json';path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2,default=str),encoding='utf8')
        archive=folder/'EcoData-native-components.zip'
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            z.write(path,path.name)
            for row in inventory:z.write(folder/row['path'],row['path'])
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None:raise ValueError('组件包CRC不一致')
        return dict(manifest=manifest,archive=str(archive))


def _update_field(files, declaration_name, raw, configuration, destination):
    """Existing lossless native patcher, bound to THIS uploaded target fingerprint."""
    import numpy as np
    from netCDF4 import Dataset
    from ecodata.engines.units import UnitEngine
    from existing_air_converters.native_netcdf_update import update_variable
    required={'target','target_sha256','variable'}
    if not required <= set(configuration):raise ValueError('字段写回缺目标资源、内容指纹或变量')
    target_name,_=files.resolve(declaration_name or 'request.json',configuration['target'])
    target=files.identity(target_name)
    if target['sha256']!=configuration['target_sha256']:raise ValueError('目标原生文件指纹不一致')
    with xr.open_dataset(io.BytesIO(raw),decode_times=False) as opened:source=opened.load()
    if source.attrs.get('native_reference_sha256')!=target['sha256']:
        raise ValueError('产品缺少与目标网格/时间绑定的native_reference_sha256，不能只按形状猜测')
    variable=configuration['variable'];source_variable=configuration.get('source_variable',variable)
    from ecodata.core.recovery import coordinate_conflicts,coordinate_value,_same_metadata
    for name in (source_variable,configuration.get('mask_variable')):
        if name in source and coordinate_conflicts(source,name):
            raise ValueError('原生写回输入字段的坐标或时间定义冲突：'+name)
    from ecodata.evaluation.quality_gates import RawInputQualityGate,ResultQualityGate
    raw_quality=RawInputQualityGate().validate(source,variable=source_variable,
                                             intended_operation='conversion',requires_spatial=False)
    (destination/'raw_quality.json').write_text(json.dumps(raw_quality,ensure_ascii=False,indent=2,default=str),encoding='utf8')
    if raw_quality['status']=='BLOCK':raise ValueError('原生写回输入质量门阻止处理，见raw_quality.json')
    template=destination/'template.nc'
    with files.files[target_name][0]() as stream,template.open('wb') as dest:
        import shutil
        shutil.copyfileobj(stream,dest,8*1024**2)
    with xr.open_dataset(template,decode_times=False) as header:
        if variable in header and source_variable in source:
            if coordinate_conflicts(header,variable):
                raise ValueError('原生目标字段的坐标或时间定义冲突：'+variable)
            for key in ('crs','time_basis'):
                original=coordinate_value(header,variable,key)
                product=coordinate_value(source,source_variable,key)
                if original is not None and product is not None and not _same_metadata(key,original,product):
                    raise ValueError('原生目标与写回产品的 '+key+' 不一致：'+variable)
    with Dataset(template) as native:
        if variable not in native.variables or source_variable not in source:raise ValueError('指定目标字段不存在')
        v=native[variable]
        if source[source_variable].dims!=v.dimensions or source[source_variable].shape!=v.shape:
            raise ValueError('产品与原生变量的维度顺序/形状不一致')
        unit=str(getattr(v,'units','')).strip()
        if not unit:raise ValueError('原生变量单位未知')
        converted=UnitEngine().convert(source[source_variable],unit).values
        original=v[:] if configuration.get('mask_variable') or configuration.get('preserve_nonfinite') else None
        native_attrs={k:v.getncattr(k) for k in v.ncattrs()}
    mask=None
    if configuration.get('mask_variable'):
        a=source[configuration['mask_variable']]
        if a.dims!=source[source_variable].dims or a.dtype.kind!='b':raise ValueError('写回掩码须与字段同形的布尔数组')
        mask=a.values
        converted=np.where(mask,converted,original)
    elif configuration.get('preserve_nonfinite'):
        mask=np.isfinite(converted)
        converted=np.where(mask,converted,original)
    proposed=converted[mask] if mask is not None else converted
    from ecodata.models.native_source_inspection import check_native_values
    check_native_values(native_attrs,proposed)
    output=destination/'native_updated.nc'
    report=update_variable(template,output,variable,converted,allowed_mask=mask)
    if report['template_sha256']!=target['sha256']:raise ValueError('读取过程中原生目标已变化，拒绝交付')
    with xr.open_dataset(output,decode_times=False,mask_and_scale=False) as actual:
        expected=np.where(mask,converted,original) if mask is not None else converted
        # Patcher independently verifies all non-target fields and unchanged mask.
        np.testing.assert_allclose(actual[variable].values,expected,rtol=1e-6,atol=1e-6,equal_nan=True)
        normalized=xr.decode_cf(actual,decode_times=False)
        normalized[variable].attrs['units']=unit
        result_quality=ResultQualityGate().validate(source,normalized,variable=variable,expected_output_unit=unit)
        (destination/'result_quality.json').write_text(json.dumps(result_quality,ensure_ascii=False,indent=2,default=str),encoding='utf8')
        if result_quality['status']=='BLOCK':raise ValueError('原生写回结果质量门未通过，见result_quality.json')
    payload=output.read_bytes();output.unlink();template.unlink()
    return {'native_updated.nc':payload},dict(native_update=report,target=target,variable=variable,
        raw_quality=raw_quality,result_quality=result_quality,
        source_grid_time_binding=source.attrs['native_reference_sha256'],native_model_executed=False,
        complete_model_input=False,scope='单个原生字段写回，非完整模型运行或跨变量物理平衡认证')
