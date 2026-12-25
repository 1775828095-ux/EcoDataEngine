"""Point/time adapter into the existing public field mutation service.

No optimizer, preference rules or scientific calibration kernels live here.
Observations after the fitting period enter independent evaluators only.
"""
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
import hashlib
import json
import numpy as np
import pandas as pd
import xarray as xr

from ecodata.algorithms.numerical_search import save
from ecodata.algorithms.paired_budget import DEFAULT_BUDGET, paired_search_budget, station_search_slots
from ecodata.algorithms.station_partition import station_partition_plan, station_training_minimum

VERSION='paired_station_mutation_v2_blocked_confirmation'


def graph_catalogue(*, nonnegative=False):
    """Inspect every registration against the actual single-field adapter ports.

    Port admission is conditional, not numerical compatibility or an error score.
    The ordinary executor still validates actual ancestors, states and outputs.
    """
    from .platform_search import platform_registry
    from .contracts import accepts_source_count
    from .port_contracts import contract_for_spec, is_executable_plugin, KIND_TIMED_GRID, KIND_ANY
    registry = platform_registry()
    components, audit = {}, []
    for spec in registry.specs():
        plugin = registry.get(spec.id)
        contract = contract_for_spec(spec, plugin)
        reasons = []
        if not is_executable_plugin(spec, plugin):
            reasons.append('Runtime unavailable: ' + spec.status)
        if spec.category in {'validation', 'model_preprocessing'}:
            reasons.append('Separate quality/model contract, not a field-processing node')
        if spec.requires_observations or spec.requires_auxiliary:
            reasons.append('Requires resource not exposed by this single-location adapter')
        if not accepts_source_count(spec.input_contract, 1):
            reasons.append('Requires multiple actual parent fields')
        if any(KIND_TIMED_GRID not in port.accepted_kinds and KIND_ANY not in port.accepted_kinds
               for port in contract.input_ports.values()):
            reasons.append('Input morphology differs from a timed singleton field')
        if contract.output_transform.get('kind') in {'embedding', 'feature_stack', 'vertical_profile'}:
            reasons.append('Output cannot serve as a physical station time-series field')
        if spec.id == 'constraint.series_nonnegative' and not nonnegative:
            reasons.append('Nonnegative constraint not declared for this quantity')
        audit.append(dict(id=spec.id, status='CONDITIONAL' if not reasons else 'NOT_BOUND_ON_THIS_ADAPTER',
                          reasons=reasons, globally_unavailable=not is_executable_plugin(spec, plugin)))
        if not reasons:
            components[spec.id] = dict(source_arity=contract.source_arity, min_sources=contract.min_sources,
                name=spec.name, capabilities=list(spec.capabilities), required_resources=list(spec.input_contract.get('requires_resources', ())),
                applicability='CONDITIONAL: validate actual parent data, parameters and chronological state; not an accuracy claim',
                parameter_domains=dict(contract.parameter_domains), requires_parameters=list(contract.requires_parameters),
                input_ports={key: port.model_dump() for key, port in contract.input_ports.items()},
                output_port=contract.output_port.model_dump())
    return components, audit

_SIGNED_TOKENS = (
    'temperature', 'temp', 't2m', 'tas', 'u10', 'v10', 'u_wind', 'v_wind',
    'anomaly', 'bias', 'residual', 'elevation', 'latitude', 'longitude',
)
_NONNEGATIVE_TOKENS = (
    'precip', 'rain', 'snow', 'wind_speed', 'wind', 'humidity', 'rh',
    'radiation', 'solar', 'runoff', 'discharge', 'streamflow', 'evap',
    'concentration', 'pm2', 'pm10', 'no2', 'so2', 'o3', 'aqi', 'aod',
    'lai', 'ndvi', 'pressure', 'moisture', 'depth', 'storage',
)


def infer_nonnegative(variable, *, unit=None, explicit=None):
    """Determine physical nonnegativity from explicit flag, unit, or variable semantics."""
    if explicit is not None:
        return bool(explicit)
    unit_norm = str(unit or '').strip().casefold()
    if unit_norm in {'k', 'kelvin'}:
        return True
    name = str(variable or '').strip().casefold()
    if any(tok in name for tok in ('wind_speed', 'ws10', 'windspeed')):
        return True
    if any(tok in name for tok in _SIGNED_TOKENS):
        return False
    return any(tok in name for tok in _NONNEGATIVE_TOKENS)


def correction_coefficients(training):
    offset = float((training.observed - training.background).mean())
    denominator = float(training.background.sum())
    ratio = float(training.observed.sum()) / denominator if denominator else np.nan
    return offset, ratio


def _monthly_prior_vectors(training):
    """Compute strict prior monthly ratio and observed monthly mean across 1..12 without inventing unseen months."""
    ratios = np.full(12, np.nan, dtype=float)
    means = np.full(12, np.nan, dtype=float)
    if 'grid_time' not in training or training.empty:
        return ratios, means
    months = pd.DatetimeIndex(training.grid_time).month
    for m in range(1, 13):
        sub = training.loc[months == m]
        if sub.empty:
            continue
        obs = sub.observed.to_numpy(float)
        bg = sub.background.to_numpy(float)
        valid = np.isfinite(obs) & np.isfinite(bg)
        if not valid.any():
            continue
        means[m - 1] = float(np.mean(obs[valid]))
        denom = float(np.sum(bg[valid]))
        if denom > 0 and (obs[valid] >= 0).all() and (bg[valid] >= 0).all():
            ratios[m - 1] = float(np.sum(obs[valid])) / denom
    return ratios, means


def paired_training_datasets(field, train, variable):
    """Build split='train' reference and historical simulation datasets bound to field()."""
    training_end = str(pd.Timestamp(train.grid_time.max()))
    ref = field(train, 'observed')
    hist = field(train, 'background')
    # These are two columns from the matched training records. Bind the
    # observation column separately, without claiming external independence.
    digest = hashlib.sha256(train[['station','grid_time','observed']].to_csv(index=False).encode()).hexdigest()
    ref.attrs.update(source_id='paired-observed:'+digest, source_role='station_observations',
                     ecodata_resource_for=hist.attrs['source_id'])
    for ds in (ref, hist):
        ds.attrs['split'] = 'train'
        ds.attrs['training_end'] = training_end
        ds[variable].attrs['split'] = 'train'
    return ref, hist


def needs_paired_training_observations(graphs, recipes, registry):
    ids = {node['algorithm'] for graph in graphs for node in graph.get('nodes',())}
    ids.update(step for recipe in recipes for step in recipe.get('steps',()))
    return any(spec.id in ids and spec.requires_observations for spec in registry.specs())


def paired_training_observation_table(train, application_start, variable, unit):
    """Bind original, located training labels as observations with explicit lineage."""
    required = {'station','grid_time','longitude','latitude','observed'}
    if not required <= set(train) or train.empty:
        raise ValueError('训练观测需要真实站点、经纬度、时刻和实测值')
    if 'unit' in train and not train.unit.eq(unit).all():
        raise ValueError('训练观测单位与已核验配对单位不一致')
    clock_basis = 'source_observation_time' if 'time' in train else 'paired_time_only'
    columns = ['station','grid_time','longitude','latitude','observed']
    columns += [k for k in ('time','qc_flag','interval_start','interval_end','temporal_semantics') if k in train]
    rows = train[columns].copy()
    if 'qc_flag' in rows:
        rows = rows.loc[rows.qc_flag.astype('string').str.strip().str.upper().eq('VALID').fillna(False)]
        rows = rows.assign(qc_flag_source=rows.qc_flag.astype(str),qc_flag='VALID')
    if rows.empty or rows.station.astype('string').str.strip().replace('',pd.NA).isna().any():
        raise ValueError('训练观测缺少有质量依据的有效站点记录')
    if (not np.isfinite(rows[['longitude','latitude','observed']].to_numpy(float)).all()
            or not rows.longitude.between(-180,180).all() or not rows.latitude.between(-90,90).all()):
        raise ValueError('训练观测的坐标或数值无效')
    rows['grid_time'] = pd.to_datetime(rows.grid_time,errors='raise',utc=True).dt.tz_localize(None)
    clock = pd.to_datetime(rows.get('time',rows.grid_time),errors='raise',utc=True).dt.tz_localize(None)
    end = pd.to_datetime(application_start,utc=True).tz_localize(None)
    if (clock.isna().any() or rows.grid_time.isna().any() or clock.ge(end).any() or rows.grid_time.ge(end).any()):
        raise ValueError('训练观测必须严格早于应用与评分时段')
    rows['time'] = clock
    if rows.duplicated(['station','time']).any() or rows.duplicated(['station','grid_time']).any():
        raise ValueError('训练观测含重复站点或配对时刻')
    rows = rows.rename(columns={'station':'station_id','observed':'value'})
    rows['station_id'] = rows.station_id.astype(str)
    rows = rows.assign(split='train',unit=unit,variable=variable)
    table = xr.Dataset.from_dataframe(rows.reset_index(drop=True).rename_axis('record'))
    table.attrs.update(row_dimension='record',crs='EPSG:4326',
                       source_role='observations',training_source='paired_retained_station_observations',
                       observation_clock_basis=clock_basis)
    table['value'].attrs.update(units=unit,physical_variable=variable,split='train')
    return table


def fitted_prior(training, *, source_id, unit, station, calibration=True):
    """Create the existing station coefficients from retained, paired records."""
    state=xr.Dataset(attrs=dict(calibration_source_id=source_id,training_end=str(pd.Timestamp(training.grid_time.max())),
        station=str(station),unit=unit,training_count=len(training)))
    if calibration:
        intercept,ratio=correction_coefficients(training)
        state['affine_slope']=xr.DataArray(1.)
        state['affine_intercept']=xr.DataArray(intercept)
        state.attrs['fitting']='Mean training residual; affine slope fixed to 1, not a new regression algorithm'
        if np.isfinite(ratio):state['mean_ratio']=xr.DataArray(ratio)
        monthly_ratios,monthly_means=_monthly_prior_vectors(training)
        if np.isfinite(monthly_ratios).all():
            state['monthly_ratio']=xr.DataArray(monthly_ratios,dims='month',coords={'month':np.arange(1,13)})
    else:
        monthly_means=training.observed.groupby(pd.DatetimeIndex(training.grid_time).month).mean().reindex(range(1,13)).to_numpy()
        state.attrs['fitting']='Observed training monthly mean'
    if np.isfinite(monthly_means).all():
        state['month_mean']=xr.DataArray(monthly_means,dims='month',coords={'month':np.arange(1,13)})
    return state


def paired_bindings(frame,train,variable,unit,*,temporal_semantics='instantaneous',unlocated_series=False):
    """Bind training state and background-only application fields by actual station/time."""
    # Source identity excludes validation/test labels, even their hashes.
    identity_columns=['station','grid_time','background'] + ([] if unlocated_series else ['longitude','latitude'])
    identity=hashlib.sha256(frame[identity_columns].to_csv(index=False).encode()).hexdigest()
    if temporal_semantics!='instantaneous':
        identity=hashlib.sha256((identity+temporal_semantics+frame[['interval_start','interval_end']].to_csv(index=False)).encode()).hexdigest()
    source_id='paired-background:'+identity
    coords={} if unlocated_series else dict(lat=[float(frame.latitude.iloc[0])],lon=[float(frame.longitude.iloc[0])])
    attrs=dict(units=unit,physical_variable=variable,physical_definition=variable,
        data_kind='continuous',spatial_semantics='point',temporal_semantics=temporal_semantics)
    def field(part,column):
        dims=('time',) if unlocated_series else ('time','lat','lon')
        values=part[column].to_numpy(float) if unlocated_series else part[column].to_numpy(float)[:,None,None]
        ds=xr.Dataset({variable:(dims,values)},
            coords=dict(time=part.grid_time.to_numpy(),**coords),attrs=dict(crs='EPSG:4326',source_id=source_id,
            support_evidence='Actual station positions; original model sampled by the upstream registered collocation adapter'))
        if unlocated_series:
            ds.attrs.pop('crs',None)
            ds.attrs['support_evidence']='Explicit unlocated series; no geographical coordinates inferred'
        ds.attrs.update(paired_station_id=str(frame.station.iloc[0]), time_basis='paired_grid_time')
        ds[variable].attrs=attrs.copy()
        if temporal_semantics!='instantaneous':
            ds['time_bounds']=(('time','bounds'),np.column_stack([part.interval_start.to_numpy(dtype='datetime64[ns]'),part.interval_end.to_numpy(dtype='datetime64[ns]')]))
        return ds
    state=fitted_prior(train,source_id=source_id,unit=unit,station=frame.station.iloc[0])
    from .precipitation_response import amount, fit_occurrence
    if amount(variable, temporal_semantics):
        fit_occurrence(train, state)
    return field,state,source_id


def _station_cohort(frame,unit,temporal_semantics,unlocated_series):
    required={'station','grid_time','observed','background','unit'}
    if not unlocated_series:required.update({'longitude','latitude'})
    if not required<=set(frame):raise ValueError('Missing paired observation columns: '+str(sorted(required-set(frame))))
    if not unit or unit=='UNKNOWN' or not frame.unit.eq(unit).all():raise ValueError('Paired units unknown or inconsistent')
    if frame.station.nunique()!=1:raise ValueError('Prepare one actual station at a time')
    if not pd.api.types.is_datetime64_any_dtype(frame.grid_time):
        frame=frame.assign(grid_time=pd.to_datetime(frame.grid_time,errors='raise'))
    if frame.duplicated(['station','grid_time']).any():raise ValueError('Duplicate paired station/time')
    if not frame.grid_time.is_monotonic_increasing:
        frame=frame.sort_values('grid_time')
    clock=pd.DatetimeIndex(frame.grid_time)
    if clock.hasnans:raise ValueError('Fixed paired cohort contains missing timestamps')
    numeric=['observed','background'] + ([] if unlocated_series else ['longitude','latitude'])
    if not np.isfinite(frame[numeric].to_numpy(float)).all():
        raise ValueError('Incomplete fixed paired cohort')
    if not unlocated_series and (frame.longitude.nunique()!=1 or frame.latitude.nunique()!=1):raise ValueError('Moving station needs a trajectory contract')
    return _paired_time_support(frame, temporal_semantics)


def _paired_time_support(frame, temporal_semantics):
    if temporal_semantics not in {'instantaneous','mean','accumulation'}:
        raise ValueError('Explicit supported paired temporal semantics required')
    if 'temporal_semantics' in frame and not frame.temporal_semantics.eq(temporal_semantics).all():
        raise ValueError('Paired temporal semantics conflict')
    if temporal_semantics!='instantaneous':
        if not {'interval_start','interval_end'}<=set(frame):
            raise ValueError('Paired interval values require explicit interval_start and interval_end verified '
                             'for both observation and background; a date label alone does not establish the accumulation window')
        clock=pd.DatetimeIndex(frame.grid_time)
        frame=frame.assign(**{name:pd.to_datetime(frame[name],errors='raise') for name in ('interval_start','interval_end')})
        starts=pd.DatetimeIndex(frame.interval_start);ends=pd.DatetimeIndex(frame.interval_end)
        widths=ends-starts
        if (starts.hasnans or ends.hasnans or (widths<=pd.Timedelta(0)).any() or len(set(widths))!=1
                or (starts[1:]<ends[:-1]).any() or not (clock.equals(starts) or clock.equals(ends))):
            raise ValueError('Paired intervals must be equal positive non-overlapping windows consistently labelled at start or end')
    return frame


def _station_plan(frame, request):
    if request.get('evaluation_protocol') == 'legacy_single_v1':
        cut = len(frame) // 2
        return dict(train_end=cut, selection_end=cut + len(frame) // 4)
    frozen = request.get('station_partitions', {}).get(str(frame.station.iloc[0]))
    minimum = station_training_minimum(request, frame.grid_time)
    if frozen is None:
        return station_partition_plan(frame.grid_time, minimum_training=minimum)
    if frozen['minimum_training'] < minimum and frozen['train_end'] < minimum:
        raise ValueError('Frozen station partition does not meet the requested algorithm training contract')
    actual = station_partition_plan(frame.grid_time, minimum_training=frozen['minimum_training'],
                                    training_through=frozen.get('training_through'),
                                    fixed_cuts=frozen.get('fixed_cuts'))
    if any(actual[key] != frozen.get(key) for key in ('times_sha256','train_end','selection_end')):
        raise ValueError('Station timestamps or boundaries changed after the preflight partition was frozen')
    actual['algorithm_minimum_training'] = minimum
    return actual


def station_baseline(frame,request):
    """Score the untouched background at the same chronological selection labels as the optimizer."""
    plan=None
    try:
        cohort=_station_cohort(frame,request['unit'],request.get('temporal_semantics','instantaneous'),
                               request.get('unlocated_series',False))
        plan=_station_plan(cohort,request)
        cut,end=plan['train_end'],plan['selection_end']
        if len(cohort)<9:
            raise ValueError(('At least nine actual times required; '+plan.get('reason','')).rstrip('; '))
        if plan.get('training_shortfall') or cut >= end or end >= len(cohort):
            raise ValueError(plan.get('reason') or 'Insufficient independent station times')
        middle=cohort.iloc[cut:end]
        difference=middle.background.to_numpy(dtype=float)-middle.observed.to_numpy(dtype=float)
        rmse=float(np.sqrt(np.mean(difference*difference)))
        mae=float(np.abs(difference).mean())
        bias=float(difference.mean())
        if not np.isfinite([rmse,mae,bias]).all():
            raise ValueError('Non-finite score on fixed paired validation cohort')
        return dict(baseline_score_status='SCORED',partition_support=plan,baseline_selection=dict(
            RMSE=rmse,MAE=mae,Bias=bias,denominator=len(middle),unit=request['unit'],
            selection_start=str(middle.grid_time.iloc[0]),selection_end=str(middle.grid_time.iloc[-1]),
            basis='pooled_fixed_chronological_selection'))
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        result=dict(baseline_score_status='UNSCORABLE',baseline_score_reason=str(error))
        if plan is not None:
            result['partition_support']=plan
        return result


def prepare(frame,variable,unit,*,temporal_semantics='instantaneous',unlocated_series=False):
    frame=_station_cohort(frame,unit,temporal_semantics,unlocated_series)
    return _prepare_fields(frame,variable,unit,temporal_semantics,unlocated_series)[:5]


def _prepare_fields(frame,variable,unit,temporal_semantics,unlocated_series,plan=None):
    if len(frame)<9:raise ValueError('At least nine actual times required; no invented validation data')
    clock=pd.DatetimeIndex(frame.grid_time)
    if plan is None:
        plan=_station_plan(frame,{})
    cut,end=plan['train_end'],plan['selection_end']
    train=frame.iloc[:cut];validation=frame.iloc[cut:end];test=frame.iloc[end:]
    fit_start=perf_counter()
    field,state,source_id=paired_bindings(frame,train,variable,unit,temporal_semantics=temporal_semantics,
                                          unlocated_series=unlocated_series)
    application=field(frame.iloc[cut:],'background')
    protocol=dict(version=VERSION,partition_support=plan,unlocated_series=unlocated_series,temporal_semantics=temporal_semantics,intervals_verified=temporal_semantics!='instantaneous',station=str(frame.station.iloc[0]),unit=unit,
        source_id=source_id,train_times=[str(t) for t in clock[:cut]],
        validation_times=[str(t) for t in clock[cut:end]],test_times=[str(t) for t in clock[end:]],
        fitted_state_sha256=hashlib.sha256(state.to_netcdf()).hexdigest(),fit_seconds=perf_counter()-fit_start,
        validation_labels_in_predictor=False,test_labels_in_predictor=False,
        scope='One-location chronological calibration; not leave-location-out or a new blind test')
    return application,state,field(validation,'observed')[variable],field(test,'observed')[variable],protocol,field,train


def partition_context(fit, query, variable, unit, *, nonnegative=None,
                      temporal_semantics='instantaneous', include_observations=False):
    """Build the same predictor inputs for discovery and execution without scoring labels."""
    from .platform_search import make_context

    if fit.empty or fit.grid_time.max()>=query.grid_time.min():
        raise ValueError('Station graph requires a separate preceding training block')
    for stage, frame in (('training', fit), ('application', query)):
        try:
            _paired_time_support(frame, temporal_semantics)
        except (ValueError, TypeError) as exc:
            raise ValueError(f'{stage}: {exc}') from exc
    def normalized(frame):
        aliases = {}
        for short, full in [('lat','latitude'), ('lon','longitude')]:
            if short in frame:
                if full in frame and not np.array_equal(frame[full], frame[short]):
                    raise ValueError('Paired station has conflicting coordinate aliases')
                aliases[full] = frame[short]
        if 'unit' in frame and not frame.unit.eq(unit).fillna(False).all():
            raise ValueError('Paired station units conflict with the requested calibration')
        return frame.assign(**aliases) if aliases else frame
    fit, query = normalized(fit), normalized(query)
    if 'split' in fit and not fit['split'].astype(str).str.strip().str.lower().eq('train').all():
        raise ValueError('Paired station calibration cannot consume protected or unverified training rows')
    if (fit.station.isna().any() or query.station.isna().any() or fit.station.nunique()!=1
            or query.station.nunique()!=1 or fit.station.iloc[0]!=query.station.iloc[0]):
        raise ValueError('Paired station training and application must identify the same station')
    axes={'latitude','longitude'}
    located=axes<=set(query.columns)
    if any(axes & set(frame.columns) for frame in (fit,query)) and not (located and axes<=set(fit.columns)):
        raise ValueError('Paired station coordinates are incomplete in training or application')
    binding_columns=['station','grid_time','background']+(['latitude','longitude'] if located else [])
    if temporal_semantics!='instantaneous':
        binding_columns+=['interval_start','interval_end']
    identity=pd.concat([fit[binding_columns],query[binding_columns]],ignore_index=True)
    _paired_time_support(identity, temporal_semantics)
    if located and not (identity.latitude.between(-90,90).fillna(False).all()
                        and identity.longitude.between(-180,180).fillna(False).all()):
        raise ValueError('Paired station coordinates must be finite geographic positions')
    if located and any(identity[axis].nunique(dropna=False)!=1 for axis in ['latitude','longitude']):
        raise ValueError('A moving station requires a trajectory contract')
    field,state,source_id=paired_bindings(identity,fit,variable,unit,temporal_semantics=temporal_semantics,unlocated_series=not located)
    data=field(query,'background')
    ref_ds,hist_ds=paired_training_datasets(field,fit,variable)
    request=dict(task='temporal',variable=variable,unit=unit,semantic_type='continuous',
                 temporal_semantics=temporal_semantics,allow_training=True,nonnegative=nonnegative,
                 parameters=dict(calibration_source_id=source_id),
                 target_times=[str(value) for value in data.time.values])
    inputs=[('primary',data),('state',state),('training_reference',ref_ds),('historical_simulation',hist_ds)]
    if include_observations:
        start = min(pd.to_datetime(query.grid_time,utc=True).min(),
                    pd.to_datetime(query.get('time',query.grid_time),utc=True).min())
        observations = paired_training_observation_table(fit,start,variable,unit)
        inputs.append(('observations',observations))
    context,_,_=make_context(inputs,request)
    return context, data


def predict_partition(graph,training,background,variable,unit,*,nonnegative=None,temporal_semantics='instantaneous',
                      measure_coverage=False):
    """Replay a proposed graph on one frozen partition; only training contains observations."""
    from ecodata.algorithms.platform_search import platform_registry
    from ecodata.algorithms.registered_graph import execute_field_graph, graph_signature
    from ecodata.core.exceptions import ValidationError
    from ecodata.evaluation.quality_gates import ResultQualityGate

    keys=['station','grid_time']
    if background.empty or background[keys].isna().any().any() or training[keys].isna().any().any():
        raise ValueError('A station graph requires nonempty application rows with identified stations and timestamps')
    if 'observed' in background:
        raise ValueError('Application data may contain background values only')
    original_index=pd.MultiIndex.from_frame(background[keys])
    training=training.assign(grid_time=pd.to_datetime(training.grid_time, errors='raise'))
    background=background.assign(grid_time=pd.to_datetime(background.grid_time, errors='raise'))
    if background.duplicated(keys).any() or training.duplicated(keys).any():
        raise ValueError('Duplicate station and timestamp in graph evaluation')
    is_nonnegative = infer_nonnegative(variable, unit=unit, explicit=nonnegative)
    registry=platform_registry()
    estimates=[]
    coverage={}
    routes={}
    for station,query in background.groupby('station',sort=False):
        query=query.sort_values('grid_time')
        fit=training[training.station==station].sort_values('grid_time')
        context, data = partition_context(
            fit, query, variable, unit, nonnegative=is_nonnegative, temporal_semantics=temporal_semantics,
            include_observations=needs_paired_training_observations([graph],(),registry))
        wanted=data[variable]
        def check_delivery(result, _graph):
            actual=result.get(variable)
            if (actual is None or set(actual.dims)!=set(wanted.dims)
                    or any(axis not in actual.coords or not np.array_equal(actual[axis],wanted[axis]) for axis in wanted.dims)):
                raise ValueError('Graph output dimensions or coordinate labels conflict with the locked station sample')
            if (actual.attrs.get('physical_variable') != wanted.attrs['physical_variable']
                    or actual.attrs.get('temporal_semantics') != temporal_semantics
                    or actual.attrs.get('spatial_semantics') != wanted.attrs['spatial_semantics']
                    or ('time_bounds' in data and ('time_bounds' not in result or not result.time_bounds.equals(data.time_bounds)))):
                raise ValueError('Graph output physical variable, station support or time interval differs from the sample')
            expected_crs, output_crs = data.attrs.get('crs'), result.attrs.get('crs')
            if expected_crs != output_crs:
                from pyproj import CRS
                if not expected_crs or not output_crs or not CRS.from_user_input(expected_crs).equals(CRS.from_user_input(output_crs)):
                    raise ValueError('Graph output CRS differs from the locked station sample')
            report=ResultQualityGate().validate(data,result,variable=variable,nonnegative=is_nonnegative,
                                                expected_output_unit=unit)
            if report['status']=='BLOCK':
                raise ValidationError('Station graph output failed: '+', '.join(
                    c['id'] for c in report['checks'] if c['status']=='BLOCK'), report)
            return report
        result,trace=execute_field_graph(graph,registry,context,auto_bridge=True,measure_coverage=measure_coverage,
                                         delivery_unit=unit,output_check=check_delivery)
        resolved=trace[-1].get('resolved_graph', graph)
        signature=graph_signature(resolved)
        if signature not in routes:
            connection=trace[-1]['connection']
            routes[signature]=dict(graph=resolved,station_count=0,route=connection['route'],
                planner=connection['planner'],selected_path=trace[-1].get('adaptation', {}).get('selected_path', []))
        routes[signature]['station_count']+=1
        if measure_coverage:
            for step in trace:
                if 'output_coverage' not in step:
                    continue
                node = step.get('graph_node', step['node'])
                row = coverage.setdefault((node, step['operation']), dict(node=node, algorithm=step['operation'],
                                                                         values=0, nonfinite=0))
                row['values'] += step['output_coverage']['values']
                row['nonfinite'] += step['output_coverage']['nonfinite']
        actual=result[variable]
        estimates.append(pd.Series(actual.transpose(*wanted.dims).values.reshape(-1),
                                  index=pd.MultiIndex.from_frame(query[keys])))
    prediction = pd.concat(estimates).reindex(pd.MultiIndex.from_frame(background[keys]))
    prediction.index=original_index
    prediction.attrs.update(requested_graph=graph, execution_routes=list(routes.values()))
    if measure_coverage:
        prediction.attrs['step_output_coverage'] = list(coverage.values())
        if len(routes)==1:
            prediction.attrs['measured_graph'] = next(iter(routes.values()))['graph']
    return prediction


def _verified_background(data, variable, unit, path, reason):
    from ecodata.evaluation.quality_gates import ResultQualityGate

    result = ResultQualityGate().validate(data, data, variable=variable, expected_output_unit=unit,
                                          nonnegative=infer_nonnegative(variable, unit=unit))
    if result["status"] == "BLOCK" or "time" not in data.coords:
        raise ValueError("Station background failed delivery structure or physical validation")
    background = data.assign_attrs(delivery_basis=reason, enhancement_recommended="false")
    temporary = path.with_suffix(".pending.nc")
    try:
        background.to_netcdf(temporary, engine="h5netcdf")
        with xr.open_dataset(temporary) as restored:
            xr.testing.assert_identical(background, restored)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def submit(inputs,request,folder,*,budget=None,seed=11,progress=None):
    from ecodata.algorithms.platform_search import parse_inputs,SearchInput,SearchValidation,DatasetReference,submit_search,BlockedSearchValidation,BlockedReference,with_frozen_graphs,platform_registry
    from ecodata.io.structures import table_frame
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    if (folder/'paired_summary.json').exists():raise ValueError('Immutable paired station request already exists')
    paired=[i for i in inputs if i.role=='paired_observations'];conditioning=[i for i in inputs if i.role=='observations']
    if len(paired)!=1 or len(conditioning)>1 or len(paired)+len(conditioning)!=len(inputs):raise ValueError('One paired target and at most one authorized observations resource required')
    update=request.get('observation_update')
    if bool(conditioning)!=bool(update):raise ValueError('Conditioning resource and explicit observation_update permission must be supplied together')
    parsed,audit=parse_inputs(inputs);frame=table_frame(next(d for r,d in parsed if r=='paired_observations'))
    policy=request.get('evaluation_protocol','blocked_confirmation_v1')
    if policy not in {'blocked_confirmation_v1','legacy_single_v1'}:raise ValueError('Unknown paired evaluation protocol')
    if 'station' not in frame:raise ValueError('Missing paired observation column: station')
    groups=frame.groupby(frame.station.astype(str),sort=True).indices
    stations=list(groups)
    if conditioning:
        allowed=table_frame(next(d for r,d in parsed if r=='observations'))
        if 'station_id' in allowed and allowed.station_id.astype(str).isin(stations).any():
            raise ValueError('Conditioning resource contains an evaluated target station; batch resources must exclude every target')
    budget=paired_search_budget(len(stations),len(frame),budget)
    started=perf_counter()
    results=[]
    scorable=[]
    if progress:
        progress(f"正在计算 {len(stations)} 个站点的原始背景评分")
    for index,station in enumerate(stations):
        row=dict(station=station,**station_baseline(frame.iloc[groups[station]],request))
        if progress and row.get('partition_support',{}).get('ready') is False:
            progress(f"站点 {station} 仅可试用：{row['partition_support']['reason']}")
        if row['baseline_score_status']=='SCORED':
            scorable.append(index)
        results.append(row)
    coverage=dict(stations=len(stations),scored=len(scorable),unscorable=len(stations)-len(scorable))
    # Publish real scores before any potentially long-running external kernel starts.
    baseline_path=folder/'station_baselines.json'
    pending=NamedTemporaryFile(mode='w',encoding='utf-8',dir=folder,delete=False)
    temporary=Path(pending.name)
    try:
        with pending as stream:
            json.dump(dict(baseline_coverage=coverage,stations=results),stream,ensure_ascii=False)
        temporary.replace(baseline_path)
    finally:
        temporary.unlink(missing_ok=True)
    for row in results:
        if row['baseline_score_status']=='SCORED':
            row.update(status='BUDGET_STOP',error='No available paired mutation search slot')
        else:
            row.update(status='BLOCKED',error=row['baseline_score_reason'])
    slots=station_search_slots(len(scorable),budget)
    if progress:
        progress(f"背景评分已完成：{len(scorable)}/{len(stations)} 个站点可评分；已分配 {len(slots)} 个变异试跑名额")
    mutation_started=perf_counter()
    for slot,position in enumerate(slots):
        index=scorable[position]
        station=stations[index]
        remaining=budget['wall_seconds']-(perf_counter()-mutation_started)
        if remaining<=0:
            results[index].update(error='Paired mutation search time exhausted after baseline scoring')
            continue
        local_budget={k:int(v)//len(slots) for k,v in budget.items() if k!='wall_seconds'}
        local_budget['wall_seconds']=remaining/(len(slots)-slot)
        baseline_path_for_station = None
        try:
            unlocated=request.get('unlocated_series',False)
            temporal_sem=request.get('temporal_semantics','instantaneous')
            cohort=_station_cohort(frame.iloc[groups[station]],request['unit'],temporal_sem,unlocated)
            data,state,reference,held,protocol,field,train_slice=_prepare_fields(
                cohort,request['variable'],request['unit'],temporal_sem,unlocated,results[index]['partition_support'])
            local=folder/f'station-{index+1}';local.mkdir()
            if request.get("station_source_provenance"):
                data.attrs["source_provenance"] = json.dumps(request["station_source_provenance"], ensure_ascii=False)
            baseline_path_for_station = _verified_background(data, request["variable"], request["unit"],
                                                              local/"baseline_product.nc", "ENHANCEMENT_FAILED")
            if update:
                if not request.get('background_product'):raise ValueError('Explicit background product required for collocated observation-state update')
                data.attrs['background_product']=request['background_product']
                protocol['observation_update']=dict(update,reference_used=False,forecast_latency_verified=False)
            save(local/'paired_protocol.json',protocol)
            state.to_netcdf(local/'fit_state.nc',engine='h5netcdf')
            reference.attrs['split']='search_validation'
            validation=(BlockedSearchValidation if policy=='blocked_confirmation_v1' else SearchValidation)(reference,request['variable'])
            independent=(BlockedReference if policy=='blocked_confirmation_v1' else DatasetReference)(held,request['variable'],role='independent_validation')
            source_id=protocol['source_id']
            ref_ds,hist_ds=paired_training_datasets(field,train_slice,request['variable'])
            is_nonnegative=infer_nonnegative(request['variable'],unit=request['unit'],explicit=request.get('nonnegative'))
            application=dict(task='temporal',variable=request['variable'],unit=request['unit'],semantic_type='continuous',
                temporal_semantics=temporal_sem,nonnegative=is_nonnegative,spatial_semantics='point',allow_training=True,soft_guidance=False,
                mutation_control='random',require_mutation_execution=True,search_stopping=dict(enabled=False,evidence='Bounded integration; no calibrated stopping threshold'),initial_proposal_limit=min(64,max(1,local_budget['proposal_limit']//2)),
                target_times=[str(t) for t in data.time.values],
                parameters=dict(reference_support='fixed_finite_reference',require_complete_output=True,calibration_source_id=source_id),
                application_contract=dict(id='paired_station_calibration',version=VERSION,field=request['variable'],
                    unit=request['unit'],semantic_type='continuous',valid_range=None,issues=[],
                    evidence='Explicit paired units and isolated chronological fitting; unlocated series, no spatial claim' if unlocated else 'Explicit paired units, real nearest-grid station support and isolated chronological fitting'))
            if request.get('recommendation_isolation'):
                application['recommendation_isolation']=request['recommendation_isolation']
            if request.get('review_risk_limits'):
                application['review_risk_limits']=request['review_risk_limits']
            if update:application['parameters']['observation_state_update']=dict(update,excluded_station_ids=stations)
            if policy=='legacy_single_v1':application['review_policy']='legacy_v1'
            compiled=[]
            for recipe in request.get('recommended_recipes',[]):
                if recipe.get('scope',{}).get('variable')!=request['variable']:raise ValueError('Recommendation variable mismatch')
                steps=[]
                for operation in recipe['steps']:
                    if operation in {'units.harmonize','format.normalize','station.time.exact','station.time.nearest','station.grid.nearest'}:continue
                    # This adapter supplies a single background for masked
                    # periods. Observation fallback is not a unary graph node.
                    if request.get('station_two_stage') and operation=='fusion.series_missing_fallback':continue
                    steps.append('bias.prior_series_affine' if operation=='station.bias.holdout' else operation)
                if steps:compiled.append(dict(recipe,steps=steps))
            if compiled:application['recommended_recipes']=compiled
            application=with_frozen_graphs(application,request.get('recommended_graphs'))
            application['continue_proposal_search'] = True
            resume_plan = request.get('station_search_resume_plans', {}).get(str(station))
            if resume_plan:
                application['resume_candidate_plan'] = resume_plan
            application_bytes=bytes(data.to_netcdf(engine='h5netcdf'))
            (local/'application_input.nc').write_bytes(application_bytes)
            resources=[SearchInput('background.nc','primary',application_bytes),
                       SearchInput('fit_state.nc','state',bytes(state.to_netcdf(engine='h5netcdf'))),
                       SearchInput('training_reference.nc','training_reference',bytes(ref_ds.to_netcdf(engine='h5netcdf'))),
                       SearchInput('historical_simulation.nc','historical_simulation',bytes(hist_ds.to_netcdf(engine='h5netcdf')))]
            if conditioning:
                resource=conditioning[0];resources.append(resource)
                stored=local/('conditioning_input'+Path(resource.filename).suffix)
                stored.write_bytes(resource.content)
                save(local/'conditioning_resource.json',dict(filename=resource.filename,role=resource.role,path=stored.name,
                    metadata=resource.metadata,sha256=hashlib.sha256(resource.content).hexdigest()))
            elif needs_paired_training_observations(
                    [option['graph'] for option in application.get('recommended_graphs',())],
                    compiled,platform_registry()):
                first_scored = cohort.iloc[len(train_slice):]
                start=min(pd.to_datetime(first_scored.grid_time,utc=True).min(),
                          pd.to_datetime(first_scored.get('time',first_scored.grid_time),utc=True).min())
                observations = paired_training_observation_table(train_slice,start,
                                                                  request['variable'],request['unit'])
                filename='retained_station_training.nc'
                content=bytes(observations.to_netcdf(engine='h5netcdf'))
                resources.append(SearchInput(filename,'observations',content))
                save(local/'training_observation_binding.json',dict(
                    filename=filename,role='observations',split='train',source='paired_training_reference',
                    station=str(station),records=observations.sizes['record'],unit=request['unit'],
                    clock_basis=observations.attrs['observation_clock_basis'],
                    qc_flag_preserved='qc_flag_source' in observations,
                    sha256=hashlib.sha256(content).hexdigest()))
            result=submit_search(resources,application,lambda d:independent(d.sel(time=held.time)),local/'search',
                budget=local_budget,seed=seed+index,progress=progress,validation=validation)
            result.update(baseline_score_status='SCORED',baseline_selection=results[index]['baseline_selection'])
            baseline=independent(data.sel(time=held.time))
            final=result.get('independent_evaluation')
            if policy=='blocked_confirmation_v1' and result.get('best') and final is not None:
                from ecodata.evaluation.blocked_confirmation import review
                selection_baseline={**result['baseline_selection'],**validation(data)}
                best=result['best']
                gate=review(best['metrics'],selection_baseline,final,baseline,
                    quality_pass=best['quality']['status']=='PASS',risk_limits=request.get('review_risk_limits'),
                    require_stable_gain=not (request.get('accept_declared_block_risk') is True
                                             and request.get('review_risk_limits')))
                from .precipitation_response import amount, enforce_response
                if amount(request['variable'], temporal_sem):
                    with xr.open_dataset(result['product']) as candidate:
                        enforce_response(gate,candidate,data,[reference,held],request['variable'])
                if result['status']!='PASS':
                    gate.update(status='SEARCH_INCOMPLETE',recommended=False,search_status=result['status'])
                isolation=request.get('recommendation_isolation')
                if resume_plan:
                    isolation=dict(status='INSUFFICIENT',reason='继续开发搜索需要新的独立确认时段才可正式推荐')
                from ecodata.evaluation.blocked_confirmation import apply_recommendation_isolation
                apply_recommendation_isolation(gate,isolation)
                if request.get('reference_basis'):
                    gate.update(reference_basis=request['reference_basis'],accuracy_recommended=False)
                save(local/'recommendation_review.json',gate)
                result.update(recommendation_review=gate,baseline_selection=selection_baseline,
                    candidate_product=result['product'],candidate_frozen_before_confirmation=True,
                    evaluation_protocol=policy,delivery_policy='Baseline unless frozen candidate passes one-shot review; no alternative search on confirmation')
                if not gate['recommended']:
                    # Explicit conservative delivery, not a new selection on
                    # confirmation labels. The searched candidate stays intact.
                    source=next((r for r in result['source_baselines'] if r['key']=='s0' and r['status']=='ELIGIBLE_OUTPUT'),None)
                    if source is None:raise ValueError('No quality-accepted baseline for conservative delivery')
                    path = _verified_background(data, request["variable"], request["unit"],
                                                local/"baseline_product.nc", gate["status"])
                    result.update(product=str(path),delivered_graph=dict(key='s0',records=dict(s0=dict(operation='source',parents=[],parameters=dict(source='source0')))),
                        delivered_best=source,delivery_status='BASELINE_RETAINED',delivered_confirmation=baseline)
                else:
                    result.update(delivered_graph=dict(key=best['key'],records=json.loads((local/'search/graphs.json').read_text(encoding='utf8'))),
                        delivered_best=best,delivery_status='ENHANCEMENT_RECOMMENDED',delivered_confirmation=final)
            if request.get('recommendation_isolation'):
                result['recommendation_isolation']=request['recommendation_isolation']
            if resume_plan:
                result['recommendation_isolation']=dict(status='INSUFFICIENT',reason='继续开发搜索后需要新的独立确认时段')
            coverage_file=local/'search/search_coverage.json'
            if coverage_file.is_file():
                result['search_coverage']=json.loads(coverage_file.read_text(encoding='utf8'))
            result.update(station=station,paired_protocol=protocol,baseline_final=baseline,
                effect_confirmation='NOT_CONFIRMED' if final is None or final['RMSE']>=baseline['RMSE'] else 'LOCAL_FINAL_GAIN_ONLY',
                product_scope='Unlocated time-series predictions; no inferred geography or simulator execution' if request.get('unlocated_series') else 'Predictions at actual station; native grid writeback and simulator execution not performed')
            from ecodata.evaluation.blocked_confirmation import mutation_acceptance
            result['post_mutation_acceptance']=mutation_acceptance(result,local/'search')
            save(local/'search/post_mutation_acceptance.json',result['post_mutation_acceptance'])
            save(local/'result.json',result)
            save(local/'search/summary.json',result)
            if result.get('recommendation_review'):save(local/'search/recommendation_review.json',result['recommendation_review'])
            results[index]=result
        except Exception as exc:
            # An optional station search cannot erase baseline receipts from the rest of the batch.
            import traceback

            failure = dict(error=str(exc) or type(exc).__name__, error_type=type(exc).__name__,
                           traceback=traceback.format_exc(), details=getattr(exc, "details", {}),
                           sources=request.get("station_source_provenance", ()))
            results[index].update(status="BLOCKED", error=failure["error"], error_type=failure["error_type"],
                                  enhancement_failure=failure)
            if baseline_path_for_station:
                results[index].update(product=str(baseline_path_for_station), delivery_status="BASELINE_RETAINED",
                    delivered_graph=dict(key="s0", records={"s0": dict(operation="source", parents=[],
                                                                      parameters=dict(source="source0"))}))
    result=dict(service='PlatformSearch/PairedStationMutation',stations=results,inputs=audit,
        seconds=perf_counter()-started,budget=budget,baseline_coverage=coverage,station_baselines=str(baseline_path),test_used_for_selection=False,
        status='PASS' if results and all(r.get('status')=='PASS' for r in results) else 'PARTIAL_OR_BLOCKED')
    save(folder/'paired_summary.json',result)
    return result
