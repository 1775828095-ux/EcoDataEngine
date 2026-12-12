"""Single-time WRF surface-temperature gap filling with spatial holdouts."""
from contextlib import ExitStack
from hashlib import file_digest, sha256
from itertools import product
from pathlib import Path, PurePosixPath
import json
import re
import ssl
from zipfile import ZipFile, is_zipfile

import certifi
import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree

from ecodata.algorithms.spatial_selection_protocol import error_metrics
from ecodata.evaluation.blocked_confirmation import block_error_change

TOOL = "wrf_station_gap"
LABEL = "WRF 多站同时段气温补缺"
STAGE = "wrf_station_gap_recommendation"
POLICY_NAME = "wrf_station_gap_policy.json"
DOMAINS = {"neighbors": (4, 8, 16), "power": (1, 2),
           "lapse_k_per_km": (0., 3.25, 6.5), "strength": (.5, .75, 1.)}
CATALOG = {
    "wrf_grid": ("WRF T2 双线性插值（网格单源）", ()),
    "station_idw": ("站点反距离插值（站点单源）", ("neighbors", "power", "lapse_k_per_km")),
    "wrf_height": ("WRF 双线性插值＋海拔订正", ("lapse_k_per_km",)),
    "wrf_residual": ("WRF 双线性插值＋邻站残差", ("neighbors", "power", "strength")),
    "wrf_height_residual": ("WRF 双线性插值＋海拔订正＋邻站偏差订正",
                            ("neighbors", "power", "lapse_k_per_km", "strength")),
}
SINGLE = ("wrf_grid", "station_idw", "wrf_height")
COLUMNS = {"station_id", "report_index", "time_utc", "platform", "latitude", "longitude",
           "elevation_m", "temperature_K", "temperature_K_qc"}
SEED = 42
BLOCK_M = 240_000
MIN_DISTANCE_M = 20_000
MAX_ROUNDS = 4
WEB_POLICY_STAGE = "wrf_station_gap_web_policy"


def discover(scan):
    """Locate a unique grid and station table by their input contracts."""
    from netCDF4 import Dataset
    from .file_tools import selected
    from .scan import safe

    root = scan.get("path")
    if root is None:
        return None
    root = Path(root)
    locators = {item["path"] for item in scan.get("directory_members", {}).values()}
    paths = [root] if root.is_file() else [Path(item[0]) for item in scan.get("signature", ())]
    for path in paths:
        prefix = path.relative_to(root).as_posix() if root.is_dir() else ""
        if prefix:
            locators.add(prefix)
        if path.suffix.casefold() == ".zip" and is_zipfile(path):
            with ZipFile(path) as archive:
                for member in archive.infolist():
                    if not member.is_dir() and safe(member.filename):
                        locators.add(f"{prefix}!/{member.filename}" if prefix else member.filename)

    def matching(suffixes, is_grid):
        candidates = sorted(path for path in locators if PurePosixPath(path).suffix.casefold() in suffixes)
        if len(candidates) > 64:
            return []
        compatible = []
        for locator in candidates:
            try:
                with selected(root, locator, max_leaf_bytes=64*1024**2,
                              prefix_bytes=None if is_grid else 8192) as (path, _, _):
                    if is_grid:
                        with Dataset(path) as grid:
                            usable = bool(getattr(grid, 'analysis_time_utc', None)) and {
                                'T2', 'HGT', 'x', 'y', 'latitude', 'longitude'} <= grid.variables.keys()
                    else:
                        usable = COLUMNS <= set(pd.read_csv(path, nrows=0).columns)
                    if usable:
                        compatible.append(locator)
            except (OSError, ValueError, RuntimeError):
                continue
        return compatible

    grids = matching({'.nc', '.nc4', '.netcdf'}, True)
    stations = matching({'.csv'}, False)
    policies = sorted(path for path in locators if PurePosixPath(path).name.casefold() == POLICY_NAME)
    def distinct(candidates):
        if len(candidates) < 2:
            return candidates
        by_content = {}
        for locator in candidates:
            with selected(root, locator, max_leaf_bytes=64*1024**2) as (path, _, _):
                with path.open('rb') as stream:
                    fingerprint = file_digest(stream, 'sha256').hexdigest()
            by_content.setdefault(fingerprint, locator)
        return list(by_content.values())
    grids, stations = distinct(grids), distinct(stations)
    if len(grids) != 1 or len(stations) != 1:
        return None
    return dict(grid=grids[0], stations=stations[0], policy_files=policies)


def read_policy(policy):
    if policy is None:
        return None
    required = {"min_mae_gain_k", "max_block_mae_increase_k", "basis"}
    if not isinstance(policy, dict) or set(policy) != required:
        raise ValueError("WRF 验收声明须包含 min_mae_gain_k、max_block_mae_increase_k 和 basis。")
    if (not isinstance(policy["basis"], str) or not policy["basis"].strip()
            or len(policy["basis"]) > 800):
        raise ValueError("WRF 温度退化限度需要预先声明业务依据。")
    for key in required - {"basis"}:
        value = policy[key]
        if type(value) not in (int, float) or not np.isfinite(value) or value < 0:
            raise ValueError(f"{key} 须为有限非负数，单位 K。")
    if policy["min_mae_gain_k"] <= 0:
        raise ValueError("整体 MAE 最小改善必须大于零。")
    return dict(policy)


def verify_public_quote(url, quote, api_key):
    from urllib.request import HTTPSHandler, Request, build_opener
    from .service import NoRedirect

    request = Request("https://api.deepseek.com/v1/tools/fetch",
                      data=json.dumps({"url": url}).encode("utf-8"),
                      headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"})
    opener = build_opener(NoRedirect(), HTTPSHandler(context=ssl.create_default_context(cafile=certifi.where())))
    with opener.open(request, timeout=15) as response:
        payload = json.loads(response.read(2_000_000))
    content = payload.get("content") if isinstance(payload, dict) else None
    return isinstance(content, str) and " ".join(quote.split()) in " ".join(content.split())


def resolve_policy(declaration, api_key, mock, progress, receipts):
    explicit = read_policy(declaration)
    if explicit is not None:
        return dict(explicit, origin="declared")
    default = dict(min_mae_gain_k=0., max_block_mae_increase_k=None, basis=None,
                   origin="no_applicable_local_limit")
    if not api_key or mock:
        return dict(default, search_status="SKIPPED_SIMULATION" if mock else "SKIPPED_NO_API_KEY")

    from urllib.parse import urlsplit
    from . import service

    request = service.preview(dict(stage=WEB_POLICY_STAGE, variable="2 m air temperature",
        use="retrospective multi-station gap filling, spatial holdout",
        local_metric="spatial-block MAE of fusion minus the strongest single-source comparator",
        required_evidence="A normative numerical limit that directly applies to this use and metric."))
    if progress:
        progress("本次未声明局部限度，正在通过 DeepSeek 联网查询是否有直接适用的规范。")
    try:
        answer = service.send(request, request.digest, api_key=api_key, on_progress=progress,
                              on_receipt=receipts.append)
        url = answer.get("source_url")
        quote = answer.get("quote")
        basis = answer.get("applicability")
        value = answer.get("max_block_mae_increase_k")
        steps = answer.get("server_tool_calls", [])
        opened = {call.get("page", {}).get("url")
                  for step in steps for call in step.get("calls", [])
                  if call.get("status") == "completed" and call.get("page")}
        cited = {row.get("url_citation", {}).get("url") for row in answer.get("citations", [])}
        source = urlsplit(url) if isinstance(url, str) and len(url) <= 8192 else None
        official = bool(source and source.scheme == "https" and not (source.username or source.password)
                        and (source.hostname or "").endswith(
                            (".gov", ".gov.cn", ".gov.uk", ".gc.ca", ".int", ".europa.eu")))
        if (official and url in opened and url in cited and isinstance(quote, str)
                and 0 < len(quote) <= 800 and isinstance(basis, str) and basis.strip()
                and type(value) in (int, float) and np.isfinite(value) and value >= 0):
            numbers = re.findall(r"(\d+(?:\.\d+)?)\s*(?:°\s*[Cc]|℃|K\b)", quote)
            metric = re.search(r"\bmae\b|mean absolute error|平均绝对误差", quote, re.I)
            comparison = re.search(r"increas|degrad|relative|增量|退化|相对", quote, re.I)
            if (metric and comparison and len(numbers) == 1 and float(numbers[0]) == value
                    and verify_public_quote(url, quote, api_key)):
                return dict(default, max_block_mae_increase_k=value, basis=basis[:800],
                            origin="cited_public_limit", source_url=url, quote=quote)
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as error:
        return dict(default, search_status="UNAVAILABLE", search_reason=str(error))
    return dict(default, search_status="NO_APPLICABLE_CITED_LIMIT")


def align(grid_path, observations_path):
    from netCDF4 import Dataset

    with Dataset(grid_path) as grid:
        names = {"x", "y", "latitude", "longitude", "T2", "HGT"}
        if not names <= grid.variables.keys() or not getattr(grid, "analysis_time_utc", None):
            raise ValueError("WRF 单时刻网格缺少 T2、HGT、空间坐标或 analysis_time_utc。")
        clock = pd.Timestamp(grid.analysis_time_utc)
        if clock.tz is None:
            raise ValueError("WRF 分析时刻须有明确时区。")
        clock = clock.tz_convert("UTC")
        def values(name):
            return np.ma.asarray(grid[name][:], dtype=float).filled(np.nan)
        if any(getattr(grid[k], "units", "").strip() != unit
               for k, unit in {"T2": "K", "HGT": "m", "x": "m", "y": "m"}.items()):
            raise ValueError("本路线需要 T2 为 K、HGT 和投影轴为 m。")
        mapping = getattr(grid["T2"], "grid_mapping", "")
        if mapping not in grid.variables or grid["HGT"].grid_mapping != mapping:
            raise ValueError("T2 和 HGT 需要相同且明确的 CF 投影。")
        projection = CRS.from_cf({key: grid[mapping].getncattr(key) for key in grid[mapping].ncattrs()})
        if not projection.is_projected or any(axis.unit_conversion_factor != 1 for axis in projection.axis_info):
            raise ValueError("WRF 站点距离须在明确的米制投影下计算。")
        transform = Transformer.from_crs("EPSG:4326", projection, always_xy=True)
        x, y = values("x"), values("y")
        if (x.ndim != 1 or y.ndim != 1 or min(len(x), len(y)) < 2
                or any(not np.isfinite(axis).all() or not (np.diff(axis) > 0).all() for axis in (x, y))):
            raise ValueError("WRF 投影网格需要有限且递增的 x/y 轴。")
        if any(grid[key].dimensions != ("y", "x") for key in ("T2", "HGT", "latitude", "longitude")):
            raise ValueError("本路线只接已声明单时刻的二维 T2/HGT 网格。")
        ax, ay = transform.transform(values("longitude"), values("latitude"))
        if not (np.allclose(ax, x[None, :], atol=5., rtol=0)
                and np.allclose(ay, y[:, None], atol=5., rtol=0)):
            raise ValueError("WRF 投影与文件的经纬度不一致。")
        interpolation = {
            name: RegularGridInterpolator((y, x), values(field), bounds_error=False)
            for name, field in (("grid_temperature_k", "T2"), ("grid_elevation_m", "HGT"))
        }

    rows = pd.read_csv(observations_path, dtype={"station_id": "string"}, usecols=lambda name: name in COLUMNS)
    if not COLUMNS <= set(rows):
        raise ValueError("站点表缺字段：" + "、".join(sorted(COLUMNS - set(rows))))
    diagnostics = {"total_reports": len(rows), "analysis_time_utc": clock.isoformat(),
                   "projection_wkt": projection.to_wkt(),
                   "matching_window_seconds": 900, "task_mode": "retrospective_same_time_gap_filling"}
    raw_time = rows["time_utc"].str.replace("_", "T", regex=False)
    times = pd.to_datetime(raw_time, utc=True, errors="coerce", format="mixed")
    rows["time_offset_seconds"] = (times - clock).dt.total_seconds()
    rows["distance_seconds"] = rows["time_offset_seconds"].abs()
    for name in ("longitude", "latitude", "elevation_m", "temperature_K", "temperature_K_qc", "report_index"):
        rows[name] = pd.to_numeric(rows[name], errors="coerce")
    rows = rows[rows.platform.isin(["FM-12 SYNOP", "FM-15 METAR"])
                & rows.distance_seconds.le(900) & rows.station_id.fillna("").str.strip().ne("")
                & rows.latitude.between(-90, 90) & rows.longitude.between(-180, 180)
                & np.isfinite(rows.elevation_m)].copy()
    rows["x"], rows["y"] = transform.transform(rows.longitude.to_numpy(), rows.latitude.to_numpy())
    rows = rows[rows.x.between(x[0], x[-1]) & rows.y.between(y[0], y[-1])].copy()
    for name, interpolator in interpolation.items():
        rows[name] = interpolator(rows[["y", "x"]].to_numpy())
    rows = rows[np.isfinite(rows[list(interpolation)]).all(axis=1)].copy()
    diagnostics["covered_reports"] = len(rows)
    rows["qc_usable"] = rows.temperature_K_qc.eq(0) & rows.temperature_K.between(180, 340)
    diagnostics["covered_qc_usable_reports"] = int(rows.qc_usable.sum())
    rows[["cell_x", "cell_y"]] = (rows[["x", "y"]] / 5_000).round().astype(int)
    rows = (rows.sort_values(["qc_usable", "distance_seconds", "report_index"],
                            ascending=[False, True, True], kind="stable")
            .drop_duplicates("station_id").drop_duplicates(["cell_x", "cell_y"])
            .sort_values(["distance_seconds", "report_index"], kind="stable").reset_index(drop=True))
    return rows, diagnostics


def partition(rows):
    valid = rows.qc_usable.to_numpy()
    block_xy = np.floor(rows[["x", "y"]].to_numpy() / BLOCK_M).astype(int)
    blocks, ids = np.unique(block_xy[valid], axis=0, return_inverse=True)
    if len(blocks) < 15:
        raise ValueError(f"独立空间分块不足：仅 {len(blocks)} 个有实测的块，开发及最终验证各需至少三个。")
    order = np.random.default_rng(SEED).permutation(len(blocks))
    count = len(order) // 5
    roles = np.full(len(rows), "gap", dtype=object)
    roles[valid] = np.select([np.isin(ids, order[:count]), np.isin(ids, order[count:2 * count])],
                             ["final", "development"], default="training")
    block_keys = [f"{x}/{y}" for x, y in block_xy]
    return roles, np.array(block_keys)


def neighbors_for(xy, training):
    tree = cKDTree(xy[training])
    excluded = tree.query_ball_point(xy, MIN_DISTANCE_M, return_length=True)
    pool = len(training) - excluded
    # Extend the query only by the excluded prefix; never build a full distance matrix.
    width = min(len(training), int(excluded.max()) + max(DOMAINS["neighbors"]))
    distance, index = tree.query(xy, k=np.arange(1, width + 1))
    distance[distance <= MIN_DISTANCE_M] = np.inf
    keep = np.argsort(distance, axis=1, kind="stable")[:, :max(DOMAINS["neighbors"])]
    return training[np.take_along_axis(index, keep, axis=1)], np.take_along_axis(distance, keep, axis=1), pool


def recipe(method, **parameters):
    return method, tuple(sorted(parameters.items()))


def fixed_controls(available):
    yield recipe("wrf_grid")
    for lapse in (3.25, 6.5):
        yield recipe("wrf_height", lapse_k_per_km=lapse)
    for k, p, lapse in product(available, DOMAINS["power"], DOMAINS["lapse_k_per_km"]):
        yield recipe("station_idw", neighbors=k, power=p, lapse_k_per_km=lapse)
    if available:
        # Nominal comparison settings. Fusion delivery requires a separate AI nomination.
        shared = dict(neighbors=min(available, key=lambda k: abs(k - 8)), power=2, strength=1.)
        yield recipe("wrf_residual", **shared)
        yield recipe("wrf_height_residual", lapse_k_per_km=6.5, **shared)


def predict(spec, rows, ids, distance, targets):
    method, params = spec
    params = dict(params)
    lapse = params.get("lapse_k_per_km", 0.) / 1_000
    height = rows.elevation_m.to_numpy()
    raw = rows.grid_temperature_k.to_numpy()
    background = raw - lapse * (height - rows.grid_elevation_m.to_numpy())
    if method in {"wrf_grid", "wrf_height"}:
        return background[targets]
    k = params["neighbors"]
    if ids.shape[1] < k:
        return np.full(len(targets), np.nan)
    near, km = ids[targets, :k], distance[targets, :k] / 1_000
    weights = 1 / km ** params["power"]
    supported = np.isfinite(km).all(axis=1)
    totals = weights.sum(axis=1, keepdims=True)
    np.divide(weights, totals, out=weights, where=totals > 0)
    observed = rows.temperature_K.to_numpy()[near]
    if method == "station_idw":
        corrected = observed + lapse * (height[near] - height[targets, None])
        estimate = (weights * corrected).sum(axis=1)
    else:
        residual = observed - background[near]
        estimate = background[targets] + params["strength"] * (weights * residual).sum(axis=1)
    return np.where(supported, estimate, np.nan)


def scored(values, observed, blocks):
    metrics = error_metrics(values, observed)
    entries = {str(key): error_metrics(values[blocks == key], observed[blocks == key])
               for key in np.unique(blocks)}
    return dict(metrics=metrics, blocks=entries)


def compare(score, baseline, policy, *, phase="selection"):
    from ecodata.evaluation.blocked_confirmation import trial_range

    rows = [dict(block=key, candidate=value, baseline=baseline["blocks"][key])
            for key, value in score["blocks"].items()]
    blocks = trial_range(rows, phase=phase)
    for block in blocks["blocks"]:
        block["mae_change_k"] = block["candidate"]["MAE"] - block["baseline"]["MAE"]
    gain = baseline["metrics"]["MAE"] - score["metrics"]["MAE"]
    worst = max(row["mae_change_k"] for row in blocks["blocks"])
    result = dict(mae_gain_k=gain, **block_error_change(score["metrics"], baseline["metrics"]),
                  worst_block_mae_increase_k=worst, range_comparison=blocks)
    minimum = policy["min_mae_gain_k"]
    limit = policy["max_block_mae_increase_k"]
    result.update(overall_ok=gain > 0 and gain >= minimum,
                  local_ok=limit is None or worst <= limit, local_limit_applied=limit is not None)
    return result


def development_feedback(comparison):
    blocks = comparison["range_comparison"]["blocks"]
    ordered = sorted(blocks, key=lambda row: row["mae_change_k"])

    def summarize(row):
        return dict(block=row["block"], sample_count=row["candidate"]["count"],
                    mae_change_k=round(row["mae_change_k"], 4),
                    candidate_bias_k=round(row["candidate"]["Bias"], 4),
                    baseline_bias_k=round(row["baseline"]["Bias"], 4))

    evidence = {key: value for key, value in comparison.items() if key != "range_comparison"}
    evidence["range_comparison"] = dict(
        measured_blocks=len(blocks), degraded_blocks=sum(row["mae_change_k"] > 0 for row in blocks),
        improved_blocks=sum(row["mae_change_k"] < 0 for row in blocks),
        blocks=[summarize(row) for row in [*ordered[:2], *ordered[max(2, len(ordered) - 4):]]])
    return evidence


def report_spec(spec):
    return dict(method=spec[0], parameters=dict(spec[1]))


def sample_training(rows, roles, blocks, pool):
    training = np.flatnonzero(roles == "training")
    group = pd.DataFrame(dict(index=training, block=blocks[training],
                              elevation=rows.elevation_m.iloc[training].to_numpy()))
    group = group.sort_values(["block", "elevation"], kind="stable")
    grouped = [frame.index.to_numpy() for _, frame in group.groupby("block", sort=True)]
    # One spatial block contributes at most one row until the others contribute.
    from .sampling_plan import distributed
    chosen = [group.loc[grouped[i][len(grouped[i]) // 2], "index"]
              for i in distributed(range(len(grouped)), 24)]
    names = ["temperature_K", "grid_temperature_k", "elevation_m",
             "grid_elevation_m", "time_offset_seconds"]
    out = rows.iloc[chosen][names].round(3).copy()
    out["available_training_neighbors"] = pool[chosen]
    return out.to_dict("records")


def training_block_evidence(rows, training, blocks):
    sample = rows.iloc[training]
    bias = sample.grid_temperature_k - sample.temperature_K
    height = sample.elevation_m - sample.grid_elevation_m
    grouped = pd.DataFrame(dict(bias=bias.to_numpy(), height=height.to_numpy(), block=blocks[training]))
    medians = grouped.groupby("block")[["bias", "height"]].median()
    return dict(station_count=len(sample), block_count=len(medians),
                grid_minus_station_bias_k=medians.bias.quantile([.1, .5, .9]).round(3).tolist(),
                station_minus_grid_height_m=medians.height.quantile([.1, .5, .9]).round(1).tolist(),
                quantiles=[.1, .5, .9],
                blocks_with_positive_grid_bias=int((medians.bias > 0).sum()),
                blocks_with_negative_grid_bias=int((medians.bias < 0).sum()))


def offered_catalogue(available):
    return [dict(method=key, description=label,
                 parameter_domains={name: list(available if name == "neighbors" else DOMAINS[name])
                                    for name in fields})
            for key, (label, fields) in CATALOG.items() if available or "neighbors" not in fields]


def proposals(reply, available):
    if not isinstance(reply, dict) or not isinstance(reply.get("proposals"), list):
        raise ValueError("DeepSeek 未提供可执行候选列表。")
    for item in reply["proposals"][:4]:
        if not isinstance(item, dict):
            continue
        method, params = item.get("method"), item.get("parameters")
        if not isinstance(method, str) or method not in CATALOG or not isinstance(params, dict):
            continue
        fields = CATALOG[method][1]
        if set(fields) != set(params):
            continue
        values = []
        for key in fields:
            domain = available if key == "neighbors" else DOMAINS[key]
            options = params[key] if isinstance(params[key], list) else [params[key]]
            if not options or any(type(x) not in (int, float) or x not in domain for x in options):
                break
            values.append(tuple(dict.fromkeys(options)))
        else:
            reason = item.get("reason")
            from itertools import islice
            for combination in islice(product(*values), 12):
                yield recipe(method, **dict(zip(fields, combination))), reason[:800] if isinstance(reason, str) else ""


def select(candidates, methods):
    return min((spec for spec in candidates if spec[0] in methods),
               key=lambda spec: (candidates[spec]["metrics"]["MAE"], spec), default=None)


def qualified(result):
    return result.get("overall_ok") is True and result.get("local_ok") is True


def public_inputs(scan, task):
    """Data adapter only: preserve native alignment and coordinate-only partitions."""
    import xarray as xr
    from .file_tools import selected
    from .scan import assert_current
    from ecodata.algorithms.platform_search import SearchInput
    assert_current(scan)
    with ExitStack() as readers:
        paths=[readers.enter_context(selected(scan['path'],task[name]))[0] for name in ('grid','stations')]
        fingerprints=[sha256(path.read_bytes()).hexdigest() for path in paths]
        rows,inventory=align(*paths)
    roles,blocks=partition(rows)
    clock=pd.DatetimeIndex([pd.Timestamp(inventory['analysis_time_utc']).tz_convert('UTC').tz_localize(None)])
    variable='air_temperature'; ids=rows.station_id.astype(str).to_numpy()
    coordinates=dict(time=clock,point=ids,lat=('point',rows.latitude.to_numpy()),lon=('point',rows.longitude.to_numpy()))
    attrs=dict(units='K',physical_variable=variable,physical_definition='2 m air temperature',
        temporal_semantics='instantaneous',spatial_semantics='grid_estimate',data_kind='continuous')
    background=xr.Dataset({variable:(('time','point'),rows.grid_temperature_k.to_numpy()[None,:])},
        coords=coordinates,attrs=dict(crs='EPSG:4326',source_id='wrf:'+fingerprints[0],
        alignment_evidence='CF projection checked; native projected bilinear sampling; observations within 900 seconds of explicit UTC analysis'))
    background[variable].attrs=attrs
    terrain=xr.Dataset({'surface_altitude':(('time','point'),rows.elevation_m.to_numpy()[None,:])},
        coords=coordinates,attrs=dict(crs='EPSG:4326',source_id='station-altitude:'+fingerprints[1]))
    terrain.surface_altitude.attrs=dict(units='m',physical_variable='surface_altitude',temporal_semantics='instantaneous')
    usable=roles!='gap'
    observations=pd.DataFrame(dict(time=np.repeat(clock[0],usable.sum()),station_id=ids[usable],
        longitude=rows.longitude.to_numpy()[usable],latitude=rows.latitude.to_numpy()[usable],
        value=rows.temperature_K.to_numpy()[usable],unit='K',variable=variable,
        split=np.where(roles[usable]=='final','test','train'),temporal_semantics='instantaneous',crs='EPSG:4326'))
    visible=roles!='final'
    block_codes={b:i for i,b in enumerate(sorted(set(blocks)))}
    request=dict(task='multisource',variable=variable,physical_variable=variable,unit='K',semantic_type='continuous',
        temporal_semantics='instantaneous',processing_goal='spatial_fusion',observation_crs='EPSG:4326',
        delivery_target=dict(kind='wrf_2m_temperature_station_gap', gap_count=int((roles=='gap').sum())),
        allow_training=True,mutation_control='random',parameters=dict(target_valid_range=[180,340]),
        spatial_validation=dict(training_ids=ids[roles=='training'].tolist(),development_ids=ids[roles=='development'].tolist(),
            block_by_station={i:block_codes[b] for i,b in zip(ids[usable & visible],blocks[usable & visible])}))
    inputs=[SearchInput('prepared_background.nc','primary',background.to_netcdf()),
        SearchInput('prepared_altitude.nc','auxiliary',terrain.to_netcdf()),
        SearchInput('prepared_observations.csv','observations',observations.to_csv(index=False).encode())]
    inventory.update(input_sha256=fingerprints,cohorts={role:int((roles==role).sum()) for role in ('training','development','final','gap')})
    return inputs,request,rows,roles,inventory


def prepare(scan,task,stage,progress=None,*,api_key=None,mock=False):
    """Use the public proposal service; no WRF-local preference or optimizer."""
    from ecodata.algorithms.platform_search import prepare_search_options
    from .service import prepared_graph_provider
    inputs,request,rows,roles,inventory=public_inputs(scan,task)
    provider=prepared_graph_provider(api_key,progress) if api_key and not mock else None
    result=prepare_search_options(inputs,request,stage,budget=dict(objective_limit=12,total_call_limit=400,
        proposal_limit=40,wall_seconds=90,kernel_seconds=10),seed=SEED,provider=provider,progress=progress)
    result['inventory']=inventory
    return result


def run(scan, task, stage, progress=None, *, api_key=None, mock=False):
    """Compatibility task name, now a client of PlatformSearch, never a local search."""
    import xarray as xr
    from ecodata.algorithms.platform_search import submit_search
    from contextlib import nullcontext
    from ecodata.algorithms.registered_graph import recommendation_session
    from .service import dump, prepared_graph_provider

    inputs,request,rows,roles,inventory=public_inputs(scan,task)
    if task.get('input_sha256') and task['input_sha256']!=inventory['input_sha256']:
        raise ValueError('WRF 输入已改变，请重新准备搜索起点')
    request['recommended_graphs']=task.get('recommended_graphs',[])
    request['recommendations_frozen']=bool(request['recommended_graphs'])
    stage=Path(stage);stage.mkdir(parents=True,exist_ok=True)
    provider = prepared_graph_provider(api_key, progress) if api_key and not mock and not request["recommendations_frozen"] else None
    with recommendation_session(provider) if provider else nullcontext():
        search=submit_search(inputs,request,None,stage/'search',budget=task.get('budget',dict(
            objective_limit=32,total_call_limit=1200,proposal_limit=80,wall_seconds=120,kernel_seconds=10)),seed=SEED,progress=progress)
    if task.get('development_agent_audit'):
        from ecodata.algorithms.spatial_fusion_task import attach_agent_audit
        attach_agent_audit(search,task['development_agent_audit'],stage/'search')
    with xr.open_dataset(search['product']) as product:
        values=product[request['variable']].isel(time=0).sel(point=rows.station_id.astype(str).to_numpy()).values
    gap=roles=='gap'
    output=rows.loc[gap,['station_id','time_offset_seconds','latitude','longitude','elevation_m']].copy()
    output['filled_temperature_K']=values[gap]
    output.to_csv(stage/'station_gap_predictions.csv',index=False)
    (stage/'input_inventory.json').write_text(dump(inventory),encoding='utf8')
    return dict(status=search['status'],service='PlatformSearch',search=search,search_folder=str(stage/'search'),inventory=inventory,
        forecast_verified=False,native_model_executed=False,
        old_protocol_comparability='Native alignment and frozen spatial cohorts retained; public algorithms and RMSE objective differ from old MAE/KNN/lapse catalogue')
