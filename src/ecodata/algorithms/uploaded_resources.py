"""Scope explicitly declared resource files to the active workbench upload."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from hashlib import sha256
import os
from inspect import signature
from io import BytesIO
from pathlib import Path

import xarray as xr

from ecodata.algorithms.resource_preparation import UPLOAD_RESOURCES


_active = ContextVar("ecodata_workbench_resources", default=None)
_DAILY_ARCHIVE = "daily_archive"
_NETCDF = {".nc", ".nc4", ".netcdf"}
_HEADER_OPTIONS = {"decode_cf":False,"cache":False}
if "create_default_indexes" in signature(xr.open_dataset).parameters:
    _HEADER_OPTIONS["create_default_indexes"] = False


@dataclass
class UploadedResource:
    upload: object
    role: str
    source_id: str
    variable: str
    receipt: dict
    content: bytes | None = None

    def read(self):
        if self.content is None:
            self.content = self.upload.getvalue()
            self.receipt["sha256"] = sha256(self.content).hexdigest()
        return self.content


def _header(upload):
    path = getattr(upload, "path", None)
    data = path if path else BytesIO(upload.getvalue())
    with xr.open_dataset(data, **_HEADER_OPTIONS) as dataset:
        return dict(dataset.attrs)


@contextmanager
def resource_scope(uploads):
    """Keep resource files out of source selection and record their actual use."""
    available = []
    regular = []
    receipts = []
    for upload in uploads:
        if Path(upload.name).suffix.casefold() not in _NETCDF:
            regular.append(upload)
            continue
        try:
            attrs = _header(upload)
        except (OSError, ValueError):
            regular.append(upload)  # Existing intake will report unreadable files.
            continue
        role = attrs.get("ecodata_resource_role")
        if role is None:
            regular.append(upload)
            continue
        source = attrs.get("ecodata_resource_for")
        variable = attrs.get("ecodata_resource_variable")
        row = dict(file=upload.name, role=str(role), source_id=source, variable=variable,
                   status="UNMATCHED", reason="No current trial with the declared source and variable")
        receipts.append(row)
        if (not isinstance(role, str) or role not in UPLOAD_RESOURCES | {_DAILY_ARCHIVE}
                or not isinstance(source, str) or not source.strip()
                or not isinstance(variable, str) or not variable.strip()):
            row.update(status="BLOCKED", reason="Resource role, target source_id and target variable must be explicit")
        elif str(attrs.get("split","")).casefold() in {"test","final_test","holdout","independent_validation"}:
            row.update(status="BLOCKED", reason="Independent evaluation labels cannot become trial resources")
        else:
            available.append(UploadedResource(upload, role, source, variable, row))
    token = _active.set(available)
    try:
        yield regular, receipts
    finally:
        _active.reset(token)


def directory_resources(directory, source, variable, *, native_daily_product=None):
    """Inspect declared local NetCDF headers before opening any data payload."""
    from ecodata.interface.engineering_upload import LocalUpload

    root = Path(directory)
    if not root.is_dir():
        raise ValueError("Configured task resource directory is not accessible")
    files = sorted(path for path in root.iterdir() if path.is_file() and not path.is_symlink()
                   and path.suffix.casefold() in _NETCDF)
    if len(files) > 256:
        raise ValueError("Task resource directory has more than 256 declared NetCDF candidates")
    available = []
    for path in files:
        upload = LocalUpload(path.name,path)
        try:
            attrs = _header(upload)
        except (OSError, ValueError):
            continue
        role = attrs.get("ecodata_resource_role")
        origin = attrs.get("ecodata_resource_provenance")
        native_daily = bool(native_daily_product and role is None and attrs.get("source") == native_daily_product)
        if native_daily:
            role, origin = _DAILY_ARCHIVE, "recognized_native_product"
        if not native_daily and (not isinstance(role,str) or role not in UPLOAD_RESOURCES | {_DAILY_ARCHIVE}
                or not source or attrs.get("ecodata_resource_for") != source
                or attrs.get("ecodata_resource_variable") != variable):
            continue
        if str(attrs.get("split","")).casefold() in {"test","final_test","holdout","validation","independent_validation"}:
            continue
        if role in {"observations","training_reference","coarse_reference",_DAILY_ARCHIVE} and not native_daily and origin != "measured":
            continue
        if role in {"observations","training_reference"} and attrs.get("split") != "train":
            continue
        row = dict(file=path.name,role=role,source_id=source,variable=variable,status="AVAILABLE",
                   method="local_catalogue", format="NetCDF", provenance=origin or "declared")
        available.append(UploadedResource(upload,role,source,variable,row))
    return available


def configured_directory(request):
    supplied = request.get("resource_catalog_directory") or os.getenv("ECODATA_TASK_RESOURCE_DIRECTORY")
    if supplied:
        return supplied
    local = Path(__file__).resolve().parents[3] / "data" / "task_resources"
    return local if local.is_dir() else None


def configured_directories(request):
    locations = (
        (configured_directory(request), "local_catalogue"),
        (request.get("historical_resource_directory"), "historical_catalogue"),
        (request.get("previous_product_directory"), "previous_product_catalogue"),
    )
    return [(directory, method) for directory, method in locations if directory]


def daily_archives(request, source, variable, *, native_product=None, rejected):
    """Search uploaded and explicitly configured local archives for an APE time step."""
    for candidate in _active.get() or ():
        if candidate.role == _DAILY_ARCHIVE and source and candidate.source_id == source and candidate.variable == variable:
            attrs = _header(candidate.upload)
            if attrs.get("ecodata_resource_provenance") == "measured":
                yield UploadedResource(candidate.upload, candidate.role, source, variable,
                                       dict(candidate.receipt, method="uploaded", provenance="measured"))
    for folder, method in configured_directories(request):
        permitted_native = native_product if method != "previous_product_catalogue" else None
        try:
            candidates = directory_resources(folder, source, variable, native_daily_product=permitted_native)
        except (OSError, ValueError) as error:
            rejected.append(f"{method}: {error}")
            continue
        for candidate in candidates:
            if candidate.role == _DAILY_ARCHIVE:
                candidate.receipt["method"] = method
                yield candidate


def record_daily_archive(receipt):
    if receipt.get("method") != "uploaded":
        return
    for resource in _active.get() or ():
        if all(resource.receipt.get(key) == receipt.get(key) for key in ("file", "source_id", "variable", "role")):
            resource.receipt.update(receipt)


def bind_trial_inputs(inputs, request):
    """Select resources for the actual primary source, with no filename fallback."""
    resources = [item for item in (_active.get() or ()) if item.role != _DAILY_ARCHIVE]
    directories = configured_directories(request)
    field = request.get("variable")
    if not (resources or directories) or not field:
        return inputs
    primary = [item for item in inputs if item.role=="primary"]
    if len(primary)!=1:
        return inputs
    item = primary[0]
    metadata = item.metadata or {}
    source = metadata.get("source_id")
    if Path(item.read_filename).suffix.casefold() in _NETCDF:
        with xr.open_dataset(BytesIO(item.content), **_HEADER_OPTIONS) as dataset:
            declared = dataset.attrs.get("source_id")
            if source and declared not in (None, source):
                raise ValueError("Primary upload has conflicting source identifiers")
        source = source or declared
    if not isinstance(source,str) or not source.strip():
        return inputs
    matching = [r for r in resources if r.variable==field and r.source_id==source]
    for directory, method in directories:
        already_available = {entry.role for entry in matching}
        for candidate in directory_resources(directory, source, field):
            if candidate.role == _DAILY_ARCHIVE:
                continue
            if method == "previous_product_catalogue" and candidate.role in {
                    "observations", "training_reference", "coarse_reference"}:
                continue
            if candidate.role not in already_available:
                candidate.receipt["method"] = method
                matching.append(candidate)
    if not matching:
        return inputs
    from ecodata.algorithms.resource_preparation import upload_role

    roles = set()
    for item in inputs:
        if item.role=="auxiliary" and Path(item.filename).suffix.casefold() in _NETCDF:
            with xr.open_dataset(BytesIO(item.content), **_HEADER_OPTIONS) as dataset:
                roles.add(upload_role(item.role,dataset,item.metadata or {}))
        else:
            roles.add(item.role)
    attached = []
    from ecodata.algorithms.platform_search import SearchInput

    for role in sorted({r.role for r in matching}):
        candidates = [r for r in matching if r.role==role]
        if role in roles and role!="auxiliary":
            for candidate in candidates:
                if candidate.receipt.get("status") != "BOUND":
                    candidate.receipt.update(status="SKIPPED", reason="This trial already has an explicitly bound resource for the role")
            continue
        if len(candidates)>1 and role!="auxiliary":
            for candidate in candidates:
                candidate.receipt.update(status="BLOCKED", reason="Multiple files declare the same singular resource role")
            continue
        if role in {"training_reference","historical_simulation"} and not request.get("allow_training"):
            for candidate in candidates:
                candidate.receipt.update(status="SKIPPED", reason="Training is not authorised for this trial")
            continue
        for candidate in candidates:
            raw = candidate.read()
            method = candidate.receipt.get("method", "uploaded")
            if any(item.role==role and (item.metadata or {}).get("resource_catalogue",{}).get("sha256") ==
                   candidate.receipt.get("sha256") for item in inputs):
                continue
            if method in {"local_catalogue", "historical_catalogue", "previous_product_catalogue"}:
                with xr.open_dataset(BytesIO(raw), **_HEADER_OPTIONS) as dataset:
                    if any(str(item.attrs.get("split","")).casefold() in
                           {"test","final_test","holdout","validation","independent_validation"}
                           for item in dataset.data_vars.values()):
                        candidate.receipt.update(status="BLOCKED",reason="Held-out field in local resource")
                        continue
                    if role in {"coarse_reference","training_reference","historical_simulation"} and field not in dataset:
                        candidate.receipt.update(status="BLOCKED",reason="Requested resource variable absent")
                        continue
                    if role == "target" and (not dataset.attrs.get("crs") or not all(
                            name in dataset.coords and dataset[name].ndim == 1 for name in ("lat","lon"))):
                        candidate.receipt.update(status="BLOCKED",reason="Catalogue target needs declared CRS and one-dimensional axes")
                        continue
                    if role == "observations":
                        from ecodata.io.structures import table_frame
                        table = table_frame(dataset)
                        if ("split" not in table or not table.split.eq("train").all()
                                or "variable" not in table or not table.variable.eq(
                                    request.get("physical_variable") or field).all()):
                            candidate.receipt.update(status="BLOCKED",reason="Observation catalogue requires retained training rows for the same variable")
                            continue
            candidate.receipt.update(status="BOUND",reason="Matched the current primary source_id and field")
            attached.append(SearchInput(candidate.upload.name,role,raw,metadata={
                "resource_catalogue":dict(candidate.receipt)}))
            candidate.receipt["bindings"] = candidate.receipt.get("bindings",0)+1
    return [*inputs,*attached] if attached else inputs


def configured_acquisition(policy=None):
    if policy is None and os.getenv("ECODATA_RESOURCE_PROVIDER"):
        return dict(provider=os.environ["ECODATA_RESOURCE_PROVIDER"],
                    cache_directory=os.getenv("ECODATA_RESOURCE_CACHE_DIRECTORY"),
                    allow_network=os.getenv("ECODATA_RESOURCE_ALLOW_NETWORK") == "1")
    return policy


def bind_external_training(inputs, request):
    """Freeze accepted external measurements as ordinary immutable replay inputs."""
    request = {key: value for key, value in request.items() if key != "_resource_acquisition_receipt"}
    policy = configured_acquisition(request.get("resource_acquisition"))
    if (not policy or not request.get("allow_training") or request.get("task") != "temporal"
            or request.get("adapter")):
        return inputs, request
    from .platform_search import SearchInput, make_context, parse_inputs
    from .task_resources import acquire_context_resources

    parsed, _ = parse_inputs(inputs)
    if any(role in {"training_reference", "state", "background"} for role, _ in parsed):
        return inputs, request
    context, _, _ = make_context(parsed, request)
    enriched = acquire_context_resources(context, policy)
    receipt = enriched.parameters.get("resource_preparation", {}).get("training_reference")
    if not receipt:
        return inputs, request
    request = dict(request, _resource_acquisition_receipt=receipt)
    reference = enriched.parameters.get("prior_resources", {}).get("training_reference")
    if reference is None:
        return inputs, request
    import json

    reference = reference.assign_attrs(ecodata_resource_role="training_reference",
                                       resource_acquisition=json.dumps(receipt, sort_keys=True))
    content = bytes(reference.to_netcdf())
    resource = SearchInput("noaa-retained-daily.nc", "training_reference", content,
                           metadata={"resource_catalogue": receipt})
    return [*inputs, resource], request
