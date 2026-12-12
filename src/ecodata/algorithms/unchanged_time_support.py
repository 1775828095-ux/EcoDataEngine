"""Carry an unchanged temporal coordinate's interval evidence through spatial numerics."""


def _matches_time_coordinate(time, bounds):
    if time.dims == ("time",):
        return bounds.ndim == 2 and bounds.dims[0] == "time" and bounds.shape == (time.size, 2)
    return (time.dims == () and bounds.ndim == 1 and bounds.shape == (2,)
            and bounds.dtype.kind == "M" and time.dtype.kind == "M"
            and bounds.values[0] <= time.values <= bounds.values[1]
            and bounds.values[0] < bounds.values[1])


def preserve_unchanged_time_support(source, output):
    """Copy only time-local metadata when original and output timestamps are exact."""
    if ("time" not in source.coords or "time" not in output.coords
            or not source.time.equals(output.time)):
        return output
    original_attrs = dict(source.time.attrs)
    name = original_attrs.pop("bounds", None) or source.time.encoding.get("bounds", "time_bounds")
    output.time.attrs.update(original_attrs)
    output.time.attrs.pop("bounds", None)
    output.time.encoding.pop("bounds", None)
    if name in output:
        if _matches_time_coordinate(output.time, output[name]):
            output.time.attrs["bounds"] = name
        return output
    if name in source and _matches_time_coordinate(source.time, source[name]):
        result = output.assign({name: source[name]})
        result.time.attrs["bounds"] = name
        return result
    return output
