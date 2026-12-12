"""Python >= 3.14 shim: typing._eval_type gained a required `type_params` argument, which
torch_geometric 2.8's inspector does not pass. Importing this module (before building any
MessagePassing layer) restores the old call signature. A no-op on Python <= 3.13.
"""
import inspect
import typing

_orig = typing._eval_type
if "type_params" in inspect.signature(_orig).parameters and inspect.signature(_orig).parameters["type_params"].default is inspect.Parameter.empty:
    def _eval_type(value, globalns, localns, type_params=(), **kw):
        return _orig(value, globalns, localns, type_params, **kw)

    typing._eval_type = _eval_type
