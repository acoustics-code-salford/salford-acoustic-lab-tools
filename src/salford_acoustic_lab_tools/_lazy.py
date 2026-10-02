import sys
from importlib import import_module


def resolve_attribute(package, name, exports):
    try:
        module_name, attribute = exports[name]
    except KeyError:
        raise AttributeError(f"module {package!r} has no attribute {name!r}") from None

    module = import_module(module_name, package)
    value = module if attribute is None else getattr(module, attribute)
    setattr(sys.modules[package], name, value)
    return value


def list_attributes(namespace, exports):
    return sorted(set(namespace) | set(exports))