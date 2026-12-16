import importlib


def find_class(name, *fallback_packages):
    """Resolve a class by name.

    Supports two formats:
    - Fully qualified path  ``'package.module.ClassName'``: imported dynamically.
    - Short name            ``'ClassName'``: looked up in *fallback_packages* (for
      backward compatibility with classes registered in playground sub-packages).

    Args:
        name: Class name to resolve.
        *fallback_packages: Packages to search when *name* does not contain a dot.

    Returns:
        The resolved class object.

    Raises:
        ImportError: If the class cannot be found.
    """
    if '.' in name:
        module_path, _, class_name = name.rpartition('.')
        module = importlib.import_module(module_path)
        return getattr(module, class_name)

    for pkg in fallback_packages:
        try:
            return getattr(pkg, name)
        except AttributeError:
            continue

    searched = ', '.join(p.__name__ for p in fallback_packages)
    raise ImportError(
        f"Cannot find class '{name}'"
        + (f" (searched in: {searched})" if searched else "")
        + ". Use a fully qualified name like 'my_project.module.ClassName'."
    )
