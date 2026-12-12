from itertools import zip_longest


def strict_zip(*iterables):
    """Zip iterables of equal length, including on Python before 3.10."""
    missing = object()
    for values in zip_longest(*iterables, fillvalue=missing):
        if any(value is missing for value in values):
            raise ValueError("strict_zip requires iterables of equal length")
        yield values
