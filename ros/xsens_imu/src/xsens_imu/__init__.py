"""Xsens MTi (USB/serial) driver: pure-Python Xbus protocol."""
from .device import DEFAULT_PORT, MTiDevice, XsensError, device_kind  # noqa: F401
from . import mtdata2, xbus  # noqa: F401
