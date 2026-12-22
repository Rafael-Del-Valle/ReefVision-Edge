"""List Media Foundation camera labels without starting streams (Windows SDK mfidl.h)."""

from __future__ import annotations

import ctypes as ct
from contextlib import ExitStack
from typing import Any
from uuid import UUID

# IMFAttributes and IUnknown vtable slots from mfobjects.h and unknwn.h.
_RELEASE, _GET_ALLOCATED_STRING, _SET_GUID = 2, 13, 24


def _guid(value: str) -> ct.Array[ct.c_char]:
    return ct.create_string_buffer(UUID(value).bytes_le)


def _method(instance: ct.c_void_p, slot: int, result: Any, *arguments: Any) -> Any:
    table = ct.cast(instance, ct.POINTER(ct.POINTER(ct.c_void_p))).contents
    return ct.WINFUNCTYPE(result, ct.c_void_p, *arguments)(table[slot])


def _check(result: int) -> None:
    if result < 0:
        raise OSError(f"Media Foundation enumeration failed (HRESULT {result & 0xFFFFFFFF:08x})")


def _release(instance: ct.c_void_p) -> None:
    _method(instance, _RELEASE, ct.c_ulong)(instance)


def camera_names() -> list[str]:
    """Follow the same MFEnumDeviceSources ordering used by OpenCV's MSMF backend."""
    mf = ct.WinDLL("mf")
    platform = ct.WinDLL("mfplat")
    ole = ct.WinDLL("ole32")
    pointer = ct.c_void_p
    with ExitStack() as resources:
        result = ole.CoInitializeEx(None, 0)
        if result >= 0:
            resources.callback(ole.CoUninitialize)
        elif result != -2147417850:  # RPC_E_CHANGED_MODE; the thread already has a COM apartment.
            _check(result)
        _check(platform.MFStartup(0x20070, 1))
        resources.callback(platform.MFShutdown)
        attributes = pointer()
        _check(platform.MFCreateAttributes(ct.byref(attributes), 1))
        resources.callback(_release, attributes)
        source_type = _guid("c60ac5fe-252a-478f-a0ef-bc8fa5f7cad3")
        video_capture = _guid("8ac3587a-4ae7-42d8-99e0-0a6013eef90f")
        friendly_name = _guid("60d0e559-52f8-4fa2-bbce-acdb34a8ec01")
        set_guid = _method(attributes, _SET_GUID, ct.c_long, pointer, pointer)
        _check(set_guid(attributes, source_type, video_capture))
        devices = ct.POINTER(pointer)()
        count = ct.c_uint()
        _check(mf.MFEnumDeviceSources(attributes, ct.byref(devices), ct.byref(count)))
        resources.callback(ole.CoTaskMemFree, devices)
        names = []
        for i in range(count.value):
            device = pointer(devices[i])
            resources.callback(_release, device)
            label = pointer()
            length = ct.c_uint()
            get_string = _method(
                device, _GET_ALLOCATED_STRING, ct.c_long, pointer, pointer, pointer
            )
            if get_string(device, friendly_name, ct.byref(label), ct.byref(length)) >= 0:
                try:
                    name = ct.wstring_at(label, length.value)
                finally:
                    ole.CoTaskMemFree(label)
            else:
                name = ""
            names.append(name or f"Camera {i + 1}")
        return names
