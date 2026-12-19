"""Set Windows display scaling of one monitor (default: the Virtual Display Driver monitor) to a
percentage, e.g. `python set_scale.py 100`. Uses the same (undocumented) DisplayConfig calls as
Settings > Display: DPI scale is set relative to the monitor's recommended scale."""
import ctypes as c
import sys
from ctypes import wintypes as w

SCALES = [100, 125, 150, 175, 200, 225, 250, 300, 350, 400, 450, 500]
QDC_ONLY_ACTIVE_PATHS = 2


class LUID(c.Structure):
    _fields_ = [("LowPart", w.DWORD), ("HighPart", w.LONG)]


class HDR(c.Structure):
    _fields_ = [("type", c.c_int), ("size", c.c_uint32), ("adapterId", LUID), ("id", c.c_uint32)]


class GET_DPI(c.Structure):
    _fields_ = [("header", HDR), ("minScaleRel", c.c_int32), ("curScaleRel", c.c_int32), ("maxScaleRel", c.c_int32)]


class SET_DPI(c.Structure):
    _fields_ = [("header", HDR), ("scaleRel", c.c_int32)]


class SOURCE_NAME(c.Structure):
    _fields_ = [("header", HDR), ("viewGdiDeviceName", c.c_wchar * 32)]


class PATH_SOURCE(c.Structure):
    _fields_ = [("adapterId", LUID), ("id", c.c_uint32), ("modeInfoIdx", c.c_uint32), ("statusFlags", c.c_uint32)]


class PATH_TARGET(c.Structure):
    _fields_ = [("adapterId", LUID), ("id", c.c_uint32), ("modeInfoIdx", c.c_uint32), ("outputTechnology", c.c_int),
                ("rotation", c.c_int), ("scaling", c.c_int), ("refreshRate", c.c_uint32 * 2),
                ("scanLineOrdering", c.c_int), ("targetAvailable", c.c_int), ("statusFlags", c.c_uint32)]


class PATH(c.Structure):
    _fields_ = [("sourceInfo", PATH_SOURCE), ("targetInfo", PATH_TARGET), ("flags", c.c_uint32)]


class MODE(c.Structure):
    _fields_ = [("infoType", c.c_int), ("id", c.c_uint32), ("adapterId", LUID), ("data", c.c_byte * 48)]


def main(percent: int, device: str) -> None:
    u = c.windll.user32
    np_, nm = c.c_uint32(), c.c_uint32()
    u.GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, c.byref(np_), c.byref(nm))
    paths, modes = (PATH * np_.value)(), (MODE * nm.value)()
    rc = u.QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS, c.byref(np_), paths, c.byref(nm), modes, None)
    assert rc == 0, rc
    for p in paths[: np_.value]:
        name = SOURCE_NAME()
        name.header = HDR(1, c.sizeof(SOURCE_NAME), p.sourceInfo.adapterId, p.sourceInfo.id)
        u.DisplayConfigGetDeviceInfo(c.byref(name))
        if name.viewGdiDeviceName != device:
            continue
        get = GET_DPI()
        get.header = HDR(-3, c.sizeof(GET_DPI), p.sourceInfo.adapterId, p.sourceInfo.id)
        assert u.DisplayConfigGetDeviceInfo(c.byref(get)) == 0
        rec = abs(get.minScaleRel)                       # index of the recommended scale
        cur = SCALES[rec + get.curScaleRel]
        want = SCALES.index(percent) - rec
        want = max(get.minScaleRel, min(get.maxScaleRel, want))
        s = SET_DPI()
        s.header = HDR(-4, c.sizeof(SET_DPI), p.sourceInfo.adapterId, p.sourceInfo.id)
        s.scaleRel = want
        print(f"{device}: {cur}% -> {SCALES[rec + want]}% (rc={u.DisplayConfigSetDeviceInfo(c.byref(s))})")
        return
    print(f"{device} not found among active displays")


if __name__ == "__main__":
    import win32api
    target = next((d.DeviceName for i in range(32) for d in [win32api.EnumDisplayDevices(None, i)]
                   if d.DeviceString == "Virtual Display Driver"), None) if len(sys.argv) < 3 else sys.argv[2]
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100, target)
