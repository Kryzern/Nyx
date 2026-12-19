import ctypes as c


class Endpoint(c.Structure):
    _fields_ = [("adapter", c.c_uint32 * 2), ("id", c.c_uint32)]


class Path(c.Structure):
    # DISPLAYCONFIG_PATH_INFO: only the two endpoint identifiers are needed.
    _fields_ = [("source", Endpoint), ("source_info", c.c_uint32 * 2),
                ("target", Endpoint), ("target_info_and_flags", c.c_uint32 * 10)]


class ColorInfo(c.Structure):
    _fields_ = [("kind", c.c_uint32), ("size", c.c_uint32), ("target", Endpoint),
                ("flags", c.c_uint32), ("encoding", c.c_uint32),
                ("bits", c.c_uint32), ("mode", c.c_uint32)]


class TargetName(c.Structure):
    _fields_ = [("kind", c.c_uint32), ("size", c.c_uint32), ("target", Endpoint),
                ("flags", c.c_uint32), ("technology", c.c_uint32),
                ("manufacturer", c.c_uint16), ("product", c.c_uint16),
                ("connector", c.c_uint32), ("name", c.c_wchar * 64), ("path", c.c_wchar * 128)]


def hdr_status():
    user = c.windll.user32
    active_paths = 2
    count, modes = c.c_uint32(), c.c_uint32()
    error = user.GetDisplayConfigBufferSizes(active_paths, c.byref(count), c.byref(modes))
    if error:
        raise c.WinError(error)
    paths = (Path * count.value)()
    mode_info = (c.c_uint64 * (8 * modes.value))()
    error = user.QueryDisplayConfig(active_paths, c.byref(count), paths, c.byref(modes), mode_info, None)
    if error:
        raise c.WinError(error)
    displays = []
    for path in paths[:count.value]:
        display = {"target": path.target.id}
        displays.append(display)
        name = TargetName(2, c.sizeof(TargetName), path.target)
        if not user.DisplayConfigGetDeviceInfo(c.byref(name)):
            display["model"] = name.name.strip() or "Unknown"
            # Return only the hardware identifier, not the device instance path.
            parts = name.path.split("#")
            if len(parts) >= 3:
                display["hardware_id"] = parts[1]
        # GET_ADVANCED_COLOR_INFO_2 distinguishes wide-gamut SDR from HDR.
        info = ColorInfo(15, c.sizeof(ColorInfo), path.target)
        error = user.DisplayConfigGetDeviceInfo(c.byref(info))
        if not error:
            display.update(hdr_supported=bool(info.flags & 16), hdr_enabled=bool(info.flags & 32),
                           hdr_active=info.mode == 2, bits_per_channel=info.bits)
        else:
            display["hdr_unavailable"] = error
    return displays
