"""MTData2 (MID 0x36) payload parser and XDI definitions for output configuration.

MTData2 = repeated [XDI(2B, BE) | size(1B) | data]; all values are big-endian.
XDI low bits: bit0-1 = precision (0 float32, 1 fp12.20, 2 fp16.32, 3 float64)
              bit2-3 = frame (0 ENU, 4 NED, 8 NWU)
"""
import struct

# XDIs for output configuration (precision/frame bits 0 = float32, ENU)
XDI = {
    "temperature": 0x0810,
    "utc_time": 0x1010,
    "packet_counter": 0x1020,
    "sample_time_fine": 0x1060,
    "sample_time_coarse": 0x1070,
    "quaternion": 0x2010,
    "rotation_matrix": 0x2020,
    "euler": 0x2030,
    "baro_pressure": 0x3010,
    "delta_v": 0x4010,
    "acceleration": 0x4020,
    "free_acceleration": 0x4030,
    "acceleration_hr": 0x4040,
    "altitude_ellipsoid": 0x5020,
    "position_ecef": 0x5030,
    "lat_lon": 0x5040,
    "gnss_pvt": 0x7010,
    "rate_of_turn": 0x8020,
    "delta_q": 0x8030,
    "rate_of_turn_hr": 0x8040,
    "magnetic_field": 0xC020,
    "velocity": 0xD010,
    "status_byte": 0xE010,
    "status_word": 0xE020,
}
NAME_FROM_XDI = {v: k for k, v in XDI.items()}

COORD_ENU, COORD_NED, COORD_NWU = 0x0, 0x4, 0x8
COORD_NAMES = {"enu": COORD_ENU, "ned": COORD_NED, "nwu": COORD_NWU}


def _floats(data, prec):
    """Decode an array of reals according to the precision bits."""
    if prec == 0:
        return struct.unpack(">%df" % (len(data) // 4), data)
    if prec == 3:
        return struct.unpack(">%dd" % (len(data) // 8), data)
    if prec == 1:  # fp12.20: int32 / 2^20
        return tuple(v / 1048576.0 for v in struct.unpack(">%di" % (len(data) // 4), data))
    # fp16.32: 4B fraction + 2B integer (6B per value)
    out = []
    for k in range(0, len(data), 6):
        frac, = struct.unpack(">I", data[k:k + 4])
        integer, = struct.unpack(">h", data[k + 4:k + 6])
        out.append(integer + frac / 4294967296.0)
    return tuple(out)


def parse(payload):
    """MTData2 payload -> dict. Unknown XDIs are kept as raw bytes under 'xdi_0xXXXX'."""
    out = {}
    i = 0
    n = len(payload)
    while i + 3 <= n:
        xdi = (payload[i] << 8) | payload[i + 1]
        size = payload[i + 2]
        d = payload[i + 3:i + 3 + size]
        i += 3 + size
        if len(d) < size:
            break
        prec = xdi & 0x3
        base = xdi & 0xFFF0
        coord = xdi & 0x000C
        name = NAME_FROM_XDI.get(base)
        if name is None:
            out["xdi_0x%04X" % xdi] = d
            continue
        if name == "packet_counter":
            out[name] = struct.unpack(">H", d)[0]
        elif name in ("sample_time_fine", "sample_time_coarse", "status_word", "baro_pressure"):
            out[name] = struct.unpack(">I", d)[0]
        elif name == "status_byte":
            out[name] = d[0]
        elif name == "utc_time":
            ns, year, month, day, hour, minute, sec, flags = struct.unpack(">IHBBBBBB", d)
            out[name] = dict(ns=ns, year=year, month=month, day=day, hour=hour,
                             minute=minute, second=sec, valid=flags)
        elif name == "gnss_pvt":
            out[name] = d  # raw
        else:
            v = _floats(d, prec)
            if name == "temperature" or name == "altitude_ellipsoid":
                v = v[0]
            out[name] = v
            if name in ("quaternion", "rotation_matrix", "euler", "free_acceleration", "velocity"):
                out[name + "_coord"] = coord
    return out


def build_output_config(items, precision=0, coord=COORD_ENU):
    """items: [(name or xdi, freq_hz)] -> SetOutputConfiguration payload."""
    data = b""
    for name, freq in items:
        xdi = XDI[name] if isinstance(name, str) else int(name)
        group = xdi & 0xF800
        if group in (0x2000, 0x4000, 0x8000, 0xC000, 0xD000, 0x5000):
            xdi |= precision & 0x3
        if group in (0x2000, 0xD000):  # frame bits apply to orientation/velocity only
            xdi |= coord
        data += struct.pack(">HH", xdi, freq)
    return data


def parse_output_config(data):
    out = []
    for k in range(0, len(data) - 3, 4):
        xdi, freq = struct.unpack(">HH", data[k:k + 4])
        out.append((NAME_FROM_XDI.get(xdi & 0xFFF0, "0x%04X" % xdi), xdi, freq))
    return out
