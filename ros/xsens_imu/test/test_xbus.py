"""Offline unit tests:  python3 -m pytest test/  (or python3 test/test_xbus.py)"""
import os
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from xsens_imu import device_kind, mtdata2  # noqa: E402
from xsens_imu.xbus import FrameParser, build  # noqa: E402


def test_goto_config_frame():
    assert build(0x30) == bytes([0xFA, 0xFF, 0x30, 0x00, 0xD1])  # example from the manual


def test_parser_resync_and_extended_length():
    big = bytes(300)
    stream = b"\x00\x12\xFA" + build(0x36, big) + build(0x31) + b"\xFA\xFF"
    p = FrameParser()
    msgs = p.feed(stream[:100]) + p.feed(stream[100:])
    assert [m.mid for m in msgs] == [0x36, 0x31]
    assert msgs[0].data == big


def test_bad_checksum_skipped():
    f = bytearray(build(0x31))
    f[-1] ^= 0xFF
    p = FrameParser()
    assert p.feed(bytes(f) + build(0x11))[0].mid == 0x11


def test_mtdata2_parse():
    payload = (struct.pack(">HBH", 0x1020, 2, 7) +
               struct.pack(">HB4f", 0x2010, 16, 1, 0, 0, 0) +
               struct.pack(">HB3f", 0x4020, 12, 0, 0, 9.81) +
               struct.pack(">HB3d", 0x8023, 24, 0.1, 0.2, 0.3))
    d = mtdata2.parse(payload)
    assert d["packet_counter"] == 7
    assert d["quaternion"] == (1, 0, 0, 0)
    assert abs(d["acceleration"][2] - 9.81) < 1e-5
    assert d["rate_of_turn"] == (0.1, 0.2, 0.3)


def test_output_config_bits():
    data = mtdata2.build_output_config([("quaternion", 100), ("acceleration", 100)], precision=3,
                                       coord=mtdata2.COORD_NED)
    assert struct.unpack(">HHHH", data) == (0x2017, 100, 0x4023, 100)


def test_device_kind():
    cases = {"MTi-630-8A1G6": "ahrs", "MTi-620": "vru", "MTi-610": "imu", "MTi-680G": "gnss",
             "MTi-3-8A7G6": "ahrs", "MTi-1-8A7G6": "imu", "MTi-2": "vru", "MTi-7": "gnss",
             "MTi-30-2A8G4": "ahrs", "MTi-100": "imu", "MTi-G-710": "gnss", "MTi-300": "ahrs", "MTi-320-8A7G6": "vru", "MTi-310": "imu"}
    for pc, kind in cases.items():
        assert device_kind(pc) == kind, pc


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
    print("all tests passed")
