#!/usr/bin/env python3
"""Fake MTi (pty) for testing the driver, node and viewer without hardware.

  python3 test/fake_mti.py --link /tmp/fake_xsens [--product MTi-630] [--reject baro_pressure]
"""
import argparse
import math
import os
import pty
import select
import struct
import sys
import time
import tty

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from xsens_imu import mtdata2  # noqa: E402
from xsens_imu.xbus import MID, FrameParser, build  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--link", default="/tmp/fake_xsens")
    ap.add_argument("--product", default="MTi-630-8A1G6")
    ap.add_argument("--reject", nargs="*", default=[], help="output names to pretend are unsupported")
    a = ap.parse_args()

    master, slave = pty.openpty()
    tty.setraw(slave)
    if os.path.lexists(a.link):
        os.remove(a.link)
    os.symlink(os.ttyname(slave), a.link)
    print("fake MTi on", a.link, "->", os.ttyname(slave), flush=True)

    parser = FrameParser()
    measuring = True
    cfg = [(0x1020, 0xFFFF), (0x1060, 0xFFFF), (0x2010, 100), (0x4020, 100), (0x8020, 100)]
    rejected = {mtdata2.XDI[n] for n in a.reject}
    counter = 0
    t0 = time.monotonic()
    next_t = t0

    def send(mid, data=b""):
        os.write(master, build(mid, data))

    while True:
        rate = max([f for x, f in cfg if f not in (0, 0xFFFF)] or [100])
        timeout = max(0.0, next_t - time.monotonic()) if measuring else 0.1
        r, _, _ = select.select([master], [], [], timeout)
        if r:
            try:
                chunk = os.read(master, 4096)
            except OSError:
                chunk = b""
            for m in parser.feed(chunk):
                if m.mid == MID.GOTO_CONFIG:
                    measuring = False
                    send(MID.ack(m.mid))
                elif m.mid == MID.GOTO_MEASUREMENT:
                    measuring = True
                    next_t = time.monotonic()
                    send(MID.ack(m.mid))
                elif m.mid == MID.REQ_DID:
                    send(0x01, struct.pack(">I", 0x0380ABCD))
                elif m.mid == MID.REQ_PRODUCT_CODE:
                    send(0x1D, a.product.encode().ljust(20, b" "))
                elif m.mid == MID.REQ_FW_REV:
                    send(0x13, bytes([1, 12, 0]) + b"\x00" * 8)
                elif m.mid == MID.REQ_HW_VERSION:
                    send(0x1F, bytes([2, 0]))
                elif m.mid == MID.OUTPUT_CONFIGURATION:
                    if m.data:
                        items = [struct.unpack(">HH", m.data[k:k + 4]) for k in range(0, len(m.data), 4)]
                        if any((x & 0xFFF0) in rejected for x, _ in items):
                            send(MID.ERROR, bytes([0x21]))
                            continue
                        cfg = items
                    send(0xC1, b"".join(struct.pack(">HH", x, f) for x, f in cfg))
                elif m.mid == MID.RESET_ORIENTATION:
                    send(MID.ack(m.mid))
                elif m.mid in (MID.RESET, MID.SET_BAUDRATE):
                    send(MID.ack(m.mid), b"\x02" if m.mid == MID.SET_BAUDRATE and not m.data else b"")
                else:
                    send(MID.ERROR, bytes([0x04]))
        if measuring and time.monotonic() >= next_t:
            next_t += 1.0 / rate
            t = time.monotonic() - t0
            yaw = 0.5 * t
            roll = 0.3 * math.sin(t)
            cy, sy, cr, sr = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(roll / 2), math.sin(roll / 2)
            q = (cy * cr, cy * sr, sy * sr, sy * cr)
            vals = {
                0x1020: struct.pack(">H", counter & 0xFFFF),
                0x1060: struct.pack(">I", int(t * 1e4) & 0xFFFFFFFF),
                0x2010: struct.pack(">4f", *q),
                0x4020: struct.pack(">3f", 0.01 * math.sin(3 * t), 0.0, 9.81),
                0x8020: struct.pack(">3f", 0.3 * math.cos(t), 0.0, 0.5),
                0xC020: struct.pack(">3f", 0.4, 0.1, -0.9),
                0x0810: struct.pack(">f", 31.5),
                0x3010: struct.pack(">I", 101325),
                0xE020: struct.pack(">I", 0x3),
            }
            payload = b""
            for x, _ in cfg:
                v = vals.get(x & 0xFFF0)
                if v is not None:
                    payload += struct.pack(">HB", x, len(v)) + v
            counter += 1
            try:
                os.write(master, build(MID.MTDATA2, payload))
            except OSError:
                pass


if __name__ == "__main__":
    main()
