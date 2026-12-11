#!/usr/bin/env python3
"""Xsens MTi command-line tool (no ROS needed).

  mti_tool.py info                         device info + current output config
  mti_tool.py stream [-n 20]               print measurements (current device config)
  mti_tool.py configure --rate 100         apply the ROS node output config (stored in flash)
  mti_tool.py save-config FILE.json        back up the output config
  mti_tool.py load-config FILE.json        restore a backup
  mti_tool.py set-baud 921600              change the baud rate (resets the device)
  mti_tool.py rate [-s 5]                  measure the actual data rate
  mti_tool.py watch [--configure]          live text dashboard (Ctrl+C to quit)
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from xsens_imu import MTiDevice  # noqa: E402


def quat_to_euler_deg(w, x, y, z):
    import math
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


def watch(dev, info, hz_display=10):
    """Dashboard that redraws in place."""
    def v3(v, f="%+9.3f"):
        return "  ".join(f % x for x in v) if v is not None else "   (not output; use --configure)"
    n, t0, last_draw, hz = 0, time.time(), 0.0, 0.0
    d_last = {}
    sys.stdout.write("\033[2J")
    for d in dev.measurements():
        if "error" in d:
            continue
        n += 1
        d_last.update(d)
        now = time.time()
        if now - t0 >= 1.0:
            hz, n, t0 = n / (now - t0), 0, now
        if now - last_draw < 1.0 / hz_display:
            continue
        last_draw = now
        q = d_last.get("quaternion")
        e = quat_to_euler_deg(*q) if q is not None else None
        lines = [
            "Xsens %s  (%s)  ID %s   %5.1f Hz   [Ctrl+C to quit]" % (info["product_code"], info["kind"],
                                                             info["device_id"], hz),
            "",
            "                    %9s  %9s  %9s" % ("x/roll", "y/pitch", "z/yaw"),
            "euler      [deg]    " + v3(e, "%+9.2f"),
            "accel      [m/s2]   " + v3(d_last.get("acceleration")),
            "gyro       [rad/s]  " + v3(d_last.get("rate_of_turn")),
            "gyro       [deg/s]  " + (v3(tuple(x * 57.29578 for x in d_last["rate_of_turn"]), "%+9.2f")
                                     if "rate_of_turn" in d_last else v3(None)),
            "mag        [a.u.]   " + v3(d_last.get("magnetic_field")),
            "quat (w,x,y,z)      " + ("  ".join("%+.4f" % x for x in q) if q is not None else "-"),
            "",
            "temperature %s   packet %s   status 0x%08X" % (
                "%.1f C" % d_last["temperature"] if "temperature" in d_last else "-",
                d_last.get("packet_counter", "-"), d_last.get("status_word", 0)),
        ]
        sys.stdout.write("\033[H" + "\n".join(l + "\033[K" for l in lines) + "\n")
        sys.stdout.flush()


def fmt(v):
    if isinstance(v, tuple):
        return "(" + ", ".join("%+9.4f" % x for x in v) + ")"
    if isinstance(v, float):
        return "%.3f" % v
    return str(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--port", default="/dev/xsens" if os.path.exists("/dev/xsens") else "/dev/ttyUSB0")
    ap.add_argument("--baudrate", type=int, default=0, help="0 = auto-detect")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info")
    s = sub.add_parser("stream")
    s.add_argument("-n", type=int, default=0, help="number of samples (0 = endless)")
    s.add_argument("--every", type=int, default=10, help="print one of every N samples")
    c = sub.add_parser("configure")
    c.add_argument("--rate", type=int, default=100)
    sub.add_parser("save-config").add_argument("file")
    sub.add_parser("load-config").add_argument("file")
    sub.add_parser("set-baud").add_argument("baud", type=int)
    w = sub.add_parser("watch")
    w.add_argument("--configure", action="store_true", help="apply the output config first (stored in flash)")
    w.add_argument("--rate", type=int, default=100)
    r = sub.add_parser("rate")
    r.add_argument("-s", type=float, default=5.0)
    args = ap.parse_args()

    dev = MTiDevice(args.port, args.baudrate or None).open()
    try:
        info = dev.info()
        if args.cmd == "info":
            for k, v in info.items():
                if k == "output_config":
                    print("output_config:")
                    for name, xdi, freq in v:
                        print("   0x%04X  %-20s %s" % (xdi, name, "max" if freq in (0, 0xFFFF) else "%d Hz" % freq))
                else:
                    print("%-14s %s" % (k + ":", v))
        elif args.cmd == "configure":
            for name, xdi, freq in dev.configure_imu(args.rate, info["kind"]):
                print("   0x%04X  %-20s %s" % (xdi, name, "max" if freq in (0, 0xFFFF) else "%d Hz" % freq))
        elif args.cmd == "save-config":
            json.dump({"product_code": info["product_code"], "device_id": info["device_id"],
                       "baudrate": dev.baudrate,
                       "output_config": [[n, x, f] for n, x, f in info["output_config"]]},
                      open(args.file, "w"), indent=2)
            print("saved →", args.file)
        elif args.cmd == "load-config":
            cfg = json.load(open(args.file))
            dev.set_output_config([(x, f) for _, x, f in cfg["output_config"]])
            print("restored", len(cfg["output_config"]), "items")
        elif args.cmd == "set-baud":
            dev.set_baudrate(args.baud)
            dev.reset()
            print("baudrate -> %d (device reset). Use --baudrate %d or auto-detect from now on" % (args.baud, args.baud))
            return
        elif args.cmd == "watch":
            if args.configure:
                dev.configure_imu(args.rate, info["kind"])
            dev.goto_measurement()
            try:
                watch(dev, info)
            except KeyboardInterrupt:
                print()
            return
        elif args.cmd in ("stream", "rate"):
            dev.goto_measurement()
            n = 0
            t_start = time.time()
            for d in dev.measurements():
                n += 1
                if args.cmd == "rate":
                    if time.time() - t_start >= args.s:
                        print("%d samples / %.1f s = %.1f Hz" % (n, args.s, n / args.s))
                        return
                    continue
                if (n - 1) % args.every == 0:
                    print("  ".join("%s=%s" % (k, fmt(v)) for k, v in d.items()
                                    if k not in ("host_time",) and not k.endswith("_coord")))
                if args.n and n >= args.n * args.every:
                    return
            return
        # return to measurement mode after configuration commands
        dev.goto_measurement()
    finally:
        dev.close()


if __name__ == "__main__":
    main()
