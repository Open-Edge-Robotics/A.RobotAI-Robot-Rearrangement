#!/usr/bin/env python3
"""Live Xsens MTi viewer: acceleration / angular rate / Euler plots + 3D attitude box.

  # directly from the device (fails if the ROS driver already holds the port)
  python3 scripts/mti_viewer.py --port /dev/xsens

  # from the topic of a running ROS driver
  python3 scripts/mti_viewer.py --ros [--topic /imu/data]
"""
import argparse
import collections
import math
import os
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import matplotlib  # noqa: E402

if "--snapshot" in sys.argv:
    matplotlib.use("Agg")
elif os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
    for _b in ("QtAgg", "TkAgg"):
        try:
            matplotlib.use(_b)
            break
        except Exception:
            pass
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation  # noqa: E402


def quat_to_rot(w, x, y, z):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def quat_to_euler_deg(w, x, y, z):
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


class Buffer:
    """Buffer shared between the receive thread and the GUI thread."""

    def __init__(self, seconds, rate=100):
        n = int(seconds * rate * 1.5)
        self.lock = threading.Lock()
        self.t = collections.deque(maxlen=n)
        self.acc = collections.deque(maxlen=n)
        self.gyr = collections.deque(maxlen=n)
        self.eul = collections.deque(maxlen=n)
        self.quat = None
        self.count = 0
        self.info = ""

    def push(self, t, acc, gyr, quat):
        with self.lock:
            self.t.append(t)
            self.acc.append(acc if acc is not None else (np.nan,) * 3)
            self.gyr.append(gyr if gyr is not None else (np.nan,) * 3)
            if quat is not None:
                self.quat = quat
                self.eul.append(quat_to_euler_deg(*quat))
            else:
                self.eul.append((np.nan,) * 3)
            self.count += 1

    def snapshot(self):
        with self.lock:
            return (np.array(self.t), np.array(self.acc), np.array(self.gyr),
                    np.array(self.eul), self.quat, self.count)


def source_device(buf, args, stop):
    from xsens_imu import MTiDevice
    dev = MTiDevice(args.port, args.baudrate or None).open()
    info = dev.info()
    buf.info = "%s  ID %s  FW %s  (%s)" % (info["product_code"], info["device_id"],
                                           info["firmware"], info["kind"])
    print(buf.info)
    if args.configure:
        dev.configure_imu(args.rate, info["kind"])
    dev.goto_measurement()
    try:
        for d in dev.measurements():
            if stop.is_set():
                break
            if "acceleration" in d or "rate_of_turn" in d or "quaternion" in d:
                buf.push(d["host_time"], d.get("acceleration"), d.get("rate_of_turn"),
                         d.get("quaternion"))
    finally:
        dev.close()


def source_ros(buf, args, stop):
    import rospy
    from sensor_msgs.msg import Imu
    rospy.init_node("mti_viewer", anonymous=True, disable_signals=True)
    buf.info = "ROS " + args.topic

    def cb(m):
        q = m.orientation
        has_q = m.orientation_covariance[0] >= 0
        buf.push(m.header.stamp.to_sec(),
                 (m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z),
                 (m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z),
                 (q.w, q.x, q.y, q.z) if has_q else None)

    rospy.Subscriber(args.topic, Imu, cb, queue_size=200)
    while not stop.is_set() and not rospy.is_shutdown():
        time.sleep(0.1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--port", default="/dev/xsens" if os.path.exists("/dev/xsens") else "/dev/ttyUSB0")
    ap.add_argument("--baudrate", type=int, default=0, help="0 = auto-detect")
    ap.add_argument("--rate", type=int, default=100)
    ap.add_argument("--configure", action="store_true", help="apply the ROS node output settings to the device")
    ap.add_argument("--ros", action="store_true", help="subscribe to a ROS topic instead of the device")
    ap.add_argument("--topic", default="/imu/data")
    ap.add_argument("--window", type=float, default=10.0, help="plot window [s]")
    ap.add_argument("--snapshot", metavar="PNG", help="no window: record --duration seconds and save a PNG")
    ap.add_argument("--duration", type=float, default=5.0)
    args = ap.parse_args()

    if not args.snapshot and matplotlib.get_backend().lower() == "agg":
        sys.exit("No DISPLAY: run from a desktop terminal or use ssh -X. "
         "(headless: --snapshot imu.png)")

    buf = Buffer(args.window, args.rate)
    stop = threading.Event()
    err = []

    def worker():
        try:
            (source_ros if args.ros else source_device)(buf, args, stop)
        except Exception as e:  # shown in the GUI
            err.append(e)
            print("ERROR:", e, file=sys.stderr)

    threading.Thread(target=worker, daemon=True).start()

    fig = plt.figure("Xsens MTi viewer", figsize=(13, 8))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.6, 1])
    ax_acc = fig.add_subplot(gs[0, 0])
    ax_gyr = fig.add_subplot(gs[1, 0], sharex=ax_acc)
    ax_eul = fig.add_subplot(gs[2, 0], sharex=ax_acc)
    ax3d = fig.add_subplot(gs[:, 1], projection="3d")
    colors = ("tab:red", "tab:green", "tab:blue")
    lines = {}
    for ax, key, labels, unit in ((ax_acc, "acc", "xyz", "m/s²"), (ax_gyr, "gyr", "xyz", "rad/s"),
                                  (ax_eul, "eul", ("roll", "pitch", "yaw"), "deg")):
        lines[key] = [ax.plot([], [], color=c, lw=1, label=l)[0] for c, l in zip(colors, labels)]
        ax.set_ylabel(unit)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", ncol=3, fontsize=8)
    ax_acc.set_title("Acceleration (incl. gravity)")
    ax_gyr.set_title("Angular velocity")
    ax_eul.set_title("Orientation (Euler, ENU)")
    ax_eul.set_xlabel("time [s]")
    status = fig.text(0.01, 0.005, "", fontsize=9, family="monospace")

    # 3D box: rough sensor housing proportions (long x)
    hx, hy, hz = 0.6, 0.4, 0.15
    corners = np.array([[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    edges = [(0, 1), (0, 2), (1, 3), (2, 3), (4, 5), (4, 6), (5, 7), (6, 7), (0, 4), (1, 5), (2, 6), (3, 7)]

    t0 = [None]
    last = [time.time(), 0]

    def draw_box(R):
        ax3d.cla()
        ax3d.set_xlim(-1, 1)
        ax3d.set_ylim(-1, 1)
        ax3d.set_zlim(-1, 1)
        ax3d.set_xlabel("East")
        ax3d.set_ylabel("North")
        ax3d.set_zlabel("Up")
        ax3d.set_box_aspect((1, 1, 1))
        ax3d.set_title("3D orientation (sensor → ENU)")
        p = corners @ R.T
        for i, j in edges:
            ax3d.plot(*zip(p[i], p[j]), color="0.3", lw=1)
        for k, c in enumerate(colors):
            v = R[:, k] * 0.9
            ax3d.quiver(0, 0, 0, *v, color=c, lw=2.5, arrow_length_ratio=0.15)
            ax3d.text(*(v * 1.1), "xyz"[k], color=c)

    def update(_frame):
        t, acc, gyr, eul, quat, count = buf.snapshot()
        now = time.time()
        if now - last[0] >= 1.0:
            hz = (count - last[1]) / (now - last[0])
            last[0], last[1] = now, count
            msg = "%s | %.0f Hz | samples %d" % (buf.info, hz, count)
            if err:
                msg = "ERROR: %s" % err[0]
            status.set_text(msg)
        if len(t) < 2:
            return
        if t0[0] is None:
            t0[0] = t[0]
        tt = t - t0[0]
        for key, arr in (("acc", acc), ("gyr", gyr), ("eul", eul)):
            if len(arr) != len(tt):
                continue
            for k in range(3):
                lines[key][k].set_data(tt, arr[:, k])
        ax_acc.set_xlim(max(0, tt[-1] - args.window), max(args.window, tt[-1]))
        for ax, arr in ((ax_acc, acc), (ax_gyr, gyr), (ax_eul, eul)):
            sel = tt >= tt[-1] - args.window
            v = arr[sel] if len(arr) == len(tt) else arr
            if np.isfinite(v).any():
                lo, hi = np.nanmin(v), np.nanmax(v)
                pad = max(0.1, 0.1 * (hi - lo))
                ax.set_ylim(lo - pad, hi + pad)
        draw_box(quat_to_rot(*quat) if quat is not None else np.eye(3))

    if args.snapshot:
        time.sleep(args.duration)
        last[0] -= 1.0  # force a status line update
        update(0)
        fig.tight_layout(rect=(0, 0.02, 1, 1))
        fig.savefig(args.snapshot, dpi=90)
        print("saved", args.snapshot)
        stop.set()
        return
    anim = FuncAnimation(fig, update, interval=50, cache_frame_data=False)  # noqa: F841
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    try:
        plt.show()
    finally:
        stop.set()


if __name__ == "__main__":
    main()
