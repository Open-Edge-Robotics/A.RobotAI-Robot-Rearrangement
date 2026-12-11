#!/usr/bin/env python3
"""Xsens MTi -> ROS 1 (Noetic) driver node.

Publishes:
  imu/data         sensor_msgs/Imu            (orientation sensor->ENU, gyro rad/s, accel m/s^2 incl. gravity)
  imu/mag          sensor_msgs/MagneticField  (Xsens a.u. × ~mag_scale)
  imu/temperature  sensor_msgs/Temperature
  imu/pressure     sensor_msgs/FluidPressure  (Pa, models with a barometer only)
  imu/euler        geometry_msgs/Vector3Stamped (roll/pitch/yaw [deg], debugging)
  /diagnostics
  TF  xsens_world -> xsens_viz (with ~publish_tf:=true, visualization only)
Services:
  ~reset_heading   std_srvs/Trigger  (set the current heading to 0, lost on power off)
"""
import math
import os
import threading

import rospy
from diagnostic_updater import FrequencyStatusParam, HeaderlessTopicDiagnostic, Updater
from geometry_msgs.msg import Vector3Stamped
from sensor_msgs.msg import FluidPressure, Imu, MagneticField, Temperature
from std_srvs.srv import Trigger, TriggerResponse

from xsens_imu import MTiDevice, XsensError


def quat_to_euler_deg(w, x, y, z):
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


def diag_cov(stddevs):
    s = list(stddevs) if isinstance(stddevs, (list, tuple)) else [stddevs] * 3
    return [s[0] ** 2, 0, 0, 0, s[1] ** 2, 0, 0, 0, s[2] ** 2]


class SensorClock:
    """Map SampleTimeFine (10 kHz sensor clock) to host time. Tracks the lower envelope of
    offset(host - sensor) to remove USB jitter, and follows clock drift slowly."""

    def __init__(self, alpha=0.002):
        self.alpha = alpha
        self.offset = None
        self.last_raw = None
        self.wraps = 0

    def stamp(self, stf, host_time):
        if self.last_raw is not None and stf < self.last_raw and self.last_raw - stf > 2 ** 31:
            self.wraps += 1
        self.last_raw = stf
        t_sensor = (stf + self.wraps * 2 ** 32) * 1e-4
        off = host_time - t_sensor
        if self.offset is None or off < self.offset or abs(off - self.offset) > 0.5:
            self.offset = off  # smaller delay seen, or a big jump (reset)
        else:
            self.offset += self.alpha * (off - self.offset)
        return t_sensor + self.offset


class XsensImuNode:
    def __init__(self):
        p = rospy.get_param
        port = p("~port", "/dev/xsens")
        if not os.path.exists(port) and os.path.exists("/dev/ttyUSB0"):
            rospy.logwarn("%s not found, using /dev/ttyUSB0 (install the udev rules)", port)
            port = "/dev/ttyUSB0"
        baud = int(p("~baudrate", 0)) or None
        self.frame_id = p("~frame_id", "imu_link")
        self.rate = int(p("~rate", 100))
        self.configure = p("~configure", True)
        self.time_source = p("~time_source", "sensor")  # sensor | host
        self.latency = float(p("~latency", 0.0))
        self.mag_scale = float(p("~mag_scale", 1.0))
        self.ori_cov = diag_cov(p("~orientation_stddev", [0.0035, 0.0035, 0.0175]))  # rad
        self.gyr_cov = diag_cov(p("~angular_velocity_stddev", 0.002))               # rad/s
        self.acc_cov = diag_cov(p("~linear_acceleration_stddev", 0.01))             # m/s^2
        self.mag_cov = diag_cov(p("~magnetic_field_stddev", 0.01))
        # visualization-only TF (tf_parent -> tf_child, rotation); off so it never clashes with the robot TF
        self.publish_tf = p("~publish_tf", False)
        self.tf_parent = p("~tf_parent_frame", "xsens_world")
        self.tf_child = p("~tf_child_frame", "xsens_viz")

        self.dev = MTiDevice(port, baud)
        self.dev.open()
        info = self.dev.info()
        rospy.loginfo("Xsens %s (ID %s, FW %s, %s) @ %s %d baud",
                      info["product_code"], info["device_id"], info["firmware"], info["kind"],
                      port, self.dev.baudrate)
        self.kind = info["kind"]
        if self.configure:
            cfg = self.dev.configure_imu(self.rate, self.kind)
            rospy.loginfo("output config: %s", ", ".join("%s@%d" % (n, f) for n, _, f in cfg))
        else:
            rospy.loginfo("keeping device output config: %s",
                          ", ".join("%s@%d" % (n, f) for n, _, f in info.get("output_config", [])))
        self.dev.goto_measurement()

        self.pub_imu = rospy.Publisher("imu/data", Imu, queue_size=50)
        self.pub_mag = rospy.Publisher("imu/mag", MagneticField, queue_size=10)
        self.pub_temp = rospy.Publisher("imu/temperature", Temperature, queue_size=10)
        self.pub_press = rospy.Publisher("imu/pressure", FluidPressure, queue_size=10)
        self.pub_euler = rospy.Publisher("imu/euler", Vector3Stamped, queue_size=10)
        self.tf_pub = None
        if self.publish_tf:
            import tf2_ros
            self.tf_pub = tf2_ros.TransformBroadcaster()
        rospy.Service("~reset_heading", Trigger, self.on_reset_heading)

        self.clock = SensorClock()
        self.last_counter = None
        self.dropped = 0
        self.errors = 0
        self.last_status = 0
        self.updater = Updater()
        self.updater.setHardwareID("%s %s" % (info["product_code"], info["device_id"]))
        self.freq = HeaderlessTopicDiagnostic(
            "imu/data", self.updater,
            FrequencyStatusParam({"min": self.rate * 0.9, "max": self.rate * 1.1}, 0.1, 10))
        self.updater.add("xsens status", self.diag_status)
        rospy.Timer(rospy.Duration(1.0), lambda _: self.updater.update())

    def diag_status(self, stat):
        from diagnostic_msgs.msg import DiagnosticStatus
        lvl = DiagnosticStatus.OK
        msg = "OK"
        if self.dropped or self.errors:
            lvl, msg = DiagnosticStatus.WARN, "packet drops or device errors"
        stat.summary(lvl, msg)
        stat.add("dropped_packets", self.dropped)
        stat.add("device_errors", self.errors)
        stat.add("status_word", "0x%08X" % self.last_status)
        stat.add("bad_checksum", self.dev.parser.bad_checksum)
        return stat

    def on_reset_heading(self, _req):
        if self.kind == "imu":
            return TriggerResponse(False, "IMU models have no orientation output")
        self.dev.reset_heading()
        return TriggerResponse(True, "heading reset (RAM only)")

    def run(self):
        for d in self.dev.measurements():
            if rospy.is_shutdown():
                break
            if "error" in d:
                self.errors += 1
                rospy.logwarn_throttle(5, "MTi error 0x%02X (%s)", d["error"], d["error_text"])
                continue
            c = d.get("packet_counter")
            if c is not None:
                if self.last_counter is not None:
                    gap = (c - self.last_counter) & 0xFFFF
                    if gap > 1:
                        self.dropped += gap - 1
                self.last_counter = c
            self.last_status = d.get("status_word", self.last_status)

            if self.time_source == "sensor" and "sample_time_fine" in d:
                t = self.clock.stamp(d["sample_time_fine"], d["host_time"])
            else:
                t = d["host_time"]
            stamp = rospy.Time.from_sec(t - self.latency)
            self.publish(d, stamp)

    def publish(self, d, stamp):
        if "acceleration" in d or "rate_of_turn" in d or "quaternion" in d:
            m = Imu()
            m.header.stamp = stamp
            m.header.frame_id = self.frame_id
            q = d.get("quaternion")
            if q is not None:
                m.orientation.w, m.orientation.x, m.orientation.y, m.orientation.z = q
                m.orientation_covariance = self.ori_cov
            else:
                m.orientation.w = 1.0
                m.orientation_covariance = [-1.0] + [0.0] * 8  # REP-145: no orientation
            g = d.get("rate_of_turn")
            if g is not None:
                m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = g
                m.angular_velocity_covariance = self.gyr_cov
            else:
                m.angular_velocity_covariance = [-1.0] + [0.0] * 8
            a = d.get("acceleration")
            if a is not None:
                m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = a
                m.linear_acceleration_covariance = self.acc_cov
            else:
                m.linear_acceleration_covariance = [-1.0] + [0.0] * 8
            self.pub_imu.publish(m)
            self.freq.tick()
            if q is not None and self.tf_pub is not None:
                from geometry_msgs.msg import TransformStamped
                tf = TransformStamped()
                tf.header.stamp = stamp
                tf.header.frame_id = self.tf_parent
                tf.child_frame_id = self.tf_child
                tf.transform.rotation = m.orientation
                self.tf_pub.sendTransform(tf)
            if q is not None and self.pub_euler.get_num_connections():
                e = Vector3Stamped()
                e.header = m.header
                e.vector.x, e.vector.y, e.vector.z = quat_to_euler_deg(*q)
                self.pub_euler.publish(e)

        if "magnetic_field" in d:
            mm = MagneticField()
            mm.header.stamp = stamp
            mm.header.frame_id = self.frame_id
            mx, my, mz = (v * self.mag_scale for v in d["magnetic_field"])
            mm.magnetic_field.x, mm.magnetic_field.y, mm.magnetic_field.z = mx, my, mz
            mm.magnetic_field_covariance = self.mag_cov
            self.pub_mag.publish(mm)
        if "temperature" in d:
            tm = Temperature()
            tm.header.stamp = stamp
            tm.header.frame_id = self.frame_id
            tm.temperature = d["temperature"]
            self.pub_temp.publish(tm)
        if "baro_pressure" in d:
            fp = FluidPressure()
            fp.header.stamp = stamp
            fp.header.frame_id = self.frame_id
            fp.fluid_pressure = float(d["baro_pressure"])
            self.pub_press.publish(fp)

    def close(self):
        self.dev.close()


def main():
    rospy.init_node("xsens_imu")
    node = None
    try:
        node = XsensImuNode()
        threading.Thread(target=rospy.spin, daemon=True).start()
        node.run()
    except (XsensError, OSError) as e:
        rospy.logfatal("Xsens: %s", e)
        raise SystemExit(1)
    finally:
        if node:
            node.close()


if __name__ == "__main__":
    main()
