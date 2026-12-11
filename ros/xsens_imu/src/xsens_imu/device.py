"""Xsens MTi device control (pyserial, no ROS dependency)."""
import struct
import time

import serial

from . import mtdata2
from .xbus import BAUD_CODES, BAUD_FROM_CODE, ERROR_CODES, MID, FrameParser, build

DEFAULT_PORT = "/dev/xsens"  # udev symlink
AUTOBAUD_ORDER = (115200, 921600, 2000000, 460800, 230400, 57600, 38400, 19200, 9600)


class XsensError(RuntimeError):
    pass


def device_kind(product_code):
    """Product code -> 'imu' | 'vru' | 'ahrs' | 'gnss' (MTi-1/2/3/7, MTi-10/20/30, MTi-100/200/300,
    MTi-G-7x0, MTi-610/620/630/670/680, ...). Falls back to 'ahrs'."""
    pc = product_code.upper().replace(" ", "")
    if "-G-" in pc or "MTI-G" in pc or pc.startswith("MTI-7") or pc.startswith("MTI-67") \
            or pc.startswith("MTI-68") or pc.startswith("MTI-8"):
        return "gnss"
    digits = ""
    for ch in pc[4:] if pc.startswith("MTI-") else pc:
        if ch.isdigit():
            digits += ch
        elif digits:
            break
    if not digits:
        return "ahrs"
    # MTi-1 series: one digit; MTi-10 and MTi-100/200/300 (old naming): first digit;
    # MTi-6x0 and MTi-3x0 (new naming, middle digit not 0): second digit
    d = digits[1] if (len(digits) == 3 and digits[1] != "0") else digits[0]
    return {"1": "imu", "2": "vru", "3": "ahrs", "7": "gnss"}.get(d, "ahrs")


class MTiDevice:
    def __init__(self, port=DEFAULT_PORT, baudrate=None, timeout=0.05):
        self.port = port
        self.ser = serial.Serial()
        self.ser.port = port
        self.ser.timeout = timeout
        self.parser = FrameParser()
        self._pending = []
        self.baudrate = baudrate

    # ------------------------------------------------------------ connection
    def open(self):
        self.ser.baudrate = self.baudrate or AUTOBAUD_ORDER[0]
        self.ser.open()
        try:
            self.ser.set_low_latency_mode(True)  # FTDI latency_timer 16 ms → 1 ms
        except Exception:
            pass
        if self.baudrate:
            self.goto_config()
        else:
            self.baudrate = self._autobaud()
        return self

    def close(self):
        if self.ser.is_open:
            self.ser.close()

    def __enter__(self):
        return self.open()

    def __exit__(self, *exc):
        self.close()

    def _autobaud(self):
        for baud in AUTOBAUD_ORDER:
            self.ser.baudrate = baud
            self.ser.reset_input_buffer()
            self.parser = FrameParser()
            self._pending = []
            try:
                self.goto_config(timeout=0.4, retries=2)
                return baud
            except XsensError:
                continue
        raise XsensError("no MTi response on %s (tried baud rates %s)" % (self.port, AUTOBAUD_ORDER))

    # ------------------------------------------------------------ low-level I/O
    def write(self, mid, data=b""):
        self.ser.write(build(mid, data))

    def read_messages(self):
        """Read messages from the receive buffer (waits up to timeout)."""
        if self._pending:
            out, self._pending = self._pending, []
            return out
        chunk = self.ser.read(max(1, self.ser.in_waiting))
        return self.parser.feed(chunk) if chunk else []

    def request(self, mid, data=b"", timeout=1.0, retries=1, ack=None):
        ack = MID.ack(mid) if ack is None else ack
        for _ in range(retries):
            self.write(mid, data)
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                msgs = self.read_messages()
                for k, m in enumerate(msgs):
                    if m.mid == ack:
                        self._pending = msgs[k + 1:]
                        return m.data
                    if m.mid == MID.ERROR:
                        code = m.data[0] if m.data else -1
                        raise XsensError("MTi error 0x%02X (%s) for MID 0x%02X"
                                         % (code, ERROR_CODES.get(code, "?"), mid))
        raise XsensError("MID 0x%02X response timeout" % mid)

    # ------------------------------------------------------------ state
    def goto_config(self, timeout=1.0, retries=3):
        self.request(MID.GOTO_CONFIG, timeout=timeout, retries=retries)

    def goto_measurement(self):
        self.request(MID.GOTO_MEASUREMENT)

    def reset(self):
        self.request(MID.RESET)

    # ------------------------------------------------------------ info
    def info(self):
        did = self.request(MID.REQ_DID)
        pc = self.request(MID.REQ_PRODUCT_CODE).split(b"\x00")[0].decode(errors="replace").strip()
        fw = self.request(MID.REQ_FW_REV)
        info = {
            "device_id": did.hex().upper() if len(did) != 4 else "%08X" % struct.unpack(">I", did)[0],
            "product_code": pc,
            "firmware": "%d.%d.%d" % tuple(fw[:3]) if len(fw) >= 3 else fw.hex(),
            "kind": device_kind(pc),
            "baudrate": self.baudrate,
            "port": self.port,
        }
        try:
            hw = self.request(MID.REQ_HW_VERSION, timeout=0.3)
            info["hardware"] = "%d.%d" % (hw[0], hw[1]) if len(hw) >= 2 else hw.hex()
        except XsensError:
            pass
        try:
            info["output_config"] = self.get_output_config()
        except XsensError:
            pass
        return info

    def get_output_config(self):
        return mtdata2.parse_output_config(self.request(MID.OUTPUT_CONFIGURATION))

    def set_output_config(self, items, precision=0, coord=mtdata2.COORD_ENU):
        payload = mtdata2.build_output_config(items, precision, coord)
        return mtdata2.parse_output_config(self.request(MID.OUTPUT_CONFIGURATION, payload))

    def set_baudrate(self, baud):
        """Takes effect after a reset: call reset(), then reopen at the new baud rate."""
        self.request(MID.SET_BAUDRATE, bytes([BAUD_CODES[baud]]))

    def get_baudrate(self):
        return BAUD_FROM_CODE.get(self.request(MID.SET_BAUDRATE)[0])

    def reset_heading(self):
        """In measurement mode: set the current heading to 0 (RAM only, lost on power off)."""
        self.write(MID.RESET_ORIENTATION, struct.pack(">H", 0x0001))

    # ------------------------------------------------------------ measurement
    def configure_imu(self, rate=100, kind="ahrs",
                      extras=("magnetic_field", "temperature", "baro_pressure", "status_word")):
        """Apply the output settings needed for a ROS Imu message. Unsupported outputs
        are dropped automatically. Returns the settings actually applied."""
        slow = {"temperature": min(rate, 100), "baro_pressure": min(rate, 100)}
        core = [("packet_counter", 0xFFFF), ("sample_time_fine", 0xFFFF),
                ("acceleration", rate), ("rate_of_turn", rate)]
        optional = ([] if kind == "imu" else ["quaternion"]) + list(extras)

        def items(opts):
            return core + [(o, slow.get(o, rate)) for o in opts]

        try:
            return self.set_output_config(items(optional))
        except XsensError:
            pass
        ok = []
        for o in optional:  # probe one by one
            try:
                self.set_output_config(items(ok + [o]))
                ok.append(o)
            except XsensError:
                pass
        return self.set_output_config(items(ok))

    def measurements(self):
        """Endless generator of MTData2 dicts, each with 'host_time' (time.time())."""
        while True:
            for m in self.read_messages():
                if m.mid == MID.MTDATA2:
                    d = mtdata2.parse(m.data)
                    d["host_time"] = time.time()
                    yield d
                elif m.mid == MID.ERROR:
                    code = m.data[0] if m.data else -1
                    yield {"error": code, "error_text": ERROR_CODES.get(code, "?"),
                           "host_time": time.time()}
