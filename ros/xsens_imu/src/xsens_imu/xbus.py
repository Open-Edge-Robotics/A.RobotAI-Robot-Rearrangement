"""Xsens Xbus protocol: frame building and parsing (MTi 1/10/100/300/600 series).

Frame:    0xFA | BID(0xFF) | MID | LEN | [LENext(2B) if LEN==0xFF] | DATA | CS
Checksum: low 8 bits of the sum of bytes BID..CS == 0
"""
import struct

PREAMBLE = 0xFA
BID_MASTER = 0xFF


class MID:
    WAKEUP = 0x3E
    WAKEUP_ACK = 0x3F
    GOTO_CONFIG = 0x30
    GOTO_MEASUREMENT = 0x10
    RESET = 0x40
    REQ_DID = 0x00
    DEVICE_ID = 0x01
    REQ_PRODUCT_CODE = 0x1C
    REQ_FW_REV = 0x12
    REQ_HW_VERSION = 0x1E
    SET_BAUDRATE = 0x18
    OUTPUT_CONFIGURATION = 0xC0
    ALIGNMENT_ROTATION = 0xEC
    SET_NO_ROTATION = 0x22
    RESET_ORIENTATION = 0xA4
    SET_FILTER_PROFILE = 0x64
    REQ_AVAILABLE_FILTER_PROFILES = 0x62
    MTDATA2 = 0x36
    ERROR = 0x42
    WARNING = 0x43

    @staticmethod
    def ack(mid):
        return (mid + 1) & 0xFF


ERROR_CODES = {
    0x03: "invalid period",
    0x04: "invalid message",
    0x1E: "timer overflow",
    0x20: "invalid baudrate",
    0x21: "invalid parameter",
    0x28: "device error",
    0x29: "data overflow",
    0x2A: "buffer overflow",
}

# Xbus SetBaudrate codes
BAUD_CODES = {
    4000000: 0x0D, 3686400: 0x0E, 2000000: 0x0C, 921600: 0x80, 460800: 0x00,
    230400: 0x01, 115200: 0x02, 76800: 0x03, 57600: 0x04, 38400: 0x05,
    28800: 0x06, 19200: 0x07, 14400: 0x08, 9600: 0x09,
}
BAUD_FROM_CODE = {v: k for k, v in BAUD_CODES.items()}


def checksum(body):
    """body = bytes BID..DATA. Returns CS."""
    return (-sum(body)) & 0xFF


def build(mid, data=b""):
    n = len(data)
    if n < 0xFF:
        body = bytes([BID_MASTER, mid, n]) + data
    else:
        body = bytes([BID_MASTER, mid, 0xFF]) + struct.pack(">H", n) + data
    return bytes([PREAMBLE]) + body + bytes([checksum(body)])


class Message:
    __slots__ = ("mid", "data")

    def __init__(self, mid, data):
        self.mid = mid
        self.data = data

    def __repr__(self):
        return "Message(mid=0x%02X, len=%d)" % (self.mid, len(self.data))


class FrameParser:
    """Byte stream -> Message. On a bad checksum/length, drop one byte and resync."""

    MAX_LEN = 2048

    def __init__(self):
        self.buf = bytearray()
        self.bad_checksum = 0

    def feed(self, chunk):
        self.buf += chunk
        out = []
        buf = self.buf
        while True:
            i = buf.find(PREAMBLE)
            if i < 0:
                buf.clear()
                break
            if i:
                del buf[:i]
            if len(buf) < 5:
                break
            if buf[1] != BID_MASTER:
                del buf[0]
                continue
            n = buf[3]
            hdr = 4
            if n == 0xFF:
                if len(buf) < 6:
                    break
                n = (buf[4] << 8) | buf[5]
                hdr = 6
                if n > self.MAX_LEN:
                    del buf[0]
                    continue
            total = hdr + n + 1
            if len(buf) < total:
                break
            if sum(buf[1:total]) & 0xFF:
                self.bad_checksum += 1
                del buf[0]
                continue
            out.append(Message(buf[2], bytes(buf[hdr:hdr + n])))
            del buf[:total]
        return out
