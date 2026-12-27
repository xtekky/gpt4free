"""Read the desktop over VNC-in-WebSocket (as noVNC does) and save a PNG.

Usage: rfb_screenshot.py ws://host:port/path out.png [seconds]

Waits until the screen shows more than a plain background. Standard library
only, because it runs in minimal containers and on CI hosts.
"""
import base64
import os
import socket
import struct
import sys
import time
import zlib
from urllib.parse import urlsplit


class Channel:
    def __init__(self, url: str) -> None:
        parts = urlsplit(url)
        self.sock = socket.create_connection((parts.hostname, parts.port or 80), timeout=20)
        key = base64.b64encode(os.urandom(16)).decode()
        self.sock.sendall((
            f"GET {parts.path} HTTP/1.1\r\nHost: {parts.netloc}\r\nUpgrade: websocket\r\n"
            f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n"
            f"Sec-WebSocket-Protocol: binary\r\nOrigin: http://{parts.netloc}\r\n\r\n").encode())
        self.raw = b""
        while b"\r\n\r\n" not in self.raw:
            self._more()
        head, self.raw = self.raw.split(b"\r\n\r\n", 1)
        if b" 101 " not in head.split(b"\r\n")[0]:
            raise ConnectionError(head.split(b"\r\n")[0].decode())
        self.data = bytearray()

    def _more(self) -> None:
        chunk = self.sock.recv(1 << 16)
        if not chunk:
            raise ConnectionError("connection closed")
        self.raw += chunk

    def _take(self, count: int) -> bytes:
        while len(self.raw) < count:
            self._more()
        part, self.raw = self.raw[:count], self.raw[count:]
        return part

    def read(self, count: int) -> bytes:
        while len(self.data) < count:
            first, second = self._take(2)
            size = second & 127
            if size == 126:
                size = struct.unpack(">H", self._take(2))[0]
            elif size == 127:
                size = struct.unpack(">Q", self._take(8))[0]
            payload = self._take(size)
            if first & 15 == 8:
                raise ConnectionError("WebSocket closed")
            if first & 15 in (0, 1, 2):
                self.data += payload
        part = bytes(self.data[:count])
        del self.data[:count]
        return part

    def write(self, payload: bytes) -> None:
        mask = os.urandom(4)
        head = bytes([0x82, 0x80 | len(payload)]) + mask  # all messages are short
        self.sock.sendall(head + bytes(b ^ mask[i % 4] for i, b in enumerate(payload)))


def capture(url: str) -> tuple[int, int, bytes]:
    rfb = Channel(url)
    if not rfb.read(12).startswith(b"RFB 003."):
        raise ConnectionError("no VNC server")
    rfb.write(b"RFB 003.008\n")
    types = rfb.read(rfb.read(1)[0])
    if 1 not in types:
        raise ConnectionError(f"unexpected security types {list(types)}")
    rfb.write(b"\x01")
    if rfb.read(4) != b"\0\0\0\0":
        raise ConnectionError("VNC login failed")
    rfb.write(b"\x01")
    width, height = struct.unpack(">HH", rfb.read(4))
    rfb.read(16)
    rfb.read(struct.unpack(">I", rfb.read(4))[0])
    # 32 bit, little endian, red in the first byte; raw encoding
    rfb.write(b"\0\0\0\0" + struct.pack(">BBBBHHHBBBxxx", 32, 24, 0, 1, 255, 255, 255, 0, 8, 16))
    rfb.write(struct.pack(">BxHi", 2, 1, 0))
    rfb.write(struct.pack(">BBHHHH", 3, 0, 0, 0, width, height))
    screen = bytearray(width * height * 4)
    seen = 0
    while seen < width * height:
        kind = rfb.read(1)[0]
        if kind == 0:
            for _ in range(struct.unpack(">xH", rfb.read(3))[0]):
                x, y, w, h, encoding = struct.unpack(">HHHHi", rfb.read(12))
                if encoding != 0:
                    raise ConnectionError(f"unexpected encoding {encoding}")
                pixels = rfb.read(w * h * 4)
                for row in range(h):
                    start = ((y + row) * width + x) * 4
                    screen[start:start + w * 4] = pixels[row * w * 4:(row + 1) * w * 4]
                seen += w * h
        elif kind == 1:
            rfb.read(struct.unpack(">xxxH", rfb.read(5))[0] * 6)
        elif kind == 3:
            rfb.read(struct.unpack(">xxxI", rfb.read(7))[0])
        elif kind != 2:
            raise ConnectionError(f"unexpected message {kind}")
    return width, height, bytes(screen)


def save_png(path: str, width: int, height: int, screen: bytes) -> None:
    rows = bytearray()
    for y in range(height):
        row = bytearray(screen[y * width * 4:(y + 1) * width * 4])
        row[3::4] = b"\xff" * width
        rows += b"\0" + row

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    with open(path, "wb") as file:
        file.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
                   + chunk(b"IDAT", zlib.compress(bytes(rows))) + chunk(b"IEND", b""))


def main() -> int:
    url, path = sys.argv[1:3]
    deadline = time.monotonic() + (float(sys.argv[3]) if len(sys.argv) > 3 else 60)
    problem = "not tried"
    while time.monotonic() < deadline:
        try:
            width, height, screen = capture(url)
            save_png(path, width, height, screen)
            # An empty X screen has one or two colours; XFCE's panel and
            # wallpaper have hundreds.
            colours = len({screen[i:i + 3] for i in range(0, len(screen), 4)})
            if colours > 100:
                print(f"ok   desktop picture {width}x{height}, {colours} colours: {path}")
                return 0
            problem = f"screen is empty ({colours} colours)"
        except (OSError, struct.error) as error:
            problem = str(error)
        time.sleep(3)
    print(f"FAIL desktop picture: {problem}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
