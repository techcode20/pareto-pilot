"""Offline guard: inside the `with` block any connection to a non-loopback address is refused and logged.
This is a process-level guard (Python sockets and DNS), not an OS firewall."""
import ipaddress, socket, threading

LOOPBACK_NAMES = {"localhost", "127.0.0.1", "::1"}

_patch_lock = threading.RLock()
_patched = False

def is_local(host):
    if host in LOOPBACK_NAMES: return True
    try: return ipaddress.ip_address(host).is_loopback
    except ValueError: return False

def _is_ip(host):
    try: ipaddress.ip_address(host); return True
    except ValueError: return False

class NetworkGuard:
    def __init__(self):
        self.blocked, self.local = [], set()
        self._lock = threading.RLock()

    def _check(self, host):
        with self._lock:
            h = str(host)
            if is_local(h):
                self.local.add(h); return
            self.blocked.append(h)
            raise ConnectionRefusedError(f"offline mode: connection to {h} blocked")

    def __enter__(self):
        global _patched
        with _patch_lock:
            if _patched:
                raise RuntimeError("NetworkGuard is not re-entrant; only one guard may be active at a time")
            guard = self
            self._orig = (socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo)
            o_connect, o_connect_ex, o_gai = self._orig
            def connect(s, addr):
                if isinstance(addr, tuple): guard._check(addr[0])
                return o_connect(s, addr)
            def connect_ex(s, addr):
                if isinstance(addr, tuple): guard._check(addr[0])
                return o_connect_ex(s, addr)
        def getaddrinfo(host, *a, **k):
            if host is not None and not is_local(str(host)) and not _is_ip(str(host)):
                with self._lock:
                    guard.blocked.append(str(host))
                raise socket.gaierror(f"offline mode: lookup of {host} blocked")
            return o_gai(host, *a, **k)
            socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo = connect, connect_ex, getaddrinfo
            _patched = True
        return self

    def __exit__(self, *exc):
        global _patched
        with _patch_lock:
            socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo = self._orig
            _patched = False
        return False
