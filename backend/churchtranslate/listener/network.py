"""Find the addresses phones on the church Wi-Fi can use to reach this computer (L2, L3)."""

from __future__ import annotations

import ipaddress
import socket
from typing import Any

import psutil


def _primary_ip() -> str | None:
    """Address of the interface the OS would route outward with. UDP connect sends no packets; works offline
    as long as there is a default route (a router), which a church Wi-Fi network has."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return None
    finally:
        s.close()


TUNNELS = ("utun", "tun", "tap", "wg", "ppp", "ipsec", "tailscale", "zt")  # VPNs: phones on the Wi-Fi can't use them
CGNAT = ipaddress.ip_network("100.64.0.0/10")  # Tailscale and carrier NAT, never a church Wi-Fi address


def _usable(ip: str, interface: str = "") -> bool:
    a = ipaddress.ip_address(ip)
    if a.is_loopback or a.is_link_local or a.is_multicast or a.is_unspecified or a in CGNAT:
        return False
    return not interface.lower().startswith(TUNNELS)


def lan_addresses() -> list[dict[str, Any]]:
    """IPv4 addresses on interfaces that are up, the routed one first. Link-local (169.254.x: no DHCP, phones
    can't reach it reliably) and loopback are left out."""
    stats = psutil.net_if_stats()
    primary = _primary_ip()
    out = []
    for name, addrs in psutil.net_if_addrs().items():
        if not stats.get(name) or not stats[name].isup:
            continue
        for a in addrs:
            if a.family != socket.AF_INET or not _usable(a.address, name):
                continue
            out.append({"ip": a.address, "interface": name, "primary": a.address == primary,
                        "private": ipaddress.ip_address(a.address).is_private})  # fmt: skip
    out.sort(key=lambda x: (not x["primary"], not x["private"], x["interface"]))
    return out


def mdns_name() -> str | None:
    """macOS answers <ComputerName>.local itself; elsewhere we don't advertise one, so return None."""
    import sys  # noqa: PLC0415

    if sys.platform != "darwin":
        return None
    host = socket.gethostname()
    return host if host.endswith(".local") else f"{host}.local"


def listener_urls(port: int) -> list[dict[str, Any]]:
    urls = [{"url": f"http://{a['ip']}:{port}/", "kind": "ip", "interface": a["interface"], "primary": a["primary"]}
            for a in lan_addresses()]  # fmt: skip
    name = mdns_name()
    if name:
        urls.append({"url": f"http://{name}:{port}/", "kind": "mdns", "interface": None, "primary": False})
    return urls
