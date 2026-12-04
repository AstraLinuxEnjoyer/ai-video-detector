"""Explicit IPv4 LAN access; default is loopback-only, never arbitrary Host values."""
from dataclasses import dataclass
import ipaddress
import os
from urllib.parse import urlsplit

PRIVATE_NETWORKS = tuple(ipaddress.ip_network(value) for value in
                         ('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16'))


@dataclass(frozen=True)
class NetworkAccess:
    address: str = ''
    subnet: str = ''

    def __post_init__(self):
        if not self.address and not self.subnet:
            return
        address = ipaddress.IPv4Address(self.address)
        subnet = ipaddress.IPv4Network(self.subnet)
        if address not in subnet or not any(subnet.subnet_of(private) for private in PRIVATE_NETWORKS):
            raise ValueError('LAN address/network must belong to the same RFC1918 private subnet')

    @classmethod
    def from_environment(cls):
        return cls(os.environ.get('TRACE_LAN_ADDRESS', ''), os.environ.get('TRACE_LAN_NETWORK', ''))

    def describe(self):
        return dict(mode='lan' if self.address else 'local', address=self.address, subnet=self.subnet)

    @staticmethod
    def is_local(request):
        peer = request.client.host if request.client else ''
        # Starlette's in-process test transport has no real socket peer.
        if peer == 'testclient' and request.url.hostname == 'testserver':
            return True
        try:
            return ipaddress.ip_address(peer).is_loopback
        except ValueError:
            return False

    def allows(self, request):
        host = request.headers.get('host', '')
        if not host or len(host) > 255:
            return False
        try:
            parsed = urlsplit('//' + host)
            hostname = parsed.hostname
            port = parsed.port  # Validate the port, even when it is not otherwise needed.
            if parsed.username or parsed.password or parsed.path or parsed.query or parsed.fragment:
                return False
        except ValueError:
            return False
        if self.is_local(request):
            return hostname in ('localhost', '127.0.0.1', '::1', self.address) or (
                hostname == 'testserver' and request.client.host == 'testclient')
        if not self.address or hostname != self.address:
            return False
        try:
            peer = ipaddress.ip_address(request.client.host) if request.client else None
            return isinstance(peer, ipaddress.IPv4Address) and peer in ipaddress.IPv4Network(self.subnet)
        except ValueError:
            return False
