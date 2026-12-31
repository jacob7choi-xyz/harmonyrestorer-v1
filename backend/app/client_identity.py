"""The client key that per-client controls attribute a request to."""

from __future__ import annotations

import ipaddress
import json

from starlette.requests import Request

from app.config import ClientIdentitySource, settings

# Set by the Lambda Web Adapter on each request it forwards. In adapter 1.1.0 (src/lib.rs,
# fetch_response) it is added with HeaderMap::insert, which removes any value the caller
# sent under the same name.
LAMBDA_REQUEST_CONTEXT_HEADER = "x-amzn-request-context"

# One IPv6 subscriber is usually allocated at least a /64, and can pick any address in it,
# so per-client limits count the block rather than the address
IPV6_CLIENT_PREFIX = 64


def client_identity(request: Request) -> str | None:
    """Return the key this backend attributes a request to.

    With CLIENT_IDENTITY=connection (the default), the address is
    request.client.host. Uvicorn sets it from the connection, or from
    X-Forwarded-For when the request comes from a proxy it trusts (the
    proxy-headers and forwarded-allow-ips settings in the Dockerfile CMD).

    With CLIENT_IDENTITY=lambda_request_context, the address is http.sourceIp
    from the request context the Lambda Web Adapter forwards. Only a host that
    runs the adapter may use this mode: elsewhere a caller can send the header
    themselves.

    The key is the address for IPv4, and the address's /64 block for IPv6 (see
    client_key). The rate limiter and the per-IP job cap both read the key
    through this function, so they agree on who the client is.

    Args:
        request: The incoming request.

    Returns:
        The client's key, or None when the server has no usable client
        address for the request, which points to a proxy misconfiguration.
    """
    if settings.client_identity_source is ClientIdentitySource.LAMBDA_REQUEST_CONTEXT:
        return _lambda_source_ip(request.headers.get(LAMBDA_REQUEST_CONTEXT_HEADER))
    if request.client is None:
        return None
    try:
        return client_key(ipaddress.ip_address(request.client.host))
    except ValueError:
        # Not an address, for example the name a test client reports; kept as before
        return request.client.host


def client_key(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> str:
    """Return the per-client key for *address*.

    An IPv4 address is its own key, including one written in IPv6 form
    (::ffff:a.b.c.d), which a dual-stack socket reports for IPv4 clients. An IPv6
    address is keyed by its /64 block, so one subscriber counts once whichever
    address in its allocation it uses.

    Args:
        address: A parsed client address.

    Returns:
        The canonical address for IPv4, or the block in CIDR form for IPv6.
    """
    if isinstance(address, ipaddress.IPv6Address):
        if address.ipv4_mapped is not None:
            return str(address.ipv4_mapped)
        return str(ipaddress.IPv6Network((address, IPV6_CLIENT_PREFIX), strict=False))
    return str(address)


def _lambda_source_ip(header: str | None) -> str | None:
    """Return the key for http.sourceIp in a Lambda request context, or None if unusable."""
    if header is None:
        return None
    try:
        context = json.loads(header)
    except json.JSONDecodeError:
        return None
    http = context.get("http") if isinstance(context, dict) else None
    source_ip = http.get("sourceIp") if isinstance(http, dict) else None
    if not isinstance(source_ip, str):
        return None
    try:
        address = ipaddress.ip_address(source_ip)
    except ValueError:
        return None
    return client_key(address)
