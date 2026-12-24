"""Fetch objects over https, patiently."""

from __future__ import annotations

import base64
import http.client
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

#: Connections that a thread keeps open, by host. Without them most of the
#: time goes into opening one for each of many small objects.
_own = threading.local()
_trust = ssl.create_default_context()


def _connect(host, port):
    proxy = urllib.request.getproxies().get("https")
    if not proxy or urllib.request.proxy_bypass(host):
        return http.client.HTTPSConnection(host, port, timeout=60,
                                           context=_trust)
    proxy = urllib.parse.urlsplit(proxy)
    out = http.client.HTTPSConnection(proxy.hostname, proxy.port, timeout=60,
                                      context=_trust)
    known = f"{proxy.username or ''}:{proxy.password or ''}"
    out.set_tunnel(host, port or 443, {} if known == ":" else {
        "Proxy-Authorization": "Basic " + base64.b64encode(
            urllib.parse.unquote(known).encode()).decode()})
    return out


def _get(url):
    """(status, contents) of a URL."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "https":
        try:
            with urllib.request.urlopen(url, timeout=60) as reply:
                return reply.status, reply.read()
        except urllib.error.HTTPError as error:
            return error.code, b""
    if not hasattr(_own, "open"):
        _own.open = {}
    line = _own.open.pop(parts.netloc, None) \
        or _connect(parts.hostname, parts.port)
    try:
        line.request("GET", parts._replace(
            scheme="", netloc="", fragment="").geturl() or "/")
        reply = line.getresponse()
        found = reply.read()
    except BaseException:
        line.close()
        raise
    _own.open[parts.netloc] = line
    if reply.status in (301, 302, 303, 307, 308):
        return _get(urllib.parse.urljoin(url, reply.headers["Location"]))
    return reply.status, found


def fetch(url: str, tries: int = 6) -> bytes | None:
    """Contents of ``url``, or None when there is nothing there."""
    for attempt in range(tries):
        if attempt > 1:
            time.sleep(0.5 * 2 ** (attempt - 1))
        try:
            status, found = _get(url)
        except (OSError, http.client.HTTPException):
            # At first it may only be a connection that was open for too long.
            if attempt == tries - 1:
                raise
            continue
        if status == 200:
            return found
        if status in (403, 404):
            return None
    raise OSError(f"{url}: status {status}")


def load(path: str) -> bytes:
    """Contents of a file or a URL that has to exist."""
    if "://" not in str(path):
        return Path(path).read_bytes()
    found = fetch(str(path))
    if found is None:
        raise FileNotFoundError(path)
    return found
