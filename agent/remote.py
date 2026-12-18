"""WebSocket adapter for the local JPEG comparison client and offline fixtures."""
import base64
import ipaddress
import json
from urllib.parse import urlsplit

from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

from .persistent import GatewayError, InferenceModel


def _endpoint(base):
    url = urlsplit(base.rstrip("/"))
    scheme = {"http": "ws", "https": "wss", "ws": "ws", "wss": "wss"}.get(url.scheme)
    host = url.hostname
    if (not scheme or not host or url.port == 0 or not base.isprintable()
            or any(c.isspace() or c in "@?#%\\" for c in base)):
        raise ValueError("Expected a loopback gateway URL without credentials, query or fragment")
    if host != "localhost" and not ipaddress.ip_address(host).is_loopback:
        raise ValueError("Forward the vLLM gateway to loopback")
    path = url.path.removesuffix("/responses").removesuffix("/skydive")
    if not path.endswith("/v1"):
        raise ValueError("Expected a gateway URL ending in /v1 or /v1/skydive")
    return url._replace(scheme=scheme, path=path + "/skydive")


class SessionModel(InferenceModel):
    backend = "session"

    def __init__(self, base_url, model, api_key=None, *, watermark=.80, timeout=90):
        super().__init__(model, watermark=watermark, timeout=timeout)
        self.url = _endpoint(base_url)
        if api_key and (len(api_key) > 4096 or not all("!" <= c <= "~" for c in api_key)):
            raise ValueError("Invalid API key")
        self.headers = {"Authorization": "Bearer " + api_key} if api_key else {}

    async def open(self):
        try:
            ws = await connect(self.url.geturl(), proxy=None, compression=None,
                               additional_headers=self.headers, open_timeout=6, close_timeout=1)
        except WebSocketException as error:
            raise GatewayError("Model gateway connection failed") from error
        return _Socket(ws)


class _Socket:
    def __init__(self, ws):
        self.ws = ws

    async def send(self, message):
        images = [base64.b64encode(b).decode("ascii") if b is not None else None for b in message["images"]]
        try:
            await self.ws.send(json.dumps(dict(message, images=images), ensure_ascii=False))
        except WebSocketException as error:
            raise GatewayError("Persistent inference failed. Check the gateway connection.") from error

    async def receive(self):
        try:
            return json.loads(await self.ws.recv())
        except WebSocketException as error:
            raise GatewayError("Persistent inference failed. Check the gateway connection.") from error

    async def check(self):
        try:
            pong = await self.ws.ping()
            await pong
        except WebSocketException as error:
            raise GatewayError("Model gateway connection closed") from error

    async def aclose(self):
        await self.ws.close()
