import asyncio

import httpx
import pytest

from hybrid_rag import AsyncHybridRAGClient, HybridRAGClient


def test_page_preview_sync_and_async():
    image = b"\x89PNG\r\n\x1a\n"

    def handler(request):
        assert request.method == "GET"
        assert request.headers["Authorization"] == "Bearer test-token"
        if request.url.path == "/documents/missing/pages/2.png":
            return httpx.Response(404)
        if request.url.path == "/documents/document/pages/2.png":
            assert dict(request.url.params) == {"file": "annual & report.pdf", "dpi": "120"}
        else:
            assert request.url.path == "/documents/document/pages/3.png"
            assert dict(request.url.params) == {"dpi": "150"}
        return httpx.Response(200, content=image, headers={"Content-Type": "image/png"})

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        sdk = HybridRAGClient(api_token="test-token", client=client)
        assert sdk.get_page_preview("document", 2, file="annual & report.pdf", dpi=120) == image
        with pytest.raises(httpx.HTTPStatusError, match="404"):
            sdk.get_page_preview("missing", 2)

    async def run():
        async with httpx.AsyncClient(transport=transport) as client:
            sdk = AsyncHybridRAGClient(api_token="test-token", client=client)
            assert await sdk.get_page_preview("document", 3) == image
            with pytest.raises(httpx.HTTPStatusError, match="404"):
                await sdk.get_page_preview("missing", 2)

    asyncio.run(run())
