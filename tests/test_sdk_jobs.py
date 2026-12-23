import asyncio

import httpx
import pytest

from hybrid_rag import AsyncHybridRAGClient, HybridRAGClient


def test_jobs_sync_and_async():
    job = {"job_id": "job-1", "status": "completed"}
    deletion = {"job_id": "job-1", "deleted": True}
    responses = {
        ("GET", "/jobs"): (200, [job]),
        ("GET", "/jobs/job-1"): (200, job),
        ("DELETE", "/jobs/job-1"): (200, deletion),
        ("DELETE", "/jobs/active"): (409, {"detail": "Job is still active"}),
    }

    def handler(request):
        assert request.headers["Authorization"] == "Bearer test-token"
        status, payload = responses[request.method, request.url.path]
        return httpx.Response(status, json=payload)

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        sdk = HybridRAGClient(api_token="test-token", client=client)
        assert sdk.list_jobs() == [job]
        assert sdk.get_job("job-1") == job
        assert sdk.delete_job("job-1") == deletion
        with pytest.raises(httpx.HTTPStatusError, match="409"):
            sdk.delete_job("active")

    async def run():
        async with httpx.AsyncClient(transport=transport) as client:
            sdk = AsyncHybridRAGClient(api_token="test-token", client=client)
            assert await sdk.list_jobs() == [job]
            assert await sdk.get_job("job-1") == job
            assert await sdk.delete_job("job-1") == deletion
            with pytest.raises(httpx.HTTPStatusError, match="409"):
                await sdk.delete_job("active")

    asyncio.run(run())
