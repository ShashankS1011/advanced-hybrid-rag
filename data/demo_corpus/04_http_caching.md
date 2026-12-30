# HTTP Caching Headers and Conditional Requests

HTTP caching reduces latency and origin server load by allowing browsers and intermediary proxies to reuse previously fetched responses. The `Cache-Control` response header defines freshness rules: `max-age=3600` permits reuse for one hour, `no-store` forbids caching sensitive data, and `public` or `private` controls whether shared caches may store the response.

When a cached response becomes stale, the client can issue a conditional request using validators rather than downloading the full payload again. The server attaches an `ETag` (an opaque version token) or `Last-Modified` timestamp to the original response.

On subsequent requests, the client sends `If-None-Match` with the saved `ETag` value. If the resource has not changed, the server replies with status `304 Not Modified` and an empty body, confirming the client can continue using its cached copy.
