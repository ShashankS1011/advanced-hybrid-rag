/**
 * OpenAI-compatible proxy over Cloudflare Workers AI (Free Tier: 10,000 Neurons/day, $0, no card).
 * Exposes GET /health, GET /v1/models, and POST /v1/chat/completions (streaming SSE & JSON).
 */

let windowDay = new Date().toISOString().slice(0, 10);
let windowCount = 0;

function corsHeaders(env) {
  return {
    "Access-Control-Allow-Origin": env.ALLOWED_ORIGINS || "*",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, Authorization",
  };
}

function jsonResponse(payload, status, env) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { "Content-Type": "application/json", ...corsHeaders(env) },
  });
}

function authorize(request, env) {
  const expected = (env.PROXY_SHARED_TOKEN || "").trim();
  if (!expected) return true;
  const auth = request.headers.get("Authorization") || "";
  const token = auth.toLowerCase().startsWith("bearer ") ? auth.slice(7).trim() : "";
  return token === expected;
}

function consumeQuota(env) {
  const today = new Date().toISOString().slice(0, 10);
  if (today !== windowDay) {
    windowDay = today;
    windowCount = 0;
  }
  const limit = Number.parseInt(env.DAILY_REQUEST_LIMIT || "250", 10);
  if (Number.isFinite(limit) && limit > 0 && windowCount >= limit) {
    return false;
  }
  windowCount += 1;
  return true;
}

function toOpenAISSEStream(cfStream, model) {
  const encoder = new TextEncoder();
  const decoder = new TextDecoder();
  let buffer = "";

  return cfStream.pipeThrough(
    new TransformStream({
      transform(chunk, controller) {
        buffer += decoder.decode(chunk, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";

        for (const rawLine of lines) {
          const line = rawLine.trim();
          if (!line.startsWith("data:")) continue;
          const payload = line.slice(5).trim();
          if (!payload || payload === "[DONE]") {
            if (payload === "[DONE]") {
              controller.enqueue(encoder.encode("data: [DONE]\n\n"));
            }
            continue;
          }
          try {
            const parsed = JSON.parse(payload);
            const token =
              typeof parsed.response === "string"
                ? parsed.response
                : parsed?.choices?.[0]?.delta?.content || "";
            if (token) {
              const out = JSON.stringify({
                id: "cf-workers-ai",
                object: "chat.completion.chunk",
                model,
                choices: [{ index: 0, delta: { content: token }, finish_reason: null }],
              });
              controller.enqueue(encoder.encode(`data: ${out}\n\n`));
            }
          } catch {
            // Skip malformed heartbeat lines
          }
        }
      },
      flush(controller) {
        controller.enqueue(encoder.encode("data: [DONE]\n\n"));
      },
    }),
  );
}

export default {
  async fetch(request, env) {
    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: corsHeaders(env) });
    }

    const url = new URL(request.url);
    if (request.method === "GET" && url.pathname === "/health") {
      return jsonResponse(
        {
          status: "ok",
          provider: "cloudflare-workers-ai",
          model: env.DEFAULT_MODEL || "@cf/meta/llama-3.1-8b-instruct",
        },
        200,
        env,
      );
    }

    if (!authorize(request, env)) {
      return jsonResponse({ error: { message: "Unauthorized" } }, 401, env);
    }

    if (request.method === "GET" && url.pathname === "/v1/models") {
      const model = env.DEFAULT_MODEL || "@cf/meta/llama-3.1-8b-instruct";
      return jsonResponse({ object: "list", data: [{ id: model, object: "model" }] }, 200, env);
    }

    if (request.method === "POST" && url.pathname === "/v1/chat/completions") {
      if (!consumeQuota(env)) {
        return jsonResponse(
          { error: { message: "Daily free-tier proxy quota reached (rate_limit_exceeded)." } },
          429,
          env,
        );
      }

      let body;
      try {
        body = await request.json();
      } catch {
        return jsonResponse({ error: { message: "Invalid JSON body." } }, 400, env);
      }

      const model = body.model || env.DEFAULT_MODEL || "@cf/meta/llama-3.1-8b-instruct";
      const messages = Array.isArray(body.messages) ? body.messages : [];
      const stream = Boolean(body.stream);
      const maxTokens = Number.isFinite(body.max_tokens) ? body.max_tokens : 1024;
      const temperature = Number.isFinite(body.temperature) ? body.temperature : 0.1;

      const aiResult = await env.AI.run(model, {
        messages,
        max_tokens: maxTokens,
        temperature,
        stream,
      });

      if (stream) {
        return new Response(toOpenAISSEStream(aiResult, model), {
          status: 200,
          headers: {
            "Content-Type": "text/event-stream; charset=utf-8",
            "Cache-Control": "no-cache",
            ...corsHeaders(env),
          },
        });
      }

      const content =
        typeof aiResult?.response === "string"
          ? aiResult.response
          : aiResult?.choices?.[0]?.message?.content || "";
      return jsonResponse(
        {
          id: "cf-workers-ai",
          object: "chat.completion",
          model,
          choices: [{ index: 0, message: { role: "assistant", content }, finish_reason: "stop" }],
        },
        200,
        env,
      );
    }

    return jsonResponse({ error: { message: "Not found" } }, 404, env);
  },
};
