/**
 * Universal OpenAI-Compatible Provider Adapter (src/gateway/providers/openai_compat_provider.js)
 *
 * Zero-dependency `fetch` adapter supporting:
 *   - `groq`        : https://api.groq.com/openai/v1          (GROQ_API_KEY)
 *   - `openrouter`  : https://openrouter.ai/api/v1            (OPENROUTER_API_KEY)
 *   - `openai`      : https://api.openai.com/v1               (OPENAI_API_KEY)
 *   - `ollama`      : http://localhost:11434/v1               (OLLAMA_BASE_URL / OLLAMA_MODEL)
 *   - `llm_gateway` : http://localhost:8000/v1                (LLM_GATEWAY_BASE_URL — connects to `llm serve` from llm-model-gateway!)
 *
 * Applies `VALID_OPENAI_OPTIONS` filtering directly inspired by `llm-model-gateway`.
 */

export const VALID_OPENAI_OPTIONS = new Set([
    "temperature",
    "max_tokens",
    "top_p",
    "frequency_penalty",
    "presence_penalty",
    "stop",
    "n",
    "logit_bias",
    "user",
    "seed",
    "tools",
    "tool_choice",
    "response_format",
]);

const PROVIDER_CONFIGS = {
    groq: {
        getBaseUrl: () => process.env.GROQ_BASE_URL || "https://api.groq.com/openai/v1",
        getApiKey: () => (process.env.GROQ_API_KEY || "").trim(),
        requiresKey: true,
        defaultModels: () => [
            process.env.GROQ_MODEL || "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
        ],
    },
    openrouter: {
        getBaseUrl: () => process.env.OPENROUTER_BASE_URL || "https://openrouter.ai/api/v1",
        getApiKey: () => (process.env.OPENROUTER_API_KEY || "").trim(),
        requiresKey: true,
        defaultModels: () => [
            process.env.OPENROUTER_MODEL || "google/gemini-2.5-flash",
            "meta-llama/llama-3.3-70b-instruct",
        ],
    },
    openai: {
        getBaseUrl: () => process.env.OPENAI_BASE_URL || "https://api.openai.com/v1",
        getApiKey: () => (process.env.OPENAI_API_KEY || "").trim(),
        requiresKey: true,
        defaultModels: () => [process.env.OPENAI_MODEL || "gpt-4o-mini"],
    },
    ollama: {
        getBaseUrl: () => process.env.OLLAMA_BASE_URL || "http://localhost:11434/v1",
        getApiKey: () => (process.env.OLLAMA_API_KEY || "ollama").trim(),
        requiresKey: false,
        isExplicitlyEnabled: () =>
            Boolean(process.env.OLLAMA_MODEL || process.env.OLLAMA_ENABLED === "true" || process.env.OLLAMA_BASE_URL),
        defaultModels: () => [process.env.OLLAMA_MODEL || "llama3.2"],
    },
    llm_gateway: {
        getBaseUrl: () => process.env.LLM_GATEWAY_BASE_URL || "http://localhost:8000/v1",
        getApiKey: () => (process.env.LLM_GATEWAY_API_KEY || "dummy").trim(),
        requiresKey: false,
        isExplicitlyEnabled: () => Boolean(process.env.LLM_GATEWAY_BASE_URL || process.env.LLM_GATEWAY_MODEL),
        defaultModels: () => [process.env.LLM_GATEWAY_MODEL || "gpt-4o-mini"],
    },
};

export function sanitizeOpenAIOptions(rawOptions = {}) {
    const clean = {};
    for (const [k, v] of Object.entries(rawOptions || {})) {
        if (VALID_OPENAI_OPTIONS.has(k) && v !== undefined) {
            clean[k] = v;
        }
    }
    return clean;
}

function buildOpenAIMessages({ systemInstruction = "", messages = null, prompt = "" }) {
    const out = [];
    if (systemInstruction) {
        out.push({ role: "system", content: systemInstruction });
    }
    if (Array.isArray(messages) && messages.length > 0) {
        for (const m of messages) {
            if (m.role === "system" && systemInstruction) continue;
            out.push(m);
        }
        return out;
    }
    out.push({ role: "user", content: String(prompt || "") });
    return out;
}

export function createOpenAICompatProvider(providerName) {
    const cfg = PROVIDER_CONFIGS[providerName];
    if (!cfg) {
        throw new Error(`Unknown OpenAI-compatible provider '${providerName}'`);
    }

    return {
        name: providerName,
        supportsMultimodal: false,
        supportsTools: providerName !== "llm_gateway",

        isConfigured() {
            if (cfg.requiresKey) {
                return Boolean(cfg.getApiKey());
            }
            return cfg.isExplicitlyEnabled ? cfg.isExplicitlyEnabled() : false;
        },

        listModels() {
            return Array.from(new Set(cfg.defaultModels()));
        },

        async generate({
            model,
            systemInstruction = "",
            prompt = "",
            messages = null,
            temperature = 0.15,
            maxTokens = undefined,
            jsonMode = false,
            tools = null,
            extraOptions = {},
            timeoutMs = 25_000,
        }) {
            const baseUrl = cfg.getBaseUrl().replace(/\/+$/, "");
            const apiKey = cfg.getApiKey();
            if (cfg.requiresKey && !apiKey) {
                throw new Error(`${providerName.toUpperCase()}_API_KEY is not configured.`);
            }

            const resolvedModel = model || cfg.defaultModels()[0];
            const finalMessages = buildOpenAIMessages({ systemInstruction, messages, prompt });

            const rawOpts = {
                temperature,
                ...(maxTokens ? { max_tokens: maxTokens } : {}),
                ...(jsonMode && providerName !== "llm_gateway"
                    ? { response_format: { type: "json_object" } }
                    : {}),
                ...extraOptions,
            };

            if (Array.isArray(tools) && tools.length > 0 && providerName !== "llm_gateway") {
                rawOpts.tools = tools.map((t) => ({
                    type: "function",
                    function: {
                        name: t.name,
                        description: t.description,
                        parameters: t.parameters || t.inputSchema || { type: "object", properties: {} },
                    },
                }));
                rawOpts.tool_choice = "auto";
            }

            const body = {
                model: resolvedModel,
                messages: finalMessages,
                stream: false,
                ...sanitizeOpenAIOptions(rawOpts),
            };

            const controller = new AbortController();
            const timer = setTimeout(() => controller.abort(), timeoutMs);

            try {
                const headers = {
                    "Content-Type": "application/json",
                };
                if (apiKey) headers.Authorization = `Bearer ${apiKey}`;
                if (providerName === "openrouter") {
                    headers["HTTP-Referer"] = "https://github.com/Nabil421-t/jobprepared-ai";
                    headers["X-Title"] = "JobPrepared AI";
                }

                const res = await fetch(`${baseUrl}/chat/completions`, {
                    method: "POST",
                    headers,
                    body: JSON.stringify(body),
                    signal: controller.signal,
                });
                clearTimeout(timer);

                const rawText = await res.text();
                if (!res.ok) {
                    throw new Error(`[${providerName} HTTP ${res.status}]: ${rawText.slice(0, 300)}`);
                }

                const data = JSON.parse(rawText);
                const choice = data.choices?.[0] || {};
                const msg = choice.message || {};

                const toolCalls = (msg.tool_calls || []).map((tc) => {
                    let parsedArgs = {};
                    try {
                        parsedArgs =
                            typeof tc.function?.arguments === "string"
                                ? JSON.parse(tc.function.arguments || "{}")
                                : tc.function?.arguments || {};
                    } catch (_) {
                        parsedArgs = {};
                    }
                    return {
                        id: tc.id || `call_${Date.now()}`,
                        name: tc.function?.name,
                        args: parsedArgs,
                    };
                });

                const usage = {
                    prompt_tokens: data.usage?.prompt_tokens || 0,
                    completion_tokens: data.usage?.completion_tokens || 0,
                    total_tokens:
                        data.usage?.total_tokens ||
                        (data.usage?.prompt_tokens || 0) + (data.usage?.completion_tokens || 0),
                };

                return {
                    provider: providerName,
                    model: data.model || resolvedModel,
                    text: msg.content || "",
                    toolCalls,
                    rawAssistantMessage: msg,
                    usage,
                };
            } catch (err) {
                clearTimeout(timer);
                throw err;
            }
        },

        async *stream({
            model,
            systemInstruction = "",
            prompt = "",
            messages = null,
            temperature = 0.2,
            maxTokens = undefined,
            extraOptions = {},
            timeoutMs = 30_000,
        }) {
            const baseUrl = cfg.getBaseUrl().replace(/\/+$/, "");
            const apiKey = cfg.getApiKey();
            const resolvedModel = model || cfg.defaultModels()[0];
            const finalMessages = buildOpenAIMessages({ systemInstruction, messages, prompt });

            const body = {
                model: resolvedModel,
                messages: finalMessages,
                stream: true,
                ...sanitizeOpenAIOptions({
                    temperature,
                    ...(maxTokens ? { max_tokens: maxTokens } : {}),
                    ...extraOptions,
                }),
            };

            const controller = new AbortController();
            const timer = setTimeout(() => controller.abort(), timeoutMs);

            const headers = { "Content-Type": "application/json" };
            if (apiKey) headers.Authorization = `Bearer ${apiKey}`;

            try {
                const res = await fetch(`${baseUrl}/chat/completions`, {
                    method: "POST",
                    headers,
                    body: JSON.stringify(body),
                    signal: controller.signal,
                });
                clearTimeout(timer);

                if (!res.ok || !res.body) {
                    const errText = await res.text().catch(() => "");
                    throw new Error(`[${providerName} stream HTTP ${res.status}]: ${errText.slice(0, 240)}`);
                }

                const decoder = new TextDecoder();
                let buffer = "";
                for await (const chunk of res.body) {
                    buffer += decoder.decode(chunk, { stream: true });
                    const lines = buffer.split("\n");
                    buffer = lines.pop() || "";
                    for (const line of lines) {
                        const trimmed = line.trim();
                        if (!trimmed.startsWith("data:")) continue;
                        const payload = trimmed.slice(5).trim();
                        if (payload === "[DONE]") return;
                        try {
                            const parsed = JSON.parse(payload);
                            const delta = parsed.choices?.[0]?.delta?.content || "";
                            if (delta) yield delta;
                        } catch (_) {}
                    }
                }
            } finally {
                clearTimeout(timer);
            }
        },
    };
}
