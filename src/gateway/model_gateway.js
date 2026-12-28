/**
 * Unified LLM Model Gateway (src/gateway/model_gateway.js)
 *
 * Combines:
 *   1. OpenAI-Compatible API Gateway surface (`/v1/models`, `/v1/chat/completions` with SSE streaming,
 *      SQLite `server_metrics` + `llm_model_gateway.log`) inspired by `Nabil421-t/llm-model-gateway`.
 *   2. Multi-Agent Production Gateway capabilities for `jobprepared-ai`:
 *      - Task-Tier Routing (`fast` | `structured` | `synthesis` | `tool_calling` | `multimodal`)
 *      - Multi-Provider Failover (`gemini` -> `groq` / `openrouter` / `openai` / `llm_gateway` / `ollama`)
 *      - Per-Provider Circuit Breakers (`CLOSED` / `OPEN` / `HALF_OPEN`)
 *      - Deterministic LRU Prompt Cache (cuts 429 RPM quota burn during batch evals)
 *      - Unified JSON Schema Extraction & Multi-Turn MCP Tool-Calling Loop
 *      - Automatic LangSmith `llm` Span Tracing
 */

import crypto from "crypto";
import path from "path";
import { fileURLToPath } from "url";
import express from "express";
import dotenv from "dotenv";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
dotenv.config({ path: path.join(__dirname, "..", "..", ".env") });
dotenv.config({ path: path.join(__dirname, "..", "..", "..", ".env") });

import { withLangSmithTrace } from "../config/langsmith_config.js";
import { CircuitBreakerRegistry } from "./circuit_breaker.js";
import { GatewayMetricsLogger } from "./metrics_logger.js";
import { geminiProvider } from "./providers/gemini_provider.js";
import {
    createOpenAICompatProvider,
    sanitizeOpenAIOptions,
} from "./providers/openai_compat_provider.js";

const RETRYABLE_ERROR_REGEX =
    /\b(429|500|502|503|504|RESOURCE_EXHAUSTED|UNAVAILABLE|rate[\s_-]?limit|overloaded|timed?\s*out|abort|ECONNRESET|ETIMEDOUT|fetch failed)\b/i;

/**
 * Simple TTL + LRU Map for deterministic prompt caching
 */
function stableStringify(value) {
    if (value === null || typeof value !== "object") {
        return JSON.stringify(value);
    }
    if (Array.isArray(value)) {
        return `[${value.map((item) => (item === undefined ? "null" : stableStringify(item))).join(",")}]`;
    }
    const keys = Object.keys(value)
        .filter((k) => value[k] !== undefined)
        .sort();
    const pairs = keys.map((k) => `${JSON.stringify(k)}:${stableStringify(value[k])}`);
    return `{${pairs.join(",")}}`;
}

export class LruPromptCache {
    constructor({ maxEntries = 100, ttlMs = 5 * 60 * 1000 } = {}) {
        if (maxEntries <= 0) throw new RangeError("maxEntries must be positive");
        if (ttlMs <= 0) throw new RangeError("ttlMs must be positive");
        this.maxEntries = maxEntries;
        this.ttlMs = ttlMs;
        this.map = new Map();
    }

    buildKey(payload) {
        return crypto
            .createHash("sha256")
            .update(stableStringify(payload))
            .digest("hex");
    }

    get(key) {
        const entry = this.map.get(key);
        if (!entry) return undefined;
        if (performance.now() >= entry.expiresAt) {
            this.map.delete(key);
            return undefined;
        }
        // Refresh LRU order
        this.map.delete(key);
        this.map.set(key, entry);
        return entry.value;
    }

    set(key, value, ttlMs = this.ttlMs) {
        if (ttlMs <= 0) throw new RangeError("ttlMs must be positive");
        const now = performance.now();
        if (this.map.has(key)) this.map.delete(key);
        this.map.set(key, {
            value,
            expiresAt: now + ttlMs,
        });
        if (this.map.size > this.maxEntries) {
            for (const [k, v] of this.map) {
                if (now >= v.expiresAt) this.map.delete(k);
            }
        }
        while (this.map.size > this.maxEntries) {
            const oldestKey = this.map.keys().next().value;
            this.map.delete(oldestKey);
        }
    }

    clear() {
        this.map.clear();
    }

    get size() {
        return this.map.size;
    }
}

export function cleanJsonFence(rawText = "") {
    const trimmed = String(rawText || "").trim();
    const fenced = trimmed.match(/```(?:json)?\s*([\s\S]*?)```/i);
    if (fenced) return fenced[1].trim();
    return trimmed;
}

export function parseModelSpec(spec = "", defaultProvider = "gemini") {
    const clean = String(spec || "").trim();
    if (!clean) {
        return {
            provider: defaultProvider,
            model: process.env.GEMINI_MODEL || "gemini-3.5-flash-lite",
        };
    }

    if (clean.includes(":")) {
        const idx = clean.indexOf(":");
        const prefix = clean.slice(0, idx).toLowerCase().trim();
        const rest = clean.slice(idx + 1).trim();
        if (["gemini", "groq", "openrouter", "openai", "ollama", "llm_gateway"].includes(prefix)) {
            return { provider: prefix, model: rest };
        }
    }

    const lower = clean.toLowerCase();
    if (lower.startsWith("gemini")) return { provider: "gemini", model: clean };
    if (lower.startsWith("gpt-") || lower.startsWith("o1") || lower.startsWith("o3")) {
        return { provider: "openai", model: clean };
    }
    if (lower.includes("/")) return { provider: "openrouter", model: clean };
    if (lower.startsWith("llama-3.3") || lower.startsWith("llama-3.1") || lower.startsWith("mixtral")) {
        return { provider: "groq", model: clean };
    }

    return { provider: defaultProvider, model: clean };
}

export class ModelGateway {
    constructor({
        failureThreshold = 3,
        cooldownMs = 60_000,
        cacheMaxEntries = 100,
        cacheTtlMs = 5 * 60 * 1000,
        retryDelayMs = 1500,
        dataDir = undefined,
    } = {}) {
        this.retryDelayMs = retryDelayMs;
        this.circuitBreakers = new CircuitBreakerRegistry({ failureThreshold, cooldownMs });
        this.cache = new LruPromptCache({ maxEntries: cacheMaxEntries, ttlMs: cacheTtlMs });
        this.metrics = new GatewayMetricsLogger({ dataDir });

        this.providers = new Map([
            ["gemini", geminiProvider],
            ["groq", createOpenAICompatProvider("groq")],
            ["openrouter", createOpenAICompatProvider("openrouter")],
            ["openai", createOpenAICompatProvider("openai")],
            ["llm_gateway", createOpenAICompatProvider("llm_gateway")],
            ["ollama", createOpenAICompatProvider("ollama")],
        ]);
    }

    registerProvider(name, adapter) {
        this.providers.set(name, adapter);
    }

    hasAnyProviderConfigured() {
        for (const adapter of this.providers.values()) {
            if (adapter.isConfigured()) return true;
        }
        return false;
    }

    listAvailableModels() {
        const models = [];
        for (const [providerName, adapter] of this.providers.entries()) {
            if (!adapter.isConfigured()) continue;
            for (const m of adapter.listModels()) {
                models.push({
                    id: `${providerName}:${m}`,
                    model: m,
                    object: "model",
                    owned_by: providerName,
                    supports_multimodal: Boolean(adapter.supportsMultimodal),
                    supports_tools: Boolean(adapter.supportsTools),
                });
            }
        }
        return models;
    }

    /**
     * Build ordered `[primary, ...fallbacks]` candidate list for a given task tier
     */
    resolveCandidateChain({ tier = "synthesis", requestedModel = "" } = {}) {
        const candidates = [];
        const addSpec = (spec) => {
            if (!spec) return;
            const parsed = typeof spec === "string" ? parseModelSpec(spec) : spec;
            const adapter = this.providers.get(parsed.provider);
            if (!adapter || !adapter.isConfigured()) return;
            if (tier === "tool_calling" && !adapter.supportsTools) return;
            const key = `${parsed.provider}:${parsed.model}`;
            if (!candidates.some((c) => `${c.provider}:${c.model}` === key)) {
                candidates.push(parsed);
            }
        };

        // 1. Explicit per-call model override
        if (requestedModel) {
            addSpec(requestedModel);
        }

        // 2. Per-tier env override (supports comma-separated primary,fallback e.g. groq:openai/gpt-oss-120b,gemini:gemini-3.8-flash)
        const tierEnvKey = `MODEL_GATEWAY_TIER_${String(tier || "").toUpperCase()}`;
        if (process.env[tierEnvKey]) {
            const tierSpecs = String(process.env[tierEnvKey])
                .split(",")
                .map((s) => s.trim())
                .filter(Boolean);
            for (const ts of tierSpecs) {
                addSpec(ts);
            }
        }

        // 3. Global primary (defaults to gemini:<GEMINI_MODEL>)
        const primarySpec =
            process.env.MODEL_GATEWAY_PRIMARY ||
            `gemini:${process.env.GEMINI_MODEL || "gemini-3.5-flash-lite"}`;
        addSpec(primarySpec);

        // 4. Explicit comma-separated fallback chain from env
        const envFallbacks = String(process.env.MODEL_GATEWAY_FALLBACKS || "")
            .split(",")
            .map((s) => s.trim())
            .filter(Boolean);
        for (const fb of envFallbacks) {
            addSpec(fb);
        }

        // 5. Auto-discovered configured secondary providers
        for (const [providerName, adapter] of this.providers.entries()) {
            if (adapter.isConfigured()) {
                const defaultModel = adapter.listModels()[0];
                if (defaultModel) addSpec({ provider: providerName, model: defaultModel });
            }
        }

        return candidates;
    }

    /**
     * Core resilient execution engine: Cache -> Circuit Breaker -> Retry -> Multi-Provider Failover -> SQLite Metrics
     */
    async _executeWithFailover({
        tier = "synthesis",
        requestedModel = "",
        systemInstruction = "",
        prompt = "",
        messages = null,
        mediaParts = [],
        fallbackTextPrompt = "",
        temperature = 0.15,
        maxTokens = undefined,
        jsonMode = false,
        tools = null,
        extraOptions = {},
        cacheable = false,
        validateResult = null,
        customRunner = null,
    }) {
        const canCache =
            cacheable &&
            !customRunner &&
            (!mediaParts || mediaParts.length === 0) &&
            (!tools || tools.length === 0);

        const cacheKey = canCache
            ? this.cache.buildKey({
                tier,
                requestedModel,
                systemInstruction,
                prompt,
                messages,
                temperature,
                jsonMode,
            })
            : null;

        if (cacheKey) {
            const hit = this.cache.get(cacheKey);
            if (hit) {
                await this.metrics.logRequest({
                    tier,
                    provider: hit.provider,
                    model: hit.model,
                    durationMs: 0,
                    cached: true,
                    success: true,
                });
                return { ...hit, cached: true };
            }
        }

        const chain = this.resolveCandidateChain({ tier, requestedModel });
        if (chain.length === 0) {
            throw new Error(
                "No LLM providers configured in ModelGateway. Set GEMINI_API_KEY (or GROQ_API_KEY / OPENROUTER_API_KEY / OPENAI_API_KEY / OLLAMA_MODEL)."
            );
        }

        // Partition into healthy circuit-breaker candidates first, keeping tripped ones only as last-resort probes if ALL are open
        const healthyChain = chain.filter((c) =>
            this.circuitBreakers.canExecute(`${c.provider}:${c.model}`)
        );
        const executionOrder = healthyChain.length > 0 ? healthyChain : [chain[0]];

        let primaryFailedKey = null;
        let lastError = null;

        for (let idx = 0; idx < executionOrder.length; idx++) {
            const candidate = executionOrder[idx];
            const candidateKey = `${candidate.provider}:${candidate.model}`;
            const adapter = this.providers.get(candidate.provider);
            if (!adapter) continue;

            // If failing over a multimodal PDF request to a text-only provider, swap to extracted text prompt!
            const hasMedia = Array.isArray(mediaParts) && mediaParts.length > 0;
            const useMedia = hasMedia && adapter.supportsMultimodal;
            const effectivePrompt =
                hasMedia && !adapter.supportsMultimodal && fallbackTextPrompt
                    ? fallbackTextPrompt
                    : prompt;

            // Allow 1 short retry on transient 429/503 before tripping failover
            const maxAttempts = executionOrder.length === 1 ? 2 : 2;
            for (let attempt = 1; attempt <= maxAttempts; attempt++) {
                const start = Date.now();
                try {
                    const tracedCall = withLangSmithTrace(
                        async () =>
                            customRunner
                                ? await customRunner({ adapter, candidate })
                                : await adapter.generate({
                                    model: candidate.model,
                                    systemInstruction,
                                    prompt: effectivePrompt,
                                    messages,
                                    mediaParts: useMedia ? mediaParts : [],
                                    temperature,
                                    maxTokens,
                                    jsonMode,
                                    tools,
                                    extraOptions,
                                }),
                        {
                            name: `ModelGateway [${tier}] -> ${candidateKey}`,
                            run_type: "llm",
                            metadata: {
                                gateway_tier: tier,
                                provider: candidate.provider,
                                model: candidate.model,
                                attempt,
                                failover_from: primaryFailedKey,
                            },
                        }
                    );

                    const result = await tracedCall();
                    const validated = validateResult ? validateResult(result) : result;

                    this.circuitBreakers.recordSuccess(candidateKey);
                    await this.metrics.logRequest({
                        tier,
                        provider: candidate.provider,
                        model: result.model || candidate.model,
                        durationMs: Date.now() - start,
                        promptTokens: result.usage?.prompt_tokens || 0,
                        completionTokens: result.usage?.completion_tokens || 0,
                        totalTokens: result.usage?.total_tokens || 0,
                        cached: false,
                        failoverFrom: primaryFailedKey,
                        success: true,
                    });

                    const finalOut = {
                        ...validated,
                        tier,
                        cached: false,
                        failover_from: primaryFailedKey,
                    };

                    if (cacheKey) {
                        this.cache.set(cacheKey, finalOut);
                    }
                    return finalOut;
                } catch (err) {
                    lastError = err;
                    const durationMs = Date.now() - start;
                    const isRetryable = RETRYABLE_ERROR_REGEX.test(err.message || "");

                    if (isRetryable && attempt < maxAttempts && this.retryDelayMs > 0) {
                        await new Promise((r) => setTimeout(r, this.retryDelayMs));
                        continue;
                    }

                    this.circuitBreakers.recordFailure(candidateKey, err.message);
                    await this.metrics.logRequest({
                        tier,
                        provider: candidate.provider,
                        model: candidate.model,
                        durationMs,
                        failoverFrom: primaryFailedKey,
                        success: false,
                        error: err.message,
                    });

                    if (!primaryFailedKey) {
                        primaryFailedKey = candidateKey;
                    }
                    if (idx < executionOrder.length - 1) {
                        const nextCandidate = executionOrder[idx + 1];
                        console.warn(
                            `🔄 [ModelGateway Failover]: ${candidateKey} failed (${err.message?.slice(0, 100)}). Switching to ${nextCandidate.provider}:${nextCandidate.model}...`
                        );
                    }
                    break;
                }
            }
        }

        throw lastError || new Error("All ModelGateway providers failed.");
    }

    /**
     * 1. Unified Text / Markdown Generation
     */
    async generateText({
        tier = "synthesis",
        model = "",
        systemInstruction = "",
        prompt = "",
        messages = null,
        temperature = 0.2,
        maxTokens = undefined,
        extraOptions = {},
        cacheable = false,
    }) {
        return await this._executeWithFailover({
            tier,
            requestedModel: model,
            systemInstruction,
            prompt,
            messages,
            temperature,
            maxTokens,
            extraOptions,
            jsonMode: false,
            cacheable,
        });
    }

    /**
     * 2. Unified Structured JSON Generation (with fence cleaning, JSON parsing & optional schema validator)
     */
    async generateJSON({
        tier = "structured",
        model = "",
        systemInstruction = "",
        prompt = "",
        mediaParts = [],
        fallbackTextPrompt = "",
        temperature = 0.1,
        maxTokens = undefined,
        cacheable = false,
        validate = null,
    }) {
        return await this._executeWithFailover({
            tier,
            requestedModel: model,
            systemInstruction,
            prompt,
            mediaParts,
            fallbackTextPrompt,
            temperature,
            maxTokens,
            jsonMode: true,
            cacheable,
            validateResult: (res) => {
                const cleaned = cleanJsonFence(res.text || "");
                const data = JSON.parse(cleaned);
                if (typeof validate === "function" && !validate(data)) {
                    throw new Error("JSON output failed schema validation.");
                }
                return { ...res, data };
            },
        });
    }

    /**
     * 3. Multi-Turn Parallel Tool-Calling Loop (reuses `_executeWithFailover` for routing, retry, circuit breaker, LangSmith & SQLite metrics)
     */
    async generateWithTools({
        tier = "tool_calling",
        model = "",
        systemInstruction = "",
        prompt = "",
        tools = [],
        maxTurns = 3,
        temperature = 0.1,
        onToolCall,
    }) {
        return await this._executeWithFailover({
            tier,
            requestedModel: model,
            systemInstruction,
            prompt,
            tools,
            temperature,
            cacheable: false,
            customRunner: async ({ adapter, candidate }) => {
                let promptTokens = 0;
                let completionTokens = 0;
                let totalTokens = 0;

                const accumulateUsage = (usage = {}) => {
                    promptTokens += usage.prompt_tokens || 0;
                    completionTokens += usage.completion_tokens || 0;
                    totalTokens +=
                        usage.total_tokens ||
                        (usage.prompt_tokens || 0) + (usage.completion_tokens || 0);
                };

                if (candidate.provider === "gemini") {
                    const geminiContents = [{ role: "user", parts: [{ text: prompt }] }];
                    let stepRes = await adapter.generate({
                        model: candidate.model,
                        systemInstruction,
                        rawGeminiContents: geminiContents,
                        tools,
                        temperature,
                    });
                    accumulateUsage(stepRes.usage);

                    for (let turn = 0; turn < maxTurns; turn++) {
                        if (!stepRes.toolCalls || stepRes.toolCalls.length === 0) break;
                        if (stepRes.rawCandidateContent) {
                            geminiContents.push(stepRes.rawCandidateContent);
                        }

                        const turnResponses = await Promise.all(
                            stepRes.toolCalls.map(async (tc) => {
                                const toolResult = await onToolCall(tc.name, tc.args || {});
                                return {
                                    functionResponse: {
                                        name: tc.name,
                                        response: { result: toolResult },
                                    },
                                };
                            })
                        );

                        geminiContents.push({ role: "user", parts: turnResponses });
                        stepRes = await adapter.generate({
                            model: candidate.model,
                            systemInstruction,
                            rawGeminiContents: geminiContents,
                            tools,
                            temperature,
                        });
                        accumulateUsage(stepRes.usage);
                    }

                    return {
                        provider: candidate.provider,
                        model: candidate.model,
                        text: stepRes.text || "",
                        usage: {
                            prompt_tokens: promptTokens,
                            completion_tokens: completionTokens,
                            total_tokens: totalTokens,
                        },
                    };
                }

                // OpenAI-compatible multi-turn tool loop (Groq / OpenRouter / OpenAI / Ollama)
                const messages = [{ role: "user", content: prompt }];
                let stepRes = await adapter.generate({
                    model: candidate.model,
                    systemInstruction,
                    messages,
                    tools,
                    temperature,
                });
                accumulateUsage(stepRes.usage);

                for (let turn = 0; turn < maxTurns; turn++) {
                    if (!stepRes.toolCalls || stepRes.toolCalls.length === 0) break;
                    messages.push(
                        stepRes.rawAssistantMessage || {
                            role: "assistant",
                            content: stepRes.text || null,
                        }
                    );

                    const toolMessages = await Promise.all(
                        stepRes.toolCalls.map(async (tc) => {
                            const toolResult = await onToolCall(tc.name, tc.args || {});
                            return {
                                role: "tool",
                                tool_call_id: tc.id,
                                name: tc.name,
                                content: JSON.stringify(toolResult),
                            };
                        })
                    );
                    messages.push(...toolMessages);

                    stepRes = await adapter.generate({
                        model: candidate.model,
                        systemInstruction,
                        messages,
                        tools,
                        temperature,
                    });
                    accumulateUsage(stepRes.usage);
                }

                return {
                    provider: candidate.provider,
                    model: candidate.model,
                    text: stepRes.text || "",
                    usage: {
                        prompt_tokens: promptTokens,
                        completion_tokens: completionTokens,
                        total_tokens: totalTokens,
                    },
                };
            },
        });
    }

    /**
     * 4. Streaming Generator (with automatic provider failover before first chunk)
     */
    async *streamChat({
        tier = "synthesis",
        model = "",
        systemInstruction = "",
        messages = [],
        prompt = "",
        temperature = 0.2,
        maxTokens = undefined,
        extraOptions = {},
    }) {
        const chain = this.resolveCandidateChain({ tier, requestedModel: model });
        if (chain.length === 0) {
            throw new Error("No LLM providers configured for streaming.");
        }

        let lastErr = null;
        for (const candidate of chain) {
            const candidateKey = `${candidate.provider}:${candidate.model}`;
            if (!this.circuitBreakers.canExecute(candidateKey)) continue;
            const adapter = this.providers.get(candidate.provider);
            if (!adapter?.stream) continue;

            const start = Date.now();
            let emittedChars = 0;
            try {
                for await (const delta of adapter.stream({
                    model: candidate.model,
                    systemInstruction,
                    messages,
                    prompt,
                    temperature,
                    maxTokens,
                    extraOptions,
                })) {
                    emittedChars += delta.length;
                    yield { delta, provider: candidate.provider, model: candidate.model };
                }
                this.circuitBreakers.recordSuccess(candidateKey);
                await this.metrics.logRequest({
                    tier,
                    provider: candidate.provider,
                    model: candidate.model,
                    durationMs: Date.now() - start,
                    completionTokens: Math.ceil(emittedChars / 4),
                    success: true,
                });
                return;
            } catch (err) {
                lastErr = err;
                this.circuitBreakers.recordFailure(candidateKey, err.message);
                await this.metrics.logRequest({
                    tier,
                    provider: candidate.provider,
                    model: candidate.model,
                    durationMs: Date.now() - start,
                    success: false,
                    error: err.message,
                });
                // Only fail over to next stream provider if no bytes were emitted yet
                if (emittedChars > 0) throw err;
            }
        }
        throw lastErr || new Error("Streaming failed across all configured providers.");
    }

    getStatus() {
        return {
            gateway: "JobPrepared-LLM-Model-Gateway",
            primary_target:
                process.env.MODEL_GATEWAY_PRIMARY ||
                `gemini:${process.env.GEMINI_MODEL || "gemini-3.5-flash-lite"}`,
            configured_providers: Array.from(this.providers.entries())
                .filter(([, adapter]) => adapter.isConfigured())
                .map(([name, adapter]) => ({
                    provider: name,
                    models: adapter.listModels(),
                    supports_multimodal: adapter.supportsMultimodal,
                    supports_tools: adapter.supportsTools,
                })),
            available_models: this.listAvailableModels(),
            cache: {
                entries: this.cache.size,
                max_entries: this.cache.maxEntries,
                ttl_ms: this.cache.ttlMs,
            },
            circuit_breakers: this.circuitBreakers.getSnapshot(),
            metrics: this.metrics.getSummary(),
        };
    }

    /**
     * OpenAI-Compatible Express Router (`/v1/models`, `/v1/chat/completions`, `/v1/metrics`)
     * Matches the exact HTTP contract of `Nabil421-t/llm-model-gateway` (`llm serve`).
     */
    createOpenAICompatRouter() {
        const v1 = express.Router();

        v1.get("/models", (_req, res) => {
            res.json({
                object: "list",
                data: this.listAvailableModels(),
            });
        });

        v1.get("/metrics", (_req, res) => {
            res.json(this.getStatus());
        });

        v1.post("/chat/completions", async (req, res) => {
            const body = req.body || {};
            const requestedModel = body.model || "";
            const messages = Array.isArray(body.messages) ? body.messages : [];
            const streamFlag = Boolean(body.stream);
            const tier = body.tier || "synthesis";

            const systemMsg = messages.find((m) => m.role === "system");
            const systemInstruction = systemMsg?.content || "";
            const nonSystemMessages = messages.filter((m) => m.role !== "system");

            const sanitized = sanitizeOpenAIOptions(body);
            const temperature = sanitized.temperature ?? 0.2;
            const maxTokens = sanitized.max_tokens;

            try {
                if (streamFlag) {
                    res.setHeader("Content-Type", "text/event-stream");
                    res.setHeader("Cache-Control", "no-cache");
                    res.setHeader("Connection", "keep-alive");

                    const completionId = `chatcmpl-${crypto.randomUUID()}`;
                    const created = Math.floor(Date.now() / 1000);

                    for await (const chunk of this.streamChat({
                        tier,
                        model: requestedModel,
                        systemInstruction,
                        messages: nonSystemMessages,
                        temperature,
                        maxTokens,
                        extraOptions: sanitized,
                    })) {
                        const frame = {
                            id: completionId,
                            object: "chat.completion.chunk",
                            created,
                            model: `${chunk.provider}:${chunk.model}`,
                            choices: [
                                {
                                    index: 0,
                                    delta: { content: chunk.delta },
                                    finish_reason: null,
                                },
                            ],
                        };
                        res.write(`data: ${JSON.stringify(frame)}\n\n`);
                    }
                    res.write("data: [DONE]\n\n");
                    res.end();
                    return;
                }

                const result = await this.generateText({
                    tier,
                    model: requestedModel,
                    systemInstruction,
                    messages: nonSystemMessages,
                    temperature,
                    maxTokens,
                    extraOptions: sanitized,
                });

                res.json({
                    id: `chatcmpl-${crypto.randomUUID()}`,
                    object: "chat.completion",
                    created: Math.floor(Date.now() / 1000),
                    model: `${result.provider}:${result.model}`,
                    choices: [
                        {
                            index: 0,
                            message: {
                                role: "assistant",
                                content: result.text,
                            },
                            finish_reason: "stop",
                        },
                    ],
                    usage: result.usage || {
                        prompt_tokens: 0,
                        completion_tokens: 0,
                        total_tokens: 0,
                    },
                    gateway_metadata: {
                        tier: result.tier,
                        provider: result.provider,
                        cached: Boolean(result.cached),
                        failover_from: result.failover_from || null,
                    },
                });
            } catch (err) {
                res.status(500).json({
                    error: {
                        message: err.message,
                        type: "gateway_error",
                    },
                });
            }
        });

        return v1;
    }
}

export const modelGateway = new ModelGateway();
export default modelGateway;
