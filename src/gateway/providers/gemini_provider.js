/**
 * Google Gemini Provider Adapter (src/gateway/providers/gemini_provider.js)
 *
 * Wraps `@google/genai` behind the unified Model Gateway provider interface:
 *   - Supports text, strict JSON (`responseMimeType: "application/json"`),
 *     multimodal PDF/image `inlineData` (`mediaParts`), function/tool calling,
 *     and streaming (`generateContentStream`).
 */

import { GoogleGenAI } from "@google/genai";

function getClient() {
    const apiKey = (process.env.GEMINI_API_KEY || "").trim();
    if (!apiKey) {
        throw new Error("GEMINI_API_KEY is not configured.");
    }
    return new GoogleGenAI({ apiKey });
}

/**
 * Convert OpenAI-style messages or single prompt + mediaParts into Gemini `contents`
 */
function buildGeminiContents({ messages = null, prompt = "", mediaParts = [] }) {
    if (Array.isArray(messages) && messages.length > 0) {
        const contents = [];
        for (const msg of messages) {
            if (msg.role === "system") continue;
            if (msg.geminiContent) {
                contents.push(msg.geminiContent);
                continue;
            }
            const role = msg.role === "assistant" ? "model" : "user";
            const text =
                typeof msg.content === "string"
                    ? msg.content
                    : JSON.stringify(msg.content ?? "");
            contents.push({ role, parts: [{ text }] });
        }
        if (contents.length > 0) return contents;
    }

    const parts = [];
    for (const mp of mediaParts || []) {
        if (mp?.inlineData) {
            parts.push({ inlineData: mp.inlineData });
        }
    }
    if (prompt) {
        parts.push({ text: String(prompt) });
    }
    return [{ role: "user", parts }];
}

function extractUsage(response) {
    const meta = response?.usageMetadata || {};
    const prompt_tokens = meta.promptTokenCount || 0;
    const completion_tokens = meta.candidatesTokenCount || 0;
    const total_tokens = meta.totalTokenCount || prompt_tokens + completion_tokens;
    return { prompt_tokens, completion_tokens, total_tokens };
}

export const geminiProvider = {
    name: "gemini",
    supportsMultimodal: true,
    supportsTools: true,

    isConfigured() {
        return Boolean((process.env.GEMINI_API_KEY || "").trim());
    },

    listModels() {
        const configured = process.env.GEMINI_MODEL || "gemini-3.5-flash-lite";
        return Array.from(new Set([configured, "gemini-3.8-flash", "gemini-3.5-flash-lite"]));
    },

    async generate({
        model = process.env.GEMINI_MODEL || "gemini-3.5-flash-lite",
        systemInstruction = "",
        prompt = "",
        messages = null,
        mediaParts = [],
        temperature = 0.15,
        maxTokens = undefined,
        jsonMode = false,
        tools = null,
        rawGeminiContents = null,
    }) {
        const ai = getClient();
        const contents = rawGeminiContents || buildGeminiContents({ messages, prompt, mediaParts });

        const config = {
            temperature,
        };
        if (systemInstruction) config.systemInstruction = systemInstruction;
        if (maxTokens) config.maxOutputTokens = maxTokens;
        if (jsonMode) config.responseMimeType = "application/json";
        if (Array.isArray(tools) && tools.length > 0) {
            config.tools = [
                {
                    functionDeclarations: tools.map((t) => ({
                        name: t.name,
                        description: t.description,
                        parameters: t.parameters || t.inputSchema,
                    })),
                },
            ];
        }

        const response = await ai.models.generateContent({
            model,
            contents,
            config,
        });

        const candidate = response.candidates?.[0];
        const parts = candidate?.content?.parts || [];
        const toolCalls = parts
            .filter((p) => p.functionCall)
            .map((p, idx) => ({
                id: `call_${Date.now()}_${idx}`,
                name: p.functionCall.name,
                args: p.functionCall.args || {},
            }));

        const textParts = parts.filter((p) => typeof p.text === "string").map((p) => p.text);
        const text = textParts.length > 0 ? textParts.join("") : response.text || "";

        return {
            provider: "gemini",
            model,
            text,
            toolCalls,
            rawCandidateContent: candidate?.content || null,
            usage: extractUsage(response),
        };
    },

    async *stream({
        model = process.env.GEMINI_MODEL || "gemini-3.5-flash-lite",
        systemInstruction = "",
        prompt = "",
        messages = null,
        temperature = 0.2,
        maxTokens = undefined,
    }) {
        const ai = getClient();
        const contents = buildGeminiContents({ messages, prompt });
        const config = { temperature };
        if (systemInstruction) config.systemInstruction = systemInstruction;
        if (maxTokens) config.maxOutputTokens = maxTokens;

        const streamResp = await ai.models.generateContentStream({
            model,
            contents,
            config,
        });

        for await (const chunk of streamResp) {
            const text = chunk?.text || "";
            if (text) yield text;
        }
    },
};
