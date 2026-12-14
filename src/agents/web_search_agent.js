/**
 * Dual-Mode Agentic Web Search Agent (job_prepared/web_search_agent.js)
 *
 * Implements the two real-time retrieval architectures with Time-Aware Guardrails:
 *   1. Fast Mode ("Scoreboard / Speedster"):
 *      User Prompt -> Time-Aware Query Optimization -> Single Search (Tavily / fallback) -> Snippet Synthesis
 *   2. Deep Multi-Hop Mode ("HopScript / Investigative Reporter"):
 *      User Prompt -> Time-Aware Query Optimization -> Parallel Multi-Source Scraping (Promise.all)
 *      -> HTML Cleaning -> Cross-Source Evaluation & Cited Synthesis
 *   3. Auto Router (`runDualModeWebSearchAgent`):
 *      Picks `fast` for simple factual lookups and `deep` for comparisons / "why" / complex research,
 *      with automatic escalation from `fast` -> `deep` if snippets are insufficient.
 */

import path from "path";
import { fileURLToPath } from "url";
import dotenv from "dotenv";
import { GoogleGenAI } from "@google/genai";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
dotenv.config({ path: path.join(__dirname, "..", "..", ".env") });
dotenv.config({ path: path.join(__dirname, "..", "..", "..", ".env") });

import { withLangSmithTrace } from "../config/langsmith_config.js";

function getGeminiClient() {
    return new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
}
const GEMINI_MODEL = process.env.GEMINI_MODEL || "gemini-3.5-flash-lite";

const DEEP_QUERY_REGEX =
    /\b(compare|comparison|versus|vs\.?|why\s+|how\s+does|deep\s+dive|trade[\s-]?offs?|pros\s+and\s+cons|interview\s+process|culture|architecture|detailed|explain\s+in\s+detail)\b/i;

const TIME_SENSITIVE_REGEX =
    /\b(latest|today|current|now|recent|2026|new|trend|trends|salary|salaries|live|score|winner|release|version|hiring)\b/i;

function getTodayInfo() {
    const now = new Date();
    return {
        isoDate: now.toISOString().slice(0, 10),
        year: now.getUTCFullYear(),
    };
}

/**
 * Clean HTML -> plain readable text (Node.js equivalent of BeautifulSoup4 scrubbing)
 */
export function cleanHtmlToText(html = "", maxChars = 2400) {
    return String(html || "")
        .replace(/<script[\s\S]*?<\/script>/gi, " ")
        .replace(/<style[\s\S]*?<\/style>/gi, " ")
        .replace(/<noscript[\s\S]*?<\/noscript>/gi, " ")
        .replace(/<svg[\s\S]*?<\/svg>/gi, " ")
        .replace(/<(nav|header|footer|aside|form)[\s\S]*?<\/\1>/gi, " ")
        .replace(/<[^>]+>/g, " ")
        .replace(/&amp;/g, "&")
        .replace(/&lt;/g, "<")
        .replace(/&gt;/g, ">")
        .replace(/&quot;/g, '"')
        .replace(/&#39;/g, "'")
        .replace(/&nbsp;/g, " ")
        .replace(/\s+/g, " ")
        .trim()
        .slice(0, maxChars);
}

/**
 * Fetch & scrub a single webpage with timeout
 */
async function scrapeAndCleanUrl(url, maxChars = 2400) {
    if (!url || !/^https?:\/\//i.test(url)) return "";
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 5500);
    try {
        const res = await fetch(url, {
            headers: {
                "User-Agent":
                    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
                Accept: "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
            },
            signal: controller.signal,
        });
        clearTimeout(timer);
        if (!res.ok) return "";
        const contentType = res.headers.get("content-type") || "";
        if (!contentType.includes("text/html") && !contentType.includes("text/plain")) return "";
        const html = await res.text();
        return cleanHtmlToText(html, maxChars);
    } catch (_) {
        clearTimeout(timer);
        return "";
    }
}

/**
 * Time-Aware Query Optimizer: prevents the "Archive Trap" by anchoring recency when appropriate
 */
export async function optimizeSearchQuery(rawQuery = "") {
    const clean = String(rawQuery || "").trim();
    const { isoDate, year } = getTodayInfo();
    const isTimeSensitive = TIME_SENSITIVE_REGEX.test(clean);

    if (!process.env.GEMINI_API_KEY) {
        return isTimeSensitive && !clean.includes(String(year)) ? `${clean} ${year}` : clean;
    }

    try {
        const response = await getGeminiClient().models.generateContent({
            model: GEMINI_MODEL,
            contents: [
                {
                    role: "user",
                    parts: [
                        {
                            text: `Today is ${isoDate} (Year ${year}). Rewrite this user question into a single concise, high-precision web search query (max 12 words). If the query asks about current/latest/live facts or trends, include the year ${year} to avoid outdated archive results. Output ONLY the query string, no quotes.\n\nUser Question: ${clean}`,
                        },
                    ],
                },
            ],
            config: { temperature: 0.1 },
        });
        const optimized = (response.text || "").replace(/^["']|["']$/g, "").trim();
        return optimized || clean;
    } catch (_) {
        return isTimeSensitive && !clean.includes(String(year)) ? `${clean} ${year}` : clean;
    }
}

/**
 * Search Provider: Tavily Search API (primary) -> DuckDuckGo fallback (if TAVILY_API_KEY not set)
 */
export async function executeWebSearch(query, { maxResults = 4, searchDepth = "basic", timeSensitive = false } = {}) {
    const tavilyKey = (process.env.TAVILY_API_KEY || "").trim();

    if (tavilyKey) {
        const controller = new AbortController();
        const timer = setTimeout(() => controller.abort(), 8000);
        try {
            const payload = {
                api_key: tavilyKey,
                query,
                search_depth: searchDepth,
                max_results: maxResults,
                include_answer: true,
                ...(timeSensitive ? { days: 60 } : {}),
            };
            const res = await fetch("https://api.tavily.com/search", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload),
                signal: controller.signal,
            });
            clearTimeout(timer);
            if (res.ok) {
                const data = await res.json();
                const results = (data.results || []).map((r) => ({
                    title: r.title || "Web Result",
                    url: r.url || "",
                    snippet: String(r.content || "").slice(0, 600),
                    published_date: r.published_date || null,
                    score: r.score ?? null,
                }));
                return {
                    provider: "tavily",
                    tavily_answer: data.answer || null,
                    results,
                };
            }
        } catch (err) {
            clearTimeout(timer);
            console.warn(`⚠️ [Tavily Search Warning]:`, err.message);
        }
    }

    // Fallback: DuckDuckGo Instant Answer API (no API key required)
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 6000);
    try {
        const url = `https://api.duckduckgo.com/?q=${encodeURIComponent(query)}&format=json&no_html=1`;
        const res = await fetch(url, { signal: controller.signal });
        clearTimeout(timer);
        if (res.ok) {
            const data = await res.json();
            const results = [];
            if (data.AbstractText) {
                results.push({
                    title: data.Heading || query,
                    url: data.AbstractURL || "",
                    snippet: data.AbstractText,
                    published_date: null,
                    score: 1,
                });
            }
            for (const topic of (data.RelatedTopics || []).slice(0, maxResults - 1)) {
                if (topic.Text && topic.FirstURL) {
                    results.push({
                        title: topic.Text.split(" - ")[0].slice(0, 80),
                        url: topic.FirstURL,
                        snippet: topic.Text,
                        published_date: null,
                        score: 0.7,
                    });
                }
            }
            return { provider: "duckduckgo_fallback", tavily_answer: null, results };
        }
    } catch (_) {
        clearTimeout(timer);
    }

    return { provider: "none", tavily_answer: null, results: [] };
}

/**
 * Synthesize a grounded, time-aware answer from retrieved web evidence
 */
function stripInlineReferences(rawText = "") {
    let text = String(rawText || "").trim();
    // Remove any trailing Sources / References block that the LLM might append on its own
    text = text.replace(/\n+(?:#{1,4}\s*|\*\*)?(?:Sources?|References?):?\*\*?\s*\n[\s\S]*$/i, "");
    // Remove inline citation Markdown links [Article Title](https://...) from explanation sentences
    text = text.replace(/\s*\(\[[^\]]+\]\(https?:\/\/[^)]+\)(?:,\s*\[[^\]]+\]\(https?:\/\/[^)]+\))*\)/g, "");
    text = text.replace(/\s*\[[^\]]+\]\(https?:\/\/[^)]+\)(?:,\s*(?:[A-Za-z0-9.& -]{2,25}|\s*\[[^\]]+\]\(https?:\/\/[^)]+\)))*(?=[.,;:]|\s|$)/g, "");
    // Clean up any leftover bare URLs in explanation body
    text = text.replace(/\s*\(?https?:\/\/[^\s)]+\)?/g, "");
    // Normalize double spaces before punctuation
    text = text.replace(/\s+([.,;:])/g, "$1");
    return text.trim();
}

async function synthesizeGroundedAnswer({
    query,
    mode,
    evidence,
    localMemoryContext = null,
    tavilyAnswer = null,
}) {
    const { isoDate, year } = getTodayInfo();

    if (!process.env.GEMINI_API_KEY) {
        if (tavilyAnswer) return stripInlineReferences(tavilyAnswer);
        if (evidence.length > 0) {
            return evidence.map((e, i) => `${i + 1}. **${e.title}** — ${e.snippet}`).join("\n");
        }
        return "No live web search results were available (set TAVILY_API_KEY and GEMINI_API_KEY for full real-time web research).";
    }

    const systemInstruction = `You are a Time-Aware Web Research Synthesizer (${mode === "deep" ? "Multi-Hop Investigative Mode" : "Fast Retrieval-First Mode"}).
Today's date is ${isoDate} (Year ${year}).

CRITICAL GUARDRAILS:
1. TIME AWARENESS (Avoid the Archive Trap): Prioritize evidence from ${year} (or the most recent date available). Explicitly ignore or flag older historical articles if the user is asking about current/live facts.
2. GROUNDING: Base your answer strictly on the retrieved web evidence (and user memory context if provided). Never invent facts.
3. NO INLINE REFERENCES IN EXPLANATION: Do NOT include source titles, inline citations, URLs, or Markdown links [Source Title](URL) anywhere inside the explanation paragraphs or bullet points, and do NOT add a "Sources:" list at the end (the UI automatically renders a dedicated "Source" section at the bottom).
4. CONCISENESS: Write a clean, well-structured explanation that directly answers the user's question.`;

    const promptPayload = JSON.stringify(
        {
            today: isoDate,
            user_question: query,
            tavily_quick_answer: tavilyAnswer,
            user_memory_context: localMemoryContext,
            retrieved_sources: evidence,
        },
        null,
        2
    );

    try {
        const response = await getGeminiClient().models.generateContent({
            model: GEMINI_MODEL,
            contents: [{ role: "user", parts: [{ text: promptPayload }] }],
            config: { systemInstruction, temperature: 0.15 },
        });
        const cleaned = stripInlineReferences(response.text || "");
        return cleaned || stripInlineReferences(tavilyAnswer || "") || "Could not synthesize answer from search results.";
    } catch (err) {
        console.warn(`⚠️ [Web Search Synthesis Fallback]:`, err.message);
        return (
            stripInlineReferences(tavilyAnswer || "") ||
            evidence.map((e, i) => `${i + 1}. **${e.title}** — ${e.snippet}`).join("\n") ||
            `Web search synthesis fallback: ${err.message}`
        );
    }
}

// ============================================================================
// MODE 1: FAST RETRIEVAL-FIRST AGENT ("Scoreboard / Speedster")
// ============================================================================

export const runFastSearchAgent = withLangSmithTrace(
    async function runFastSearchAgent({ query, localMemoryContext = null }) {
        const start = Date.now();
        const timeSensitive = TIME_SENSITIVE_REGEX.test(query);
        const optimizedQuery = await optimizeSearchQuery(query);
        const search = await executeWebSearch(optimizedQuery, {
            maxResults: 4,
            searchDepth: "basic",
            timeSensitive,
        });

        const answer = await synthesizeGroundedAnswer({
            query,
            mode: "fast",
            evidence: search.results,
            localMemoryContext,
            tavilyAnswer: search.tavily_answer,
        });

        return {
            mode_used: "fast",
            provider: search.provider,
            optimized_query: optimizedQuery,
            sources: search.results,
            answer,
            duration_ms: Date.now() - start,
        };
    },
    { name: "WebSearch: Fast-Scoreboard-Agent", run_type: "chain" }
);

// ============================================================================
// MODE 2: DEEP MULTI-HOP AGENT ("HopScript / Investigative Reporter")
// ============================================================================

export const runDeepMultiHopSearchAgent = withLangSmithTrace(
    async function runDeepMultiHopSearchAgent({ query, localMemoryContext = null }) {
        const start = Date.now();
        const timeSensitive = TIME_SENSITIVE_REGEX.test(query);
        const optimizedQuery = await optimizeSearchQuery(query);
        const search = await executeWebSearch(optimizedQuery, {
            maxResults: 4,
            searchDepth: "advanced",
            timeSensitive,
        });

        // Parallel Multi-Source Scraping + HTML Cleaning (Promise.all)
        const enrichedSources = await Promise.all(
            search.results.slice(0, 4).map(async (item) => {
                const cleanedPage = await scrapeAndCleanUrl(item.url, 2200);
                return {
                    ...item,
                    scraped_content: cleanedPage || item.snippet,
                    scraped_chars: cleanedPage.length,
                };
            })
        );

        const answer = await synthesizeGroundedAnswer({
            query,
            mode: "deep",
            evidence: enrichedSources,
            localMemoryContext,
            tavilyAnswer: search.tavily_answer,
        });

        return {
            mode_used: "deep",
            provider: search.provider,
            optimized_query: optimizedQuery,
            sources: enrichedSources.map(({ scraped_content, ...rest }) => rest),
            scraped_pages_count: enrichedSources.filter((s) => s.scraped_chars > 0).length,
            answer,
            duration_ms: Date.now() - start,
        };
    },
    { name: "WebSearch: Deep-HopScript-Agent", run_type: "chain" }
);

// ============================================================================
// SMART AUTO-ROUTER (Fast vs. Deep + Auto-Escalation)
// ============================================================================

export function chooseSearchMode(query = "") {
    return DEEP_QUERY_REGEX.test(String(query || "")) ? "deep" : "fast";
}

export const runDualModeWebSearchAgent = withLangSmithTrace(
    async function runDualModeWebSearchAgent({ query = "", mode = "auto", localMemoryContext = null }) {
        const selectedMode = mode === "fast" || mode === "deep" ? mode : chooseSearchMode(query);

        if (selectedMode === "deep") {
            return await runDeepMultiHopSearchAgent({ query, localMemoryContext });
        }

        const fastResult = await runFastSearchAgent({ query, localMemoryContext });

        // Auto-escalate to Deep Multi-Hop if Fast mode found URLs but very thin snippets
        const totalSnippetChars = (fastResult.sources || []).reduce(
            (sum, s) => sum + String(s.snippet || "").length,
            0
        );
        if (mode === "auto" && fastResult.sources.length > 0 && totalSnippetChars < 180) {
            const deepResult = await runDeepMultiHopSearchAgent({ query, localMemoryContext });
            return { ...deepResult, escalated_from_fast: true };
        }

        return fastResult;
    },
    { name: "WebSearch: Dual-Mode-Router", run_type: "chain" }
);
