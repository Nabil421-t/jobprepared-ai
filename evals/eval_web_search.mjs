/**
 * LangSmith 3-Way Web Search Benchmark (job_prepared/eval_web_search.mjs)
 *
 * Mirrors the PM benchmark from the article, comparing 3 architectures on the same queries:
 *   1. Direct LLM (No Web Search — baseline)
 *   2. Fast Mode ("Scoreboard / Speedster" — Query Opt -> Single Search -> Snippet Synthesis)
 *   3. Deep Mode ("HopScript / Investigative" — Query Opt -> Parallel Multi-Source Scrape -> Cross-Source Synthesis)
 *
 * Scores every run on:
 *   - citation_grounding (includes real URLs/sources)
 *   - time_awareness     (avoids stale archive confusion for 2026 queries)
 *   - answer_substantive (non-empty, detailed response)
 *
 * Usage:
 *   npm run eval:search
 */

import path from "path";
import { fileURLToPath } from "url";
import dotenv from "dotenv";
import { GoogleGenAI } from "@google/genai";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
dotenv.config({ path: path.join(__dirname, "..", ".env") });
dotenv.config({ path: path.join(__dirname, "..", "..", ".env") });

import { evaluate } from "langsmith/evaluation";
import { langsmithClient, flushLangSmithTraces } from "../src/config/langsmith_config.js";
import { runFastSearchAgent, runDeepMultiHopSearchAgent } from "../src/agents/web_search_agent.js";

const DATASET_NAME = "JobPrepared-WebSearch-Benchmark-v1";
const GEMINI_MODEL = process.env.GEMINI_MODEL || "gemini-3.5-flash-lite";

const SEARCH_BENCHMARK_CASES = [
    {
        id: "S1",
        type: "factual_realtime",
        inputs: { query: "What is the average Backend Software Engineer salary in Bangladesh in 2026?" },
        reference: { expectsCitations: true, expectsCurrentYear: true },
    },
    {
        id: "S2",
        type: "factual_realtime",
        inputs: { query: "What is the latest version of LangGraph JS in 2026?" },
        reference: { expectsCitations: true, expectsCurrentYear: true },
    },
    {
        id: "S3",
        type: "factual_tech",
        inputs: { query: "What is Model Context Protocol (MCP) in AI agents?" },
        reference: { expectsCitations: true, expectsCurrentYear: false },
    },
    {
        id: "S4",
        type: "deep_comparison",
        inputs: { query: "Compare engineering culture and tech stack at Pathao vs Brain Station 23" },
        reference: { expectsCitations: true, expectsCurrentYear: false },
    },
    {
        id: "S5",
        type: "deep_reasoning",
        inputs: { query: "Why are AI engineering teams adopting multi-agent LangGraph workflows over single prompts in 2026?" },
        reference: { expectsCitations: true, expectsCurrentYear: true },
    },
];

async function runDirectLLM({ query }) {
    const start = Date.now();
    if (!process.env.GEMINI_API_KEY) {
        return { mode_used: "direct_llm", answer: "GEMINI_API_KEY not configured", sources: [], duration_ms: 0 };
    }
    const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
    try {
        const res = await ai.models.generateContent({
            model: GEMINI_MODEL,
            contents: [{ role: "user", parts: [{ text: query }] }],
            config: { temperature: 0.2 },
        });
        return {
            mode_used: "direct_llm",
            answer: res.text || "",
            sources: [],
            duration_ms: Date.now() - start,
        };
    } catch (err) {
        return { mode_used: "direct_llm", answer: `Error: ${err.message}`, sources: [], duration_ms: Date.now() - start };
    }
}

// Evaluators
function citationGroundingEvaluator({ outputs, referenceOutputs }) {
    if (!referenceOutputs?.expectsCitations) return { key: "citation_grounding", score: 1 };
    const hasSources = Array.isArray(outputs.sources) && outputs.sources.length > 0;
    const hasLink = /https?:\/\//i.test(outputs.answer || "");
    const score = hasSources || hasLink ? 1 : 0;
    return {
        key: "citation_grounding",
        score,
        comment: score ? `Grounded with ${outputs.sources?.length || 0} sources` : "No live sources cited",
    };
}

function answerSubstantiveEvaluator({ outputs }) {
    const len = String(outputs.answer || "").trim().length;
    const score = len >= 80 && !String(outputs.answer || "").startsWith("Error:") ? 1 : 0;
    return { key: "answer_substantive", score, comment: `chars=${len}` };
}

function timeAwarenessEvaluator({ outputs, referenceOutputs }) {
    if (!referenceOutputs?.expectsCurrentYear) return { key: "time_awareness", score: 1 };
    const ans = String(outputs.answer || "");
    const mentions2026OrRecent = /2026|current|recent|latest/i.test(ans);
    return {
        key: "time_awareness",
        score: mentions2026OrRecent ? 1 : 0,
        comment: mentions2026OrRecent ? "Time-aware response" : "Missing current-year grounding",
    };
}

const EVALUATORS = [citationGroundingEvaluator, answerSubstantiveEvaluator, timeAwarenessEvaluator];

async function main() {
    console.log(`\n🔍 [Web Search 3-Way Comparison Eval] (${SEARCH_BENCHMARK_CASES.length} queries)`);
    console.log(`   • GEMINI_API_KEY    : ${process.env.GEMINI_API_KEY ? "✅ set" : "⚠️ not set"}`);
    console.log(`   • TAVILY_API_KEY    : ${process.env.TAVILY_API_KEY ? "✅ set (Tavily AI Search)" : "⚠️ not set (DuckDuckGo fallback)"}`);
    console.log(`   • LANGSMITH_API_KEY : ${langsmithClient ? "✅ set (logging 3 experiments)" : "⚠️ not set (local table)"}\n`);

    const architectures = [
        { name: "1-direct-llm", fn: runDirectLLM },
        { name: "2-fast-scoreboard", fn: ({ query }) => runFastSearchAgent({ query }) },
        { name: "3-deep-hopscript", fn: ({ query }) => runDeepMultiHopSearchAgent({ query }) },
    ];

    if (langsmithClient) {
        let dataset;
        try {
            dataset = await langsmithClient.readDataset({ datasetName: DATASET_NAME });
        } catch (_) {
            dataset = await langsmithClient.createDataset(DATASET_NAME, {
                description: "3-Way Web Search Benchmark: Direct LLM vs Fast Scoreboard vs Deep HopScript",
            });
            await langsmithClient.createExamples({
                datasetId: dataset.id,
                inputs: SEARCH_BENCHMARK_CASES.map((c) => c.inputs),
                outputs: SEARCH_BENCHMARK_CASES.map((c) => c.reference),
            });
        }

        for (const arch of architectures) {
            console.log(`▶️ Running LangSmith experiment: websearch-${arch.name}...`);
            const res = await evaluate(arch.fn, {
                data: DATASET_NAME,
                evaluators: EVALUATORS,
                experimentPrefix: `websearch-${arch.name}`,
                maxConcurrency: 1,
                client: langsmithClient,
            });
            console.log(`✅ Completed: ${res.experimentName}`);
        }
        await flushLangSmithTraces();
        return;
    }

    // Local side-by-side scorecard
    for (const arch of architectures) {
        let totalScore = 0;
        let totalMs = 0;
        for (const c of SEARCH_BENCHMARK_CASES) {
            const out = await arch.fn(c.inputs);
            totalMs += out.duration_ms || 0;
            const scores = EVALUATORS.map((ev) => ev({ outputs: out, referenceOutputs: c.reference }));
            const avg = scores.reduce((s, x) => s + x.score, 0) / scores.length;
            totalScore += avg;
        }
        const pct = Math.round((totalScore / SEARCH_BENCHMARK_CASES.length) * 100);
        const avgMs = Math.round(totalMs / SEARCH_BENCHMARK_CASES.length);
        console.log(`📊 ${arch.name.padEnd(20)} | Score: ${pct}% | Avg Latency: ${avgMs} ms`);
    }
}

main().catch((err) => {
    console.error("❌ Web Search Eval Error:", err);
    process.exit(1);
});
