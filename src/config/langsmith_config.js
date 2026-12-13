import path from "path";
import { fileURLToPath } from "url";
import { Client } from "langsmith";
import { traceable } from "langsmith/traceable";
import dotenv from "dotenv";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// Load .env from job_prepared/ or parent root directory automatically
dotenv.config({ path: path.join(__dirname, "..", "..", ".env") });
dotenv.config({ path: path.join(__dirname, "..", "..", "..", ".env") });

const apiKey = (process.env.LANGSMITH_API_KEY || process.env.LANGCHAIN_API_KEY || "").trim();

if (!apiKey) {
    process.env.LANGSMITH_TRACING = "false";
    process.env.LANGCHAIN_TRACING_V2 = "false";
}

export const langsmithClient = apiKey
    ? new Client({
          apiUrl: process.env.LANGSMITH_ENDPOINT || "https://api.smith.langchain.com",
          apiKey,
      })
    : null;

export const LANGSMITH_PROJECT =
    process.env.LANGSMITH_PROJECT ||
    process.env.LANGCHAIN_PROJECT ||
    "CV-LinkedIn-Multi-Agent-Orchestrator";

export function withLangSmithTrace(fn, options = {}) {
    if (!apiKey || !langsmithClient) {
        return fn;
    }
    return traceable(fn, {
        client: langsmithClient,
        project_name: LANGSMITH_PROJECT,
        ...options,
    });
}

export async function flushLangSmithTraces() {
    if (apiKey && langsmithClient) {
        try {
            await langsmithClient.awaitPendingTraceBatches();
        } catch (err) {
            console.warn(`⚠️ [LangSmith] Trace flush warning:`, err.message);
        }
    }
}
