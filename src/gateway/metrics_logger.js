/**
 * Gateway Persistent Metrics & Event Logger (src/gateway/metrics_logger.js)
 *
 * Adapted from `ServerMetrics` & `setup_logging` in `llm-model-gateway`:
 *   - Persists every LLM call into SQLite `server_metrics` (`data/gateway_logs.db`)
 *     using Node 22's built-in `node:sqlite` (`DatabaseSync`) with zero external packages.
 *   - Appends structured event logs to `data/llm_model_gateway.log`.
 *   - Maintains fast in-memory aggregates for `/api/orchestrator/gateway/status` and `/v1/metrics`.
 */

import fs from "fs";
import path from "path";
import crypto from "crypto";
import { fileURLToPath } from "url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const DEFAULT_DATA_DIR = path.join(__dirname, "..", "..", "data");

export class GatewayMetricsLogger {
    constructor({ dataDir = process.env.LLM_USER_PATH || DEFAULT_DATA_DIR } = {}) {
        this.dataDir = dataDir;
        this.logFilePath = path.join(this.dataDir, "llm_model_gateway.log");
        this.dbFilePath = path.join(this.dataDir, "gateway_logs.db");

        this.db = null;
        this.sqliteReady = false;
        this._initAttempted = false;

        this.stats = {
            started_at: new Date().toISOString(),
            total_requests: 0,
            successful_requests: 0,
            failed_requests: 0,
            cache_hits: 0,
            failover_count: 0,
            total_tokens: 0,
            by_model: {},
            recent_requests: [],
        };
    }

    async _ensureSqlite() {
        if (this._initAttempted) return;
        this._initAttempted = true;

        try {
            fs.mkdirSync(this.dataDir, { recursive: true });
            const sqliteMod = await import("node:sqlite");
            if (sqliteMod?.DatabaseSync) {
                this.db = new sqliteMod.DatabaseSync(this.dbFilePath);
                this.db.exec(`
                    CREATE TABLE IF NOT EXISTS server_metrics (
                        id TEXT PRIMARY KEY,
                        timestamp TEXT NOT NULL,
                        tier TEXT,
                        provider TEXT,
                        model TEXT NOT NULL,
                        duration REAL NOT NULL,
                        prompt_tokens INTEGER DEFAULT 0,
                        completion_tokens INTEGER DEFAULT 0,
                        tokens INTEGER DEFAULT 0,
                        cached INTEGER DEFAULT 0,
                        failover_from TEXT,
                        success INTEGER NOT NULL,
                        error TEXT
                    );
                `);
                this.sqliteReady = true;
            }
        } catch (_) {
            this.sqliteReady = false;
        }
    }

    writeLog(level, message, meta = null) {
        try {
            fs.mkdirSync(this.dataDir, { recursive: true });
            const ts = new Date().toISOString();
            const suffix = meta ? ` | ${JSON.stringify(meta)}` : "";
            fs.appendFileSync(
                this.logFilePath,
                `${ts} - llm_model_gateway - ${level.toUpperCase()} - ${message}${suffix}\n`,
                "utf8"
            );
        } catch (_) {
            // Ignore filesystem errors in restricted environments
        }
    }

    async logRequest({
        id = crypto.randomUUID(),
        tier = "default",
        provider = "unknown",
        model = "unknown",
        durationMs = 0,
        promptTokens = 0,
        completionTokens = 0,
        totalTokens = 0,
        cached = false,
        failoverFrom = null,
        success = true,
        error = null,
    }) {
        const timestamp = new Date().toISOString();
        const durationSec = Number((durationMs / 1000).toFixed(4));
        const tokens = totalTokens || promptTokens + completionTokens;
        const modelKey = `${provider}:${model}`;

        // Update in-memory aggregates
        this.stats.total_requests += 1;
        if (success) this.stats.successful_requests += 1;
        else this.stats.failed_requests += 1;
        if (cached) this.stats.cache_hits += 1;
        if (failoverFrom) this.stats.failover_count += 1;
        this.stats.total_tokens += tokens;

        if (!this.stats.by_model[modelKey]) {
            this.stats.by_model[modelKey] = {
                calls: 0,
                successes: 0,
                failures: 0,
                tokens: 0,
                avg_latency_ms: 0,
            };
        }
        const m = this.stats.by_model[modelKey];
        m.calls += 1;
        if (success) m.successes += 1;
        else m.failures += 1;
        m.tokens += tokens;
        m.avg_latency_ms = Math.round(((m.avg_latency_ms * (m.calls - 1)) + durationMs) / m.calls);

        const record = {
            id,
            timestamp,
            tier,
            provider,
            model,
            duration_ms: durationMs,
            tokens,
            cached,
            failover_from: failoverFrom,
            success,
            error: error ? String(error).slice(0, 240) : null,
        };
        this.stats.recent_requests.unshift(record);
        if (this.stats.recent_requests.length > 25) {
            this.stats.recent_requests.length = 25;
        }

        this.writeLog(
            success ? "INFO" : "ERROR",
            `[${tier}] ${modelKey} (${durationMs}ms, tokens=${tokens}, cached=${cached}${failoverFrom ? `, failover_from=${failoverFrom}` : ""})`,
            error ? { error: record.error } : null
        );

        await this._ensureSqlite();
        if (this.sqliteReady && this.db) {
            try {
                const stmt = this.db.prepare(`
                    INSERT INTO server_metrics (
                        id, timestamp, tier, provider, model, duration,
                        prompt_tokens, completion_tokens, tokens, cached,
                        failover_from, success, error
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                `);
                stmt.run(
                    id,
                    timestamp,
                    tier,
                    provider,
                    model,
                    durationSec,
                    promptTokens,
                    completionTokens,
                    tokens,
                    cached ? 1 : 0,
                    failoverFrom || null,
                    success ? 1 : 0,
                    record.error
                );
            } catch (_) {
                // Non-fatal SQLite insert warning
            }
        }

        return record;
    }

    getSummary() {
        return {
            ...this.stats,
            sqlite_enabled: this.sqliteReady,
            sqlite_db_path: this.dbFilePath,
            log_file_path: this.logFilePath,
        };
    }
}
