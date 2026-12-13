/**
 * Idempotent Write-Ahead Send Log (src/memory/send_log.js)
 *
 * Prevents duplicate outbound HR messages on retries, double-clicks, or crashes
 * by writing a unique idempotency key BEFORE calling LinkedIn MCP `send_message`.
 */

import crypto from "crypto";
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const DATA_DIR = path.join(__dirname, "..", "..", "data");
const SEND_LOG_FILE = path.join(DATA_DIR, "send_log.json");

function readLog() {
    try {
        if (!fs.existsSync(SEND_LOG_FILE)) return {};
        const raw = fs.readFileSync(SEND_LOG_FILE, "utf8");
        return raw ? JSON.parse(raw) : {};
    } catch (_) {
        return {};
    }
}

function writeLog(log) {
    if (!fs.existsSync(DATA_DIR)) {
        fs.mkdirSync(DATA_DIR, { recursive: true });
    }
    fs.writeFileSync(SEND_LOG_FILE, JSON.stringify(log, null, 2), "utf8");
}

export function buildSendIdempotencyKey({ userId = "default_user", recipient = "", jobId = "", message = "" }) {
    const normalized = `${userId}|${String(recipient).toLowerCase().trim()}|${String(jobId || "").trim()}|${String(message).trim()}`;
    return crypto.createHash("sha256").update(normalized).digest("hex").slice(0, 24);
}

/**
 * Write-ahead claim: returns { allowed: true } if this key has never been sent/claimed,
 * or { allowed: false, existing } if it would be a duplicate.
 */
export function claimSendKey(key, metadata = {}) {
    const log = readLog();
    if (log[key] && (log[key].status === "SENT" || log[key].status === "PENDING")) {
        return { allowed: false, duplicate: true, existing: log[key] };
    }
    log[key] = {
        key,
        status: "PENDING",
        claimed_at: new Date().toISOString(),
        ...metadata,
    };
    writeLog(log);
    return { allowed: true, duplicate: false };
}

export function markSendComplete(key, extra = {}) {
    const log = readLog();
    if (!log[key]) return;
    log[key] = { ...log[key], status: "SENT", sent_at: new Date().toISOString(), ...extra };
    writeLog(log);
}

export function markSendFailed(key, errorMessage = "") {
    const log = readLog();
    if (!log[key]) return;
    log[key] = { ...log[key], status: "FAILED", failed_at: new Date().toISOString(), error: errorMessage };
    writeLog(log);
}

export function getSendLog() {
    return readLog();
}
