/**
 * Short-Term Memory Engine with TTL (src/memory/short_term.js)
 *
 * Mirrors `app/memory/short_term.py` + `InMemorySTMBackend` from
 * Intelligent-Memory-Management-for-AI-Applications:
 *   - Session-scoped key/value store with automatic TTL expiration
 *   - `set`, `get`, `getAll`, `clear`, `cleanupExpired`, `exportJson`, `importJson`
 */

import fs from "fs";
import path from "path";
import { createShortTermEntry } from "./schema.js";

export class InMemorySTMBackend {
    constructor({ ttlMinutes = 120 } = {}) {
        this._store = new Map(); // sessionId -> Map<key, ShortTermMemoryEntry>
        this.ttlMs = ttlMinutes * 60 * 1000;
    }

    _isExpired(timestampIso) {
        const ts = Date.parse(timestampIso);
        if (Number.isNaN(ts)) return true;
        return Date.now() - ts > this.ttlMs;
    }

    set(sessionId, key, entry) {
        const sid = String(sessionId || "default_session");
        if (!this._store.has(sid)) {
            this._store.set(sid, new Map());
        }
        this._store.get(sid).set(String(key), entry);
    }

    get(sessionId, key) {
        const sessionMap = this._store.get(String(sessionId || "default_session"));
        if (!sessionMap) return null;
        const entry = sessionMap.get(String(key));
        if (!entry) return null;
        if (this._isExpired(entry.timestamp)) {
            sessionMap.delete(String(key));
            return null;
        }
        return entry;
    }

    getAll(sessionId) {
        const sid = String(sessionId || "default_session");
        const sessionMap = this._store.get(sid);
        if (!sessionMap) return {};
        const out = {};
        for (const [k, entry] of sessionMap.entries()) {
            if (this._isExpired(entry.timestamp)) {
                sessionMap.delete(k);
            } else {
                out[k] = entry;
            }
        }
        return out;
    }

    clear(sessionId) {
        this._store.delete(String(sessionId || "default_session"));
    }

    cleanupExpired() {
        let removed = 0;
        for (const [sid, sessionMap] of this._store.entries()) {
            for (const [k, entry] of sessionMap.entries()) {
                if (this._isExpired(entry.timestamp)) {
                    sessionMap.delete(k);
                    removed += 1;
                }
            }
            if (sessionMap.size === 0) {
                this._store.delete(sid);
            }
        }
        return removed;
    }

    exportAll() {
        this.cleanupExpired();
        const out = {};
        for (const [sid, sessionMap] of this._store.entries()) {
            out[sid] = Object.fromEntries(sessionMap.entries());
        }
        return out;
    }
}

export class ShortTermMemory {
    constructor({ backend = null, ttlMinutes = 120 } = {}) {
        this.backend = backend || new InMemorySTMBackend({ ttlMinutes });
    }

    set(sessionId, key, value, { category = "general", metadata = {} } = {}) {
        const entry = createShortTermEntry({ session_id: sessionId, key, value, category, metadata });
        this.backend.set(sessionId, key, entry);
        return entry;
    }

    get(sessionId, key) {
        const entry = this.backend.get(sessionId, key);
        return entry ? entry.value : "";
    }

    getEntry(sessionId, key) {
        return this.backend.get(sessionId, key);
    }

    getAll(sessionId) {
        const entries = this.backend.getAll(sessionId);
        const flat = {};
        for (const [k, v] of Object.entries(entries)) {
            flat[k] = v.value;
        }
        return flat;
    }

    getAllEntries(sessionId) {
        return this.backend.getAll(sessionId);
    }

    clear(sessionId) {
        this.backend.clear(sessionId);
    }

    cleanupExpired() {
        return this.backend.cleanupExpired();
    }

    exportJson(filepath) {
        fs.mkdirSync(path.dirname(filepath), { recursive: true });
        fs.writeFileSync(filepath, JSON.stringify(this.backend.exportAll(), null, 2), "utf8");
    }

    importJson(filepath) {
        if (!fs.existsSync(filepath)) return 0;
        const data = JSON.parse(fs.readFileSync(filepath, "utf8"));
        let count = 0;
        for (const [sid, entries] of Object.entries(data || {})) {
            for (const [key, entry] of Object.entries(entries || {})) {
                this.backend.set(sid, key, entry);
                count += 1;
            }
        }
        return count;
    }
}
