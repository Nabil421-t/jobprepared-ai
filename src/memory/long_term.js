/**
 * Long-Term Memory Engine with Deduplication, Semantic Search & Summarization (src/memory/long_term.js)
 *
 * Mirrors `app/memory/long_term.py` + `LTMBackend` from
 * Intelligent-Memory-Management-for-AI-Applications, using a zero-dependency
 * persistent local vector store (`data/memory_entries.json`):
 *   - Cosine-similarity deduplication before insertion (`DEDUPLICATION_THRESHOLD = 0.88`)
 *   - Importance-weighted semantic search (`search(query, { userId, category, topK, minScore })`)
 *   - Old memory consolidation (`summarizeOldMemories(userId, daysOld)`)
 *   - JSON export / import & per-user cleanup
 */

import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";
import { createLongTermEntry } from "./schema.js";
import { computeTextVector, cosineSimilarity } from "./scoring.js";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const DEFAULT_LTM_ENTRIES_FILE = path.join(__dirname, "..", "..", "data", "memory_entries.json");

export class LocalVectorLTMBackend {
    constructor({ filePath = DEFAULT_LTM_ENTRIES_FILE, maxEntriesPerUser = 80 } = {}) {
        this.filePath = filePath;
        this.maxEntriesPerUser = maxEntriesPerUser;
    }

    _readAll() {
        try {
            if (!fs.existsSync(this.filePath)) return [];
            const raw = fs.readFileSync(this.filePath, "utf8");
            const parsed = raw ? JSON.parse(raw) : [];
            return Array.isArray(parsed) ? parsed : [];
        } catch (_) {
            return [];
        }
    }

    _writeAll(entries) {
        try {
            fs.mkdirSync(path.dirname(this.filePath), { recursive: true });
            fs.writeFileSync(this.filePath, JSON.stringify(entries, null, 2), "utf8");
        } catch (_) {
            // Non-fatal in read-only environments
        }
    }

    addEntry(entry) {
        const all = this._readAll();
        all.push(entry);

        // Enforce per-user cap by pruning lowest-importance oldest entries when full
        const userEntries = all.filter((e) => e.user_id === entry.user_id);
        if (userEntries.length > this.maxEntriesPerUser) {
            const toKeepIds = new Set(
                userEntries
                    .sort((a, b) => (b.importance || 0.5) - (a.importance || 0.5) || Date.parse(b.timestamp) - Date.parse(a.timestamp))
                    .slice(0, this.maxEntriesPerUser)
                    .map((e) => e.id)
            );
            const pruned = all.filter((e) => e.user_id !== entry.user_id || toKeepIds.has(e.id));
            this._writeAll(pruned);
        } else {
            this._writeAll(all);
        }
        return entry.id;
    }

    search(queryText, { topK = 5, filters = {}, minScore = 0.15 } = {}) {
        const all = this._readAll();
        const queryVec = computeTextVector(queryText);

        const filtered = all.filter((entry) => {
            for (const [k, v] of Object.entries(filters || {})) {
                if (v === undefined || v === null || v === "") continue;
                if (k === "user_id" && entry.user_id !== v) return false;
                else if (k === "category" && entry.category !== v) return false;
                else if (k !== "user_id" && k !== "category" && entry.metadata?.[k] !== v) return false;
            }
            return true;
        });

        const scored = filtered
            .map((entry) => {
                const entryVec = entry.embedding || computeTextVector(entry.text);
                const sim = cosineSimilarity(queryVec, entryVec);
                // Blend semantic similarity (80%) + stored importance (20%)
                const blended = Number((sim * 0.8 + (entry.importance || 0.5) * 0.2).toFixed(4));
                return { entry, sim, blended };
            })
            .filter((r) => r.sim >= minScore)
            .sort((a, b) => b.blended - a.blended || b.sim - a.sim);

        return scored.slice(0, topK).map((r) => ({
            ...r.entry,
            relevance_score: r.sim,
        }));
    }

    exportAll(userId = null) {
        const all = this._readAll();
        return userId ? all.filter((e) => e.user_id === userId) : all;
    }

    deleteEntries(ids = []) {
        const idSet = new Set(ids);
        const remaining = this._readAll().filter((e) => !idSet.has(e.id));
        this._writeAll(remaining);
        return ids.length;
    }

    clearUser(userId) {
        const remaining = this._readAll().filter((e) => e.user_id !== userId);
        this._writeAll(remaining);
    }
}

export class LongTermMemory {
    constructor({
        backend = null,
        filePath = DEFAULT_LTM_ENTRIES_FILE,
        deduplicationThreshold = 0.88,
        minSearchScore = 0.15,
    } = {}) {
        this.backend = backend || new LocalVectorLTMBackend({ filePath });
        this.deduplicationThreshold = deduplicationThreshold;
        this.minSearchScore = minSearchScore;
    }

    /**
     * Add an entry to LTM with cosine-similarity deduplication (skips near-duplicates >= 0.88)
     */
    addEntry({
        userId = "default_user",
        text = "",
        category = "general",
        metadata = {},
        importance = 0.5,
        conversationId = null,
    }) {
        const cleanText = String(text || "").trim();
        if (!cleanText) return null;

        const newVec = computeTextVector(cleanText);
        const searchFilters = { user_id: userId };
        if (conversationId) searchFilters.conversation_id = conversationId;

        const existing = this.backend.search(cleanText, {
            topK: 3,
            filters: searchFilters,
            minScore: this.deduplicationThreshold,
        });

        for (const e of existing) {
            const sim = cosineSimilarity(newVec, e.embedding || computeTextVector(e.text));
            if (sim >= this.deduplicationThreshold) {
                return null; // Duplicate detected — skip insertion
            }
        }

        const mergedMeta = {
            ...(metadata || {}),
            ...(conversationId ? { conversation_id: conversationId } : {}),
            importance,
        };

        const entry = createLongTermEntry({
            user_id: userId,
            text: cleanText,
            category,
            metadata: mergedMeta,
            embedding: newVec,
            importance,
        });

        return this.backend.addEntry(entry);
    }

    search(queryText, { topK = 5, filters = {}, minScore = this.minSearchScore } = {}) {
        return this.backend.search(queryText, { topK, filters, minScore });
    }

    getAllForUser(userId) {
        return this.backend.exportAll(userId);
    }

    clearUser(userId) {
        this.backend.clearUser(userId);
    }

    /**
     * Consolidate memories older than `daysOld` into a single compact summary entry
     */
    summarizeOldMemories(userId, { daysOld = 30, pruneAfterSummary = true } = {}) {
        const cutoffMs = Date.now() - daysOld * 24 * 60 * 60 * 1000;
        const userEntries = this.backend.exportAll(userId);
        const oldEntries = userEntries.filter(
            (e) => e.category !== "summary" && Date.parse(e.timestamp) < cutoffMs
        );

        if (oldEntries.length < 2) return null;

        const combined = oldEntries
            .map((e) => `[${e.category}] ${e.text}`)
            .join(" | ")
            .slice(0, 600);
        const summaryText = `Consolidated summary of ${oldEntries.length} older career memories: ${combined}`;

        const summaryId = this.addEntry({
            userId,
            text: summaryText,
            category: "summary",
            importance: 0.7,
            metadata: { source_entries: oldEntries.map((e) => e.id) },
        });

        if (pruneAfterSummary && summaryId) {
            this.backend.deleteEntries(oldEntries.map((e) => e.id));
        }

        return summaryId;
    }

    exportJson(filepath, userId = null) {
        fs.mkdirSync(path.dirname(filepath), { recursive: true });
        fs.writeFileSync(filepath, JSON.stringify(this.backend.exportAll(userId), null, 2), "utf8");
    }

    importJson(filepath) {
        if (!fs.existsSync(filepath)) return 0;
        const entries = JSON.parse(fs.readFileSync(filepath, "utf8"));
        let imported = 0;
        for (const e of entries || []) {
            const id = this.addEntry({
                userId: e.user_id,
                text: e.text,
                category: e.category || "general",
                metadata: e.metadata || {},
                importance: e.importance ?? e.metadata?.importance ?? 0.5,
            });
            if (id) imported += 1;
        }
        return imported;
    }
}
