/**
 * Unified Intelligent Memory Manager (src/memory/memory_manager.js)
 *
 * Mirrors `app/memory/memory_manager.py` from Intelligent-Memory-Management-for-AI-Applications:
 *   - Unified STM (TTL) + LTM (Deduplicated Vector Store) interface
 *   - Context-aware `scoreImportance()` on every LTM write & promotion
 *   - `recall({ userId, query, sessionId, category, topK })` checking STM first, then semantic LTM
 *   - `promoteStmToLtm({ sessionId, userId, minImportance })` promoting high-signal session insights
 *   - Optional lifecycle hooks: `onMemoryAdd`, `onMemoryRecall`, `onStmPromote`
 */

import { ShortTermMemory } from "./short_term.js";
import { LongTermMemory } from "./long_term.js";
import { scoreImportance } from "./scoring.js";
import { createMemoryEntry } from "./schema.js";

export class MemoryManager {
    constructor({
        stmTtlMinutes = 120,
        ltmFilePath = undefined,
        deduplicationThreshold = 0.88,
        minSearchScore = 0.15,
        onMemoryAdd = null,
        onMemoryRecall = null,
        onStmPromote = null,
    } = {}) {
        this.stm = new ShortTermMemory({ ttlMinutes: stmTtlMinutes });
        this.ltm = new LongTermMemory({
            filePath: ltmFilePath,
            deduplicationThreshold,
            minSearchScore,
        });

        this.onMemoryAdd = onMemoryAdd;
        this.onMemoryRecall = onMemoryRecall;
        this.onStmPromote = onStmPromote;
    }

    // --- Short-Term Memory (Session + TTL) ---
    setShortTerm(sessionId, key, value, { category = "general", metadata = {} } = {}) {
        const entry = this.stm.set(sessionId, key, value, { category, metadata });
        if (typeof this.onMemoryAdd === "function") {
            this.onMemoryAdd("short_term", entry);
        }
        return entry;
    }

    getShortTerm(sessionId, key) {
        return this.stm.get(sessionId, key);
    }

    getAllShortTerm(sessionId) {
        return this.stm.getAll(sessionId);
    }

    clearShortTerm(sessionId) {
        this.stm.clear(sessionId);
    }

    cleanupExpired() {
        return this.stm.cleanupExpired();
    }

    // --- Long-Term Memory (Scored + Deduplicated) ---
    addLongTerm({
        userId = "default_user",
        text = "",
        category = "general",
        metadata = {},
        importance = null,
        conversationId = null,
        context = {},
    }) {
        const computedImportance =
            typeof importance === "number"
                ? importance
                : scoreImportance(text, { ...context, category });

        const id = this.ltm.addEntry({
            userId,
            text,
            category,
            metadata,
            importance: computedImportance,
            conversationId,
        });

        if (id && typeof this.onMemoryAdd === "function") {
            this.onMemoryAdd("long_term", {
                id,
                user_id: userId,
                text,
                category,
                importance: computedImportance,
            });
        }
        return id;
    }

    searchLongTerm({
        query = "",
        userId = "default_user",
        category = null,
        topK = 5,
        minScore = 0.15,
        filters = {},
    }) {
        const mergedFilters = {
            ...(filters || {}),
            ...(userId ? { user_id: userId } : {}),
            ...(category ? { category } : {}),
        };
        const hits = this.ltm.search(query, { topK, filters: mergedFilters, minScore });
        return hits.map((entry) =>
            createMemoryEntry({
                id: entry.id,
                user_id: entry.user_id,
                text: entry.text,
                category: entry.category,
                metadata: entry.metadata,
                timestamp: entry.timestamp,
                source: "long_term",
                importance: entry.importance ?? entry.metadata?.importance ?? 0.5,
                relevance_score: entry.relevance_score ?? null,
            })
        );
    }

    /**
     * Unified Recall: checks STM first, then semantic LTM, deduplicates & ranks top_k
     */
    recall({
        userId = "default_user",
        query = "",
        sessionId = null,
        category = null,
        topK = 5,
        minScore = 0.12,
    }) {
        const stmEntries = [];
        const qLower = String(query || "").trim().toLowerCase();

        if (sessionId) {
            const allStm = this.stm.getAllEntries(sessionId);
            for (const [key, entry] of Object.entries(allStm)) {
                if (category && entry.category !== category) continue;
                const valLower = String(entry.value || "").toLowerCase();
                const words = qLower.split(/\s+/).filter((w) => w.length >= 3);
                const matches = !qLower || valLower.includes(qLower) || words.some((w) => valLower.includes(w));
                if (matches) {
                    stmEntries.push(
                        createMemoryEntry({
                            id: null,
                            user_id: userId,
                            text: entry.value,
                            category: entry.category,
                            metadata: { key, ...(entry.metadata || {}) },
                            timestamp: entry.timestamp,
                            source: "short_term",
                            importance: scoreImportance(entry.value, { category: entry.category }),
                        })
                    );
                }
            }
        }

        let results;
        if (stmEntries.length >= topK) {
            results = stmEntries.slice(0, topK);
        } else {
            const ltmEntries = this.searchLongTerm({
                query,
                userId,
                category,
                topK,
                minScore,
            });
            const seenTexts = new Set(stmEntries.map((e) => e.text));
            const combined = [
                ...stmEntries,
                ...ltmEntries.filter((e) => !seenTexts.has(e.text)),
            ];
            results = combined.slice(0, topK);
        }

        if (typeof this.onMemoryRecall === "function") {
            this.onMemoryRecall({ user_id: userId, query, results });
        }
        return results;
    }

    /**
     * Promote high-importance STM session entries into persistent deduplicated LTM
     */
    promoteStmToLtm({
        sessionId,
        userId = "default_user",
        conversationId = null,
        minImportance = 0.35,
        clearAfterPromote = false,
    }) {
        const allStm = this.stm.getAllEntries(sessionId);
        const keys = Object.keys(allStm);
        if (keys.length === 0) return null;

        const combinedText = keys.map((k) => `${k}: ${allStm[k].value}`).join(" | ");
        const score = scoreImportance(combinedText, { conversation_length: keys.length });

        if (score < minImportance) return null;

        const ltmId = this.addLongTerm({
            userId,
            text: combinedText,
            category: "preference",
            metadata: { source: "stm_promotion", session_id: sessionId },
            importance: score,
            conversationId,
        });

        if (clearAfterPromote && ltmId) {
            this.clearShortTerm(sessionId);
        }

        if (ltmId && typeof this.onStmPromote === "function") {
            this.onStmPromote({ session_id: sessionId, user_id: userId, ltm_id: ltmId, importance: score });
        }

        return ltmId;
    }

    getTopMemories(userId = "default_user", limit = 10) {
        return this.ltm
            .getAllForUser(userId)
            .sort((a, b) => (b.importance || 0.5) - (a.importance || 0.5))
            .slice(0, limit)
            .map(({ embedding, ...rest }) => rest);
    }

    clearUserLongTerm(userId = "default_user") {
        this.ltm.clearUser(userId);
    }
}

export const memoryManager = new MemoryManager();
export default memoryManager;
