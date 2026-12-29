/**
 * Memory Schema & Entry Models (src/memory/schema.js)
 *
 * Mirrors `app/memory/schema.py` from Intelligent-Memory-Management-for-AI-Applications,
 * tailored to `jobprepared-ai` career categories:
 *   - "profile"      : Candidate skills, seniority, location, target roles
 *   - "preference"   : Remote/location, salary_min, excluded stacks, interests
 *   - "skill_gap"    : Identified missing skills & JD coverage findings
 *   - "study_plan"   : Active learning roadmap milestones
 *   - "job_match"    : High-signal matched LinkedIn roles / companies
 *   - "outreach"     : HR recruiter outreach history & verified contacts
 *   - "research"     : Company / salary / market research takeaways
 */

import crypto from "crypto";

export const MEMORY_CATEGORIES = new Set([
    "profile",
    "preference",
    "skill_gap",
    "study_plan",
    "job_match",
    "outreach",
    "research",
    "summary",
    "general",
]);

export function nowUtcIso() {
    return new Date().toISOString();
}

export function createShortTermEntry({ session_id, key, value, category = "general", metadata = {} }) {
    return {
        session_id: String(session_id || "default_session"),
        key: String(key || `stm_${Date.now()}`),
        value: String(value || ""),
        category: MEMORY_CATEGORIES.has(category) ? category : "general",
        metadata: metadata || {},
        timestamp: nowUtcIso(),
    };
}

export function createLongTermEntry({
    id = crypto.randomUUID(),
    user_id = "default_user",
    text = "",
    category = "general",
    metadata = {},
    embedding = null,
    importance = 0.5,
    timestamp = nowUtcIso(),
}) {
    return {
        id: String(id),
        user_id: String(user_id || "default_user"),
        text: String(text || "").trim(),
        category: MEMORY_CATEGORIES.has(category) ? category : "general",
        metadata: { ...(metadata || {}), importance },
        embedding,
        importance: Number(importance ?? 0.5),
        timestamp,
    };
}

export function createMemoryEntry({
    id = null,
    user_id = null,
    text = "",
    category = "general",
    metadata = {},
    timestamp = nowUtcIso(),
    source = "long_term", // "short_term" | "long_term"
    importance = 0.5,
    relevance_score = null,
}) {
    return {
        id,
        user_id,
        text: String(text || ""),
        category: MEMORY_CATEGORIES.has(category) ? category : "general",
        metadata: metadata || {},
        timestamp,
        source,
        importance: Number(importance ?? 0.5),
        ...(relevance_score !== null ? { relevance_score: Number(relevance_score.toFixed(4)) } : {}),
    };
}
