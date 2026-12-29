/**
 * Compact Two-Tier Memory Layer (job_prepared/memory_layer.js)
 *
 * Designed to store ONLY high-signal facts and distilled summaries (never raw CV dumps
 * or verbose reply logs) so memory retrieval stays fast, clean, and token-efficient.
 *
 * 1. Short-Term Memory (Summary Buffer, Session-Scoped in RAM):
 *    - Keeps a rolling `session_summary` of older turns + only the last 3 compact turns
 *      (`{ query, route, outcome, tools }`) + top 5 minimal `last_jobs`.
 *
 * 2. Long-Term Memory (High-Signal Profile, Persistent JSON in data/long_term_memory.json):
 *    - Stores only `{ user_info: { full_name, seniority_level, location }, profile_summary,
 *      skills (max 15), target_roles (max 5), interests (max 8), search_keywords (max 6) }`.
 *    - Drops bulky raw `education`, `experience`, and `projects` arrays after summarizing them.
 */

import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";
import { memoryManager } from "./memory_manager.js";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const DATA_DIR = path.join(__dirname, "..", "..", "data");
const LONG_TERM_FILE = path.join(DATA_DIR, "long_term_memory.json");

// Strict memory caps to prevent bloat & keep retrieval sharp
const MAX_RECENT_TURNS = 3;
const MAX_SESSION_SUMMARY_CHARS = 320;
const MAX_LAST_JOBS = 5;
const SHORT_TERM_TTL_MS = 2 * 60 * 60 * 1000; // 2 hours

const MAX_SKILLS = 15;
const MAX_TARGET_ROLES = 5;
const MAX_INTERESTS = 8;
const MAX_SEARCH_KEYWORDS = 6;

function truncate(str = "", max = 100) {
    const clean = String(str || "").replace(/\s+/g, " ").trim();
    return clean.length > max ? `${clean.slice(0, max - 1)}…` : clean;
}

function dedupeCapped(arr = [], limit = 15) {
    const seen = new Set();
    const out = [];
    for (const item of arr) {
        const clean = String(item || "").trim();
        if (!clean) continue;
        const key = clean.toLowerCase();
        if (!seen.has(key)) {
            seen.add(key);
            out.push(clean);
            if (out.length >= limit) break;
        }
    }
    return out;
}

// ============================================================================
// 1. SHORT-TERM MEMORY (Summary Buffer: Rolling Summary + Last 3 Compact Turns)
// ============================================================================

const shortTermStore = new Map();

function pruneExpiredSessions() {
    const now = Date.now();
    for (const [sid, session] of shortTermStore.entries()) {
        if (now - session.lastActiveAt > SHORT_TERM_TTL_MS) {
            shortTermStore.delete(sid);
        }
    }
}

function foldTurnIntoSummary(currentSummary = "", evictedTurn) {
    const digest = `${evictedTurn.route}: ${truncate(evictedTurn.query, 45)}`;
    const combined = currentSummary ? `${currentSummary} | ${digest}` : digest;
    return combined.length > MAX_SESSION_SUMMARY_CHARS
        ? `…${combined.slice(-(MAX_SESSION_SUMMARY_CHARS - 1))}`
        : combined;
}

export function getShortTermMemory(sessionId = "default_session") {
    pruneExpiredSessions();
    const sid = String(sessionId || "default_session");
    const session = shortTermStore.get(sid);
    if (!session) {
        return {
            session_id: sid,
            session_summary: "",
            recent_turns: [],
            last_jobs: [],
            last_active_at: null,
        };
    }
    return {
        session_id: sid,
        session_summary: session.sessionSummary,
        recent_turns: session.recentTurns,
        last_jobs: session.lastJobs,
        last_active_at: new Date(session.lastActiveAt).toISOString(),
    };
}

export function addShortTermTurn(
    sessionId = "default_session",
    { userIntention, route, intentSummary, replySnippet = "", toolsUsed = [], jobsFound = [] }
) {
    pruneExpiredSessions();
    const sid = String(sessionId || "default_session");
    const existing = shortTermStore.get(sid) || {
        sessionSummary: "",
        recentTurns: [],
        lastJobs: [],
        lastActiveAt: Date.now(),
    };

    const outcome =
        jobsFound.length > 0
            ? `Found ${jobsFound.length} live LinkedIn jobs`
            : truncate(intentSummary || replySnippet || "Completed", 90);

    existing.recentTurns.push({
        query: truncate(userIntention, 90),
        route,
        outcome,
        tools: dedupeCapped(toolsUsed, 4),
    });

    // Summary Buffer: compress evicted turns into a compact rolling summary
    while (existing.recentTurns.length > MAX_RECENT_TURNS) {
        const evicted = existing.recentTurns.shift();
        existing.sessionSummary = foldTurnIntoSummary(existing.sessionSummary, evicted);
    }

    if (Array.isArray(jobsFound) && jobsFound.length > 0) {
        existing.lastJobs = jobsFound.slice(0, MAX_LAST_JOBS).map((j) => ({
            job_id: j.job_id,
            title: truncate(j.title, 60),
            company: truncate(j.company, 40),
            company_slug: j.company_slug,
        }));
    }

    existing.lastActiveAt = Date.now();
    shortTermStore.set(sid, existing);

    // Mirror into TTL ShortTermMemory for unified `recall()` & STM -> LTM promotion
    if (userIntention) {
        memoryManager.setShortTerm(sid, `turn_${Date.now()}`, `${truncate(userIntention, 140)} -> ${outcome}`, {
            category: route === "web_search" ? "research" : "general",
            metadata: { route },
        });
    }

    return getShortTermMemory(sid);
}

export function clearShortTermMemory(sessionId = "default_session") {
    const sid = String(sessionId || "default_session");
    shortTermStore.delete(sid);
    memoryManager.clearShortTerm(sid);
    return { cleared: true, scope: "short_term", session_id: sid };
}

// ============================================================================
// 2. LONG-TERM MEMORY (Distilled User Info, Summary, Core Skills & Interests)
// ============================================================================

const INTEREST_PATTERNS = [
    { label: "Remote Work", regex: /\bremote\b/i },
    { label: "Hybrid Work", regex: /\bhybrid\b/i },
    { label: "On-Site", regex: /\bon[\s-]?site\b/i },
    { label: "Backend Engineering", regex: /\bback[\s-]?end\b/i },
    { label: "Frontend Engineering", regex: /\bfront[\s-]?end\b/i },
    { label: "Full-Stack Engineering", regex: /\bfull[\s-]?stack\b/i },
    { label: "AI / LLM / Agentic Systems", regex: /\b(ai|llm|agentic|genai|langchain|langgraph|mcp|rag|machine learning|ml)\b/i },
    { label: "DevOps / Cloud", regex: /\b(devops|cloud|aws|gcp|azure|kubernetes|docker)\b/i },
    { label: "Fintech", regex: /\bfintech\b/i },
    { label: "Startup Culture", regex: /\bstartup\b/i },
    { label: "Recruiter Outreach", regex: /\b(recruiter|hr|outreach|connect|message)\b/i },
    { label: "Bangladesh / Dhaka Market", regex: /\b(bangladesh|dhaka)\b/i },
];

export function extractInterestsFromText(text = "") {
    const found = [];
    for (const item of INTEREST_PATTERNS) {
        if (item.regex.test(String(text || ""))) {
            found.push(item.label);
        }
    }
    return found;
}

/**
 * Distills a bulky CV profile into a crisp 1-2 sentence summary so raw CV arrays don't need to be stored.
 */
function buildProfileSummary({ user_info, skills, target_roles, interests, expCount = 0, projectCount = 0 }) {
    const role = target_roles[0] || "Software Engineer";
    const seniority = user_info.seniority_level && user_info.seniority_level !== "Not specified"
        ? `${user_info.seniority_level} `
        : "";
    const loc = user_info.location ? ` based in ${user_info.location}` : "";
    const topSkills = skills.slice(0, 6).join(", ");
    const bgCounts = [];
    if (expCount > 0) bgCounts.push(`${expCount} experience entries`);
    if (projectCount > 0) bgCounts.push(`${projectCount} projects`);
    const bgPart = bgCounts.length > 0 ? ` (${bgCounts.join(", ")})` : "";
    const interestPart = interests.length > 0 ? ` Interests: ${interests.slice(0, 4).join(", ")}.` : "";

    return truncate(
        `${user_info.full_name} is a ${seniority}${role}${loc}${bgPart}${topSkills ? ` skilled in ${topSkills}` : ""}.${interestPart}`,
        260
    );
}

function readLongTermStore() {
    try {
        if (!fs.existsSync(LONG_TERM_FILE)) return {};
        const raw = fs.readFileSync(LONG_TERM_FILE, "utf8");
        return raw ? JSON.parse(raw) : {};
    } catch (err) {
        console.warn("⚠️ [Long-Term Memory Read Warning]:", err.message);
        return {};
    }
}

function writeLongTermStore(store) {
    try {
        if (!fs.existsSync(DATA_DIR)) {
            fs.mkdirSync(DATA_DIR, { recursive: true });
        }
        fs.writeFileSync(LONG_TERM_FILE, JSON.stringify(store, null, 2), "utf8");
    } catch (err) {
        console.warn("⚠️ [Long-Term Memory Write Warning]:", err.message);
    }
}

export function getLongTermProfile(userId = "default_user") {
    const uid = String(userId || "default_user");
    const store = readLongTermStore();
    return store[uid] || null;
}

/**
 * Save ONLY distilled high-signal user_info, summary, core skills, target_roles, and interests.
 */
export function saveLongTermProfile(
    userId = "default_user",
    cvProfile = {},
    { interests = [], userIntention = "" } = {}
) {
    const uid = String(userId || "default_user");
    const store = readLongTermStore();
    const prev = store[uid] || {
        user_id: uid,
        user_info: {},
        profile_summary: "",
        skills: [],
        target_roles: [],
        interests: [],
        search_keywords: [],
        interaction_count: 0,
        created_at: new Date().toISOString(),
    };

    const inferredInterests = extractInterestsFromText(
        `${userIntention} ${(cvProfile.target_roles || []).join(" ")} ${(cvProfile.all_technical_skills || []).join(" ")}`
    );

    const user_info = {
        full_name: cvProfile.full_name || prev.user_info.full_name || "Candidate",
        seniority_level: cvProfile.seniority_level || prev.user_info.seniority_level || "Not specified",
        location: cvProfile.location || prev.user_info.location || "Bangladesh",
    };

    const skills = dedupeCapped([...(cvProfile.all_technical_skills || []), ...(prev.skills || [])], MAX_SKILLS);
    const target_roles = dedupeCapped([...(cvProfile.target_roles || []), ...(prev.target_roles || [])], MAX_TARGET_ROLES);
    const mergedInterests = dedupeCapped([...interests, ...inferredInterests, ...(prev.interests || [])], MAX_INTERESTS);
    const search_keywords = dedupeCapped(
        [...(cvProfile.linkedin_search_keywords || []), ...(prev.search_keywords || prev.linkedin_search_keywords || [])],
        MAX_SEARCH_KEYWORDS
    );

    const updated = {
        user_id: uid,
        user_info,
        profile_summary: buildProfileSummary({
            user_info,
            skills,
            target_roles,
            interests: mergedInterests,
            expCount: Array.isArray(cvProfile.experience) ? cvProfile.experience.length : 0,
            projectCount: Array.isArray(cvProfile.projects) ? cvProfile.projects.length : 0,
        }),
        skills,
        target_roles,
        interests: mergedInterests,
        search_keywords,
        interaction_count: (prev.interaction_count || 0) + 1,
        created_at: prev.created_at,
        updated_at: new Date().toISOString(),
    };

    store[uid] = updated;
    writeLongTermStore(store);

    // Also store a high-importance deduplicated profile memory entry in MemoryManager
    if (updated.profile_summary) {
        memoryManager.addLongTerm({
            userId: uid,
            text: updated.profile_summary,
            category: "profile",
            importance: 0.9,
            metadata: {
                skills_count: skills.length,
                target_roles: target_roles.slice(0, 3),
            },
        });
    }
    return updated;
}

/**
 * Update compact interests/skills/location in Long-Term Memory without uploading a CV.
 */
export function updateLongTermInterests(
    userId = "default_user",
    { interests = [], skills = [], location = "", userIntention = "" } = {}
) {
    const uid = String(userId || "default_user");
    const store = readLongTermStore();
    const prev = store[uid];
    const inferred = extractInterestsFromText(userIntention);
    const mergedInterests = dedupeCapped([...interests, ...inferred, ...(prev?.interests || [])], MAX_INTERESTS);

    if (!prev) {
        if (mergedInterests.length === 0 && skills.length === 0 && !location) {
            return null;
        }
        const user_info = {
            full_name: "Candidate",
            seniority_level: "Not specified",
            location: location || "Remote",
        };
        const cappedSkills = dedupeCapped(skills, MAX_SKILLS);
        store[uid] = {
            user_id: uid,
            user_info,
            profile_summary: buildProfileSummary({
                user_info,
                skills: cappedSkills,
                target_roles: [],
                interests: mergedInterests,
            }),
            skills: cappedSkills,
            target_roles: [],
            interests: mergedInterests,
            search_keywords: [],
            interaction_count: 1,
            created_at: new Date().toISOString(),
            updated_at: new Date().toISOString(),
        };
    } else {
        prev.interests = mergedInterests;
        if (skills.length > 0) prev.skills = dedupeCapped([...skills, ...(prev.skills || [])], MAX_SKILLS);
        if (location) prev.user_info.location = location;
        prev.profile_summary = buildProfileSummary({
            user_info: prev.user_info,
            skills: prev.skills || [],
            target_roles: prev.target_roles || [],
            interests: prev.interests,
        });
        prev.interaction_count = (prev.interaction_count || 0) + 1;
        prev.updated_at = new Date().toISOString();
        store[uid] = prev;
    }

    writeLongTermStore(store);
    return store[uid];
}

export function clearLongTermProfile(userId = "default_user") {
    const uid = String(userId || "default_user");
    const store = readLongTermStore();
    delete store[uid];
    writeLongTermStore(store);
    memoryManager.clearUserLongTerm(uid);
    return { cleared: true, scope: "long_term", user_id: uid };
}

/**
 * Store a scored, deduplicated career memory entry (skill gap, preference, study plan, outreach, research)
 */
export function recordCareerMemory({
    userId = "default_user",
    sessionId = null,
    text = "",
    category = "general",
    metadata = {},
    importance = null,
}) {
    const clean = String(text || "").trim();
    if (!clean) return null;
    if (sessionId) {
        memoryManager.setShortTerm(sessionId, `${category}_${Date.now()}`, clean, { category, metadata });
    }
    return memoryManager.addLongTerm({
        userId,
        text: clean,
        category,
        metadata,
        importance,
        conversationId: sessionId,
    });
}

/**
 * Unified STM + semantic LTM recall for any user query
 */
export function recallRelevantMemories({
    userId = "default_user",
    query = "",
    sessionId = null,
    category = null,
    topK = 5,
}) {
    return memoryManager.recall({ userId, query, sessionId, category, topK });
}

export function getTopCareerMemories(userId = "default_user", limit = 10) {
    return memoryManager.getTopMemories(userId, limit);
}

export function promoteSessionMemory({ sessionId, userId = "default_user", minImportance = 0.35 }) {
    return memoryManager.promoteStmToLtm({ sessionId, userId, minImportance });
}

/**
 * Single token-efficient retrieval helper for LLM prompts (Intent Agent & Orchestrator).
 */
export function getCompactMemoryContext(userId = "default_user", sessionId = "default_session") {
    const lt = getLongTermProfile(userId);
    const st = getShortTermMemory(sessionId);
    return {
        long_term: lt
            ? {
                full_name: lt.user_info?.full_name,
                seniority_level: lt.user_info?.seniority_level,
                location: lt.user_info?.location,
                profile_summary: lt.profile_summary,
                skills: lt.skills || [],
                target_roles: lt.target_roles || [],
                interests: lt.interests || [],
            }
            : null,
        short_term: {
            session_summary: st.session_summary || "",
            recent_turns: st.recent_turns || [],
            last_jobs: st.last_jobs || [],
        },
    };
}

/**
 * Hydrate a lightweight CVProfile directly from Long-Term Memory for Agent 2 (LinkedIn MCP)
 * without needing a CV upload.
 */
export function buildCVProfileFromLongTermMemory(record) {
    if (!record) return null;
    const info = record.user_info || {};
    const keywords = record.search_keywords || record.linkedin_search_keywords || [];
    return {
        full_name: info.full_name || "Candidate",
        seniority_level: info.seniority_level || "Not specified",
        location: info.location || "Bangladesh",
        profile_summary: record.profile_summary || "",
        all_technical_skills: record.skills || [],
        target_roles:
            record.target_roles && record.target_roles.length > 0
                ? record.target_roles
                : ["Software Engineer"],
        interests: record.interests || [],
        linkedin_search_keywords:
            keywords.length > 0
                ? keywords
                : [...(record.target_roles || []), ...(record.skills || []).slice(0, 4)],
        education: [],
        experience: [],
        projects: [],
    };
}
