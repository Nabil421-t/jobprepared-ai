/**
 * Profile Analyzer Agent (job_prepared/profile_analyzer_agent.js)
 *
 * Implements the parallel Fan-Out / Fan-In Coordinator from the Multi-Agent Career Architecture:
 *   1. cv_analyzer sub-agent               -> runs independently, writes state.cv_profile
 *   2. linkedin_profile_analyzer sub-agent -> runs independently, writes state.linkedin_profile
 *   3. profile_merger (profile_manager)    -> reads BOTH state.cv_profile & state.linkedin_profile,
 *                                             reconciles skills/roles/conflicts, saves Long-Term Memory,
 *                                             and writes state.merged_profile.
 */

import { updateGraphState } from "../graph/graph_state.js";
import { runCVAnalyzerAgent } from "./cv_analyzer_agent.js";
import { getLinkedInMCPClient } from "../mcp/mcp_client.js";
import { withLangSmithTrace } from "../config/langsmith_config.js";
import {
    getLongTermProfile,
    saveLongTermProfile,
    buildCVProfileFromLongTermMemory,
} from "../memory/memory_layer.js";

function dedupeStrings(items = []) {
    const seen = new Set();
    const out = [];
    for (const item of items) {
        const clean = String(item || "").trim();
        if (!clean) continue;
        const key = clean.toLowerCase();
        if (!seen.has(key)) {
            seen.add(key);
            out.push(clean);
        }
    }
    return out;
}

function extractLinkedInUsername(input = "") {
    const raw = String(input || "").trim();
    if (!raw) return "";
    const urlMatch = raw.match(/linkedin\.com\/in\/([^/?#]+)/i);
    if (urlMatch) return urlMatch[1];
    return raw.replace(/^@/, "").replace(/\/+$/, "");
}

// ============================================================================
// SUB-AGENT 1: cv_analyzer (Works independently -> writes state.cv_profile)
// ============================================================================

export const runCVSubAgent = withLangSmithTrace(
    async function runCVSubAgent(state, cvInput = {}) {
        const {
            cvText = "",
            filePath = "",
            fileBase64 = "",
            filename = "resume.pdf",
            mimeType = "",
            useLLM = true,
            userId = "default_user",
        } = cvInput;

        const hasCVInput = Boolean(cvText || filePath || fileBase64);

        // If no CV was uploaded, check Long-Term Memory
        if (!hasCVInput) {
            const saved = getLongTermProfile(userId);
            const hydrated = saved ? buildCVProfileFromLongTermMemory(saved) : null;
            return updateGraphState(state, { cv_profile: hydrated }, "cv_analyzer");
        }

        const result = await runCVAnalyzerAgent({
            cvText,
            filePath,
            fileBase64,
            filename,
            mimeType,
            taskInstruction: state.user_query || "",
            useLLM,
        });

        if (result.status !== "success") {
            console.warn("⚠️ [cv_analyzer failed]:", result.summary);
        }

        const cvProfile =
            result.status === "success" ? result.structured_output?.cv_profile || null : null;

        return updateGraphState(state, { cv_profile: cvProfile }, "cv_analyzer");
    },
    { name: "SubAgent: cv_analyzer", run_type: "chain" }
);

// ============================================================================
// SUB-AGENT 2: linkedin_profile_analyzer (Works independently -> writes state.linkedin_profile)
// ============================================================================

export const runLinkedInProfileSubAgent = withLangSmithTrace(
    async function runLinkedInProfileSubAgent(state, { linkedinUsername = "", linkedinUrl = "" } = {}) {
        const username = extractLinkedInUsername(linkedinUsername || linkedinUrl);
        if (!username) {
            return updateGraphState(state, { linkedin_profile: null }, "linkedin_profile_analyzer");
        }

        try {
            const { client } = await getLinkedInMCPClient();
            const res = await client.callTool({
                name: "get_person_profile",
                arguments: {
                    linkedin_username: username,
                    sections: "experience,education,skills,projects",
                },
            });

            const rawText = res.content?.[0]?.text || "{}";
            let parsed = {};
            try {
                parsed = JSON.parse(rawText);
            } catch (_) {
                parsed = { raw: rawText };
            }

            const profile = parsed.profile || parsed;
            const normalizedLinkedInProfile = {
                username: profile.username || username,
                full_name: profile.name || profile.full_name || username,
                headline: profile.title || profile.headline || "",
                company: profile.company || "",
                location: profile.location || "",
                skills: Array.isArray(profile.skills) ? profile.skills : [],
                profile_url: parsed.url || `https://www.linkedin.com/in/${username}/`,
            };

            return updateGraphState(
                state,
                { linkedin_profile: normalizedLinkedInProfile },
                "linkedin_profile_analyzer"
            );
        } catch (err) {
            return updateGraphState(
                state,
                {
                    linkedin_profile: {
                        username,
                        error: err.message,
                        skills: [],
                    },
                },
                "linkedin_profile_analyzer"
            );
        }
    },
    { name: "SubAgent: linkedin_profile_analyzer", run_type: "chain" }
);

// ============================================================================
// JOIN / MERGE NODE: profile_merger (Profile Manager)
// Reads BOTH state.cv_profile and state.linkedin_profile -> reconciles -> writes state.merged_profile
// ============================================================================

export function runProfileMerger(state, { userId = "default_user", interests = [] } = {}) {
    const cv = state.cv_profile || null;
    const li = state.linkedin_profile && !state.linkedin_profile.error ? state.linkedin_profile : null;

    const cvSkills = cv?.all_technical_skills || [];
    const liSkills = li?.skills || [];

    const cvSkillSet = new Set(cvSkills.map((s) => s.toLowerCase()));
    const liSkillSet = new Set(liSkills.map((s) => s.toLowerCase()));

    const skills_only_in_cv = cvSkills.filter((s) => !liSkillSet.has(s.toLowerCase()));
    const skills_only_in_linkedin = liSkills.filter((s) => !cvSkillSet.has(s.toLowerCase()));
    const shared_skills = cvSkills.filter((s) => liSkillSet.has(s.toLowerCase()));

    const mergedSkills = dedupeStrings([...cvSkills, ...liSkills]);
    const mergedRoles = dedupeStrings([
        ...(cv?.target_roles || []),
        ...(li?.headline ? [li.headline] : []),
    ]);

    const merged_profile = {
        full_name: cv?.full_name || li?.full_name || "Candidate",
        seniority_level: cv?.seniority_level || "Not specified",
        location: cv?.location || li?.location || "Bangladesh",
        headline: li?.headline || mergedRoles[0] || "Software Engineer",
        linkedin_username: li?.username || null,
        linkedin_url: li?.profile_url || null,
        all_technical_skills: mergedSkills,
        target_roles: mergedRoles.length > 0 ? mergedRoles : ["Software Engineer"],
        interests: dedupeStrings([...(cv?.interests || []), ...interests]),
        linkedin_search_keywords: dedupeStrings([
            ...(cv?.linkedin_search_keywords || []),
            ...mergedRoles.slice(0, 2),
            ...mergedSkills.slice(0, 5),
        ]),
        education: cv?.education || [],
        experience: cv?.experience || [],
        projects: cv?.projects || [],
        reconciliation: {
            sources_used: [
                ...(cv ? ["cv_analyzer"] : []),
                ...(li ? ["linkedin_profile_analyzer"] : []),
            ],
            shared_skills_count: shared_skills.length,
            skills_only_in_cv,
            skills_only_in_linkedin,
            location_mismatch:
                Boolean(cv?.location && li?.location) &&
                cv.location.toLowerCase() !== li.location.toLowerCase(),
        },
    };

    // Persist compact high-signal merged profile into Long-Term Memory only when real skills or CV data were extracted
    if (mergedSkills.length > 0 || cv) {
        saveLongTermProfile(userId, merged_profile, {
            interests,
            userIntention: state.user_query || "",
        });
    }

    return updateGraphState(state, { merged_profile }, "profile_merger");
}

// ============================================================================
// COORDINATOR: profile_analyzer_agent (Parallel Fan-Out -> Fan-In)
// ============================================================================

export const runProfileAnalyzerAgent = withLangSmithTrace(
    async function runProfileAnalyzerAgent(
        state,
        { cvInput = {}, linkedinUsername = "", linkedinUrl = "", userId = "default_user", interests = [] } = {}
    ) {
        const baseTraceLen = (state.trace || []).length;

        // Fan-Out: run both sub-agents in parallel on the shared state snapshot
        const [cvState, liState] = await Promise.all([
            runCVSubAgent(state, { ...cvInput, userId }),
            runLinkedInProfileSubAgent(state, { linkedinUsername, linkedinUrl }),
        ]);

        // Combine both sub-agent outputs into shared state
        const joinedState = {
            ...state,
            cv_profile: cvState.cv_profile,
            linkedin_profile: liState.linkedin_profile,
            trace: [
                ...(state.trace || []),
                ...cvState.trace.slice(baseTraceLen),
                ...liState.trace.slice(baseTraceLen),
            ],
        };

        // Fan-In: Profile Manager reconciles both into state.merged_profile
        return runProfileMerger(joinedState, { userId, interests });
    },
    { name: "Agent: profile_analyzer_agent (Parallel Fan-Out / Fan-In)", run_type: "chain" }
);
