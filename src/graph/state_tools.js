/**
 * State-Driven Agent Tools (job_prepared/state_tools.js)
 *
 * Implements every node/tool in the Multi-Agent Career Assistant Workflow using the shared
 * GraphState from graph_state.js — WITHOUT LangGraph yet.
 *
 * Every tool follows the exact same signature pattern:
 *   async function someTool(state, options?) => updatedState
 *
 * So later, wiring into LangGraph is just `graph.addNode("name", someTool)`.
 */

import path from "path";
import { fileURLToPath } from "url";
import dotenv from "dotenv";
import { GoogleGenAI } from "@google/genai";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
dotenv.config({ path: path.join(__dirname, "..", "..", ".env") });
dotenv.config({ path: path.join(__dirname, "..", "..", "..", ".env") });

import { updateGraphState } from "./graph_state.js";
import { runLinkedInMCPAgent } from "../agents/cv_linkedin_pipeline.js";
import { getLinkedInMCPClient } from "../mcp/mcp_client.js";
import { getLongTermProfile } from "../memory/memory_layer.js";
import { runDualModeWebSearchAgent } from "../agents/web_search_agent.js";
import {
    runCVSubAgent,
    runLinkedInProfileSubAgent,
    runProfileMerger,
    runProfileAnalyzerAgent,
} from "../agents/profile_analyzer_agent.js";

function getGeminiClient() {
    return new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
}
const GEMINI_MODEL = process.env.GEMINI_MODEL || "gemini-3.5-flash-lite";

// ============================================================================
// 1. PROFILE ANALYZER TOOLS (Re-exported from profile_analyzer_agent.js)
// ============================================================================

export {
    runCVSubAgent as cvAnalyzerTool,
    runLinkedInProfileSubAgent as linkedinProfileAnalyzerTool,
    runProfileMerger as profileMergerTool,
    runProfileAnalyzerAgent as runProfileAnalyzerParallel,
};

// ============================================================================
// 3. JOB SEARCH TOOL
// ============================================================================

function extractRequestedJobLimit(query = "") {
    const match = String(query || "").match(
        /\b(?:top|best|first|give|show|list|find|only)\s+(\d{1,2})\s*(?:best\s+|matching\s+|top\s+|linkedin\s+)?(?:jobs?|roles?|positions?|openings?)?\b/i
    );
    if (match) {
        const n = parseInt(match[1], 10);
        if (n >= 1 && n <= 15) return n;
    }
    return 6;
}

export async function jobSearchTool(state) {
    const profile = state.merged_profile || state.cv_profile || {
        full_name: "Candidate",
        seniority_level: "Not specified",
        location: "Remote",
        all_technical_skills: [],
        target_roles: ["Software Engineer"],
        linkedin_search_keywords: [state.user_query || "Software Engineer"],
    };

    const userQuery = state.user_query || "Find matching LinkedIn jobs and HR recruiters for my profile.";
    const requestedLimit = extractRequestedJobLimit(userQuery);

    const agent2Res = await runLinkedInMCPAgent({
        cvProfile: profile,
        userIntention: userQuery,
    });

    const rawJobs = (agent2Res.tools_executed || [])
        .filter((t) => t.tool === "search_jobs")
        .flatMap((t) => (Array.isArray(t.output?.jobs) ? t.output.jobs : []));

    const detailMap = new Map();
    for (const t of agent2Res.tools_executed || []) {
        if (t.tool === "get_job_details" && t.output?.job_id) {
            detailMap.set(String(t.output.job_id), t.output);
        }
    }

    const hrContacts = (agent2Res.tools_executed || [])
        .filter((t) => t.tool === "get_company_employees")
        .flatMap((t) =>
            (t.output?.employees || []).map((e) => ({
                ...e,
                company: t.output?.company_name,
                company_slug: t.output?.company_slug,
            }))
        );

    // Deduplicate by job_id and merge enriched get_job_details outputs
    const dedupedMap = new Map();
    for (const j of rawJobs) {
        const id = String(j.job_id || `${j.title}_${j.company}`);
        const detail = detailMap.get(id) || {};
        const prev = dedupedMap.get(id) || {};
        dedupedMap.set(id, { ...prev, ...j, ...detail });
    }

    const cvSkillLower = new Map(
        (profile.all_technical_skills || []).map((s) => [s.toLowerCase(), s])
    );
    const roleTokens = (profile.target_roles || [])
        .join(" ")
        .toLowerCase()
        .split(/[^a-z0-9+#.]+/)
        .filter((w) => w.length >= 2 && w !== "engineer" && w !== "developer" && w !== "software");

    const queryTokens = userQuery
        .toLowerCase()
        .split(/[^a-z0-9+#.]+/)
        .filter(
            (w) =>
                w.length >= 2 &&
                !["give", "show", "find", "list", "top", "best", "job", "jobs", "role", "roles", "for", "my", "the", "and", "with"].includes(w)
        );

    const scoredJobs = Array.from(dedupedMap.values()).map((job) => {
        const textBlob = `${job.title || ""} ${job.description || ""}`;
        const detectedSkills =
            Array.isArray(job.required_skills) && job.required_skills.length > 0
                ? job.required_skills
                : extractJdSkillsFallback(textBlob);

        const matchedCvSkills = [];
        const unmatchedJobSkills = [];
        for (const sk of detectedSkills) {
            const hit = cvSkillLower.get(sk.toLowerCase());
            if (hit) matchedCvSkills.push(hit);
            else unmatchedJobSkills.push(sk);
        }

        // Also check if CV skills appear directly in job title/description
        for (const [low, orig] of cvSkillLower.entries()) {
            if (
                !matchedCvSkills.includes(orig) &&
                new RegExp(`(^|[^a-z0-9])${low.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}([^a-z0-9]|$)`, "i").test(textBlob)
            ) {
                matchedCvSkills.push(orig);
            }
        }

        const titleLower = String(job.title || "").toLowerCase();
        const roleHits = roleTokens.filter((rt) => titleLower.includes(rt)).length;
        const queryHits = queryTokens.filter((qt) =>
            `${titleLower} ${(job.location || "").toLowerCase()} ${textBlob.toLowerCase()}`.includes(qt)
        ).length;

        // Penalize titles focused explicitly on stacks absent from the candidate's CV (e.g. .NET, Golang, PHP, iOS)
        const mismatchStacks = ["golang", ".net", "angular", "laravel", "php", "flutter", "ios", "swift", "wordpress"];
        const hasTitleMismatch = mismatchStacks.some(
            (ms) => titleLower.includes(ms) && !cvSkillLower.has(ms) && !queryTokens.includes(ms)
        );

        const rawScore =
            matchedCvSkills.length * 8 +
            roleHits * 6 +
            queryHits * 10 -
            unmatchedJobSkills.length * 2 -
            (hasTitleMismatch ? 18 : 0);

        const denom = Math.max(1, matchedCvSkills.length + unmatchedJobSkills.length);
        let pct =
            detectedSkills.length > 0
                ? Math.round((matchedCvSkills.length / denom) * 100)
                : Math.min(92, 64 + roleHits * 8 + queryHits * 6);
        if (hasTitleMismatch) pct = Math.min(pct, 54);
        pct = Math.max(42, Math.min(97, pct));

        return {
            ...job,
            required_skills: detectedSkills,
            matched_cv_skills: matchedCvSkills,
            match_score: rawScore,
            cv_match_pct: pct,
            hr_contacts: hrContacts.filter(
                (hr) => hr.company_slug === job.company_slug || hr.company === job.company
            ),
        };
    });

    scoredJobs.sort((a, b) => b.match_score - a.match_score || b.cv_match_pct - a.cv_match_pct);
    const matched_jobs = scoredJobs.slice(0, requestedLimit);

    return updateGraphState(state, { matched_jobs }, "job_search_agent");
}

// ============================================================================
// 3B. JD ANALYZER TOOL (Parses a pasted Job Description -> feeds gap_find_agent)
// ============================================================================

const JD_SKILL_FALLBACK_LIST = [
    "JavaScript", "TypeScript", "Python", "Java", "C++", "C#", "Go", "Golang", "Rust", "PHP", "SQL", "Bash",
    "React", "Next.js", "Vue", "Angular", "Tailwind CSS", "Redux",
    "Node.js", "Express", "FastAPI", "Django", "Flask", "Spring Boot", "NestJS", "GraphQL", "REST API", "gRPC", "Microservices",
    "PostgreSQL", "MySQL", "MongoDB", "Redis", "SQLite", "Supabase", "Firebase", "Elasticsearch", "Kafka", "RabbitMQ",
    "LLM", "GenAI", "Agentic AI", "LangChain", "LangGraph", "LangSmith", "MCP", "RAG", "PyTorch", "TensorFlow", "NLP",
    "Docker", "Kubernetes", "AWS", "GCP", "Azure", "CI/CD", "GitHub Actions", "Linux", "Nginx", "Git", "Terraform",
];

function extractJdSkillsFallback(text = "") {
    const lower = String(text).toLowerCase();
    const found = [];
    for (const skill of JD_SKILL_FALLBACK_LIST) {
        const escaped = skill.toLowerCase().replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
        const re = new RegExp(`(^|[^a-z0-9])${escaped}([^a-z0-9]|$)`, "i");
        if (re.test(lower)) found.push(skill);
    }
    return found;
}

export function extractLinkedInJobId(text = "") {
    const str = String(text || "");
    const viewSlugMatch = str.match(/linkedin\.com\/jobs\/view\/(?:[^/?#\s]*?-)?(\d{7,12})(?:[/?#\s]|$)/i);
    if (viewSlugMatch) return viewSlugMatch[1];
    const currentIdMatch = str.match(/[?&]currentJobId=(\d{7,12})\b/i);
    if (currentIdMatch) return currentIdMatch[1];
    const explicitIdMatch = str.match(/\bjob[_\s-]?id[:\s=#]+(\d{7,12})\b/i);
    if (explicitIdMatch) return explicitIdMatch[1];
    return "";
}

export async function jdAnalyzerTool(state) {
    const combinedInput = `${state.job_description || ""}\n${state.user_query || ""}`.trim();
    const linkedInJobId = extractLinkedInJobId(combinedInput);
    let jdText = String(state.job_description || state.user_query || "").trim();
    if (!jdText && !linkedInJobId) {
        return updateGraphState(state, { parsed_jd: null }, "jd_analyzer_agent");
    }

    // If the user supplied a LinkedIn Job URL or job_id, fetch the live job posting via LinkedIn MCP!
    let liveLinkedInJob = null;
    if (linkedInJobId) {
        try {
            const { client } = await getLinkedInMCPClient();
            const res = await client.callTool({
                name: "get_job_details",
                arguments: { job_id: linkedInJobId },
            });
            const raw = res.content?.[0]?.text || "{}";
            const parsedRes = JSON.parse(raw);
            if (!res.isError && !parsedRes.error && (parsedRes.title || parsedRes.description)) {
                liveLinkedInJob = parsedRes;
                jdText = `Job Title: ${liveLinkedInJob.title || ""}\nCompany: ${liveLinkedInJob.company || ""}\nLocation: ${liveLinkedInJob.location || ""}\nSeniority: ${liveLinkedInJob.experience_level || ""}\n\nJob Description:\n${liveLinkedInJob.description || ""}`;
            } else {
                const msg =
                    parsedRes.error ||
                    `Could not fetch live job description for LinkedIn job ID ${linkedInJobId} (the posting may have expired or is behind LinkedIn login). Please paste the job description text directly.`;
                return updateGraphState(
                    state,
                    { parsed_jd: null, last_error: msg },
                    "jd_analyzer_agent"
                );
            }
        } catch (err) {
            return updateGraphState(
                state,
                {
                    parsed_jd: null,
                    last_error: `Failed to load LinkedIn job ${linkedInJobId}: ${err.message}. Please paste the job description text directly.`,
                },
                "jd_analyzer_agent"
            );
        }
    }

    let parsedJd = null;

    if (process.env.GEMINI_API_KEY) {
        const systemInstruction = `You are jd_analyzer_agent. Extract structured job requirements from the provided Job Description.
Return STRICTLY valid JSON (no markdown fences) matching this schema:
{
  "title": "Job Title",
  "company": "Company Name or 'Target Company'",
  "location": "Location or 'Not specified'",
  "seniority_level": "intern | junior | mid | senior | lead | unknown",
  "required_skills": ["list of concrete technical skills, languages, frameworks, databases, cloud/devops tools required"],
  "nice_to_have_skills": ["optional/preferred skills"],
  "summary": "1-2 sentence summary of the role"
}`;

        for (let attempt = 1; attempt <= 2; attempt++) {
            try {
                const response = await getGeminiClient().models.generateContent({
                    model: GEMINI_MODEL,
                    contents: [{ role: "user", parts: [{ text: jdText.slice(0, 12000) }] }],
                    config: {
                        systemInstruction,
                        temperature: 0.1,
                        responseMimeType: "application/json",
                    },
                });
                const cleaned = (response.text || "")
                    .replace(/^```json\s*/i, "")
                    .replace(/```\s*$/i, "")
                    .trim();
                const parsed = JSON.parse(cleaned);
                if (parsed && Array.isArray(parsed.required_skills)) {
                    const combinedSkills = Array.from(
                        new Set([...(parsed.required_skills || []), ...(liveLinkedInJob?.required_skills || [])])
                    );
                    parsedJd = {
                        job_id: "pasted_jd",
                        linkedin_job_id: liveLinkedInJob?.job_id || linkedInJobId || null,
                        url: liveLinkedInJob?.url || null,
                        title: liveLinkedInJob?.title || parsed.title || "Target Role (Pasted JD)",
                        company: liveLinkedInJob?.company || parsed.company || "Target Company",
                        company_slug: liveLinkedInJob?.company_slug || null,
                        location: liveLinkedInJob?.location || parsed.location || "Not specified",
                        seniority_level: parsed.seniority_level || liveLinkedInJob?.experience_level || "unknown",
                        required_skills: combinedSkills,
                        nice_to_have_skills: Array.isArray(parsed.nice_to_have_skills)
                            ? parsed.nice_to_have_skills
                            : [],
                        summary: parsed.summary || "",
                        source: liveLinkedInJob ? "linkedin_live_job_url" : "pasted_job_description",
                    };
                    break;
                }
            } catch (err) {
                const isRetryable =
                    err.message?.includes("429") ||
                    err.message?.includes("RESOURCE_EXHAUSTED") ||
                    err.message?.includes("503");
                if (isRetryable && attempt < 2) {
                    await new Promise((r) => setTimeout(r, 2000));
                    continue;
                }
                console.warn(`⚠️ [jd_analyzer_agent LLM fallback]:`, err.message);
                break;
            }
        }
    }

    if (!parsedJd) {
        const fallbackSkills = Array.from(
            new Set([...extractJdSkillsFallback(jdText), ...(liveLinkedInJob?.required_skills || [])])
        );
        parsedJd = {
            job_id: "pasted_jd",
            linkedin_job_id: liveLinkedInJob?.job_id || linkedInJobId || null,
            url: liveLinkedInJob?.url || null,
            title: liveLinkedInJob?.title || "Target Role (Pasted JD)",
            company: liveLinkedInJob?.company || "Target Company",
            company_slug: liveLinkedInJob?.company_slug || null,
            location: liveLinkedInJob?.location || "Not specified",
            seniority_level: liveLinkedInJob?.experience_level || "unknown",
            required_skills: fallbackSkills,
            nice_to_have_skills: [],
            summary: jdText.slice(0, 220),
            source: liveLinkedInJob ? "linkedin_live_job_url_fallback" : "pasted_job_description_fallback",
        };
    }

    // Place parsed JD at the front of matched_jobs so gapFindTool & improvementPlanTool work seamlessly
    const updatedMatchedJobs = [
        parsedJd,
        ...(state.matched_jobs || []).filter((j) => j.job_id !== "pasted_jd"),
    ];

    return updateGraphState(
        state,
        { parsed_jd: parsedJd, matched_jobs: updatedMatchedJobs },
        "jd_analyzer_agent"
    );
}

// ============================================================================
// 4. GAP FIND TOOL & IMPROVEMENT PLAN TOOL
// ============================================================================

export function gapFindTool(state) {
    const userSkills = (state.merged_profile?.all_technical_skills || []).map((s) => s.trim());
    const userSkillSet = new Set(userSkills.map((s) => s.toLowerCase()));
    const jobs = state.matched_jobs || [];

    const missingFreq = new Map();
    const matchedSet = new Set();
    const per_job_gaps = [];

    for (const job of jobs.slice(0, 6)) {
        const req = job.required_skills || [];
        const matched = [];
        const missing = [];

        for (const sk of req) {
            if (userSkillSet.has(sk.toLowerCase())) {
                matched.push(sk);
                matchedSet.add(sk);
            } else {
                missing.push(sk);
                missingFreq.set(sk, (missingFreq.get(sk) || 0) + 1);
            }
        }

        per_job_gaps.push({
            job_id: job.job_id,
            title: job.title,
            company: job.company,
            matched_skills: matched,
            missing_skills: missing,
            match_pct: req.length > 0 ? Math.round((matched.length / req.length) * 100) : 100,
        });
    }

    const top_missing_skills = [...missingFreq.entries()]
        .sort((a, b) => b[1] - a[1])
        .map(([skill, demand_count]) => ({ skill, demand_count }));

    const totalUniqueRequired = matchedSet.size + top_missing_skills.length;
    const coverage_pct =
        totalUniqueRequired > 0 ? Math.round((matchedSet.size / totalUniqueRequired) * 100) : 100;

    const skill_gaps = {
        matched_skills: [...matchedSet],
        top_missing_skills,
        coverage_pct,
        per_job_gaps,
    };

    return updateGraphState(state, { skill_gaps }, "gap_find_agent");
}

export async function improvementPlanTool(state) {
    const gaps = state.skill_gaps || {};
    const profile = state.merged_profile || {};
    const coveragePct = gaps.coverage_pct ?? 100;
    const gapLevel = coveragePct >= 75 ? "low" : coveragePct >= 40 ? "moderate" : "high";
    const missingList = (gaps.top_missing_skills || []).slice(0, 6);
    const targetRole = profile.target_roles?.[0] || "Software Engineer";

    // Try Gemini LLM for a truly personalized roadmap calibrated to the candidate's gap level
    if (process.env.GEMINI_API_KEY) {
        const systemInstruction = `You are a Senior Engineering Career Coach (improvement_agent).
Generate a personalized, practical upskilling roadmap calibrated to the candidate's exact gap level:
- "low" gap (>=75% coverage): 1-2 weeks — quick skill polish, portfolio framing, and interview prep.
- "moderate" gap (40-74% coverage): 3-4 weeks — targeted skill building + integrating missing tools into existing stack.
- "high" gap (<40% coverage): 4-6 weeks — structured fundamentals, guided projects, and milestone checkpoints.

Return STRICTLY valid JSON (no markdown fences) matching this schema:
{
  "target_role": "string",
  "gap_level": "low" | "moderate" | "high",
  "current_coverage_pct": number,
  "estimated_weeks": number,
  "strategy_summary": "2-sentence tailored coaching summary",
  "weekly_roadmap": [
    {
      "week": number,
      "focus_skill": "string",
      "reason": "string",
      "action_items": ["2-3 concrete, specific tasks"],
      "mini_project": "1 concrete hands-on deliverable connecting this skill to the candidate's existing stack"
    }
  ]
}`;

        const promptPayload = JSON.stringify(
            {
                candidate: {
                    name: profile.full_name || "Candidate",
                    seniority_level: profile.seniority_level || "mid",
                    existing_skills: (profile.all_technical_skills || []).slice(0, 15),
                    target_role: targetRole,
                },
                gap_analysis: {
                    gap_level: gapLevel,
                    coverage_pct: coveragePct,
                    matched_skills: gaps.matched_skills || [],
                    top_missing_skills: missingList,
                    sample_target_jobs: (gaps.per_job_gaps || []).slice(0, 3),
                },
            },
            null,
            2
        );

        for (let attempt = 1; attempt <= 2; attempt++) {
            try {
                const response = await getGeminiClient().models.generateContent({
                    model: GEMINI_MODEL,
                    contents: [{ role: "user", parts: [{ text: promptPayload }] }],
                    config: {
                        systemInstruction,
                        temperature: 0.25,
                        responseMimeType: "application/json",
                    },
                });
                const cleaned = (response.text || "")
                    .replace(/^```json\s*/i, "")
                    .replace(/```\s*$/i, "")
                    .trim();
                const parsed = JSON.parse(cleaned);
                if (parsed && Array.isArray(parsed.weekly_roadmap)) {
                    const improvement_plan = {
                        ...parsed,
                        gap_level: parsed.gap_level || gapLevel,
                        current_coverage_pct: coveragePct,
                        generated_by: `llm:${GEMINI_MODEL}`,
                    };
                    return updateGraphState(state, { improvement_plan }, "improvement_agent");
                }
            } catch (err) {
                const isRetryable =
                    err.message?.includes("429") ||
                    err.message?.includes("RESOURCE_EXHAUSTED") ||
                    err.message?.includes("503");
                if (isRetryable && attempt < 2) {
                    await new Promise((r) => setTimeout(r, 2000));
                    continue;
                }
                console.warn(`⚠️ [improvement_agent LLM fallback]:`, err.message);
                break;
            }
        }
    }

    // Minimal fallback if GEMINI_API_KEY is absent or API call fails
    const weekly_roadmap = missingList.map((item, idx) => ({
        week: idx + 1,
        focus_skill: item.skill,
        reason: `Requested in ${item.demand_count} matched ${targetRole} job(s)`,
        action_items: [
            `Learn core concepts and hands-on patterns for ${item.skill}`,
            `Build a small feature integrating ${item.skill} with your existing stack`,
        ],
        mini_project: `Add ${item.skill} support to one of your existing ${targetRole} projects`,
    }));

    const improvement_plan = {
        target_role: targetRole,
        gap_level: gapLevel,
        current_coverage_pct: coveragePct,
        estimated_weeks: weekly_roadmap.length || 1,
        strategy_summary: `Gap level is ${gapLevel} (${coveragePct}% skill coverage). Focus on the highest-demand missing skills for ${targetRole}.`,
        weekly_roadmap:
            weekly_roadmap.length > 0
                ? weekly_roadmap
                : [
                      {
                          week: 1,
                          focus_skill: "Interview & System Design Prep",
                          reason: "Your skills already cover the matched job requirements",
                          action_items: [
                              "Practice system design and behavioral stories from your top projects",
                              "Quantify impact metrics on your CV and LinkedIn profile",
                          ],
                          mini_project: "Write architecture case studies for your top 2 projects",
                      },
                  ],
        generated_by: "fallback",
    };

    return updateGraphState(state, { improvement_plan }, "improvement_agent");
}

// ============================================================================
// 5. HR CONTACT VERIFICATION -> DRAFT -> HUMAN APPROVAL -> SAFE SEND TOOLS
// ============================================================================

const RECRUITER_ROLE_REGEX =
    /\b(recruiter|talent|hr\b|human\s+resources|hiring\s+manager|engineering\s+manager|vp\s+of\s+engineering|head\s+of|cto|people\s+ops|acquisition)\b/i;

const PLACEHOLDER_USERNAME_REGEX = /(^company-recruiting$|-recruiting$|-engineering$)/i;

/**
 * Verifies a recruiter/HR contact across 3 dimensions:
 *   1. Profile Identity (non-empty valid username, not a synthetic placeholder)
 *   2. Role (recruiter / HR / talent / hiring manager / engineering lead)
 *   3. Company Affiliation (matches target job's company or company_slug)
 */
export function verifyRecruiterContact(contact = {}, targetJob = {}) {
    const username = String(contact.username || "").trim().replace(/^@/, "");
    const title = String(contact.title || contact.headline || "").trim();
    const contactCompany = String(contact.company || "").trim().toLowerCase();
    const contactSlug = String(contact.company_slug || "").trim().toLowerCase();

    const targetCompany = String(targetJob.company || "").trim().toLowerCase();
    const targetSlug = String(targetJob.company_slug || "").trim().toLowerCase();

    const identity_ok =
        Boolean(username) &&
        /^[a-z0-9][a-z0-9._-]{1,80}$/i.test(username) &&
        !PLACEHOLDER_USERNAME_REGEX.test(username);

    const role_ok = Boolean(title) && RECRUITER_ROLE_REGEX.test(title);

    const company_ok = Boolean(
        (targetSlug && contactSlug && (contactSlug.includes(targetSlug) || targetSlug.includes(contactSlug))) ||
        (targetCompany && contactCompany && (contactCompany.includes(targetCompany) || targetCompany.includes(contactCompany))) ||
        (targetCompany && title.toLowerCase().includes(targetCompany))
    );

    const reasons = [];
    if (!identity_ok) reasons.push(username ? `Username '${username}' looks like a placeholder or invalid handle` : "Recipient username is empty");
    if (!role_ok) reasons.push(`Role '${title || "unknown"}' is not verified as HR/Recruiter/Hiring Manager`);
    if (!company_ok) reasons.push(`Company affiliation does not match target company '${targetJob.company || "unknown"}'`);

    return {
        verified: identity_ok && role_ok && company_ok,
        checks: { identity_ok, role_ok, company_ok },
        reasons,
    };
}

export function draftHrMessageTool(
    state,
    { jobIndex = 0, recipientUsername = "", verifiedContact = null, verification = null } = {}
) {
    const profile = state.merged_profile || {};
    const job = (state.matched_jobs || [])[jobIndex] || {};
    const hr = verifiedContact || (job.hr_contacts || [])[0] || {};
    const cleanRecipient = String(recipientUsername || hr.username || "").trim().replace(/^@/, "");

    const computedVerification =
        verification || verifyRecruiterContact({ ...hr, username: cleanRecipient }, job);

    const recipient_valid = Boolean(cleanRecipient) && !PLACEHOLDER_USERNAME_REGEX.test(cleanRecipient);
    const recipient_verified = Boolean(computedVerification.verified);
    const can_send = recipient_valid && recipient_verified;

    const topSkills = (profile.all_technical_skills || []).slice(0, 4).join(", ") || "software engineering";

    const hr_message_draft = {
        recipient_username: cleanRecipient,
        recipient_name: hr.name || (cleanRecipient ? `@${cleanRecipient}` : ""),
        recipient_title: hr.title || "",
        company: job.company || "Target Company",
        job_id: job.job_id || null,
        job_title: job.title || profile.target_roles?.[0] || "Software Engineer",
        recipient_valid,
        recipient_verified,
        can_send,
        verification: computedVerification,
        block_reason: can_send ? null : computedVerification.reasons.join("; ") || "Unverified or empty recipient",
        message: `Hi ${hr.name || "there"}, I saw the ${job.title || "open engineering"} role at ${job.company || "your company"}. With hands-on experience in ${topSkills}, I'd love to connect and share my profile. Best regards, ${profile.full_name || "Candidate"}.`,
    };

    return updateGraphState(
        state,
        {
            hr_contact_verified: recipient_verified,
            hr_message_draft,
            hr_message_approved: false,
            hr_message_sent: false,
        },
        "draft_hr_message"
    );
}

export function humanApprovalTool(state, { approved = false, editedMessage = null } = {}) {
    const updatedDraft =
        editedMessage && state.hr_message_draft
            ? { ...state.hr_message_draft, message: editedMessage }
            : state.hr_message_draft;

    return updateGraphState(
        state,
        {
            hr_message_draft: updatedDraft,
            hr_message_approved: Boolean(approved),
        },
        "human_approval"
    );
}

export async function sendMessageTool(state) {
    const draft = state.hr_message_draft;
    const recipient = String(draft?.recipient_username || "").trim();

    // Hard safety gates: MUST be approved, non-empty recipient, and verified contact
    if (!state.hr_message_approved || !draft) {
        return updateGraphState(state, { hr_message_sent: false }, "send_message_agent");
    }
    if (!recipient || !draft.recipient_valid || !draft.recipient_verified || !draft.can_send) {
        return updateGraphState(
            state,
            {
                hr_message_sent: false,
                last_error: `Blocked send_message: ${draft.block_reason || "Recipient is empty or not verified."}`,
            },
            "send_message_agent"
        );
    }

    const { client } = await getLinkedInMCPClient();
    await client.callTool({
        name: "send_message",
        arguments: {
            linkedin_username: recipient,
            message: draft.message,
            confirm_send: true,
        },
    });

    return updateGraphState(state, { hr_message_sent: true }, "send_message_agent");
}

// ============================================================================
// 6. RAG / WEB SEARCH TOOL
// ============================================================================

export async function ragWebSearchTool(state, { userId = "default_user", mode = "auto" } = {}) {
    const savedMemory = getLongTermProfile(userId);
    const local_memory_context = savedMemory
        ? {
              profile_summary: savedMemory.profile_summary,
              skills: savedMemory.skills,
              interests: savedMemory.interests,
          }
        : null;

    const searchResult = await runDualModeWebSearchAgent({
        query: state.user_query,
        mode,
        localMemoryContext: local_memory_context,
    });

    const rag_context = {
        query: state.user_query,
        mode_used: searchResult.mode_used,
        provider: searchResult.provider,
        optimized_query: searchResult.optimized_query,
        answer: searchResult.answer,
        local_memory_context,
        web_snippets: (searchResult.sources || []).map((s) => ({
            title: s.title,
            snippet: s.snippet,
            url: s.url,
            published_date: s.published_date || null,
        })),
        duration_ms: searchResult.duration_ms,
    };

    return updateGraphState(state, { rag_context }, "rag_web_search_agent");
}

// ============================================================================
// 7. RESPONSE SYNTHESIZER TOOL
// ============================================================================

export function responseTool(state) {
    if (state.intent === "direct" && state.final_response) {
        return updateGraphState(state, { final_response: state.final_response }, "response_agent");
    }

    // If a worker stopped early due to missing info or an expired/unreachable job link, surface that message directly
    if (state.last_status === "empty" && (state.last_error || state.final_response)) {
        const msg = state.last_error || state.final_response;
        return updateGraphState(state, { final_response: msg }, "response_agent");
    }

    const sections = [];

    if (state.merged_profile) {
        const p = state.merged_profile;
        sections.push(
            `### Profile Summary\n- **Name:** ${p.full_name} (${p.seniority_level}, ${p.location})\n- **Target Roles:** ${(p.target_roles || []).join(", ")}\n- **Core Skills:** ${(p.all_technical_skills || []).join(", ")}`
        );
    }

    if (state.matched_jobs && state.matched_jobs.length > 0) {
        const jobLines = state.matched_jobs
            .slice(0, 5)
            .map((j, i) => `${i + 1}. **${j.title}** at **${j.company}** (${j.location}) — ${j.url || ""}`)
            .join("\n");
        sections.push(`### Matched LinkedIn Jobs (${state.matched_jobs.length})\n${jobLines}`);
    }

    if (state.skill_gaps) {
        const missing = (state.skill_gaps.top_missing_skills || [])
            .map((m) => `${m.skill} (${m.demand_count} jobs)`)
            .join(", ");
        sections.push(
            `### Skill Gap Analysis\n- **Overall Skill Coverage:** ${state.skill_gaps.coverage_pct}%\n- **Top Missing Skills:** ${missing || "None — strong match!"}`
        );
    }

    if (state.improvement_plan) {
        const steps = (state.improvement_plan.weekly_roadmap || [])
            .map((w) => `- **Week ${w.week} (${w.focus_skill}):** ${w.action_items[0]}`)
            .join("\n");
        sections.push(`### Improvement Plan (${state.improvement_plan.estimated_weeks} Weeks)\n${steps}`);
    }

    if (state.hr_message_draft) {
        const status = state.hr_message_sent
            ? "Sent"
            : state.hr_message_approved
            ? "Approved (ready to send)"
            : "Drafted (awaiting human approval)";
        sections.push(
            `### HR Outreach (${status})\n- **To:** ${state.hr_message_draft.recipient_name} (\`${state.hr_message_draft.recipient_username}\`)\n- **Message:** "${state.hr_message_draft.message}"`
        );
    }

    if (state.rag_context) {
        const modeLabel = state.rag_context.mode_used ? ` (${state.rag_context.mode_used.toUpperCase()} Web Search)` : "";
        const seenUrls = new Set();
        const snippets = (state.rag_context.web_snippets || [])
            .filter((s) => {
                if (!s.url || seenUrls.has(s.url)) return false;
                seenUrls.add(s.url);
                return true;
            })
            .slice(0, 4)
            .map((s) => `- [${s.title || s.url}](${s.url})`)
            .join("\n");
        sections.push(
            `### Research Answer${modeLabel}\n${state.rag_context.answer || "Answered using saved profile & local context."}${snippets ? `\n\n### Source\n${snippets}` : ""}`
        );
    }

    const final_response =
        sections.length > 0 ? sections.join("\n\n") : "No results were generated for this request.";

    return updateGraphState(state, { final_response }, "response_agent");
}

/**
 * Query-Aware LLM Response Synthesizer (used by LangGraph `respondNode`).
 * Directly answers `state.user_query` grounded strictly in the active turn's results
 * instead of dumping the exact same static Profile Summary + 1..5 job template every turn.
 */
export async function synthesizeResponseTool(state) {
    if (state.intent === "direct" && state.final_response) {
        return updateGraphState(state, { final_response: state.final_response }, "response_agent");
    }

    // If a worker stopped early due to missing info or an expired/unreachable job link, surface that message directly
    if (state.last_status === "empty" && (state.last_error || state.final_response)) {
        const msg = state.last_error || state.final_response;
        return updateGraphState(state, { final_response: msg }, "response_agent");
    }

    // Web Research / RAG answers: clean explanation first, references strictly in bottom "Source" section
    if (state.intent === "research" && state.rag_context?.answer) {
        const seenUrls = new Set();
        const snippets = (state.rag_context.web_snippets || [])
            .filter((s) => {
                if (!s.url || seenUrls.has(s.url)) return false;
                seenUrls.add(s.url);
                return true;
            })
            .slice(0, 4)
            .map((s) => `- [${s.title || s.url}](${s.url})`)
            .join("\n");
        const final_response = `${state.rag_context.answer}${snippets ? `\n\n### Source\n${snippets}` : ""}`;
        return updateGraphState(state, { final_response }, "response_agent");
    }

    if (!process.env.GEMINI_API_KEY) {
        return responseTool(state);
    }

    // Build a compact, token-efficient context snapshot tailored to what ran in this turn
    const realJobs = (state.matched_jobs || []).filter((j) => j.job_id !== "pasted_jd");
    const contextPayload = {
        user_question: state.user_query,
        active_task: state.sub_task || state.intent || "career",
        candidate_profile: state.merged_profile
            ? {
                  full_name: state.merged_profile.full_name,
                  seniority_level: state.merged_profile.seniority_level,
                  location: state.merged_profile.location,
                  target_roles: state.merged_profile.target_roles,
                  skills: state.merged_profile.all_technical_skills,
              }
            : null,
        parsed_job_description: state.parsed_jd
            ? {
                  title: state.parsed_jd.title,
                  company: state.parsed_jd.company,
                  required_skills: state.parsed_jd.required_skills,
              }
            : null,
        matched_linkedin_jobs: realJobs.map((j, idx) => ({
            rank: idx + 1,
            title: j.title,
            company: j.company,
            location: j.location,
            cv_match_pct: j.cv_match_pct,
            matched_cv_skills: j.matched_cv_skills,
            required_skills: j.required_skills,
            url: j.url,
        })),
        skill_gaps: state.skill_gaps
            ? {
                  coverage_pct: state.skill_gaps.coverage_pct,
                  matched_skills: state.skill_gaps.matched_skills,
                  top_missing_skills: state.skill_gaps.top_missing_skills,
              }
            : null,
        improvement_plan: state.improvement_plan
            ? {
                  estimated_weeks: state.improvement_plan.estimated_weeks,
                  strategy_summary: state.improvement_plan.strategy_summary,
                  weekly_focus: (state.improvement_plan.weekly_roadmap || []).map(
                      (w) => `Week ${w.week}: ${w.focus_skill}`
                  ),
              }
            : null,
        hr_outreach: state.hr_message_draft
            ? {
                  recipient_name: state.hr_message_draft.recipient_name,
                  recipient_username: state.hr_message_draft.recipient_username,
                  company: state.hr_message_draft.company,
                  verified: state.hr_message_draft.recipient_verified,
                  sent: state.hr_message_sent,
                  block_reason: state.hr_message_draft.block_reason,
                  draft_message: state.hr_message_draft.message,
              }
            : null,
    };

    const systemInstruction = `You are JobPrepared AI, an expert career copilot.
Write a direct, helpful, natural Markdown reply that answers the user's EXACT question ("user_question") using ONLY the verified facts in the JSON snapshot.

STRICT RULES:
1. NEVER output the same boilerplate template every turn. Answer what the user actually asked!
2. Do NOT repeat a full "Profile Summary" block unless the user specifically asked to analyze/summarize their CV, skills, or profile (active_task === "cv_only").
3. When matched_linkedin_jobs are present (note: interactive job cards with links are already rendered below your text in the UI):
   - Directly address the user's filter/count/question (e.g., if they asked for "top 3 jobs", highlight why these 3 specific roles fit their CV skills, or call out honestly if local listings lean toward adjacent stacks).
   - Keep it concise (2-5 short bullet points or a tight summary) without pasting raw long URLs.
4. When skill_gaps or improvement_plan is present (note: visual Skill Coverage meter & Study Plan cards render below your text):
   - Give a sharp, actionable 2-4 sentence coaching takeaway on their strongest matched skills and the #1 highest-impact gap to close first.
5. Never invent jobs, companies, skills, or recruiter names not in the JSON.`;

    try {
        const response = await getGeminiClient().models.generateContent({
            model: GEMINI_MODEL,
            contents: [{ role: "user", parts: [{ text: JSON.stringify(contextPayload) }] }],
            config: {
                systemInstruction,
                temperature: 0.25,
            },
        });
        const text = (response.text || "").trim();
        if (text.length > 15) {
            return updateGraphState(state, { final_response: text }, "response_agent");
        }
    } catch (err) {
        console.warn("⚠️ [synthesizeResponseTool fallback]:", err.message);
    }

    return responseTool(state);
}
