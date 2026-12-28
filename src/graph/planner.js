/**
 * Agentic Planner, Plan Validator & Goal Evaluator (src/graph/planner.js)
 *
 * Implements the full Plan -> Validate -> Execute -> Evaluate -> Replan (Backtrack)
 * lifecycle for `career_graph.js`:
 *
 *   1. `generatePlan(state)`       : Creates (or backtracks & revises) a multi-step execution plan
 *                                    using `modelGateway` (`structured` tier) with deterministic fallback.
 *   2. `validatePlan(plan, state)` : Validates schema, allowed workers/sub-tasks, preconditions
 *                                    (profile before gap_find, gap_find before study_plan, etc.),
 *                                    HITL safety policy, and step budget BEFORE execution.
 *   3. `evaluateStepOutcome(state)`: Evaluates each completed step against the user's goal ->
 *                                    advances to next step, finishes, asks user, or triggers
 *                                    backtracking (`replan`) with failure diagnostics.
 */

import { modelGateway } from "../gateway/model_gateway.js";
import { extractLinkedInJobId } from "./state_tools.js";
import { getLongTermProfile } from "../memory/memory_layer.js";

export const MAX_PLAN_STEPS = 5;
export const MAX_PLAN_RETRIES = 2;
export const MAX_REPLANS = 2;

export const ALLOWED_WORKERS = new Set(["profile", "jobs", "research", "outreach", "respond"]);

export const ALLOWED_SUB_TASKS = {
    profile: new Set(["cv_only", "profile_then_jobs", "jd_gap_after_profile"]),
    jobs: new Set(["job_search", "jd_gap", "gap_find", "study_plan"]),
    research: new Set(["web_search", "direct_qa"]),
    outreach: new Set(["outreach"]),
    respond: new Set(["cv_only", "respond"]),
};

const CV_ONLY_REGEX =
    /\b((?:only|just)\s+(?:analyze|extract|parse|summarize|review)\s+(?:my\s+)?(?:cv|resume|profile)|(?:find|list|show|what\s+are|extract|summarize|analyze|review)\s+(?:all\s+)?my\s+(?:technical\s+|core\s+)?(?:skills?|cv|resume|strengths?|target\s+roles?|profile))\b/i;

const EXPLICIT_JOB_SEARCH_REGEX =
    /\b(jobs?|roles?|openings?|positions?|vacanc|hiring|feed|matches|recruiter|hr\b|apply)\b/i;

const GAP_REGEX = /\b(skill\s+gap|find\s+gap|check\s+gap|show\s+gap|gap\s+between|gaps?)\b/i;
const STUDY_PLAN_REGEX = /\b(study\s+plan|improvement\s+plan|learning\s+plan|roadmap)\b/i;
const OUTREACH_REGEX = /\b(message\s+hr|hr\s+outreach|draft\s+hr|contact\s+recruiter|email\s+hr|outreach)\b/i;
const RESEARCH_REGEX =
    /\b(research|web\s+search|rag|market\s+trend|salary\s+trend|industry\s+trend|compare|what\s+is|explain|how\s+does|guide\s+to)\b/i;
const CAREER_LINKEDIN_REGEX =
    /\b(linkedin|find\s+jobs?|search\s+jobs?|matching\s+(jobs?|feed)|my\s+(feed|jobs?|matches)|job\s+(opening|listing|posting|match|search|feed)|recruiter|recruiters|hr\b|hiring\s+post|company\s+(profile|employees)|connect\s+with|send\s+message|apply\s+url|job_id|job\s+details|skill\s+gap|improvement\s+plan|top\s+\d+\s+jobs?)\b/i;

const GOAL_TECH_KEYWORDS = [
    "Python", "TypeScript", "JavaScript", "Node.js", "FastAPI", "React", "Next.js",
    "Django", "PostgreSQL", "Docker", "Kubernetes", "AWS", "AI", "LLM", "LangGraph",
    "LangChain", "MCP", "Backend", "Frontend", "Full Stack", "DevOps", "ML", "Data",
];

/**
 * 0. GOAL IDENTIFIER (Deterministic): Turns a raw user question + inputs into a verifiable GoalSpec
 */
export function extractGoalSpecHeuristic(state = {}) {
    const query = String(state.user_query || "").trim();
    const hasNewCV = Boolean(state.cv_input?.cvText || state.cv_input?.filePath || state.cv_input?.fileBase64);
    const hasNewLinkedIn = Boolean(state.linkedin_username);
    const hasPastedJD = Boolean(String(state.job_description || "").trim());
    const linkedInJobId = extractLinkedInJobId(`${state.job_description || ""} ${query}`);
    const hasTargetJD = hasPastedJD || Boolean(linkedInJobId);

    // 1. Job count ("top 3 jobs", "give 5 roles")
    const countMatch = query.match(
        /\b(?:top|best|first|give|show|list|find|only)\s+(\d{1,2})\s+(?:[a-z0-9+#.-]+\s+){0,5}(?:jobs?|roles?|positions?|openings?)\b/i
    );
    const job_count = countMatch ? Math.min(15, Math.max(1, parseInt(countMatch[1], 10))) : null;

    // 2. Work type ("remote" | "hybrid" | "onsite")
    let work_type = null;
    if (/\bremote\b/i.test(query)) work_type = "remote";
    else if (/\bhybrid\b/i.test(query)) work_type = "hybrid";
    else if (/\b(?:on[\s-]?site|in[\s-]?office)\b/i.test(query)) work_type = "onsite";

    // 3. Location (cities, countries, or Remote)
    let location = null;
    const locMatch = query.match(
        /\b(Dhaka|Chittagong|Sylhet|Bangladesh|USA|United States|UK|London|Canada|Germany|Berlin|Europe|Singapore|Dubai|UAE|India|Bengaluru|Australia|Remote)\b/i
    );
    if (locMatch) location = locMatch[1];
    else if (work_type === "remote") location = "Remote";

    // 4. Experience / seniority level
    let experience_level = null;
    if (/\b(?:intern|internship)\b/i.test(query)) experience_level = "intern";
    else if (/\b(?:fresher|entry[\s-]?level|graduate|0[\s-]1\s*years?)\b/i.test(query)) experience_level = "entry";
    else if (/\bjunior\b/i.test(query)) experience_level = "junior";
    else if (/\bmid(?:[\s-]?level)?\b/i.test(query)) experience_level = "mid";
    else if (/\b(?:senior|sr\.?)\b/i.test(query)) experience_level = "senior";
    else if (/\b(?:lead|staff|principal)\b/i.test(query)) experience_level = "lead";

    // 5. Employment type
    let employment_type = null;
    if (/\bfull[\s-]?time\b/i.test(query)) employment_type = "full-time";
    else if (/\bpart[\s-]?time\b/i.test(query)) employment_type = "part-time";
    else if (/\b(?:contract|contractor)\b/i.test(query)) employment_type = "contract";
    else if (/\binternship\b/i.test(query)) employment_type = "internship";
    else if (/\bfreelance\b/i.test(query)) employment_type = "freelance";

    // 6. Excluded keywords ("no PHP", "without .NET", "exclude Java", "not frontend")
    const excluded_keywords = [];
    const exclRegex = /\b(?:no|not|without|exclude|excluding|avoid)\s+([A-Za-z0-9.+#-]{2,20})\b/gi;
    let em;
    while ((em = exclRegex.exec(query)) !== null) {
        const token = em[1].trim();
        if (!/^(a|an|the|my|me|any|more|need|cv|resume|job|jobs|plan|time|experience)$/i.test(token)) {
            excluded_keywords.push(token);
        }
    }
    const excludedLower = new Set(excluded_keywords.map((s) => s.toLowerCase()));

    // 7. Required tech/role keywords (excluding anything negated)
    const required_keywords = GOAL_TECH_KEYWORDS.filter((kw) => {
        if (excludedLower.has(kw.toLowerCase())) return false;
        const escaped = kw.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
        return new RegExp(`(^|[^a-z0-9])${escaped}([^a-z0-9]|$)`, "i").test(query);
    });

    // 8. Target companies ("at Pathao", "at Brain Station 23", "at Google")
    const target_companies = [];
    const compRegex = /\b(?:at|for|in)\s+([A-Z][A-Za-z0-9&.-]*(?:\s+[A-Z0-9][A-Za-z0-9&.-]*){0,2})/g;
    let cm;
    while ((cm = compRegex.exec(query)) !== null) {
        const cand = cm[1].trim();
        if (
            !/^(Dhaka|Bangladesh|USA|UK|Europe|Canada|Germany|Singapore|Dubai|India|Remote|Bangla|Bengali|English|LinkedIn)$/i.test(
                cand
            )
        ) {
            target_companies.push(cand);
        }
    }

    // 9. Minimum salary ("above $80k", "100k+", "min 80,000 BDT", "salary >= 120k")
    const salMatch = query.match(
        /(?:above|over|min(?:imum)?|at\s+least|>=?)\s*(\$?\d[\d,]*(?:\.\d+)?\s*(?:k|K|BDT|USD|EUR|GBP|lakh)?)|(\$?\d{2,3}k\+)/i
    );
    const salary_min = salMatch ? (salMatch[1] || salMatch[2] || "").trim() : null;

    // 10. Posting recency ("today", "last 24 hours", "this week", "last 7 days", "this month")
    let posted_within = null;
    if (/\b(?:today|last\s+24\s*h(?:ours?)?|past\s+24\s*h(?:ours?)?)\b/i.test(query)) posted_within = "24h";
    else if (/\b(?:this\s+week|last\s+7\s+days?|past\s+week)\b/i.test(query)) posted_within = "week";
    else if (/\b(?:this\s+month|last\s+30\s+days?|past\s+month)\b/i.test(query)) posted_within = "month";

    // 11. Easy Apply filter
    const easy_apply_only = /\b(?:easy\s+apply|quick\s+apply)\b/i.test(query);

    // 12. Custom study plan timeline ("2 week study plan", "1 month roadmap", "14 days")
    let study_duration_weeks = null;
    const weekMatch = query.match(/\b(\d{1,2})\s*[\s-]?weeks?\b/i);
    const monthMatch = query.match(/\b(\d{1,2})\s*[\s-]?months?\b/i);
    const dayMatch = query.match(/\b(\d{1,2})\s*[\s-]?days?\b/i);
    if (weekMatch) study_duration_weeks = Math.min(24, Math.max(1, parseInt(weekMatch[1], 10)));
    else if (monthMatch && STUDY_PLAN_REGEX.test(query)) {
        study_duration_weeks = Math.min(24, Math.max(1, parseInt(monthMatch[1], 10) * 4));
    } else if (dayMatch && STUDY_PLAN_REGEX.test(query)) {
        study_duration_weeks = Math.max(1, Math.ceil(parseInt(dayMatch[1], 10) / 7));
    }

    // 13. Outreach tone ("formal", "friendly", "concise", "referral")
    let outreach_tone = null;
    if (/\breferral\b/i.test(query)) outreach_tone = "referral";
    else if (/\b(?:formal|professional)\b/i.test(query)) outreach_tone = "formal";
    else if (/\b(?:friendly|casual|warm)\b/i.test(query)) outreach_tone = "friendly";
    else if (/\b(?:short|brief|concise)\b/i.test(query)) outreach_tone = "concise";

    // 14. Response language ("in bangla", "in bengali", "বাংলা")
    let language = null;
    if (/\b(?:bangla|bengali)\b|[\u0980-\u09FF]/i.test(query)) language = "bn";
    else if (/\bin\s+english\b/i.test(query)) language = "en";

    const wantsGap = GAP_REGEX.test(query);
    const wantsStudyPlan = STUDY_PLAN_REGEX.test(query) || Boolean(state.wants_improvement_plan);
    const wantsOutreach = OUTREACH_REGEX.test(query);
    const wantsCvOnly =
        /\b(only|just)\s+(analyze|extract|parse|summarize|review)/i.test(query) ||
        (CV_ONLY_REGEX.test(query) && !EXPLICIT_JOB_SEARCH_REGEX.test(query) && !hasTargetJD && !wantsGap && !wantsStudyPlan);
    const asksForJobs =
        CAREER_LINKEDIN_REGEX.test(query) ||
        Boolean(job_count) ||
        /\b(?:find|search|show|give|list)\b.*\b(?:jobs?|roles?|positions?|openings?)\b/i.test(query);
    const wantsCareerJobs =
        !wantsCvOnly &&
        !hasTargetJD &&
        (asksForJobs || hasNewCV || hasNewLinkedIn) &&
        !(wantsOutreach && !/\b(find|search|top\s+\d+)\b/i.test(query));
    const wantsResearch = !wantsCvOnly && !hasTargetJD && !wantsCareerJobs && !wantsGap && !wantsStudyPlan && !wantsOutreach && RESEARCH_REGEX.test(query);

    const needs_profile = Boolean(hasNewCV || hasNewLinkedIn || wantsCvOnly || hasTargetJD || wantsGap || wantsStudyPlan);
    const needs_jd_analysis = Boolean(hasTargetJD);
    const needs_jobs = Boolean(wantsCareerJobs);
    const needs_skill_gaps = Boolean(wantsGap || hasTargetJD || wantsStudyPlan);
    const needs_study_plan = Boolean(wantsStudyPlan);
    const needs_hr_draft = Boolean(wantsOutreach);
    const needs_research = Boolean(wantsResearch);
    const needs_direct_answer = !(
        needs_profile ||
        needs_jd_analysis ||
        needs_jobs ||
        needs_skill_gaps ||
        needs_study_plan ||
        needs_hr_draft ||
        needs_research
    );

    return {
        objective: query || "Assist candidate with career goal",
        constraints: {
            job_count,
            location,
            work_type,
            experience_level,
            employment_type,
            required_keywords,
            excluded_keywords,
            target_companies,
            salary_min,
            posted_within,
            easy_apply_only,
            study_duration_weeks,
            outreach_tone,
            language,
            target_linkedin_job_id: linkedInJobId || null,
        },
        success_criteria: {
            needs_profile,
            needs_jd_analysis,
            needs_jobs,
            needs_skill_gaps,
            needs_study_plan,
            needs_hr_draft,
            needs_research,
            needs_direct_answer,
        },
        source: "heuristic",
    };
}

/**
 * 0B. GOAL IDENTIFIER (LLM-assisted on `fast` tier + deterministic safety merge)
 */
export async function extractGoalSpec(state = {}, { useLLM = true } = {}) {
    const base = extractGoalSpecHeuristic(state);
    const query = String(state.user_query || "").trim();

    // Only spend a fast LLM call for non-trivial multi-word queries when a provider is configured
    if (!useLLM || !query || query.split(/\s+/).length < 4 || !modelGateway.hasAnyProviderConfigured()) {
        return base;
    }

    const systemInstruction = `You are a Goal Identifier for an AI career assistant.
Extract the user's exact goal, ALL real-world constraints, and verifiable success criteria from their message.
Use null / [] / false for any constraint not mentioned by the user. Do NOT invent constraints.
Return STRICTLY valid JSON:
{
  "objective": "1 concise sentence describing what the user wants achieved",
  "constraints": {
    "job_count": number or null,
    "location": "city/country/Remote or null",
    "work_type": "remote | hybrid | onsite | null",
    "experience_level": "intern | entry | junior | mid | senior | lead | null",
    "employment_type": "full-time | part-time | contract | internship | freelance | null",
    "required_keywords": ["tech/role keywords explicitly requested"],
    "excluded_keywords": ["tech/roles the user explicitly wants to avoid"],
    "target_companies": ["specific company names mentioned"],
    "salary_min": "minimum salary expectation string or null",
    "posted_within": "24h | week | month | null",
    "easy_apply_only": boolean,
    "study_duration_weeks": number or null,
    "outreach_tone": "formal | friendly | concise | referral | null",
    "language": "en | bn | null"
  },
  "success_criteria": {
    "needs_profile": boolean,
    "needs_jd_analysis": boolean,
    "needs_jobs": boolean,
    "needs_skill_gaps": boolean,
    "needs_study_plan": boolean,
    "needs_hr_draft": boolean,
    "needs_research": boolean,
    "needs_direct_answer": boolean
  }
}`;

    try {
        const res = await modelGateway.generateJSON({
            tier: "fast",
            systemInstruction,
            prompt: JSON.stringify({
                user_query: query,
                has_cv_attached: Boolean(state.cv_input?.cvText || state.cv_input?.filePath || state.cv_input?.fileBase64),
                has_jd_or_linkedin_url: base.success_criteria.needs_jd_analysis,
            }),
            temperature: 0.1,
            cacheable: true,
            validate: (d) => d && typeof d.objective === "string" && d.success_criteria && typeof d.success_criteria === "object",
        });

        const llm = res.data;
        const lc = llm.constraints || {};
        // Merge safely so hard input signals (attached CV, pasted JD, explicit flags) are never dropped
        return {
            objective: llm.objective || base.objective,
            constraints: {
                job_count: typeof lc.job_count === "number" ? lc.job_count : base.constraints.job_count,
                location: lc.location || base.constraints.location,
                work_type: lc.work_type || base.constraints.work_type,
                experience_level: lc.experience_level || base.constraints.experience_level,
                employment_type: lc.employment_type || base.constraints.employment_type,
                required_keywords: Array.from(
                    new Set([...(base.constraints.required_keywords || []), ...(lc.required_keywords || [])])
                ),
                excluded_keywords: Array.from(
                    new Set([...(base.constraints.excluded_keywords || []), ...(lc.excluded_keywords || [])])
                ),
                target_companies: Array.from(
                    new Set([...(base.constraints.target_companies || []), ...(lc.target_companies || [])])
                ),
                salary_min: lc.salary_min || base.constraints.salary_min,
                posted_within: lc.posted_within || base.constraints.posted_within,
                easy_apply_only: Boolean(base.constraints.easy_apply_only || lc.easy_apply_only),
                study_duration_weeks:
                    typeof lc.study_duration_weeks === "number"
                        ? lc.study_duration_weeks
                        : base.constraints.study_duration_weeks,
                outreach_tone: lc.outreach_tone || base.constraints.outreach_tone,
                language: lc.language || base.constraints.language,
                target_linkedin_job_id: base.constraints.target_linkedin_job_id,
            },
            success_criteria: {
                needs_profile: Boolean(base.success_criteria.needs_profile || llm.success_criteria.needs_profile),
                needs_jd_analysis: Boolean(base.success_criteria.needs_jd_analysis || llm.success_criteria.needs_jd_analysis),
                needs_jobs: Boolean(base.success_criteria.needs_jobs || llm.success_criteria.needs_jobs),
                needs_skill_gaps: Boolean(base.success_criteria.needs_skill_gaps || llm.success_criteria.needs_skill_gaps),
                needs_study_plan: Boolean(base.success_criteria.needs_study_plan || llm.success_criteria.needs_study_plan),
                needs_hr_draft: Boolean(base.success_criteria.needs_hr_draft || llm.success_criteria.needs_hr_draft),
                needs_research: Boolean(base.success_criteria.needs_research || llm.success_criteria.needs_research),
                needs_direct_answer: Boolean(llm.success_criteria.needs_direct_answer && base.success_criteria.needs_direct_answer),
            },
            source: `gateway:${res.provider}:${res.model}`,
        };
    } catch (_) {
        return base;
    }
}

/**
 * 0C. GOAL SATISFACTION CHECKER: Verifies every criterion in `goal_spec` against current `CareerGraphState`
 */
export function checkGoalSatisfaction(goalSpec, state = {}) {
    const met_criteria = [];
    const missing_criteria = [];
    const constraint_gaps = [];
    const quality_gaps = [];

    const realJobs = (state.matched_jobs || []).filter((j) => j.job_id !== "pasted_jd");

    // Quality alignment check for job_search results (avg CV match < 48% triggers replan once)
    if (
        state.active_worker === "jobs" &&
        state.sub_task === "job_search" &&
        realJobs.length > 0
    ) {
        const avgPct =
            realJobs.reduce((acc, j) => acc + (j.cv_match_pct ?? 70), 0) / realJobs.length;
        if (avgPct < 48) {
            quality_gaps.push(
                `Goal alignment low (avg job match ${Math.round(avgPct)}% < 48%). Broaden search strategy.`
            );
        }
    }

    if (!goalSpec || !goalSpec.success_criteria) {
        return { satisfied: false, met_criteria, missing_criteria, constraint_gaps, quality_gaps };
    }

    const c = goalSpec.success_criteria;
    const constraints = goalSpec.constraints || {};

    const checkFlag = (name, needed, isMet) => {
        if (!needed) return;
        if (isMet) met_criteria.push(name);
        else missing_criteria.push(name);
    };

    checkFlag(
        "needs_profile",
        c.needs_profile,
        Boolean(state.merged_profile?.all_technical_skills?.length || state.merged_profile?.full_name)
    );
    checkFlag("needs_jd_analysis", c.needs_jd_analysis, Boolean(state.parsed_jd));
    checkFlag("needs_jobs", c.needs_jobs, realJobs.length > 0);
    checkFlag("needs_skill_gaps", c.needs_skill_gaps, Boolean(state.skill_gaps));
    checkFlag(
        "needs_study_plan",
        c.needs_study_plan,
        Boolean(state.improvement_plan?.weekly_roadmap?.length > 0)
    );
    checkFlag("needs_hr_draft", c.needs_hr_draft, Boolean(state.hr_message_draft));
    checkFlag("needs_research", c.needs_research, Boolean(state.rag_context?.answer?.length > 20));
    checkFlag("needs_direct_answer", c.needs_direct_answer, Boolean(state.final_response?.length > 5));

    // Verify explicit real-world user constraints on jobs
    if (c.needs_jobs && realJobs.length > 0) {
        if (constraints.location) {
            const locLower = String(constraints.location).toLowerCase();
            const hasLocMatch = realJobs.some((j) =>
                `${j.location || ""} ${j.title || ""}`.toLowerCase().includes(locLower)
            );
            if (!hasLocMatch) {
                constraint_gaps.push(
                    `Expected '${constraints.location}' jobs, but none of the ${realJobs.length} results matched that location`
                );
            }
        }
        if (constraints.easy_apply_only && !realJobs.some((j) => j.easy_apply === true)) {
            constraint_gaps.push("Requested Easy Apply jobs, but none of the returned jobs are Easy Apply");
        }
        if (Array.isArray(constraints.target_companies) && constraints.target_companies.length > 0) {
            const hasComp = realJobs.some((j) =>
                constraints.target_companies.some((tc) =>
                    String(j.company || "").toLowerCase().includes(tc.toLowerCase())
                )
            );
            if (!hasComp) {
                constraint_gaps.push(
                    `Expected jobs at ${constraints.target_companies.join(", ")}, but none matched`
                );
            }
        }
        if (Array.isArray(constraints.excluded_keywords) && constraints.excluded_keywords.length > 0) {
            const allViolated = realJobs.every((j) =>
                constraints.excluded_keywords.some((ex) =>
                    String(j.title || "").toLowerCase().includes(ex.toLowerCase())
                )
            );
            if (allViolated) {
                constraint_gaps.push(
                    `All returned jobs contained excluded keyword(s): ${constraints.excluded_keywords.join(", ")}`
                );
            }
        }
    }

    return {
        satisfied:
            missing_criteria.length === 0 &&
            constraint_gaps.length === 0 &&
            quality_gaps.length === 0 &&
            met_criteria.length > 0,
        met_criteria,
        missing_criteria,
        constraint_gaps,
        quality_gaps,
    };
}

/**
 * Deterministic Plan Builder (used when offline/no LLM key, or as fallback if LLM planner fails)
 */
export function buildDeterministicPlan(state) {
    const query = String(state.user_query || "").trim();
    const hasNewCV = Boolean(state.cv_input?.cvText || state.cv_input?.filePath || state.cv_input?.fileBase64);
    const hasNewLinkedIn = Boolean(state.linkedin_username);
    const hasPastedJD = Boolean(String(state.job_description || "").trim());
    const linkedInJobId = extractLinkedInJobId(`${state.job_description || ""} ${query}`);
    const hasTargetJD = hasPastedJD || Boolean(linkedInJobId);
    const savedLongTerm = getLongTermProfile(state.user_id);
    const hasExistingProfile = Boolean(
        state.merged_profile ||
            (savedLongTerm && (savedLongTerm.skills?.length || savedLongTerm.target_roles?.length))
    );
    const hasExistingJobs = Array.isArray(state.matched_jobs) && state.matched_jobs.length > 0;
    const hasExistingGaps = Boolean(state.skill_gaps);

    // If replanning after an error/empty LinkedIn job fetch -> switch strategy cleanly
    if (state.replan_reason) {
        const reasonLower = String(state.replan_reason).toLowerCase();
        if (reasonLower.includes("linkedin job") || reasonLower.includes("expired") || reasonLower.includes("unreachable")) {
            return {
                goal: query || "Recover from unreachable LinkedIn job URL",
                steps: [
                    {
                        id: "replan_1",
                        worker: "research",
                        sub_task: "web_search",
                        reason: "Fallback to live web search because LinkedIn job URL could not be loaded",
                    },
                ],
                planner_mode: "deterministic_replan",
            };
        }
        if (reasonLower.includes("search_jobs") || reasonLower.includes("jobs worker") || reasonLower.includes("alignment")) {
            return {
                goal: query || "Retry job search with broader strategy",
                steps: [
                    {
                        id: "replan_1",
                        worker: "jobs",
                        sub_task: "job_search",
                        reason: "Backtrack and broaden job search criteria based on prior evaluation feedback",
                    },
                ],
                planner_mode: "deterministic_replan",
            };
        }
    }

    const steps = [];
    let stepNum = 1;
    const pushStep = (worker, sub_task, reason) => {
        steps.push({ id: `s${stepNum++}`, worker, sub_task, reason });
    };

    const wantsGap = GAP_REGEX.test(query);
    const wantsStudyPlan = STUDY_PLAN_REGEX.test(query) || Boolean(state.wants_improvement_plan);
    const wantsOutreach = OUTREACH_REGEX.test(query);
    const wantsCvOnly =
        /\b(only|just)\s+(analyze|extract|parse|summarize|review)/i.test(query) ||
        (CV_ONLY_REGEX.test(query) && !EXPLICIT_JOB_SEARCH_REGEX.test(query) && !hasTargetJD && !wantsGap && !wantsStudyPlan);

    // 1. Profile analysis step if new CV / LinkedIn provided and not yet merged
    let willHaveProfile = hasExistingProfile;
    if ((hasNewCV || hasNewLinkedIn) && !state.merged_profile) {
        pushStep(
            "profile",
            wantsCvOnly ? "cv_only" : hasTargetJD ? "jd_gap_after_profile" : "profile_then_jobs",
            "Extract and merge candidate CV and LinkedIn profile"
        );
        willHaveProfile = true;
        if (wantsCvOnly) {
            return { goal: query || "Analyze candidate profile", steps, planner_mode: "deterministic" };
        }
    }

    // 2. Question strictly about already-saved profile/skills
    if (hasExistingProfile && wantsCvOnly) {
        pushStep("respond", "cv_only", "Answer question directly from saved candidate profile");
        return { goal: query || "Summarize saved profile", steps, planner_mode: "deterministic" };
    }

    // 3. Pasted JD or LinkedIn Job URL -> jd_gap (+ optional study_plan / outreach)
    let willHaveJobs = hasExistingJobs;
    let willHaveGaps = hasExistingGaps;
    if (hasTargetJD && !state.parsed_jd) {
        pushStep("jobs", "jd_gap", "Analyze target JD / LinkedIn Job URL and compute skill gaps");
        willHaveJobs = true;
        willHaveGaps = true;
    } else if (
        (CAREER_LINKEDIN_REGEX.test(query) || hasNewCV || hasNewLinkedIn) &&
        !wantsOutreach &&
        !(wantsStudyPlan && hasExistingGaps) &&
        !(wantsGap && hasExistingJobs && !/\b(find|search|top\s+\d+)\b/i.test(query))
    ) {
        pushStep("jobs", "job_search", "Search live LinkedIn jobs matching candidate profile and query");
        willHaveJobs = true;
    }

    // 4. Skill gap analysis if explicitly requested (and not already covered by jd_gap)
    if (wantsGap && !willHaveGaps) {
        if (!willHaveJobs) {
            pushStep("jobs", "job_search", "Find matching jobs first before computing skill gaps");
            willHaveJobs = true;
        }
        pushStep("jobs", "gap_find", "Compare candidate skills against matched jobs");
        willHaveGaps = true;
    }

    // 5. Improvement / study plan if explicitly requested
    if (wantsStudyPlan) {
        if (!willHaveGaps && willHaveJobs) {
            pushStep("jobs", "gap_find", "Compute skill gaps before building personalized study plan");
            willHaveGaps = true;
        }
        pushStep("jobs", "study_plan", "Generate personalized weekly study plan calibrated to skill gaps");
    }

    // 6. HR Outreach (always ends at outreach -> human_approval gate, NEVER direct send!)
    if (wantsOutreach) {
        if (!willHaveJobs && willHaveProfile) {
            pushStep("jobs", "job_search", "Find target job & company before drafting HR outreach");
            willHaveJobs = true;
        }
        pushStep("outreach", "outreach", "Verify recruiter contact and draft HR outreach for human approval");
    }

    // 7. Research / Web Search or Direct Q&A if no career steps were planned
    if (steps.length === 0) {
        if (RESEARCH_REGEX.test(query)) {
            pushStep("research", "web_search", "Run dual-mode web research to answer user question");
        } else {
            pushStep("research", "direct_qa", "Answer general question directly without external tools");
        }
    }

    return {
        goal: query || "Help candidate with career request",
        steps: steps.slice(0, MAX_PLAN_STEPS),
        planner_mode: "deterministic",
    };
}

/**
 * 1. PLANNER / REPLANNER: Generates or revises a structured multi-step plan
 */
export async function generatePlan(state, { useLLM = true } = {}) {
    const query = String(state.user_query || "").trim();
    const hasNewCV = Boolean(state.cv_input?.cvText || state.cv_input?.filePath || state.cv_input?.fileBase64);
    const hasNewLinkedIn = Boolean(state.linkedin_username);
    const hasPastedJD = Boolean(String(state.job_description || "").trim());
    const linkedInJobId = extractLinkedInJobId(`${state.job_description || ""} ${query}`);
    const savedLongTerm = getLongTermProfile(state.user_id);
    const hasProfile = Boolean(
        state.merged_profile ||
            (savedLongTerm && (savedLongTerm.skills?.length || savedLongTerm.target_roles?.length))
    );

    const isReplan = Boolean(state.replan_reason);
    const hasValidationErrors =
        Array.isArray(state.plan_validation_errors) && state.plan_validation_errors.length > 0;

    // For simple, unambiguous requests on the first pass (no replan/validation errors),
    // deterministic planning is instant (0 LLM latency) unless the query is compound/multi-part.
    const isCompoundRequest =
        [
            hasNewCV || hasNewLinkedIn,
            hasPastedJD || Boolean(linkedInJobId),
            GAP_REGEX.test(query),
            STUDY_PLAN_REGEX.test(query),
            OUTREACH_REGEX.test(query),
            RESEARCH_REGEX.test(query),
            CAREER_LINKEDIN_REGEX.test(query),
        ].filter(Boolean).length >= 2;

    if (!useLLM || !modelGateway.hasAnyProviderConfigured() || (!isCompoundRequest && !isReplan && !hasValidationErrors)) {
        return buildDeterministicPlan(state);
    }

    const systemInstruction = `You are the Strategic Planner of JobPrepared AI (a Multi-Agent Career Assistant).
Generate an ordered, minimal execution plan (1 to ${MAX_PLAN_STEPS} steps) to achieve the user's goal.

ALLOWED WORKERS & SUB-TASKS (STRICT):
- worker "profile": sub_task "cv_only" | "profile_then_jobs" | "jd_gap_after_profile"
- worker "jobs": sub_task "job_search" | "jd_gap" | "gap_find" | "study_plan"
- worker "research": sub_task "web_search" | "direct_qa"
- worker "outreach": sub_task "outreach" (NEVER send messages directly — outreach drafts for human_approval!)
- worker "respond": sub_task "cv_only" | "respond"

PRECONDITION RULES:
1. If new CV/LinkedIn was provided and hasProfile is false -> put "profile" step FIRST.
2. "jobs/study_plan" requires "skill_gaps" (if hasSkillGaps is false, include "jobs/jd_gap" or "jobs/gap_find" before "jobs/study_plan").
3. "outreach/outreach" requires matched jobs (if hasMatchedJobs is false, include "jobs/job_search" first).
4. If replan_reason is provided -> DO NOT repeat the exact failing step unchanged; backtrack and pick a valid alternative step (e.g., "research/web_search" if a LinkedIn URL failed, or "respond/respond" if unrecoverable).
5. If validation_errors are provided -> fix EVERY validation error listed.

Output STRICTLY valid JSON:
{
  "goal": "concise 1-sentence goal",
  "steps": [
    { "id": "s1", "worker": "...", "sub_task": "...", "reason": "why this step is needed" }
  ]
}`;

    const promptPayload = JSON.stringify(
        {
            user_query: query,
            context: {
                has_new_cv: hasNewCV,
                has_new_linkedin: hasNewLinkedIn,
                has_pasted_jd_or_linkedin_job_url: hasPastedJD || Boolean(linkedInJobId),
                has_profile: hasProfile,
                has_matched_jobs: (state.matched_jobs || []).length > 0,
                has_skill_gaps: Boolean(state.skill_gaps),
                wants_improvement_plan: Boolean(state.wants_improvement_plan),
            },
            completed_steps: state.completed_steps || [],
            previous_plan: state.plan || [],
            validation_errors_to_fix: state.plan_validation_errors || [],
            replan_reason: state.replan_reason || null,
            last_error: state.last_error || null,
        },
        null,
        2
    );

    try {
        const res = await modelGateway.generateJSON({
            tier: "structured",
            systemInstruction,
            prompt: promptPayload,
            temperature: 0.1,
            validate: (d) => d && Array.isArray(d.steps) && d.steps.length > 0,
        });
        return {
            goal: res.data.goal || query,
            steps: res.data.steps.slice(0, MAX_PLAN_STEPS).map((s, idx) => ({
                id: s.id || `s${idx + 1}`,
                worker: String(s.worker || "").trim(),
                sub_task: String(s.sub_task || "").trim(),
                reason: String(s.reason || "").trim(),
            })),
            planner_mode: `gateway:${res.provider}:${res.model}`,
        };
    } catch (err) {
        console.warn("⚠️ [Planner LLM fallback]:", err.message);
        return buildDeterministicPlan(state);
    }
}

/**
 * 2. PLAN VALIDATOR: Verifies schema, allowed workers, preconditions, and safety BEFORE execution
 */
export function validatePlan(plan, state = {}) {
    const errors = [];

    if (!plan || !Array.isArray(plan.steps) || plan.steps.length === 0) {
        return { valid: false, errors: ["Plan must contain a non-empty 'steps' array."] };
    }

    if (plan.steps.length > MAX_PLAN_STEPS) {
        errors.push(`Plan exceeds maximum step count (${plan.steps.length} > ${MAX_PLAN_STEPS}).`);
    }

    const savedLongTerm = state.user_id ? getLongTermProfile(state.user_id) : null;
    let simHasProfile = Boolean(
        state.merged_profile ||
            state.cv_profile ||
            (savedLongTerm && (savedLongTerm.skills?.length || savedLongTerm.target_roles?.length))
    );
    let simHasJobs = Array.isArray(state.matched_jobs) && state.matched_jobs.length > 0;
    let simHasGaps = Boolean(state.skill_gaps);

    const hasNewCV = Boolean(state.cv_input?.cvText || state.cv_input?.filePath || state.cv_input?.fileBase64);
    const hasNewLinkedIn = Boolean(state.linkedin_username);

    let prevSig = "";

    for (let i = 0; i < plan.steps.length; i++) {
        const step = plan.steps[i];
        const label = `Step ${i + 1} (${step?.worker}/${step?.sub_task})`;

        if (!step || typeof step !== "object") {
            errors.push(`Step ${i + 1} is not a valid object.`);
            continue;
        }

        // Rule 1: Policy check — NEVER allow direct send_message in a plan (must go through outreach -> human_approval)
        if (step.worker === "send_message" || step.sub_task === "send_message") {
            errors.push(`${label}: Policy violation — plans cannot invoke 'send_message' directly; use 'outreach/outreach' for human approval.`);
            continue;
        }

        // Rule 2: Allowed worker & sub_task
        if (!ALLOWED_WORKERS.has(step.worker)) {
            errors.push(`${label}: Unknown worker '${step.worker}'.`);
            continue;
        }
        if (!ALLOWED_SUB_TASKS[step.worker]?.has(step.sub_task)) {
            errors.push(`${label}: Invalid sub_task '${step.sub_task}' for worker '${step.worker}'.`);
            continue;
        }

        // Rule 3: Prevent duplicate consecutive steps
        const sig = `${step.worker}:${step.sub_task}`;
        if (sig === prevSig) {
            errors.push(`${label}: Duplicate consecutive step '${sig}' is not allowed.`);
        }
        prevSig = sig;

        // Rule 4: Precondition checks
        if (step.worker === "profile") {
            if (!hasNewCV && !hasNewLinkedIn && !simHasProfile) {
                errors.push(`${label}: Cannot run 'profile' worker without CV input, LinkedIn username, or saved profile.`);
            }
            simHasProfile = true;
        } else if (step.worker === "jobs") {
            if (step.sub_task === "jd_gap") {
                simHasJobs = true;
                simHasGaps = true;
            } else if (step.sub_task === "job_search") {
                simHasJobs = true;
            } else if (step.sub_task === "gap_find") {
                // Allow gap_find if jobs already exist, were planned earlier, OR session memory may hydrate them
                simHasGaps = true;
            } else if (step.sub_task === "study_plan") {
                if (!simHasGaps && !simHasJobs) {
                    errors.push(`${label}: 'study_plan' requires prior 'jd_gap' or 'gap_find' step (or existing skill_gaps).`);
                }
            }
        } else if (step.worker === "outreach") {
            if (!simHasJobs) {
                errors.push(`${label}: 'outreach' requires matched jobs first — add 'jobs/job_search' before 'outreach'.`);
            }
        }
    }

    return {
        valid: errors.length === 0,
        errors,
    };
}

/**
 * 3. GOAL EVALUATOR: Checks each step's result against the goal and decides:
 *    - "replan"        : Backtrack to `planner` with diagnostics (error or poor goal alignment)
 *    - "next_step"     : Advance `current_step_index` and execute next planned step via `router`
 *    - "human_approval": Pause for mandatory HITL approval on outreach
 *    - "ask_user"      : Pause for user clarification / next-step choice
 *    - "error_reply"   : Replan/retry budget exhausted
 *    - "respond"       : Goal achieved -> synthesize final answer
 */
export function evaluateStepOutcome(state, { maxGraphSteps = 8 } = {}) {
    const planSteps = Array.isArray(state.plan) ? state.plan : [];
    const currentIdx = state.current_step_index || 0;
    const currentStep = planSteps[currentIdx] || {
        id: `s${currentIdx + 1}`,
        worker: state.active_worker,
        sub_task: state.sub_task,
    };
    const nextIdx = currentIdx + 1;
    const hasMoreSteps = nextIdx < planSteps.length;
    const replanCount = state.replan_count || 0;

    // 1. Error path -> Backtrack & Replan (up to MAX_REPLANS), else fail cleanly
    if (state.last_status === "error") {
        if (replanCount < MAX_REPLANS && (state.step_count || 0) < maxGraphSteps) {
            return {
                decision: "replan",
                goal_achieved: false,
                replan_reason: `Step ${currentStep.id} (${currentStep.worker}/${currentStep.sub_task}) failed: ${state.last_error || "Unknown error"}`,
                step_record: {
                    ...currentStep,
                    status: "error",
                    error: state.last_error || "Unknown error",
                },
            };
        }
        return {
            decision: "error_reply",
            goal_achieved: false,
            replan_reason: "",
            step_record: { ...currentStep, status: "error", error: state.last_error },
        };
    }

    // 2. Hard step budget reached -> respond with best progress so far
    if ((state.step_count || 0) >= maxGraphSteps) {
        return {
            decision: "respond",
            goal_achieved: true,
            replan_reason: "",
            step_record: { ...currentStep, status: "budget_stop" },
        };
    }

    // 3. Outreach ALWAYS goes to mandatory human_approval gate (never bypassed!)
    if (state.active_worker === "outreach" && state.hr_message_draft && !state.hr_message_sent) {
        return {
            decision: "human_approval",
            goal_achieved: false,
            replan_reason: "",
            step_record: { ...currentStep, status: "awaiting_approval" },
        };
    }

    // 4. Empty result -> replan if a LinkedIn URL was unreachable and replan budget remains, else ask_user
    if (state.last_status === "empty") {
        const isUnreachableJobUrl = state.pending_question?.type === "unreachable_jd";
        if (isUnreachableJobUrl && replanCount < MAX_REPLANS && (state.step_count || 0) < maxGraphSteps - 1) {
            return {
                decision: "replan",
                goal_achieved: false,
                replan_reason: state.last_error || "LinkedIn job URL unreachable; switch to alternative research strategy.",
                step_record: { ...currentStep, status: "empty_replan" },
            };
        }
        return {
            decision: "ask_user",
            goal_achieved: false,
            replan_reason: "",
            step_record: { ...currentStep, status: "empty" },
        };
    }

    // 5. Unified Goal Verification (completeness + constraints + job match quality) right after hard safety gates
    const completedRecord = { ...currentStep, status: "completed" };
    const goalCheck = checkGoalSatisfaction(state.goal_spec, state);

    // If job match quality is too low (< 48% avg), backtrack once to broaden search strategy
    if (
        goalCheck.quality_gaps.length > 0 &&
        replanCount < 1 &&
        (state.step_count || 0) < maxGraphSteps - 2
    ) {
        return {
            decision: "replan",
            goal_achieved: false,
            met_criteria: goalCheck.met_criteria,
            missing_criteria: goalCheck.missing_criteria,
            replan_reason: goalCheck.quality_gaps.join("; "),
            step_record: { ...currentStep, status: "low_goal_alignment" },
        };
    }

    if (goalCheck.satisfied) {
        // Every user goal criterion is met -> stop early (no wasted extra steps!)
        if (state.active_worker === "jobs" && state.pending_question && !hasMoreSteps) {
            return {
                decision: "ask_user",
                next_step_index: nextIdx,
                goal_achieved: true,
                met_criteria: goalCheck.met_criteria,
                missing_criteria: [],
                replan_reason: "",
                step_record: completedRecord,
            };
        }
        return {
            decision: "respond",
            next_step_index: nextIdx,
            goal_achieved: true,
            met_criteria: goalCheck.met_criteria,
            missing_criteria: [],
            replan_reason: "",
            step_record: completedRecord,
        };
    }

    // If more planned steps remain -> advance directly to next step!
    if (hasMoreSteps) {
        return {
            decision: "next_step",
            next_step_index: nextIdx,
            goal_achieved: false,
            met_criteria: goalCheck?.met_criteria || [],
            missing_criteria: goalCheck?.missing_criteria || [],
            replan_reason: "",
            step_record: completedRecord,
        };
    }

    // Plan ran out of steps, but goal_spec STILL has missing criteria or unmet constraints -> backtrack & replan!
    if (
        goalCheck &&
        (goalCheck.missing_criteria.length > 0 || goalCheck.constraint_gaps.length > 0) &&
        replanCount < MAX_REPLANS &&
        (state.step_count || 0) < maxGraphSteps - 1
    ) {
        const gapsSummary = [...goalCheck.missing_criteria, ...goalCheck.constraint_gaps].join("; ");
        return {
            decision: "replan",
            next_step_index: nextIdx,
            goal_achieved: false,
            met_criteria: goalCheck.met_criteria,
            missing_criteria: goalCheck.missing_criteria,
            replan_reason: `Goal not yet satisfied after plan completion. Missing: ${gapsSummary}`,
            step_record: { ...currentStep, status: "goal_incomplete" },
        };
    }

    // 7. Last step in plan finished: if `jobs` produced a follow-up question (`ask_user`), pause for user; otherwise respond!
    if (state.active_worker === "jobs" && state.pending_question) {
        return {
            decision: "ask_user",
            next_step_index: nextIdx,
            goal_achieved: true,
            met_criteria: goalCheck?.met_criteria || [],
            missing_criteria: goalCheck?.missing_criteria || [],
            replan_reason: "",
            step_record: completedRecord,
        };
    }

    return {
        decision: "respond",
        next_step_index: nextIdx,
        goal_achieved: true,
        met_criteria: goalCheck?.met_criteria || [],
        missing_criteria: goalCheck?.missing_criteria || [],
        replan_reason: "",
        step_record: completedRecord,
    };
}
