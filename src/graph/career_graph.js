/**
 * Unified LangGraph Multi-Agent Career Assistant & Express Router (job_prepared/career_graph.js)
 *
 * Single source of truth combining:
 *   1. Built-in Intent Detection (`detectIntent` -> "career" | "jd_gap" | "research" | "direct")
 *   2. LangGraph `StateGraph` (`careerGraph`) with:
 *      - 16 Nodes (orchestrator, profile_analyzer_agent, cv_analyzer, linkedin_profile_analyzer,
 *        profile_merger, jd_analyzer_agent, job_search_agent, ask_user_next_step, draft_hr_message,
 *        human_approval, send_message_agent, gap_find_agent, ask_improvement_plan,
 *        improvement_agent, rag_web_search_agent, response_agent)
 *      - Parallel Fan-Out / Fan-In: profile_analyzer_agent -> (cv_analyzer || linkedin_profile_analyzer) -> profile_merger
 *      - Memory-Skip & Pasted-JD Conditional Edges + HITL `interrupt()` Approval Gates
 *   3. Non-interrupt single-turn runner (`runAutoReActOrchestrator`) for direct REST & eval calls
 *   4. Express API Router (`router` / default export) mounted at `/api/orchestrator`
 */

import path from "path";
import { fileURLToPath } from "url";
import express from "express";
import dotenv from "dotenv";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
dotenv.config({ path: path.join(__dirname, "..", "..", ".env") });
dotenv.config({ path: path.join(__dirname, "..", "..", "..", ".env") });

import {
    Annotation,
    StateGraph,
    START,
    END,
    MemorySaver,
    interrupt,
    Command,
} from "@langchain/langgraph";

import { getLinkedInMCPClient } from "../mcp/mcp_client.js";
import { runCVAnalyzerAgent } from "../agents/cv_analyzer_agent.js";
import { runLinkedInMCPAgent } from "../agents/cv_linkedin_pipeline.js";
import { withLangSmithTrace } from "../config/langsmith_config.js";
import { createInitialGraphState, updateGraphState } from "./graph_state.js";
import {
    runCVSubAgent,
    runLinkedInProfileSubAgent,
    runProfileMerger,
    runProfileAnalyzerAgent,
} from "../agents/profile_analyzer_agent.js";
import {
    jobSearchTool,
    jdAnalyzerTool,
    extractLinkedInJobId,
    gapFindTool,
    improvementPlanTool,
    draftHrMessageTool,
    verifyRecruiterContact,
    humanApprovalTool,
    sendMessageTool,
    ragWebSearchTool,
    responseTool,
    synthesizeResponseTool,
} from "./state_tools.js";
import {
    getShortTermMemory,
    addShortTermTurn,
    clearShortTermMemory,
    getLongTermProfile,
    saveLongTermProfile,
    updateLongTermInterests,
    clearLongTermProfile,
    getCompactMemoryContext,
    buildCVProfileFromLongTermMemory,
    recordCareerMemory,
    recallRelevantMemories,
    getTopCareerMemories,
    promoteSessionMemory,
} from "../memory/memory_layer.js";
import {
    buildSendIdempotencyKey,
    claimSendKey,
    markSendComplete,
    markSendFailed,
} from "../memory/send_log.js";
import { modelGateway } from "../gateway/model_gateway.js";
import {
    extractGoalSpec,
    generatePlan,
    validatePlan,
    evaluateStepOutcome,
    MAX_PLAN_RETRIES,
} from "./planner.js";

const router = express.Router();

const DEFAULT_INTENTION =
    "Find matching LinkedIn jobs, target companies, and HR recruiters for my CV skills.";

const CV_ONLY_REGEX =
    /\b((?:only|just)\s+(?:analyze|extract|parse|summarize|review)\s+(?:my\s+)?(?:cv|resume|profile)|(?:find|list|show|what\s+are|extract|summarize|analyze|review)\s+(?:all\s+)?my\s+(?:technical\s+|core\s+)?(?:skills?|cv|resume|strengths?|target\s+roles?|profile))\b/i;

const EXPLICIT_JOB_SEARCH_REGEX =
    /\b(jobs?|roles?|openings?|positions?|vacanc|hiring|feed|matches|recruiter|hr\b|apply)\b/i;

const CAREER_LINKEDIN_REGEX =
    /\b(linkedin|find\s+jobs?|search\s+jobs?|matching\s+(jobs?|feed)|my\s+(feed|jobs?|matches)|job\s+(opening|listing|posting|match|search|feed)|recruiter|recruiters|hr\b|hiring\s+post|company\s+(profile|employees)|connect\s+with|send\s+message|apply\s+url|job_id|job\s+details|skill\s+gap|improvement\s+plan)\b/i;

const RESEARCH_REGEX =
    /\b(research|web\s+search|rag|market\s+trend|salary\s+trend|industry\s+trend|compare|what\s+is|explain|how\s+does|guide\s+to)\b/i;

function safeJsonParse(raw) {
    if (!raw) return null;
    try {
        const cleaned = String(raw)
            .replace(/^```json\s*/i, "")
            .replace(/^```\s*/i, "")
            .replace(/```\s*$/, "")
            .trim();
        return JSON.parse(cleaned);
    } catch (_) {
        const match = String(raw).match(/\{[\s\S]*\}/);
        if (!match) return null;
        try {
            return JSON.parse(match[0]);
        } catch (__) {
            return null;
        }
    }
}

function summarizeToolCall(t) {
    if (t.tool === "search_jobs") {
        const count = t.output?.jobs?.length || 0;
        const src = t.output?.data_source === "linkedin_live_api" ? "🟢 LIVE LINKEDIN API" : "API";
        return `[${src}] Found ${count} matching LinkedIn jobs`;
    }
    if (t.tool === "get_job_details") {
        return `[🟢 LIVE LINKEDIN API] Job #${t.output?.job_id || "?"} (${t.output?.title || "Job"} at ${t.output?.company || "Company"})`;
    }
    if (t.tool === "get_company_employees") {
        return `Resolved HR/Recruiter directory for ${t.output?.company_name || "company"}`;
    }
    return t.output?.error ? `Error: ${t.output.error}` : "Completed";
}

function buildFallbackProfileFromQuery(userIntention = "") {
    return {
        full_name: "Candidate",
        seniority_level: "Not specified",
        location: "Remote",
        all_technical_skills: [],
        target_roles: ["Software Engineer"],
        interests: [],
        linkedin_search_keywords: [userIntention.slice(0, 80) || "Software Engineer"],
        education: [],
        experience: [],
        projects: [],
    };
}

// ============================================================================
// 1. BUILT-IN ORCHESTRATOR INTENT DETECTION ("career" | "jd_gap" | "research" | "direct")
// ============================================================================

function classifyIntentHeuristic({ userIntention = "", hasCVInput = false, longTermProfile = null }) {
    const text = String(userIntention || "").trim();
    const hasLongTerm = Boolean(longTermProfile && (longTermProfile.skills?.length || longTermProfile.target_roles?.length));

    if (hasCVInput) {
        if (CV_ONLY_REGEX.test(text)) {
            return {
                intent: "career",
                route: "CV_ONLY",
                intent_summary: "User uploaded a CV and only wants profile/skill extraction without LinkedIn job search.",
                needs_cv_analyzer: true,
                needs_linkedin_mcp: false,
                use_long_term_memory: false,
                refined_intention: text || "Extract structured skills, experience, and target roles from the CV.",
                direct_answer: null,
                confidence: 0.9,
            };
        }
        return {
            intent: "career",
            route: "CV_AND_LINKEDIN",
            intent_summary: "User provided a CV and wants profile analysis + matching LinkedIn jobs/recruiters.",
            needs_cv_analyzer: true,
            needs_linkedin_mcp: true,
            use_long_term_memory: false,
            refined_intention: text || DEFAULT_INTENTION,
            direct_answer: null,
            confidence: 0.92,
        };
    }

    if (CAREER_LINKEDIN_REGEX.test(text)) {
        return {
            intent: "career",
            route: "LINKEDIN_ONLY",
            intent_summary: hasLongTerm
                ? "User wants matching LinkedIn jobs/feed without a CV; hydrating saved Long-Term Memory."
                : "User wants live LinkedIn job, company, or recruiter data.",
            needs_cv_analyzer: false,
            needs_linkedin_mcp: true,
            use_long_term_memory: hasLongTerm,
            refined_intention: text,
            direct_answer: null,
            confidence: 0.9,
        };
    }

    if (RESEARCH_REGEX.test(text)) {
        return {
            intent: "research",
            route: "RAG_WEB_SEARCH",
            intent_summary: "User requested informational/research context; routing to RAG / Web Search agent.",
            needs_cv_analyzer: false,
            needs_linkedin_mcp: false,
            use_long_term_memory: hasLongTerm,
            refined_intention: text,
            direct_answer: null,
            confidence: 0.85,
        };
    }

    return {
        intent: "direct",
        route: "DIRECT_ANSWER",
        intent_summary: "General question that can be answered directly without CV parsing or LinkedIn MCP.",
        needs_cv_analyzer: false,
        needs_linkedin_mcp: false,
        use_long_term_memory: hasLongTerm,
        refined_intention: text,
        direct_answer:
            "This looks like a general question. Configure GEMINI_API_KEY for full AI direct answers, or ask for your matching LinkedIn job feed.",
        confidence: 0.8,
    };
}

export const detectIntent = withLangSmithTrace(
    async function detectIntent({
        userIntention = "",
        hasCVInput = false,
        shortTermMemory = null,
        longTermProfile = null,
        useLLM = true,
    }) {
        const startTime = Date.now();
        const trimmedIntent = String(userIntention || "").trim();
        const hasLongTerm = Boolean(longTermProfile && (longTermProfile.skills?.length || longTermProfile.target_roles?.length));

        if (!useLLM || !modelGateway.hasAnyProviderConfigured()) {
            return {
                agent_name: "orchestrator",
                status: "success",
                intent_analysis: classifyIntentHeuristic({
                    userIntention: trimmedIntent,
                    hasCVInput,
                    longTermProfile,
                }),
                metadata: { mode: "heuristic_fallback", duration_ms: Date.now() - startTime },
            };
        }

        const systemInstruction = `You are the Orchestrator (Intent Router & Task Distributor) of a Multi-Agent Career Assistant.

Analyze the user's request and classify it into ONE of 3 top-level intents:
1. "career":
   - route "CV_AND_LINKEDIN": User provided a CV and wants profile analysis + matching LinkedIn jobs/recruiters.
   - route "CV_ONLY": User provided a CV and ONLY wants CV extraction/analysis.
   - route "LINKEDIN_ONLY": User did NOT provide a CV, and wants live LinkedIn jobs, their matching feed (using saved Long-Term Memory), recruiters, or skill gaps.
2. "research":
   - route "RAG_WEB_SEARCH": User wants external info/research (salary trends, company comparisons, industry research, technical guides).
3. "direct":
   - route "DIRECT_ANSWER": General Q&A, greetings, or asking what is saved in their memory that needs no external tools. Provide a complete Markdown answer in "direct_answer".

RULES:
- If hasCVInput is true and the user asks for jobs/recruiters/default career help -> intent="career", route="CV_AND_LINKEDIN".
- If hasCVInput is false AND hasLongTermMemory is true AND the user asks for "my matching feed/jobs" -> intent="career", route="LINKEDIN_ONLY", use_long_term_memory=true.
- Return STRICTLY valid JSON:
{
  "intent": "career" | "research" | "direct",
  "route": "CV_AND_LINKEDIN" | "CV_ONLY" | "LINKEDIN_ONLY" | "RAG_WEB_SEARCH" | "DIRECT_ANSWER",
  "intent_summary": "string",
  "needs_cv_analyzer": boolean,
  "needs_linkedin_mcp": boolean,
  "use_long_term_memory": boolean,
  "refined_intention": "string",
  "direct_answer": "string or null",
  "confidence": number
}`;

        const userPrompt = JSON.stringify(
            {
                hasCVInput,
                hasLongTermMemory: hasLongTerm,
                longTermMemorySummary: hasLongTerm
                    ? {
                        full_name: longTermProfile.user_info?.full_name,
                        location: longTermProfile.user_info?.location,
                        profile_summary: longTermProfile.profile_summary,
                        skills: (longTermProfile.skills || []).slice(0, 10),
                        target_roles: longTermProfile.target_roles || [],
                        interests: longTermProfile.interests || [],
                    }
                    : null,
                shortTermContext: {
                    session_summary: shortTermMemory?.session_summary || "",
                    recent_turns: shortTermMemory?.recent_turns || [],
                },
                userMessage: trimmedIntent || "(empty — default career match request)",
            },
            null,
            2
        );

        let parsed = null;
        let gatewayMode = "heuristic_fallback";
        try {
            const gatewayRes = await modelGateway.generateJSON({
                tier: "fast",
                systemInstruction,
                prompt: userPrompt,
                temperature: 0.1,
                cacheable: true,
                validate: (d) => Boolean(d?.intent),
            });
            parsed = gatewayRes.data;
            gatewayMode = `gateway:${gatewayRes.provider}:${gatewayRes.model}`;
        } catch (err) {
            console.warn(`⚠️ [Orchestrator Intent ModelGateway Fallback]:`, err.message);
        }

        if (!parsed || !parsed.intent) {
            return {
                agent_name: "orchestrator",
                status: "success",
                intent_analysis: classifyIntentHeuristic({
                    userIntention: trimmedIntent,
                    hasCVInput,
                    longTermProfile,
                }),
                metadata: { mode: "heuristic_fallback", duration_ms: Date.now() - startTime },
            };
        }

        const validIntents = new Set(["career", "research", "direct"]);
        const intent = validIntents.has(parsed.intent)
            ? parsed.intent
            : hasCVInput
                ? "career"
                : "direct";

        const route =
            parsed.route ||
            (intent === "direct"
                ? "DIRECT_ANSWER"
                : intent === "research"
                    ? "RAG_WEB_SEARCH"
                    : hasCVInput
                        ? "CV_AND_LINKEDIN"
                        : "LINKEDIN_ONLY");

        return {
            agent_name: "orchestrator",
            status: "success",
            intent_analysis: {
                intent,
                route,
                intent_summary: parsed.intent_summary || "Classified user request intent.",
                needs_cv_analyzer:
                    (route === "CV_ONLY" || route === "CV_AND_LINKEDIN") && Boolean(hasCVInput),
                needs_linkedin_mcp: route === "LINKEDIN_ONLY" || route === "CV_AND_LINKEDIN",
                use_long_term_memory: Boolean(!hasCVInput && hasLongTerm && (parsed.use_long_term_memory ?? true)),
                refined_intention: parsed.refined_intention || trimmedIntent,
                direct_answer: intent === "direct" ? parsed.direct_answer || "" : null,
                confidence: typeof parsed.confidence === "number" ? parsed.confidence : 0.9,
            },
            metadata: { mode: gatewayMode, duration_ms: Date.now() - startTime },
        };
    },
    { name: "Orchestrator-Intent-Router", run_type: "chain" }
);

// ============================================================================
// 2. LANGGRAPH SHARED STATE SCHEMA (Loop-Based Production Architecture)
// ============================================================================

export const MAX_GRAPH_STEPS = 8;
export const MAX_NODE_RETRIES = 2;

const replace = (_prev, next) => next;
const appendArray = (prev = [], next = []) => [...prev, ...(Array.isArray(next) ? next : [next])];

export const CareerGraphState = Annotation.Root({
    // Inputs
    user_query: Annotation({ reducer: replace, default: () => "" }),
    job_description: Annotation({ reducer: replace, default: () => "" }),
    user_id: Annotation({ reducer: replace, default: () => "default_user" }),
    session_id: Annotation({ reducer: replace, default: () => "default_session" }),
    cv_input: Annotation({ reducer: replace, default: () => ({}) }),
    linkedin_username: Annotation({ reducer: replace, default: () => "" }),
    interests: Annotation({ reducer: replace, default: () => [] }),

    // Planner / Validator / Goal Evaluation State (Goal -> Plan -> Validate -> Execute -> Evaluate -> Replan)
    goal_spec: Annotation({ reducer: replace, default: () => null }),
    goal_missing_criteria: Annotation({ reducer: replace, default: () => [] }),
    plan_goal: Annotation({ reducer: replace, default: () => "" }),
    plan: Annotation({ reducer: replace, default: () => [] }),
    current_step_index: Annotation({ reducer: replace, default: () => 0 }),
    completed_steps: Annotation({ reducer: appendArray, default: () => [] }),
    plan_valid: Annotation({ reducer: replace, default: () => false }),
    plan_validation_errors: Annotation({ reducer: replace, default: () => [] }),
    plan_retries: Annotation({ reducer: replace, default: () => 0 }),
    replan_count: Annotation({ reducer: replace, default: () => 0 }),
    replan_reason: Annotation({ reducer: replace, default: () => "" }),
    goal_achieved: Annotation({ reducer: replace, default: () => false }),

    // Loop & Safety Control (Step budget <= 8, Retry cap <= 2)
    step_count: Annotation({ reducer: replace, default: () => 0 }),
    retry_count: Annotation({ reducer: replace, default: () => 0 }),
    active_worker: Annotation({ reducer: replace, default: () => "" }), // "profile" | "jobs" | "research" | "outreach" | "respond"
    sub_task: Annotation({ reducer: replace, default: () => "" }),      // "cv_only" | "job_search" | "jd_gap" | "gap_find" | "study_plan" | "web_search" | "direct_qa" | "outreach"
    last_status: Annotation({ reducer: replace, default: () => "success" }), // "success" | "empty" | "error"
    last_error: Annotation({ reducer: replace, default: () => "" }),
    check_decision: Annotation({ reducer: replace, default: () => "respond" }), // "router" | "ask_user" | "human_approval" | "error_reply" | "respond"
    pending_question: Annotation({ reducer: replace, default: () => null }),

    // Domain State
    intent: Annotation({ reducer: replace, default: () => "" }),
    cv_profile: Annotation({ reducer: replace, default: () => null }),
    linkedin_profile: Annotation({ reducer: replace, default: () => null }),
    merged_profile: Annotation({ reducer: replace, default: () => null }),

    parsed_jd: Annotation({ reducer: replace, default: () => null }),
    matched_jobs: Annotation({ reducer: replace, default: () => [] }),
    skill_gaps: Annotation({ reducer: replace, default: () => null }),
    wants_improvement_plan: Annotation({ reducer: replace, default: () => false }),
    improvement_plan: Annotation({ reducer: replace, default: () => null }),

    // Safe Outreach State (Verify -> Draft -> Human Approval -> Idempotent Send)
    hr_contact_verified: Annotation({ reducer: replace, default: () => false }),
    hr_message_draft: Annotation({ reducer: replace, default: () => null }),
    hr_approval_decision: Annotation({ reducer: replace, default: () => "reject" }), // "approve" | "edit" | "reject"
    hr_message_approved: Annotation({ reducer: replace, default: () => false }),
    hr_message_sent: Annotation({ reducer: replace, default: () => false }),
    send_idempotency_key: Annotation({ reducer: replace, default: () => "" }),

    rag_context: Annotation({ reducer: replace, default: () => null }),
    final_response: Annotation({ reducer: replace, default: () => "" }),
    trace: Annotation({ reducer: appendArray, default: () => [] }),
});

// ============================================================================
// 3. PLAN-VALIDATE-EXECUTE-REPLAN LANGGRAPH NODES
//    START -> planner -> plan_validator -> router -> 4 workers -> check (evaluator)
//             ^_____________| (invalid)                                |
//             ^________________________________________________________| (backtrack/replan)
// ============================================================================

async function plannerNode(state) {
    // 1. Identify structured user goal first (preserve locked goal_spec during a backtrack/replan!)
    const goalSpec =
        state.goal_spec && state.replan_reason
            ? state.goal_spec
            : await extractGoalSpec(state);

    // 2. Generate (or revise) multi-step plan targeting that goal_spec
    const generated = await generatePlan({ ...state, goal_spec: goalSpec });
    return {
        goal_spec: goalSpec,
        plan_goal: goalSpec.objective || generated.goal || state.user_query || "",
        plan: generated.steps || [],
        current_step_index: 0,
        plan_valid: false,
        plan_validation_errors: [],
        replan_reason: "",
        last_status: "success",
        trace: [
            {
                node: "planner",
                goal_source: goalSpec.source,
                goal_objective: goalSpec.objective,
                constraints: goalSpec.constraints,
                mode: generated.planner_mode || "deterministic",
                steps: (generated.steps || []).map((s) => `${s.worker}/${s.sub_task}`),
                replan_count: state.replan_count || 0,
            },
        ],
    };
}

function planValidatorNode(state) {
    const check = validatePlan(
        { goal: state.plan_goal, steps: state.plan },
        state
    );
    if (check.valid) {
        return {
            plan_valid: true,
            plan_validation_errors: [],
            plan_retries: 0,
            trace: [{ node: "plan_validator", valid: true, steps_count: (state.plan || []).length }],
        };
    }

    const nextRetries = (state.plan_retries || 0) + 1;
    const errSummary = `Plan validation failed (${nextRetries}/${MAX_PLAN_RETRIES}): ${check.errors.join("; ")}`;
    return {
        plan_valid: false,
        plan_validation_errors: check.errors,
        plan_retries: nextRetries,
        last_error: errSummary,
        trace: [{ node: "plan_validator", valid: false, retries: nextRetries, errors: check.errors }],
    };
}

async function routerNode(state) {
    const nextStep = (state.step_count || 0) + 1;

    // Hard step-budget guardrail (max 8 steps)
    if (nextStep > MAX_GRAPH_STEPS) {
        return {
            step_count: nextStep,
            active_worker: "respond",
            last_status: "error",
            last_error: `Reached maximum step budget (${MAX_GRAPH_STEPS}). Returning current progress.`,
            trace: [{ node: "router", step: nextStep, reason: "step_budget_exceeded" }],
        };
    }

    const query = String(state.user_query || "").trim();
    const hasNewCV = Boolean(state.cv_input?.cvText || state.cv_input?.filePath || state.cv_input?.fileBase64);
    const hasNewLinkedIn = Boolean(state.linkedin_username);
    const savedLongTerm = getLongTermProfile(state.user_id);

    const hydratedProfile =
        state.merged_profile ||
        (!hasNewCV && !hasNewLinkedIn && savedLongTerm ? buildCVProfileFromLongTermMemory(savedLongTerm) : null);

    // Execute the active validated step from `state.plan[current_step_index]`
    const planSteps = Array.isArray(state.plan) ? state.plan : [];
    const stepIdx = state.current_step_index || 0;
    const plannedStep = planSteps[stepIdx];

    if (plannedStep && plannedStep.worker) {
        const intentMap = {
            jd_gap: "jd_gap",
            web_search: "research",
            direct_qa: "direct",
        };
        const resolvedIntent = intentMap[plannedStep.sub_task] || "career";

        let directAnswerPatch = {};
        if (plannedStep.worker === "research" && plannedStep.sub_task === "direct_qa" && !state.final_response) {
            const intentRes = await detectIntent({
                userIntention: query,
                hasCVInput: hasNewCV,
                shortTermMemory: getShortTermMemory(state.session_id),
                longTermProfile: savedLongTerm,
            });
            if (intentRes.intent_analysis?.direct_answer) {
                directAnswerPatch = { final_response: intentRes.intent_analysis.direct_answer };
            }
        }

        return {
            step_count: nextStep,
            active_worker: plannedStep.worker,
            sub_task: plannedStep.sub_task,
            intent: resolvedIntent,
            ...(hydratedProfile ? { merged_profile: hydratedProfile } : {}),
            ...directAnswerPatch,
            trace: [
                {
                    node: "router",
                    step: nextStep,
                    plan_step: `${stepIdx + 1}/${planSteps.length}`,
                    worker: plannedStep.worker,
                    sub_task: plannedStep.sub_task,
                },
            ],
        };
    }

    const hasPastedJD = Boolean(String(state.job_description || "").trim());
    const linkedInJobId = extractLinkedInJobId(`${state.job_description || ""} ${query}`);
    const hasTargetJD = hasPastedJD || Boolean(linkedInJobId);

    // Explicit re-routing commands from mid-conversation loops
    if (/\b(message\s+hr|hr\s+outreach|draft\s+hr|contact\s+recruiter|email\s+hr)\b/i.test(query)) {
        return {
            step_count: nextStep,
            active_worker: "outreach",
            sub_task: "outreach",
            intent: "career",
            ...(hydratedProfile ? { merged_profile: hydratedProfile } : {}),
            trace: [{ node: "router", step: nextStep, worker: "outreach", sub_task: "outreach" }],
        };
    }

    const explicitlyAskedStudyPlan = /\b(study\s+plan|improvement\s+plan|learning\s+plan|roadmap)\b/i.test(query);
    if (
        (explicitlyAskedStudyPlan && (!hasTargetJD || state.parsed_jd)) ||
        (state.wants_improvement_plan && (Boolean(state.skill_gaps) || !hasTargetJD))
    ) {
        return {
            step_count: nextStep,
            active_worker: "jobs",
            sub_task: "study_plan",
            intent: "career",
            ...(hydratedProfile ? { merged_profile: hydratedProfile } : {}),
            trace: [{ node: "router", step: nextStep, worker: "jobs", sub_task: "study_plan" }],
        };
    }

    if (hasTargetJD && !state.parsed_jd) {
        // If user uploaded CV along with JD or LinkedIn Job URL, parse profile first; otherwise go straight to jobs/jd_gap
        if ((hasNewCV || hasNewLinkedIn) && !state.merged_profile) {
            return {
                step_count: nextStep,
                active_worker: "profile",
                sub_task: "jd_gap_after_profile",
                intent: "jd_gap",
                trace: [{ node: "router", step: nextStep, worker: "profile", sub_task: "jd_gap_after_profile" }],
            };
        }
        return {
            step_count: nextStep,
            active_worker: "jobs",
            sub_task: "jd_gap",
            intent: "jd_gap",
            ...(hydratedProfile ? { merged_profile: hydratedProfile } : {}),
            trace: [{ node: "router", step: nextStep, worker: "jobs", sub_task: "jd_gap" }],
        };
    }

    if (/\b(skill\s+gap|find\s+gap|check\s+gap|show\s+gap|gap\s+between)\b/i.test(query)) {
        return {
            step_count: nextStep,
            active_worker: "jobs",
            sub_task: "gap_find",
            intent: "career",
            ...(hydratedProfile ? { merged_profile: hydratedProfile } : {}),
            trace: [{ node: "router", step: nextStep, worker: "jobs", sub_task: "gap_find" }],
        };
    }

    // New CV or LinkedIn URL provided and not yet merged -> profile worker
    if ((hasNewCV || hasNewLinkedIn) && !state.merged_profile) {
        const cvOnly =
            /\b(only|just)\s+(analyze|extract|parse|summarize|review)/i.test(query) ||
            (CV_ONLY_REGEX.test(query) && !EXPLICIT_JOB_SEARCH_REGEX.test(query));
        return {
            step_count: nextStep,
            active_worker: "profile",
            sub_task: cvOnly ? "cv_only" : "profile_then_jobs",
            intent: "career",
            trace: [{ node: "router", step: nextStep, worker: "profile", sub_task: cvOnly ? "cv_only" : "profile_then_jobs" }],
        };
    }

    // Question strictly about the user's already-saved CV/skills/profile (without asking to search jobs)
    if (hydratedProfile && CV_ONLY_REGEX.test(query) && !EXPLICIT_JOB_SEARCH_REGEX.test(query)) {
        return {
            step_count: nextStep,
            active_worker: "respond",
            sub_task: "cv_only",
            intent: "career",
            merged_profile: hydratedProfile,
            trace: [{ node: "router", step: nextStep, worker: "respond", sub_task: "cv_only" }],
        };
    }

    // Otherwise run Intent Detector
    const res = await detectIntent({
        userIntention: query,
        hasCVInput: hasNewCV,
        shortTermMemory: getShortTermMemory(state.session_id),
        longTermProfile: savedLongTerm,
    });
    const analysis = res.intent_analysis;

    if (analysis.intent === "direct") {
        return {
            step_count: nextStep,
            active_worker: "research",
            sub_task: "direct_qa",
            intent: "direct",
            ...(hydratedProfile ? { merged_profile: hydratedProfile } : {}),
            ...(analysis.direct_answer ? { final_response: analysis.direct_answer } : {}),
            trace: [{ node: "router", step: nextStep, worker: "research", sub_task: "direct_qa" }],
        };
    }

    if (analysis.intent === "research") {
        return {
            step_count: nextStep,
            active_worker: "research",
            sub_task: "web_search",
            intent: "research",
            ...(hydratedProfile ? { merged_profile: hydratedProfile } : {}),
            trace: [{ node: "router", step: nextStep, worker: "research", sub_task: "web_search" }],
        };
    }

    return {
        step_count: nextStep,
        active_worker: "jobs",
        sub_task: "job_search",
        intent: "career",
        ...(hydratedProfile ? { merged_profile: hydratedProfile } : {}),
        trace: [{ node: "router", step: nextStep, worker: "jobs", sub_task: "job_search" }],
    };
}

/**
 * WORKER 1: `profile` (Parallel CV Analyzer || LinkedIn Parser -> Profile Merger)
 */
async function profileWorkerNode(state) {
    try {
        const updated = await runProfileAnalyzerAgent(state, {
            cvInput: { ...(state.cv_input || {}), userId: state.user_id },
            linkedinUsername: state.linkedin_username,
            userId: state.user_id,
            interests: state.interests || [],
        });

        const hasSkills = (updated.merged_profile?.all_technical_skills || []).length > 0;
        if (!updated.merged_profile || (!hasSkills && !updated.cv_profile && !updated.linkedin_profile)) {
            return {
                last_status: "empty",
                last_error: "Could not extract profile details. Please upload a readable CV or LinkedIn profile.",
                pending_question: {
                    type: "missing_profile",
                    question: "We couldn't find your CV or LinkedIn details. Please paste your skills or upload a CV.",
                },
                trace: [{ node: "profile", status: "empty" }],
            };
        }

        return {
            cv_profile: updated.cv_profile,
            linkedin_profile: updated.linkedin_profile,
            merged_profile: updated.merged_profile,
            last_status: "success",
            last_error: "",
            retry_count: 0,
            trace: [{ node: "profile", status: "success", skills: updated.merged_profile.all_technical_skills.length }],
        };
    } catch (err) {
        return {
            last_status: "error",
            last_error: `Profile analysis failed: ${err.message}`,
            retry_count: (state.retry_count || 0) + 1,
            trace: [{ node: "profile", status: "error", error: err.message }],
        };
    }
}

/**
 * WORKER 2: `jobs` (Job Search | JD Analyzer | Gap Finder | Study Plan)
 */
async function jobsWorkerNode(state) {
    try {
        // Sub-task A: Pasted JD -> JD Analyzer -> Gap Finder (requires profile!)
        if (state.sub_task === "jd_gap") {
            if (!state.merged_profile || (state.merged_profile.all_technical_skills || []).length === 0) {
                return {
                    last_status: "empty",
                    pending_question: {
                        type: "need_cv_for_jd",
                        question: "You pasted a Job Description, but I don't have your CV or saved skills yet. Please upload your CV or share your skills so I can find your exact gaps.",
                    },
                    trace: [{ node: "jobs", sub_task: "jd_gap", status: "empty_no_profile" }],
                };
            }
            let next = await jdAnalyzerTool(state);
            if (!next.parsed_jd) {
                const errMsg =
                    next.last_error ||
                    "Could not read that Job Description or LinkedIn job link. Please paste the job description text directly.";
                return {
                    parsed_jd: null,
                    last_status: "empty",
                    last_error: errMsg,
                    pending_question: {
                        type: "unreachable_jd",
                        question: errMsg,
                    },
                    trace: [{ node: "jobs", sub_task: "jd_gap", status: "empty_jd_fetch_failed" }],
                };
            }
            next = gapFindTool(next);
            return {
                parsed_jd: next.parsed_jd,
                matched_jobs: next.matched_jobs,
                skill_gaps: next.skill_gaps,
                last_status: "success",
                last_error: "",
                retry_count: 0,
                pending_question: {
                    type: "ask_study_plan",
                    question: `Your skill match for "${next.parsed_jd?.title}" is ${next.skill_gaps?.coverage_pct}%. Would you like a personalized study plan? (Reply "yes" for study plan, "message hr" for outreach, or "done")`,
                },
                trace: [{ node: "jobs", sub_task: "jd_gap", coverage_pct: next.skill_gaps?.coverage_pct }],
            };
        }

        // Sub-task B: Gap Finder on existing matched jobs (with Short-Term Memory session fallback!)
        if (state.sub_task === "gap_find") {
            let workingState = state;
            if (!workingState.matched_jobs || workingState.matched_jobs.length === 0) {
                const recentJobs = getShortTermMemory(state.session_id)?.last_jobs || [];
                if (recentJobs.length > 0) {
                    try {
                        const { client } = await getLinkedInMCPClient();
                        const hydratedJobs = await Promise.all(
                            recentJobs.slice(0, 4).map(async (j) => {
                                if (!j.job_id || j.job_id === "pasted_jd") return j;
                                const r = await client.callTool({
                                    name: "get_job_details",
                                    arguments: { job_id: String(j.job_id) },
                                });
                                const p = JSON.parse(r.content?.[0]?.text || "{}");
                                return !r.isError && p.title ? { ...j, ...p } : j;
                            })
                        );
                        workingState = { ...state, matched_jobs: hydratedJobs };
                    } catch (_) {
                        workingState = { ...state, matched_jobs: recentJobs };
                    }
                }
            }
            if (!workingState.matched_jobs || workingState.matched_jobs.length === 0) {
                const msg =
                    "I don't see a Job Description, LinkedIn job URL, or recent job search in this session yet. Paste a LinkedIn job link (e.g. linkedin.com/jobs/view/...), paste a JD, or ask me to search jobs first.";
                return {
                    last_status: "empty",
                    last_error: msg,
                    pending_question: {
                        type: "no_jobs_for_gap",
                        question: msg,
                    },
                    trace: [{ node: "jobs", sub_task: "gap_find", status: "empty" }],
                };
            }
            const next = gapFindTool(workingState);
            return {
                matched_jobs: workingState.matched_jobs,
                skill_gaps: next.skill_gaps,
                last_status: "success",
                last_error: "",
                retry_count: 0,
                pending_question: {
                    type: "ask_study_plan",
                    question: `Overall skill match is ${next.skill_gaps?.coverage_pct}%. Reply "yes" for a personalized study plan, "message hr" for outreach, "search another job", or "done".`,
                },
                trace: [{ node: "jobs", sub_task: "gap_find", coverage_pct: next.skill_gaps?.coverage_pct }],
            };
        }

        // Sub-task C: Study Plan (ONLY runs on explicit yes / study_plan request!)
        if (state.sub_task === "study_plan") {
            const next = await improvementPlanTool(state);
            return {
                improvement_plan: next.improvement_plan,
                wants_improvement_plan: false,
                last_status: "success",
                last_error: "",
                retry_count: 0,
                pending_question: null,
                trace: [{ node: "jobs", sub_task: "study_plan", weeks: next.improvement_plan?.estimated_weeks }],
            };
        }

        // Sub-task D: Live LinkedIn Job Search
        const next = await jobSearchTool(state);
        if (!next.matched_jobs || next.matched_jobs.length === 0) {
            return {
                matched_jobs: [],
                last_status: "empty",
                pending_question: {
                    type: "empty_jobs",
                    question: "No live LinkedIn jobs matched that exact query. Try broader keywords or another location (e.g., 'Remote Backend Engineer')?",
                },
                trace: [{ node: "jobs", sub_task: "job_search", status: "empty" }],
            };
        }

        return {
            matched_jobs: next.matched_jobs,
            last_status: "success",
            last_error: "",
            retry_count: 0,
            pending_question: {
                type: "ask_next_after_jobs",
                question: `Found ${next.matched_jobs.length} matching jobs. What next? Reply "check gaps", "message hr", "search another job", or "done".`,
            },
            trace: [{ node: "jobs", sub_task: "job_search", jobs_found: next.matched_jobs.length }],
        };
    } catch (err) {
        return {
            last_status: "error",
            last_error: `Jobs worker failed: ${err.message}`,
            retry_count: (state.retry_count || 0) + 1,
            trace: [{ node: "jobs", status: "error", error: err.message }],
        };
    }
}

/**
 * WORKER 3: `research` (RAG Search | Dual-Mode Web Search | Direct Q&A)
 */
async function researchWorkerNode(state) {
    try {
        if (state.sub_task === "direct_qa" && state.final_response) {
            return {
                last_status: "success",
                last_error: "",
                retry_count: 0,
                pending_question: null,
                trace: [{ node: "research", sub_task: "direct_qa", status: "success" }],
            };
        }

        const next = await ragWebSearchTool(state, { userId: state.user_id, mode: "auto" });
        return {
            rag_context: next.rag_context,
            last_status: "success",
            last_error: "",
            retry_count: 0,
            pending_question: null,
            trace: [{ node: "research", sub_task: "web_search", mode: next.rag_context?.mode_used }],
        };
    } catch (err) {
        return {
            last_status: "error",
            last_error: `Research worker failed: ${err.message}`,
            retry_count: (state.retry_count || 0) + 1,
            trace: [{ node: "research", status: "error", error: err.message }],
        };
    }
}

/**
 * WORKER 4: `outreach` (Verify Contact -> Draft Message -> Compute Idempotency Key)
 * Never sends directly — always routes through `human_approval` -> deterministic `send_message`.
 */
async function outreachWorkerNode(state) {
    const mcpTraceEvents = [];
    try {
        const job = (state.matched_jobs || [{}])[0];
        if (!job) {
            return {
                hr_contact_verified: false,
                last_status: "empty",
                pending_question: {
                    type: "no_job_for_outreach",
                    question: "I need a target job or company before drafting an HR message. Which company or role should I search?",
                },
                trace: [{ node: "outreach", status: "empty_no_job" }],
            };
        }

        // Step 1: Discover candidate HR contact (prefer job.hr_contacts, else query LinkedIn MCP)
        let candidateContact = job.hr_contacts?.[0] || null;
        if (!candidateContact && job.company_slug) {
            try {
                const { client } = await getLinkedInMCPClient();
                const res = await client.callTool({
                    name: "get_company_employees",
                    arguments: { company_name: job.company_slug, keywords: "recruiter" },
                });
                const parsed = JSON.parse(res.content?.[0]?.text || "{}");
                if (parsed.employees?.[0]) {
                    candidateContact = {
                        ...parsed.employees[0],
                        company: parsed.company_name || job.company,
                        company_slug: parsed.company_slug || job.company_slug,
                    };
                }
            } catch (mcpErr) {
                // Improvement #3: Trace MCP errors explicitly instead of silently swallowing
                mcpTraceEvents.push({
                    node: "outreach",
                    warning: "mcp_get_company_employees_failed",
                    company_slug: job.company_slug,
                    error: mcpErr.message,
                });
            }
        }

        // Step 2: Cross-verify profile identity, role, and company affiliation via MCP `get_person_profile`
        if (candidateContact?.username) {
            try {
                const { client } = await getLinkedInMCPClient();
                const profileRes = await client.callTool({
                    name: "get_person_profile",
                    arguments: { linkedin_username: candidateContact.username },
                });
                const parsedProfile = JSON.parse(profileRes.content?.[0]?.text || "{}");
                const p = parsedProfile.profile || {};
                candidateContact = {
                    ...candidateContact,
                    name: p.name || candidateContact.name,
                    title: p.title || candidateContact.title,
                    company: p.company || candidateContact.company,
                    profile_url: parsedProfile.url || candidateContact.profile_url,
                };
            } catch (profileErr) {
                // Improvement #3: Trace MCP profile verification failure explicitly
                mcpTraceEvents.push({
                    node: "outreach",
                    warning: "mcp_get_person_profile_failed",
                    username: candidateContact.username,
                    error: profileErr.message,
                });
            }
        }

        // Step 3: Strict 3-point verification (Identity + Recruiter Role + Company Affiliation)
        const verification = verifyRecruiterContact(candidateContact || {}, job);
        const next = draftHrMessageTool(state, {
            jobIndex: 0,
            recipientUsername: candidateContact?.username || "",
            verifiedContact: candidateContact,
            verification,
        });
        const draft = next.hr_message_draft;
        const idempotencyKey = draft.can_send
            ? buildSendIdempotencyKey({
                userId: state.user_id,
                recipient: draft.recipient_username,
                jobId: draft.job_id,
                message: draft.message,
            })
            : "";

        return {
            hr_contact_verified: verification.verified,
            hr_message_draft: draft,
            hr_message_approved: false,
            hr_message_sent: false,
            send_idempotency_key: idempotencyKey,
            last_status: "success",
            last_error: verification.verified ? "" : draft.block_reason || "",
            retry_count: 0,
            trace: [
                ...mcpTraceEvents,
                {
                    node: "outreach",
                    verified_contact: verification.verified,
                    verification_checks: verification.checks,
                    can_send: draft.can_send,
                    recipient: draft.recipient_username || "(empty)",
                    idempotency_key: idempotencyKey,
                },
            ],
        };
    } catch (err) {
        return {
            last_status: "error",
            last_error: `Outreach draft failed: ${err.message}`,
            retry_count: (state.retry_count || 0) + 1,
            trace: [...mcpTraceEvents, { node: "outreach", status: "error", error: err.message }],
        };
    }
}

/**
 * CENTRAL CHECK / GOAL EVALUATOR NODE (`check`):
 * Evaluates whether the step achieved the goal, advances to the next planned step (`router`),
 * backtracks to create a revised plan (`planner`), pauses for user/HITL (`ask_user` / `human_approval`),
 * or finishes (`respond` / `error_reply`).
 */
function checkNode(state) {
    const evaluation = evaluateStepOutcome(state, { maxGraphSteps: MAX_GRAPH_STEPS });

    if (evaluation.decision === "replan") {
        const nextReplanCount = (state.replan_count || 0) + 1;
        return {
            check_decision: "planner",
            replan_count: nextReplanCount,
            replan_reason: evaluation.replan_reason,
            goal_achieved: false,
            goal_missing_criteria: evaluation.missing_criteria || [],
            completed_steps: [evaluation.step_record],
            trace: [
                {
                    node: "check",
                    decision: "backtrack_replan",
                    replan_count: nextReplanCount,
                    missing_criteria: evaluation.missing_criteria || [],
                    reason: evaluation.replan_reason,
                },
            ],
        };
    }

    if (evaluation.decision === "next_step") {
        return {
            check_decision: "router",
            current_step_index: evaluation.next_step_index,
            goal_achieved: false,
            goal_missing_criteria: evaluation.missing_criteria || [],
            completed_steps: [evaluation.step_record],
            trace: [
                {
                    node: "check",
                    decision: "advance_next_step",
                    next_step_index: evaluation.next_step_index,
                    met_criteria: evaluation.met_criteria || [],
                    missing_criteria: evaluation.missing_criteria || [],
                },
            ],
        };
    }

    return {
        check_decision: evaluation.decision,
        ...(typeof evaluation.next_step_index === "number"
            ? { current_step_index: evaluation.next_step_index }
            : {}),
        goal_achieved: Boolean(evaluation.goal_achieved),
        goal_missing_criteria: evaluation.missing_criteria || [],
        completed_steps: [evaluation.step_record],
        trace: [
            {
                node: "check",
                decision: evaluation.decision,
                goal_achieved: Boolean(evaluation.goal_achieved),
                met_criteria: evaluation.met_criteria || [],
                missing_criteria: evaluation.missing_criteria || [],
            },
        ],
    };
}

/**
 * HITL NODE 1: `ask_user` (interrupt -> loops back to `router` OR finishes cleanly)
 * Fixes Breakpoint #1 (user can change mind mid-flow!) and Breakpoint #3 ("no" never runs study plan!).
 */
function askUserNode(state) {
    const reply = interrupt({
        type: state.pending_question?.type || "ask_user",
        question: state.pending_question?.question || "What would you like to do next?",
        step_count: state.step_count,
    });

    const text = typeof reply === "string" ? reply.trim() : String(reply?.message || reply?.choice || "").trim();
    const isExplicitYes = /^(yes|y|sure|ok|build plan|study plan|improvement plan)$/i.test(text);
    const isExplicitNoOrDone = /^(no|n|done|finish|skip|cancel|stop|nothing)$/i.test(text);

    // Explicit "no" / "done" -> clear pending question and route to respond (NEVER runs study plan or overwrites original user_query!)
    if (isExplicitNoOrDone) {
        const emptyFallback =
            state.last_status === "empty"
                ? state.last_error || state.pending_question?.question || ""
                : "";
        return {
            wants_improvement_plan: false,
            active_worker: "respond",
            pending_question: null,
            ...(emptyFallback ? { final_response: emptyFallback } : {}),
            trace: [{ node: "ask_user", user_reply: text, next: "respond" }],
        };
    }

    // Explicit "yes" to study plan question -> set wants_improvement_plan = true and loop to router
    if (state.pending_question?.type === "ask_study_plan" && isExplicitYes) {
        return {
            user_query: "build improvement plan",
            wants_improvement_plan: true,
            pending_question: null,
            last_status: "success",
            trace: [{ node: "ask_user", user_reply: text, next: "router(study_plan)" }],
        };
    }

    // Otherwise user provided a new request, CV text, or changed their mind -> loop back to router!
    const extraCv = typeof reply === "object" && reply?.cv_input ? { cv_input: reply.cv_input } : {};
    return {
        user_query: text || state.user_query,
        ...extraCv,
        wants_improvement_plan: false,
        pending_question: null,
        last_status: "success",
        trace: [{ node: "ask_user", user_reply: text, next: "router" }],
    };
}

/**
 * HITL NODE 2: `human_approval` (Approve / Edit / Reject)
 * - approve -> `send_message`
 * - edit / reject -> loops back to `router` (or `respond`)
 */
function humanApprovalNode(state) {
    const decision = interrupt({
        type: "human_approval",
        question: "Review the HR recipient and message below. Reply with { action: 'approve' | 'edit' | 'reject', editedMessage?, nextQuery? }.",
        contact_verified: state.hr_contact_verified,
        draft: state.hr_message_draft,
        idempotency_key: state.send_idempotency_key,
    });

    const action =
        typeof decision === "boolean"
            ? decision
                ? "approve"
                : "reject"
            : String(decision?.action || (decision?.approved ? "approve" : "reject")).toLowerCase();

    const editedMessage = typeof decision === "object" ? decision?.editedMessage || null : null;
    const updated = humanApprovalTool(state, { approved: action === "approve", editedMessage });

    // Recompute idempotency key if user edited the message
    const finalKey = buildSendIdempotencyKey({
        userId: state.user_id,
        recipient: updated.hr_message_draft?.recipient_username,
        jobId: updated.hr_message_draft?.job_id,
        message: updated.hr_message_draft?.message,
    });

    return {
        hr_message_draft: updated.hr_message_draft,
        hr_approval_decision: action,
        hr_message_approved: action === "approve",
        send_idempotency_key: finalKey,
        ...(decision?.nextQuery ? { user_query: decision.nextQuery } : {}),
        trace: [{ node: "human_approval", action, approved: action === "approve" }],
    };
}

/**
 * DETERMINISTIC SEND SERVICE (`send_message` — NO LLM!)
 * 1. Re-checks approval + profile/job validity after long interrupt wait (Breakpoint #6)
 * 2. Write-ahead idempotency claim via `send_log.js` so retries/crashes NEVER send duplicates (Breakpoint #4)
 */
async function sendMessageNode(state) {
    const draft = state.hr_message_draft;
    const recipient = String(draft?.recipient_username || "").trim();

    if (!state.hr_message_approved || !draft) {
        return {
            hr_message_sent: false,
            trace: [{ node: "send_message", blocked: "not_approved" }],
        };
    }

    // Improvement #2: Hard-block sending if recipient is empty or unverified
    if (!recipient || !draft.recipient_valid || !draft.recipient_verified || !draft.can_send || !state.hr_contact_verified) {
        return {
            hr_message_sent: false,
            last_error: `Sending blocked: ${draft.block_reason || "Verified recipient required before sending."}`,
            trace: [
                {
                    node: "send_message",
                    blocked: "unverified_or_empty_recipient",
                    recipient: recipient || "(empty)",
                    reason: draft.block_reason || "Unverified recipient",
                },
            ],
        };
    }

    const key =
        state.send_idempotency_key ||
        buildSendIdempotencyKey({
            userId: state.user_id,
            recipient: state.hr_message_draft.recipient_username,
            jobId: state.hr_message_draft.job_id,
            message: state.hr_message_draft.message,
        });

    // Write-ahead duplicate protection (prevents double-send even on crash/retry!)
    const claim = claimSendKey(key, {
        user_id: state.user_id,
        recipient: state.hr_message_draft.recipient_username,
        job_id: state.hr_message_draft.job_id,
    });

    if (!claim.allowed) {
        return {
            hr_message_sent: true,
            trace: [{ node: "send_message", duplicate_blocked: true, idempotency_key: key }],
        };
    }

    try {
        const updated = await sendMessageTool(state);
        markSendComplete(key);
        return {
            hr_message_sent: updated.hr_message_sent,
            trace: [{ node: "send_message", sent: updated.hr_message_sent, idempotency_key: key }],
        };
    } catch (err) {
        markSendFailed(key, err.message);
        return {
            hr_message_sent: false,
            last_status: "error",
            last_error: `Send message failed: ${err.message}`,
            trace: [{ node: "send_message", error: err.message, idempotency_key: key }],
        };
    }
}

function errorReplyNode(state) {
    const msg = `We couldn't complete that step after ${state.retry_count || 0} retries: ${state.last_error || "Unknown error"}. Please try again or refine your request.`;
    return {
        final_response: msg,
        trace: [{ node: "error_reply", error: state.last_error }],
    };
}

async function respondNode(state) {
    const updated = await synthesizeResponseTool(state);
    return {
        final_response: updated.final_response,
        trace: [{ node: "respond", status: "complete" }],
    };
}

// ============================================================================
// 4. CONDITIONAL EDGE ROUTERS & COMPILED PLAN-VALIDATE-EXECUTE-REPLAN STATEGRAPH
// ============================================================================

function routeFromPlanValidator(state) {
    if (state.plan_valid) return "router";
    if ((state.plan_retries || 0) <= MAX_PLAN_RETRIES) return "planner";
    return "error_reply";
}

function routeFromRouter(state) {
    if (state.active_worker === "profile") return "profile";
    if (state.active_worker === "jobs") return "jobs";
    if (state.active_worker === "research") return "research";
    if (state.active_worker === "outreach") return "outreach";
    return "respond";
}

function routeFromCheck(state) {
    if (state.check_decision === "planner") return "planner";
    if (state.check_decision === "router") return "router";
    if (state.check_decision === "ask_user") return "ask_user";
    if (state.check_decision === "human_approval") return "human_approval";
    if (state.check_decision === "error_reply") return "error_reply";
    return "respond";
}

function routeFromAskUser(state) {
    return state.active_worker === "respond" ? "respond" : "planner";
}

function routeFromHumanApproval(state) {
    if (state.hr_approval_decision === "approve" && state.hr_message_approved === true) {
        return "send_message";
    }
    if (state.hr_approval_decision === "edit") {
        return "planner";
    }
    return "respond";
}

const workflow = new StateGraph(CareerGraphState)
    .addNode("planner", plannerNode)
    .addNode("plan_validator", planValidatorNode)
    .addNode("router", routerNode)
    .addNode("profile", profileWorkerNode)
    .addNode("jobs", jobsWorkerNode)
    .addNode("research", researchWorkerNode)
    .addNode("outreach", outreachWorkerNode)
    .addNode("check", checkNode)
    .addNode("ask_user", askUserNode)
    .addNode("error_reply", errorReplyNode)
    .addNode("respond", respondNode)
    .addNode("human_approval", humanApprovalNode)
    .addNode("send_message", sendMessageNode)

    // Entry -> Planner -> Plan Validator
    .addEdge(START, "planner")
    .addEdge("planner", "plan_validator")

    // Plan Validator -> router (valid), planner (regenerate invalid plan), or error_reply (retries exhausted)
    .addConditionalEdges("plan_validator", routeFromPlanValidator, {
        router: "router",
        planner: "planner",
        error_reply: "error_reply",
    })

    // Router -> 4 domain workers (or respond)
    .addConditionalEdges("router", routeFromRouter, {
        profile: "profile",
        jobs: "jobs",
        research: "research",
        outreach: "outreach",
        respond: "respond",
    })

    // All 4 workers funnel into central `check` (Goal Evaluator) node
    .addEdge("profile", "check")
    .addEdge("jobs", "check")
    .addEdge("research", "check")
    .addEdge("outreach", "check")

    // Central `check` node -> next step (router), backtrack/replan (planner), ask_user, human_approval, error_reply, or respond
    .addConditionalEdges("check", routeFromCheck, {
        planner: "planner",
        router: "router",
        ask_user: "ask_user",
        human_approval: "human_approval",
        error_reply: "error_reply",
        respond: "respond",
    })

    // `ask_user` loops back to `planner` for a new validated plan (or exits cleanly to `respond` on "no"/"done")
    .addConditionalEdges("ask_user", routeFromAskUser, {
        planner: "planner",
        respond: "respond",
    })

    // `human_approval` -> approve goes to `send_message`, edit replans via `planner`, reject goes to `respond`
    .addConditionalEdges("human_approval", routeFromHumanApproval, {
        send_message: "send_message",
        planner: "planner",
        respond: "respond",
    })

    // `send_message` -> `respond` -> END; `error_reply` -> END
    .addEdge("send_message", "respond")
    .addEdge("error_reply", END)
    .addEdge("respond", END);

export const checkpointer = new MemorySaver();
export const careerGraph = workflow.compile({ checkpointer });

export async function startCareerGraph({
    threadId = `thread_${Date.now()}`,
    userQuery = "",
    jobDescription = "",
    userId = "default_user",
    sessionId = "default_session",
    cvInput = {},
    linkedinUsername = "",
    interests = [],
}) {
    const config = { configurable: { thread_id: threadId } };
    const result = await careerGraph.invoke(
        {
            user_query: userQuery,
            job_description: jobDescription,
            user_id: userId,
            session_id: sessionId,
            cv_input: cvInput,
            linkedin_username: linkedinUsername,
            interests,
        },
        config
    );
    const snapshot = await careerGraph.getState(config);
    const pendingInterrupt = snapshot?.tasks?.[0]?.interrupts?.[0]?.value || null;
    return {
        thread_id: threadId,
        status: pendingInterrupt ? "AWAITING_USER_INPUT" : "COMPLETED",
        interrupt: pendingInterrupt,
        state: result,
    };
}

export async function resumeCareerGraph({ threadId, resumeValue }) {
    const config = { configurable: { thread_id: threadId } };
    const result = await careerGraph.invoke(new Command({ resume: resumeValue }), config);
    const snapshot = await careerGraph.getState(config);
    const pendingInterrupt = snapshot?.tasks?.[0]?.interrupts?.[0]?.value || null;
    return {
        thread_id: threadId,
        status: pendingInterrupt ? "AWAITING_USER_INPUT" : "COMPLETED",
        interrupt: pendingInterrupt,
        state: result,
    };
}

// ============================================================================
// 5. THIN LANGGRAPH WRAPPER (Runs UI, REST & Eval calls through `careerGraph`)
// ============================================================================

export const runAutoReActOrchestrator = withLangSmithTrace(
    async function runAutoReActOrchestrator({
        userId = "default_user",
        sessionId = "default_session",
        cvText = "",
        filePath = "",
        fileBase64 = "",
        filename = "resume.pdf",
        mimeType = "",
        linkedinUsername = "",
        jobDescription = "",
        interests = [],
        userIntention = DEFAULT_INTENTION,
        wantsGapAnalysis = false,
        wantsImprovementPlan = false,
        wantsHrOutreach = false,
        hrMessageApproved = false,
        useLLMForCV = true,
    }) {
        const startTime = Date.now();
        const hadLongTermBefore = Boolean(getLongTermProfile(userId));
        const hasCVInput = Boolean(cvText || filePath || fileBase64);
        const threadId = `rest_${sessionId}_${Date.now()}`;

        // 1. Run the single real LangGraph (`careerGraph`)
        let run = await startCareerGraph({
            threadId,
            userQuery: userIntention,
            jobDescription,
            userId,
            sessionId,
            cvInput: { cvText, filePath, fileBase64, filename, mimeType, useLLM: useLLMForCV },
            linkedinUsername,
            interests,
        });

        // 2. Auto-resolve HITL interrupts for single-turn REST / Eval callers using explicit flags
        let autoSteps = 0;
        while (run.status === "AWAITING_USER_INPUT" && autoSteps < MAX_GRAPH_STEPS) {
            autoSteps++;
            const intr = run.interrupt || {};
            let resumeValue = "done";

            if (intr.type === "ask_next_after_jobs") {
                if (wantsGapAnalysis && !run.state.skill_gaps) {
                    resumeValue = "check gaps";
                } else if (wantsHrOutreach && !run.state.hr_message_draft) {
                    resumeValue = "message hr";
                } else {
                    resumeValue = "done";
                }
            } else if (intr.type === "ask_study_plan") {
                if (wantsImprovementPlan && !run.state.improvement_plan) {
                    resumeValue = "yes";
                } else if (wantsHrOutreach && !run.state.hr_message_draft) {
                    resumeValue = "message hr";
                } else {
                    resumeValue = "no";
                }
            } else if (intr.type === "human_approval") {
                resumeValue = { action: hrMessageApproved ? "approve" : "reject" };
            }

            run = await resumeCareerGraph({ threadId, resumeValue });
        }

        const st = run.state || {};
        const longTermAfter = getLongTermProfile(userId);
        const longTermUsed = !hasCVInput && hadLongTermBefore && Boolean(st.merged_profile);
        const longTermSaved = hasCVInput && Boolean(longTermAfter);

        const shortTermAfter = addShortTermTurn(sessionId, {
            userIntention,
            route: st.sub_task || st.intent || "career",
            intentSummary: `LangGraph completed (${st.intent || "career"} / ${st.sub_task || "done"})`,
            replySnippet: st.final_response || "",
            toolsUsed: (st.trace || []).map((t) => t.node).filter(Boolean),
            jobsFound: st.matched_jobs || [],
        });

        // Intelligent Memory Persistence: score & deduplicate high-signal career facts into LTM
        if (st.skill_gaps?.top_missing_skills?.length) {
            const topGaps = st.skill_gaps.top_missing_skills.slice(0, 5).map((m) => m.skill).join(", ");
            recordCareerMemory({
                userId,
                sessionId,
                category: "skill_gap",
                text: `Skill gap analysis (${st.skill_gaps.coverage_pct}% coverage for ${st.parsed_jd?.title || st.merged_profile?.target_roles?.[0] || "target role"}): missing ${topGaps}.`,
                metadata: { coverage_pct: st.skill_gaps.coverage_pct },
            });
        }
        if (st.improvement_plan?.strategy_summary) {
            recordCareerMemory({
                userId,
                sessionId,
                category: "study_plan",
                text: `${st.improvement_plan.estimated_weeks}-week study plan for ${st.improvement_plan.target_role}: ${st.improvement_plan.strategy_summary}`,
            });
        }
        if (st.goal_spec?.constraints) {
            const c = st.goal_spec.constraints;
            const prefBits = [];
            if (c.work_type) prefBits.push(`work_type=${c.work_type}`);
            if (c.location) prefBits.push(`location=${c.location}`);
            if (c.salary_min) prefBits.push(`salary_min=${c.salary_min}`);
            if (c.excluded_keywords?.length) prefBits.push(`exclude=${c.excluded_keywords.join(",")}`);
            if (c.target_companies?.length) prefBits.push(`companies=${c.target_companies.join(",")}`);
            if (prefBits.length > 0) {
                recordCareerMemory({
                    userId,
                    sessionId,
                    category: "preference",
                    text: `User job search preferences: ${prefBits.join("; ")}.`,
                });
            }
        }
        if (st.hr_message_sent && st.hr_message_draft) {
            recordCareerMemory({
                userId,
                sessionId,
                category: "outreach",
                text: `Sent HR outreach to ${st.hr_message_draft.recipient_name} (@${st.hr_message_draft.recipient_username}) at ${st.hr_message_draft.company} for ${st.hr_message_draft.job_title}.`,
                importance: 0.85,
            });
        }

        const totalMs = Date.now() - startTime;
        const matchedJobs = st.matched_jobs || [];

        return {
            success: st.last_status !== "error" || Boolean(st.final_response),
            pipeline: "LangGraph-Loop-CareerGraph",
            thread_id: threadId,
            user_intention: userIntention,
            intent_analysis: {
                intent: st.intent || "career",
                route: st.sub_task || st.intent || "career",
            },
            graph_state: st,
            memory: {
                user_id: userId,
                session_id: sessionId,
                long_term_used: longTermUsed,
                long_term_saved: longTermSaved,
                short_term_turns: shortTermAfter.recent_turns.length,
                session_summary: shortTermAfter.session_summary,
                saved_interests: longTermAfter?.interests || [],
            },
            react_trace: st.trace || [],
            agent1_cv_analyzer: {
                agent_name: "cv_analyzer",
                summary: longTermUsed
                    ? `Loaded saved profile from Long-Term Memory (${st.merged_profile?.full_name || "Candidate"})`
                    : st.merged_profile
                        ? `Profile analyzed (${st.merged_profile.full_name})`
                        : "Skipped",
                extracted_profile: st.merged_profile || buildFallbackProfileFromQuery(userIntention),
                metadata: { mode: longTermUsed ? "long_term_memory" : "langgraph", duration_ms: 0 },
            },
            agent2_linkedin_mcp: {
                agent_name: "linkedin_mcp_server",
                tools_called: matchedJobs.length > 0 && !st.parsed_jd
                    ? [{ tool: "search_jobs", result_summary: `Found ${matchedJobs.length} matching LinkedIn jobs` }]
                    : [],
                raw_tool_outputs: matchedJobs.length > 0 && !st.parsed_jd
                    ? [{ tool: "search_jobs", output: { jobs: matchedJobs } }]
                    : [],
                metadata: { step_count: st.step_count || 0 },
            },
            final_reply: st.final_response || "",
            timing: { intent_ms: 0, agent1_ms: 0, agent2_ms: 0, total_ms: totalMs },
        };
    },
    { name: "CareerGraph-Unified-Runner", run_type: "chain" }
);

// ============================================================================
// 6. EXPRESS API ROUTER (Mounted at /api/orchestrator in server.js)
// ============================================================================

router.get("/routes", async (req, res) => {
    try {
        const { tools } = await getLinkedInMCPClient();
        res.json({
            application: "job_prepared (Unified LangGraph Career Assistant)",
            graph_file: "career_graph.js",
            memory_tiers: ["short_term_summary_buffer", "long_term_compact_profile"],
            agents: [
                { id: "orchestrator", name: "Orchestrator (Intent + Memory-Skip Router)" },
                { id: "profile_analyzer_agent", name: "Profile Analyzer (cv_analyzer || linkedin_profile_analyzer -> profile_merger)" },
                { id: "jd_analyzer_agent", name: "Job Description Analyzer" },
                { id: "job_search_agent", name: "Job Search & Outreach Agent (linkedin_mcp_server)", mcp_tools_count: tools.length, mcp_tools: tools.map((t) => t.name) },
                { id: "gap_find_agent", name: "Skill Gap Analyzer" },
                { id: "improvement_agent", name: "Gemini Learning Roadmap Planner" },
                { id: "rag_web_search_agent", name: "RAG & Web Search Agent" },
                { id: "response_agent", name: "Final Response Synthesizer" },
            ],
        });
    } catch (error) {
        res.status(500).json({ error: error.message });
    }
});

router.get("/gateway/status", (_req, res) => {
    res.json({
        success: true,
        ...modelGateway.getStatus(),
    });
});

router.get("/memory", (req, res) => {
    const userId = req.query.userId || req.query.user_id || "default_user";
    const sessionId = req.query.sessionId || req.query.session_id || "default_session";
    res.json({
        user_id: userId,
        session_id: sessionId,
        compact_context: getCompactMemoryContext(userId, sessionId),
        short_term: getShortTermMemory(sessionId),
        long_term: getLongTermProfile(userId),
        top_memories: getTopCareerMemories(userId, 10),
    });
});

router.get("/memory/recall", (req, res) => {
    const userId = req.query.userId || req.query.user_id || "default_user";
    const sessionId = req.query.sessionId || req.query.session_id || null;
    const query = String(req.query.query || req.query.q || "").trim();
    const category = req.query.category || null;
    const topK = Math.min(20, Math.max(1, Number(req.query.topK || req.query.top_k || 5)));
    const memories = recallRelevantMemories({ userId, query, sessionId, category, topK });
    res.json({ success: true, user_id: userId, query, count: memories.length, memories });
});

router.post("/memory/promote", (req, res) => {
    const { user_id, userId = user_id || "default_user", session_id, sessionId = session_id || "default_session", min_importance = 0.35 } = req.body || {};
    const promotedId = promoteSessionMemory({ sessionId, userId, minImportance: Number(min_importance) });
    res.json({ success: true, promoted: Boolean(promotedId), ltm_id: promotedId });
});

router.post("/memory/interests", (req, res) => {
    const { user_id, userId = user_id || "default_user", interests = [], skills = [], location = "" } = req.body;
    const updated = updateLongTermInterests(userId, { interests, skills, location });
    res.json({ success: true, user_id: userId, long_term: updated });
});

router.delete("/memory", (req, res) => {
    const userId = req.query.userId || req.query.user_id || "default_user";
    const sessionId = req.query.sessionId || req.query.session_id || "default_session";
    const scope = String(req.query.scope || "all").toLowerCase();
    const results = {};
    if (scope === "all" || scope === "short") results.short_term = clearShortTermMemory(sessionId);
    if (scope === "all" || scope === "long") results.long_term = clearLongTermProfile(userId);
    res.json({ success: true, cleared: results });
});

router.post("/intent", async (req, res) => {
    try {
        const {
            user_id,
            userId = user_id || "default_user",
            session_id,
            sessionId = session_id || "default_session",
            intention,
            message,
            userIntention = intention || message || "",
            has_cv = false,
            hasCVInput = Boolean(has_cv || req.body.cvText || req.body.cv_text || req.body.fileBase64 || req.body.file_base64),
        } = req.body;

        const result = await detectIntent({
            userIntention,
            hasCVInput,
            shortTermMemory: getShortTermMemory(sessionId),
            longTermProfile: getLongTermProfile(userId),
        });
        res.json(result);
    } catch (error) {
        res.status(500).json({ error: error.message });
    }
});

router.post("/cv-analyze", async (req, res) => {
    try {
        const {
            user_id,
            userId = user_id || "default_user",
            cv_text,
            cvText = cv_text,
            file_path,
            filePath = file_path,
            file_base64,
            fileBase64 = file_base64,
            filename = "resume.pdf",
            mime_type,
            mimeType = mime_type,
            task_instruction = "",
            interests = [],
        } = req.body;

        const result = await runCVAnalyzerAgent({
            cvText,
            filePath,
            fileBase64,
            filename,
            mimeType,
            taskInstruction: task_instruction,
        });

        if (result.status === "success" && result.structured_output?.cv_profile) {
            saveLongTermProfile(userId, result.structured_output.cv_profile, {
                interests,
                userIntention: task_instruction,
            });
        }

        res.status(result.status === "success" ? 200 : 400).json(result);
    } catch (error) {
        res.status(500).json({ error: error.message });
    }
});

async function handleAutoOrchestrate(req, res) {
    try {
        const {
            user_id,
            userId = user_id || "default_user",
            session_id,
            sessionId = session_id || "default_session",
            cv_text,
            cvText = cv_text,
            file_path,
            filePath = file_path,
            file_base64,
            fileBase64 = file_base64,
            filename = "resume.pdf",
            mime_type,
            mimeType = mime_type,
            linkedin_username,
            linkedinUsername = linkedin_username || "",
            job_description,
            jobDescription = job_description || "",
            interests = [],
            wants_gap_analysis,
            wantsGapAnalysis = Boolean(wants_gap_analysis),
            wants_improvement_plan,
            wantsImprovementPlan = Boolean(wants_improvement_plan),
            wants_hr_outreach,
            wantsHrOutreach = Boolean(wants_hr_outreach),
            hr_message_approved,
            hrMessageApproved = Boolean(hr_message_approved),
            intention,
            userIntention = intention || req.body.message || req.body.ticket || DEFAULT_INTENTION,
        } = req.body;

        const result = await runAutoReActOrchestrator({
            userId,
            sessionId,
            cvText,
            filePath,
            fileBase64,
            filename,
            mimeType,
            linkedinUsername,
            jobDescription,
            interests,
            wantsGapAnalysis,
            wantsImprovementPlan,
            wantsHrOutreach,
            hrMessageApproved,
            userIntention,
        });
        res.status(result.success ? 200 : 400).json(result);
    } catch (error) {
        console.error("[CareerGraph API Error]:", error);
        res.status(500).json({ error: error.message });
    }
}

router.post("/cv-linkedin", handleAutoOrchestrate);
router.post("/auto", handleAutoOrchestrate);
router.post("/pipeline", handleAutoOrchestrate);

router.post("/graph/start", async (req, res) => {
    try {
        const {
            thread_id,
            threadId = thread_id || `thread_${Date.now()}`,
            user_id,
            userId = user_id || "default_user",
            session_id,
            sessionId = session_id || "default_session",
            cv_text,
            cvText = cv_text,
            file_path,
            filePath = file_path,
            file_base64,
            fileBase64 = file_base64,
            filename = "resume.pdf",
            mime_type,
            mimeType = mime_type,
            linkedin_username,
            linkedinUsername = linkedin_username || "",
            job_description,
            jobDescription = job_description || "",
            interests = [],
            intention,
            userQuery = intention || req.body.message || req.body.user_query || DEFAULT_INTENTION,
        } = req.body;

        const out = await startCareerGraph({
            threadId,
            userQuery,
            jobDescription,
            userId,
            sessionId,
            cvInput: { cvText, filePath, fileBase64, filename, mimeType },
            linkedinUsername,
            interests,
        });
        res.json({ success: true, ...out });
    } catch (error) {
        console.error("[LangGraph Start Error]:", error);
        res.status(500).json({ success: false, error: error.message });
    }
});

router.post("/graph/resume", async (req, res) => {
    try {
        const { thread_id, threadId = thread_id, resume } = req.body;
        if (!threadId) {
            return res.status(400).json({ success: false, error: "thread_id is required to resume." });
        }
        const out = await resumeCareerGraph({ threadId, resumeValue: resume });
        res.json({ success: true, ...out });
    } catch (error) {
        console.error("[LangGraph Resume Error]:", error);
        res.status(500).json({ success: false, error: error.message });
    }
});

export {
    router,
    detectIntent as runIntentAgent,
    runLinkedInMCPAgent,
    runAutoReActOrchestrator as runCVToLinkedInPipeline,
};
export default router;
