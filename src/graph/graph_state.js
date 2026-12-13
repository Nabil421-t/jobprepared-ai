/**
 * Shared GraphState Schema & State Update Helpers (job_prepared/graph_state.js)
 *
 * Plain JavaScript state container matching the Multi-Agent Career Assistant workflow.
 * Ready to be plugged directly into LangGraph later without changing any tool signatures.
 */

export function createInitialGraphState(overrides = {}) {
    return {
        user_query: "",
        job_description: "",         // optional pasted Job Description text
        intent: "",                  // "career" | "jd_gap" | "research" | "direct"
        cv_profile: null,            // written by cv_analyzer
        linkedin_profile: null,      // written by linkedin_profile_analyzer
        merged_profile: null,        // written by profile_merger
        parsed_jd: null,             // written by jd_analyzer_agent
        matched_jobs: [],            // written by job_search_agent (or jd_analyzer_agent)
        skill_gaps: null,            // written by gap_find_agent
        improvement_plan: null,      // written by improvement_agent
        hr_message_draft: null,      // written by draft_hr_message
        hr_message_approved: false,  // written by human_approval
        hr_message_sent: false,      // written by send_message_agent
        rag_context: null,           // written by rag_web_search_agent
        final_response: "",          // written by response_agent
        trace: [],                   // compact execution log across tools
        ...overrides,
    };
}

/**
 * Returns a new state object with `patch` merged in and a trace entry recorded.
 */
export function updateGraphState(state, patch = {}, sourceNode = "unknown") {
    const nextTrace = [
        ...(state.trace || []),
        {
            node: sourceNode,
            updated_keys: Object.keys(patch),
            timestamp: new Date().toISOString(),
        },
    ];
    return {
        ...state,
        ...patch,
        trace: nextTrace,
    };
}
