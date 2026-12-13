/**
 * Agent 2: Autonomous LinkedIn MCP Agent (job_prepared/cv_linkedin_pipeline.js)
 *
 * Receives a structured CVProfile (from Agent 1 / orchestrator.js) + User's Intention,
 * connects to the LinkedIn MCP Server via mcp_client.js, and autonomously selects and
 * executes LinkedIn MCP tools via Gemini functionDeclarations with Multi-Turn Parallel
 * Execution (Promise.all) & Self-Correction Error Recovery Loop.
 */

import path from "path";
import { fileURLToPath } from "url";
import { GoogleGenAI } from "@google/genai";
import dotenv from "dotenv";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
dotenv.config({ path: path.join(__dirname, "..", "..", ".env") });
dotenv.config({ path: path.join(__dirname, "..", "..", "..", ".env") });

import { getLinkedInMCPClient } from "../mcp/mcp_client.js";
import { withLangSmithTrace } from "../config/langsmith_config.js";

const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
const GEMINI_MODEL = process.env.GEMINI_MODEL || "gemini-3.5-flash-lite";

/**
 * Resilient Gemini invocation with LangSmith tracing & automatic 429 retry
 */
const invokeAgent2LLMTraced = withLangSmithTrace(
    async function invokeAgent2LLM(params) {
        for (let attempt = 1; attempt <= 3; attempt++) {
            try {
                return await ai.models.generateContent(params);
            } catch (err) {
                const isRateLimit =
                    err.message?.includes("429") ||
                    err.message?.includes("RESOURCE_EXHAUSTED") ||
                    err.message?.includes("503");
                if (isRateLimit && attempt < 3) {
                    console.warn(`⚠️ [Agent 2 Gemini Rate Limit]. Retrying (${attempt}/3) in 2.5s...`);
                    await new Promise((r) => setTimeout(r, 2500));
                    continue;
                }
                throw err;
            }
        }
    },
    {
        name: `Agent-2-Gemini-Tool-Caller (${GEMINI_MODEL})`,
        run_type: "llm",
        metadata: { provider: "google-genai", model: GEMINI_MODEL },
    }
);

/**
 * Agent 2: Autonomous LinkedIn MCP Agent (Traced in LangSmith as Agent-2: LinkedIn-MCP-Server)
 */
export const runLinkedInMCPAgent = withLangSmithTrace(
    async function runLinkedInMCPAgent({
        cvProfile,
        userIntention = "Find matching LinkedIn jobs, target companies, and HR recruiters based on my CV skills.",
    }) {
        const startTime = Date.now();
        const { client, tools } = await getLinkedInMCPClient();

        // 1. Convert all 12 LinkedIn MCP tools into Gemini functionDeclarations
        const functionDeclarations = tools.map((t) => ({
            name: t.name,
            description: t.description,
            parameters: t.inputSchema,
        }));
        const allowedToolNames = new Set(tools.map((t) => t.name));

        const topRoles = (cvProfile.target_roles || ["Software Engineer"]).slice(0, 3);
        const topSkills = (cvProfile.all_technical_skills || []).slice(0, 8);
        const searchKeywords = `${topRoles[0]} ${topSkills.slice(0, 5).join(" ")}`.trim();

        const executedTools = [];

        console.log(`\n🔗 [Agent 2: Autonomous LinkedIn MCP Agent] Received CV Profile from Agent 1:`);
        console.log(`   • Candidate    : ${cvProfile.full_name} (${cvProfile.seniority_level})`);
        console.log(`   • Extracted Skills (${topSkills.length}): ${topSkills.join(", ")}`);
        console.log(`   • Target Roles : ${topRoles.join(", ")}`);
        console.log(`   • MCP Tools Bound: ${functionDeclarations.length} tools (${tools.map((t) => t.name).join(", ")})`);
        console.log(`   • User Intent  : "${userIntention}"`);

        async function callLinkedInTool(toolName, toolArgs) {
            if (!allowedToolNames.has(toolName)) {
                throw new Error(`Security Violation: Agent 2 attempted unknown LinkedIn tool '${toolName}'`);
            }
            console.log(`  🛠️  [Agent 2 -> LinkedIn MCP] Autonomous Tool Call: '${toolName}'`, toolArgs);
            const tracedCall = withLangSmithTrace(
                async (args) =>
                    await client.callTool({
                        name: toolName,
                        arguments: args || {},
                    }),
                {
                    name: `MCP-Tool: ${toolName}`,
                    run_type: "tool",
                    metadata: { agent: "Agent-2-LinkedIn-MCP", toolName },
                }
            );

            const res = await tracedCall(toolArgs);
            const outputText = res.content?.[0]?.text || JSON.stringify(res);
            let parsedOutput = outputText;
            try {
                parsedOutput = JSON.parse(outputText);
            } catch (_) { }

            executedTools.push({
                agent: "linkedin_mcp_server",
                tool: toolName,
                args: toolArgs,
                output: parsedOutput,
            });
            return parsedOutput;
        }

        const systemInstruction = `You are Agent 2: Autonomous LinkedIn MCP Career & Research Specialist.
You receive a structured CV Profile extracted by Agent 1 (cv_analyzer) along with the user's intention.
You have direct access to 12 live LinkedIn MCP tools via function calling:
- Job Tools: search_jobs, get_job_details, get_job_apply_url
- Company & Recruiter Tools: search_companies, get_company_profile, get_company_employees
- People & Profile Tools: search_people, get_person_profile
- Content & Outreach Tools: search_posts, connect_with_person, send_message, get_session_status

EXECUTION RULES:
1. Autonomously choose and call the exact LinkedIn MCP tool(s) that fulfill the User Intention using the candidate's extracted CV skills, target roles, and location.
2. When searching jobs (search_jobs), pass concise keywords combining the candidate's top role and top 2-3 skills (e.g., "${topRoles[0]} ${topSkills.slice(0, 3).join(" ")}"), then call get_job_details on the best matching job_id and get_company_employees on the top company_slug if relevant.
3. Ground your final Markdown response 100% in the real outputs returned by the LinkedIn MCP tools (include real Job IDs, company names, locations, matched skills, clickable LinkedIn URLs, and a tailored outreach message).`;

        const contents = [
            {
                role: "user",
                parts: [
                    {
                        text: `Agent 1 (cv_analyzer) Extracted CV Profile:
${JSON.stringify(
                            {
                                full_name: cvProfile.full_name,
                                seniority_level: cvProfile.seniority_level,
                                location: cvProfile.location || "Bangladesh",
                                all_technical_skills: cvProfile.all_technical_skills,
                                target_roles: cvProfile.target_roles,
                                linkedin_search_keywords: cvProfile.linkedin_search_keywords,
                            },
                            null,
                            2
                        )}

User Intention: "${userIntention}"

Execute the appropriate LinkedIn MCP tools now and provide the grounded career report.`,
                    },
                ],
            },
        ];

        const generateConfig = {
            systemInstruction,
            temperature: 0.1,
            tools: [{ functionDeclarations }],
        };

        let finalReply = "";
        let executionMode = "autonomous_gemini_function_calling";

        try {
            let response = await invokeAgent2LLMTraced({
                model: GEMINI_MODEL,
                contents,
                config: generateConfig,
            });

            // Multi-Turn Parallel Tool Execution & Self-Correction Loop (up to 3 turns)
            const MAX_TOOL_TURNS = 3;
            for (let turn = 0; turn < MAX_TOOL_TURNS; turn++) {
                const candidate = response.candidates?.[0];
                const parts = candidate?.content?.parts || [];
                const toolCalls = parts.filter((p) => p.functionCall).map((p) => p.functionCall);

                if (toolCalls.length === 0) {
                    break;
                }

                contents.push(candidate.content);

                const turnResponses = await Promise.all(
                    toolCalls.map(async (tc) => {
                        let toolResult;
                        try {
                            toolResult = await callLinkedInTool(tc.name, tc.args || {});

                            if (
                                tc.name === "search_jobs" &&
                                Array.isArray(toolResult?.jobs) &&
                                toolResult.jobs.length === 0
                            ) {
                                console.warn(
                                    `  🔄 [Agent 2 Self-Correction Triggered]: 'search_jobs' returned 0 jobs for args ${JSON.stringify(tc.args)}.`
                                );
                                toolResult = {
                                    ...toolResult,
                                    self_correction_required: true,
                                    recovery_hint: `0 jobs matched "${tc.args?.keywords}" in "${tc.args?.location}". Re-reason and call 'search_jobs' again with broader 2-word keywords (e.g. "${topRoles[0]}" or "${topSkills[0]} Developer") and location "Bangladesh" or "Remote".`,
                                };
                            }
                        } catch (toolErr) {
                            console.warn(
                                `  🔄 [Agent 2 Error Recovery Triggered]: Tool '${tc.name}' failed (${toolErr.message}).`
                            );
                            toolResult = {
                                error: toolErr.message,
                                self_correction_required: true,
                                recovery_hint: `Tool '${tc.name}' failed with error: "${toolErr.message}". Inspect your arguments (${JSON.stringify(tc.args)}), fix invalid parameters or pick an alternative LinkedIn MCP tool, and retry in the next turn.`,
                            };
                        }
                        return {
                            functionResponse: {
                                name: tc.name,
                                response: { result: toolResult },
                            },
                        };
                    })
                );

                contents.push({
                    role: "user",
                    parts: turnResponses,
                });

                response = await invokeAgent2LLMTraced({
                    model: GEMINI_MODEL,
                    contents,
                    config: generateConfig,
                });
            }

            finalReply = response.text || "";
        } catch (err) {
            console.warn(`⚠️ [Agent 2 Autonomous LLM Fallback Triggered]:`, err.message);
            executionMode = "fallback_direct_mcp";
        }

        if (executedTools.length === 0 && (executionMode === "fallback_direct_mcp" || !finalReply)) {
            const jobsResult = await callLinkedInTool("search_jobs", {
                keywords: searchKeywords,
                location: cvProfile.location || "Bangladesh",
            });
            const topJobId = jobsResult?.job_ids?.[0];
            if (topJobId) {
                await callLinkedInTool("get_job_details", { job_id: topJobId });
            }
            const topCompanySlug = jobsResult?.jobs?.[0]?.company_slug;
            if (topCompanySlug) {
                await callLinkedInTool("get_company_employees", {
                    company_name: topCompanySlug,
                    keywords: "recruiter",
                });
            }
        }
        return {
            agent_name: "linkedin_mcp_server",
            status: "success",
            execution_mode: executionMode,
            tools_executed: executedTools,
            reply: finalReply,
            metadata: {
                execution_mode: executionMode,
                bound_tools_count: functionDeclarations.length,
                search_keywords_used: searchKeywords,
                total_mcp_tools_called: executedTools.length,
                duration_ms: Date.now() - startTime,
            },
        };
    },
    {
        name: "Agent-2: LinkedIn-MCP-Server (linkedin_mcp_server)",
        run_type: "chain",
        metadata: {
            agent_number: 2,
            role: "linkedin_mcp_server",
            uses_mcp_tools: true,
            architecture: "Autonomous-Gemini-FunctionDeclarations-MultiTurn",
        },
    }
);
