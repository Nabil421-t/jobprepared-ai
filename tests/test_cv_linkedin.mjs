/**
 * End-to-End Verification Script for job_prepared/ (job_prepared/test_cv_linkedin.mjs)
 *
 * Tests:
 *   1. Agent 1 (cv_analyzer) extracting skills & target roles from Nabil_CV.pdf
 *   2. State Handoff (cvProfile) from Agent 1 -> Agent 2 (linkedin_mcp_server)
 *   3. Agent 2 connecting via mcp_client.js to linkedin_mcp_server.mjs and fetching real live LinkedIn jobs
 */

import path from "path";
import { fileURLToPath } from "url";
import { runAutoReActOrchestrator } from "../src/graph/career_graph.js";
import { closeLinkedInMCPClient } from "../src/mcp/mcp_client.js";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

async function runVerification() {
    console.log("🧪 [job_prepared Verification] Testing PDF CV -> Agent 1 -> Agent 2 Live LinkedIn MCP...");

    const pdfPath = path.join(__dirname, "fixtures", "Nabil_CV.pdf");
    const result = await runAutoReActOrchestrator({
        filePath: pdfPath,
        userIntention: "Extract my CV skills and find real matching Software Engineer jobs on LinkedIn.",
        useLLMForCV: true,
    });

    if (!result.success) {
        console.error("❌ Pipeline Failed:", result.error);
        process.exit(1);
    }

    const p = result.agent1_cv_analyzer.extracted_profile;
    console.log(`\n✅ Agent 1 Extracted (${p.all_technical_skills.length} skills):`, p.all_technical_skills.join(", "));
    console.log(`✅ Agent 1 Target Roles:`, p.target_roles.join(", "));
    console.log(
        `✅ Agent 2 Executed ${result.agent2_linkedin_mcp.tools_called.length} MCP Tools:`,
        result.agent2_linkedin_mcp.tools_called.map((t) => `${t.tool} -> ${t.result_summary}`).join(" | ")
    );

    const searchCall = result.agent2_linkedin_mcp.raw_tool_outputs.find((t) => t.tool === "search_jobs");
    const jobs = searchCall?.output?.jobs || [];
    console.log(`\n📋 Top Matching LinkedIn Jobs Returned (${jobs.length}):`);
    for (const j of jobs.slice(0, 3)) {
        console.log(`   • [${j.job_id}] ${j.title} @ ${j.company} (${j.location}) — ${j.url}`);
    }

    await closeLinkedInMCPClient();
    process.exit(0);
}

runVerification().catch((err) => {
    console.error("❌ Verification Error:", err);
    process.exit(1);
});
