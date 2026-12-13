/**
 * Standalone Express Server for CV-to-LinkedIn 2-Agent Application (job_prepared/server.js)
 *
 * Usage:
 *   cd job_prepared
 *   node server.js
 *
 * Opens Web UI at:
 *   - http://localhost:3002/
 *   - http://localhost:3002/cv-linkedin
 */

import path from "path";
import { fileURLToPath } from "url";
import express from "express";
import cors from "cors";
import dotenv from "dotenv";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// Load .env from job_prepared/ or parent root directory
dotenv.config({ path: path.join(__dirname, ".env") });
dotenv.config({ path: path.join(__dirname, "..", ".env") });

import careerGraphRouter from "./src/graph/career_graph.js";
import { getLinkedInMCPClient } from "./src/mcp/mcp_client.js";

const app = express();
const PORT = Number(process.env.JOB_PREPARED_PORT || process.env.PORT || 3002);

app.use(cors());
app.use(express.json({ limit: "25mb" }));
app.use(express.urlencoded({ extended: true, limit: "25mb" }));
app.use(express.static(path.join(__dirname, "public")));

// Serve the CV-to-LinkedIn Web UI at both / and /cv-linkedin
app.get(["/", "/cv-linkedin"], (req, res) => {
    res.sendFile(path.join(__dirname, "public", "cv-linkedin.html"));
});

// Mount all Orchestrator API endpoints (/api/orchestrator/cv-linkedin, /cv-analyze, /pipeline, /routes)
app.use("/api/orchestrator", careerGraphRouter);

app.listen(PORT, async () => {
    console.log(`\n==================================================================`);
    console.log(`🚀 [job_prepared] CV-to-LinkedIn 2-Agent Server Running!`);
    console.log(`🌐 Web UI      : http://localhost:${PORT}/cv-linkedin`);
    console.log(`🔌 API Endpoint: http://localhost:${PORT}/api/orchestrator/cv-linkedin`);
    console.log(`==================================================================\n`);

    try {
        await getLinkedInMCPClient();
    } catch (err) {
        console.warn(`⚠️ [MCP Client Warmup Warning]:`, err.message);
    }
});
