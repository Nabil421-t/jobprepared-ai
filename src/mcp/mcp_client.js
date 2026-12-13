/**
 * Dedicated MCP Client Manager for LinkedIn MCP Server (mcp_client.js)
 *
 * Spawns and manages the Stdio connection to `linkedin_mcp_server.mjs`
 * (or optional Python Playwright `linkedin-mcp-server` when LINKEDIN_MCP_MODE=python_browser).
 */

import path from "path";
import { fileURLToPath } from "url";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

let cachedLinkedInClient = null;

/**
 * Connect to (or retrieve cached) LinkedIn MCP Server client & tool schemas
 */
export async function getLinkedInMCPClient() {
    if (cachedLinkedInClient) {
        return cachedLinkedInClient;
    }

    const scriptPath = path.join(__dirname, "linkedin_mcp_server.mjs");
    const usePythonBrowser = process.env.LINKEDIN_MCP_MODE === "python_browser";

    const transport = new StdioClientTransport(
        usePythonBrowser
            ? {
                  command: process.env.LINKEDIN_PYTHON_BIN || "uvx",
                  args: process.env.LINKEDIN_PYTHON_ARGS
                      ? process.env.LINKEDIN_PYTHON_ARGS.split(" ")
                      : ["linkedin-mcp-server", "--transport", "stdio"],
                  env: { ...process.env },
              }
            : {
                  command: process.execPath,
                  args: [scriptPath],
                  env: { ...process.env },
              }
    );

    const client = new Client(
        { name: "job_prepared_linkedin_mcp_client", version: "1.0.0" },
        { capabilities: {} }
    );

    await client.connect(transport);
    const { tools } = await client.listTools();

    console.log(
        `[MCP Client] Connected to LinkedIn MCP Server (${tools.length} tools: ${tools
            .map((t) => t.name)
            .join(", ")})`
    );

    cachedLinkedInClient = { client, tools, transport };
    return cachedLinkedInClient;
}

/**
 * Compatibility helper used by router_orchestrator / role pipeline
 */
export async function getSpecialistClient(routeKey = "LINKEDIN") {
    if (routeKey !== "LINKEDIN") {
        throw new Error(`job_prepared MCP client only manages LINKEDIN route (requested: ${routeKey})`);
    }
    return await getLinkedInMCPClient();
}

/**
 * Close the active MCP client connection cleanly
 */
export async function closeLinkedInMCPClient() {
    if (cachedLinkedInClient?.client) {
        try {
            await cachedLinkedInClient.client.close();
        } catch (_) {}
        cachedLinkedInClient = null;
    }
}
