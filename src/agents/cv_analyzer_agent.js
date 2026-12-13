/**
 * Agent 1: CV Analyzer Agent (cv_analyzer)
 *
 * Online Gemini-powered CV & Resume Skill Extractor:
 * - Reads raw CV text or files (.txt, .md, .docx, .pdf — including native multimodal PDF inlineData)
 * - Uses Gemini LLM (with automatic 429/503 retry) to extract a structured CVProfile:
 *   skills (languages, frameworks_libraries, databases, cloud_devops, tools_other, soft_skills),
 *   all_technical_skills, seniority_level, target_roles, linkedin_search_keywords, experience, education, projects.
 * - Uses ZERO MCP tools (strict separation of concerns).
 */

import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";
import zlib from "zlib";
import { GoogleGenAI } from "@google/genai";
import dotenv from "dotenv";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
dotenv.config({ path: path.join(__dirname, "..", "..", ".env") });

import { withLangSmithTrace } from "../config/langsmith_config.js";

const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
const GEMINI_MODEL = process.env.GEMINI_MODEL || "gemini-3.5-flash-lite";

export const CV_EXTRACTION_SYSTEM_PROMPT = `You are Agent 1: CV Analyzer Agent in a multi-agent LinkedIn career assistant pipeline.
Your ONLY job is to analyze the candidate's CV/Resume and return a single valid JSON object matching the exact schema below. Do NOT include markdown fences, commentary, or extra keys.

Schema:
{
  "full_name": "string",
  "email": "string",
  "phone": "string",
  "location": "string",
  "linkedin_url": "string",
  "github_url": "string",
  "summary": "2-3 sentence professional summary of the candidate",
  "seniority_level": "intern | junior | mid | senior | lead | unknown",
  "years_of_experience": 0.0,
  "skills": {
    "languages": ["..."],
    "frameworks_libraries": ["..."],
    "databases": ["..."],
    "cloud_devops": ["..."],
    "tools_other": ["..."],
    "soft_skills": ["..."]
  },
  "education": [
    {
      "degree": "string",
      "institution": "string",
      "field_of_study": "string",
      "graduation_year": "string",
      "grade": "string"
    }
  ],
  "experience": [
    {
      "title": "string",
      "company": "string",
      "duration": "string",
      "highlights": ["..."]
    }
  ],
  "projects": [
    {
      "name": "string",
      "description": "string",
      "technologies": ["..."]
    }
  ],
  "target_roles": ["3-6 realistic LinkedIn job titles for this candidate"],
  "linkedin_search_keywords": ["5-10 high-signal LinkedIn search keywords/phrases for Agent 2"],
  "strengths": ["3-5 standout strengths from the CV"],
  "improvement_suggestions": ["2-4 actionable CV or LinkedIn profile improvements"]
}

Rules:
- Extract BOTH explicitly listed skills AND skills clearly demonstrated in experience/projects.
- Never fabricate employers, degrees, or metrics not present in the CV.
- Output ONLY raw JSON.`;

/**
 * Extract readable text preview from a PDF, DOCX, TXT, or MD buffer
 */
export function extractTextFromBuffer(buffer, filename = "resume.pdf") {
    if (!buffer || buffer.length === 0) return "";
    const ext = path.extname(filename).toLowerCase();

    if (ext === ".txt" || ext === ".md" || ext === ".markdown") {
        return buffer.toString("utf-8").trim();
    }

    if (ext === ".docx") {
        const rawStr = buffer.toString("latin1");
        const xmlMatches = rawStr.match(/<w:t[^>]*>([^<]+)<\/w:t>/g);
        if (xmlMatches && xmlMatches.length > 0) {
            return xmlMatches.map((m) => m.replace(/<[^>]+>/g, "")).join(" ").trim();
        }
    }

    const rawLatin = buffer.toString("latin1");
    const collected = [];
    const streamRegex = /stream[\r\n]+([\s\S]*?)[\r\n]+endstream/g;
    let match;
    while ((match = streamRegex.exec(rawLatin)) !== null) {
        try {
            const compressed = Buffer.from(match[1], "latin1");
            const inflated = zlib.inflateSync(compressed).toString("latin1");
            const textOps = inflated.match(/\(([^()\\]|\\.)*\)\s*Tj|\[([\s\S]*?)\]\s*TJ/g) || [];
            for (const op of textOps) {
                const literals = op.match(/\(([^()\\]|\\.)*\)/g) || [];
                const line = literals
                    .map((lit) => lit.slice(1, -1).replace(/\\([()\\])/g, "$1"))
                    .join("");
                if (line.trim()) collected.push(line.trim());
            }
        } catch (_) {
            // Non-zlib stream (e.g. image stream), skip
        }
    }

    if (collected.length < 5) {
        const plainLiterals = rawLatin.match(/\(([A-Za-z0-9@._+,\-:;/\s]{3,})\)/g) || [];
        for (const lit of plainLiterals) {
            collected.push(lit.slice(1, -1));
        }
    }

    const joined = collected.join("\n").replace(/\s+/g, " ").trim();
    if (joined.length >= 20) return joined;

    return buffer
        .toString("utf-8")
        .replace(/[^\x20-\x7E\n\r]/g, " ")
        .replace(/\s+/g, " ")
        .trim();
}

export function extractTextFromCVFile(filePath) {
    const resolved = path.resolve(filePath);
    if (!fs.existsSync(resolved)) {
        throw new Error(`CV file not found: ${resolved}`);
    }
    const data = fs.readFileSync(resolved);
    return extractTextFromBuffer(data, resolved);
}

function getAllTechnicalSkills(skills = {}) {
    const seen = new Set();
    const merged = [];
    const groups = [
        skills.languages || [],
        skills.frameworks_libraries || [],
        skills.databases || [],
        skills.cloud_devops || [],
        skills.tools_other || [],
    ];
    for (const group of groups) {
        for (const item of group) {
            const trimmed = String(item || "").trim();
            const key = trimmed.toLowerCase();
            if (key && !seen.has(key)) {
                seen.add(key);
                merged.push(trimmed);
            }
        }
    }
    return merged;
}

/**
 * Agent 1 Main Execution Function (Online Gemini LLM)
 */
export const runCVAnalyzerAgent = withLangSmithTrace(
    async function runCVAnalyzerAgent({
        cvText = "",
        filePath = "",
        fileBase64 = "",
        filename = "resume.pdf",
        mimeType = "",
        taskInstruction = "Extract candidate skills, target roles, and LinkedIn search keywords for Agent 2.",
    }) {
        const startTime = Date.now();
        let rawText = String(cvText || "").trim();
        let pdfBuffer = null;

        if (fileBase64) {
            const cleanBase64 = String(fileBase64).replace(/^data:[^;]+;base64,/, "");
            pdfBuffer = Buffer.from(cleanBase64, "base64");
            if (!rawText) {
                rawText = extractTextFromBuffer(pdfBuffer, filename);
            }
        } else if (!rawText && filePath) {
            const resolved = path.resolve(filePath);
            if (fs.existsSync(resolved)) {
                pdfBuffer = fs.readFileSync(resolved);
                filename = path.basename(resolved);
                rawText = extractTextFromBuffer(pdfBuffer, filename);
            }
        }

        if (!rawText && !pdfBuffer) {
            return {
                agent_name: "cv_analyzer",
                status: "error",
                summary: "No CV input provided. Upload a PDF/DOCX/TXT file or supply 'cvText'.",
                errors: ["Missing CV input."],
            };
        }

        if (!process.env.GEMINI_API_KEY) {
            return {
                agent_name: "cv_analyzer",
                status: "error",
                summary: "GEMINI_API_KEY is not configured. Online CV analysis requires a valid Gemini API key.",
                errors: ["Missing GEMINI_API_KEY."],
            };
        }

        const isPdf =
            mimeType === "application/pdf" ||
            String(filename || "").toLowerCase().endsWith(".pdf");

        const userParts = [];
        if (isPdf && pdfBuffer) {
            userParts.push({
                inlineData: {
                    mimeType: "application/pdf",
                    data: pdfBuffer.toString("base64"),
                },
            });
            userParts.push({
                text: `Task focus: ${taskInstruction}\n\nAnalyze the attached PDF CV/Resume document thoroughly and extract the complete JSON profile.${
                    rawText.length > 30 ? `\n\nExtracted text preview:\n${rawText.slice(0, 8000)}` : ""
                }`,
            });
        } else {
            userParts.push({
                text: `Task focus: ${taskInstruction}\n\n--- BEGIN CV TEXT ---\n${rawText.slice(0, 20000)}\n--- END CV TEXT ---`,
            });
        }

        let parsed = null;
        let lastErr = null;
        for (let attempt = 1; attempt <= 2; attempt++) {
            try {
                const response = await ai.models.generateContent({
                    model: GEMINI_MODEL,
                    contents: [{ role: "user", parts: userParts }],
                    config: {
                        systemInstruction: CV_EXTRACTION_SYSTEM_PROMPT,
                        temperature: 0.1,
                        responseMimeType: "application/json",
                    },
                });
                const cleaned = (response.text || "")
                    .replace(/^```json\s*/i, "")
                    .replace(/```\s*$/i, "")
                    .trim();
                parsed = JSON.parse(cleaned);
                break;
            } catch (err) {
                lastErr = err;
                const isRetryable =
                    err.message?.includes("429") ||
                    err.message?.includes("RESOURCE_EXHAUSTED") ||
                    err.message?.includes("503");
                if (isRetryable && attempt < 2) {
                    console.warn(`⚠️ [Agent 1: CV Analyzer] Gemini rate-limited. Retrying in 2s...`);
                    await new Promise((r) => setTimeout(r, 2000));
                    continue;
                }
                break;
            }
        }

        if (!parsed) {
            return {
                agent_name: "cv_analyzer",
                status: "error",
                summary: `Gemini CV extraction failed: ${lastErr?.message || "Invalid JSON response"}`,
                errors: [lastErr?.message || "Gemini CV extraction failed"],
            };
        }

        const skills = {
            languages: parsed.skills?.languages || [],
            frameworks_libraries: parsed.skills?.frameworks_libraries || [],
            databases: parsed.skills?.databases || [],
            cloud_devops: parsed.skills?.cloud_devops || [],
            tools_other: parsed.skills?.tools_other || [],
            soft_skills: parsed.skills?.soft_skills || [],
        };
        const allTech = getAllTechnicalSkills(skills);
        const targetRoles =
            Array.isArray(parsed.target_roles) && parsed.target_roles.length > 0
                ? parsed.target_roles
                : ["Software Engineer"];

        const finalProfile = {
            full_name: parsed.full_name || "Candidate",
            email: parsed.email || "",
            phone: parsed.phone || "",
            location: parsed.location || "Remote",
            linkedin_url: parsed.linkedin_url || "",
            github_url: parsed.github_url || "",
            summary: parsed.summary || "",
            seniority_level: parsed.seniority_level || "mid",
            years_of_experience: parsed.years_of_experience ?? 0,
            skills,
            all_technical_skills: allTech,
            education: Array.isArray(parsed.education) ? parsed.education : [],
            experience: Array.isArray(parsed.experience) ? parsed.experience : [],
            projects: Array.isArray(parsed.projects) ? parsed.projects : [],
            target_roles: targetRoles,
            linkedin_search_keywords:
                Array.isArray(parsed.linkedin_search_keywords) && parsed.linkedin_search_keywords.length > 0
                    ? parsed.linkedin_search_keywords
                    : [...targetRoles.slice(0, 2), ...allTech.slice(0, 5)],
            strengths: Array.isArray(parsed.strengths) ? parsed.strengths : [],
            improvement_suggestions: Array.isArray(parsed.improvement_suggestions)
                ? parsed.improvement_suggestions
                : [],
        };

        const summary = `Analyzed CV for ${finalProfile.full_name} (${finalProfile.seniority_level}) — extracted ${finalProfile.all_technical_skills.length} technical skills [${finalProfile.all_technical_skills.slice(0, 6).join(", ")}], ${finalProfile.target_roles.length} target roles [${finalProfile.target_roles.slice(0, 3).join(", ")}], and ${finalProfile.linkedin_search_keywords.length} LinkedIn search keywords.`;

        return {
            agent_name: "cv_analyzer",
            status: "success",
            structured_output: {
                cv_profile: finalProfile,
            },
            summary,
            metadata: {
                mode: `llm:${GEMINI_MODEL}`,
                raw_text_chars: rawText.length,
                duration_ms: Date.now() - startTime,
            },
        };
    },
    {
        name: "Agent-1: CV-Analyzer (cv_analyzer)",
        run_type: "chain",
        metadata: { agent_number: 1, role: "cv_analyzer", uses_mcp_tools: false },
    }
);
