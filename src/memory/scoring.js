/**
 * Career-Aware Importance Scoring & Lightweight Semantic Vectorizer (src/memory/scoring.js)
 *
 * Mirrors `app/memory/scoring.py` from Intelligent-Memory-Management-for-AI-Applications,
 * adapted with `jobprepared-ai` career signals + zero-dependency TF-weighted token/bigram
 * cosine similarity for local deduplication & semantic recall.
 */

const HIGH_IMPORTANCE_KEYWORDS = [
    "cv", "resume", "skill", "skills", "target role", "salary", "remote",
    "missing skill", "skill gap", "coverage", "study plan", "roadmap",
    "recruiter", "hr", "interview", "deadline", "urgent", "important",
    "critical", "prefer", "avoid", "exclude", "must have",
];

const MEDIUM_IMPORTANCE_KEYWORDS = [
    "remember", "note", "follow up", "linkedin", "company", "location",
    "dhaka", "bangladesh", "backend", "frontend", "ai", "python", "node",
    "react", "typescript", "fastapi", "langgraph", "docker", "kubernetes",
    "hybrid", "senior", "junior", "intern", "full-time", "contract",
];

const STOP_WORDS = new Set([
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "to", "of",
    "in", "for", "on", "with", "at", "by", "from", "as", "it", "this", "that",
    "and", "or", "but", "my", "me", "i", "you", "your", "we", "our", "they",
]);

/**
 * Score the importance of a career memory entry in [0.0, 1.0].
 */
export function scoreImportance(text = "", context = {}) {
    const clean = String(text || "").trim();
    if (!clean) return 0.0;

    const lower = clean.toLowerCase();
    let score = 0.1;

    const highMatches = HIGH_IMPORTANCE_KEYWORDS.filter((kw) => lower.includes(kw)).length;
    const mediumMatches = MEDIUM_IMPORTANCE_KEYWORDS.filter((kw) => lower.includes(kw)).length;

    score += Math.min(0.6, highMatches * 0.2);
    score += Math.min(0.3, mediumMatches * 0.08);

    // Length adjustment (fixed order: > 500 checked before > 200)
    if (clean.length > 500) score += 0.15;
    else if (clean.length > 200) score += 0.1;

    // Context adjustments
    if (context.conversation_length > 6) score += 0.1;
    if (context.user_explicitly_asked_to_remember) score += 0.4;
    if (["profile", "preference", "skill_gap", "study_plan"].includes(context.category)) {
        score += 0.2;
    }

    return Number(Math.min(1.0, Math.max(0.0, score)).toFixed(3));
}

/**
 * Tokenize text into normalized unigrams + bigrams for zero-dependency cosine similarity
 */
export function tokenizeForVector(text = "") {
    const words = String(text || "")
        .toLowerCase()
        .replace(/[^a-z0-9+#.\s-]/g, " ")
        .split(/\s+/)
        .filter((w) => w.length >= 2 && !STOP_WORDS.has(w));

    const terms = [...words];
    for (let i = 0; i < words.length - 1; i++) {
        terms.push(`${words[i]}_${words[i + 1]}`);
    }
    return terms;
}

/**
 * Build a sparse normalized term-frequency vector (object map `{ term: weight }`)
 */
export function computeTextVector(text = "") {
    const terms = tokenizeForVector(text);
    if (terms.length === 0) return {};

    const counts = {};
    for (const t of terms) {
        counts[t] = (counts[t] || 0) + 1;
    }

    let normSq = 0;
    for (const val of Object.values(counts)) {
        normSq += val * val;
    }
    const norm = Math.sqrt(normSq) || 1;

    const vec = {};
    for (const [term, val] of Object.entries(counts)) {
        vec[term] = Number((val / norm).toFixed(5));
    }
    return vec;
}

/**
 * Cosine similarity between two sparse normalized vectors in [0.0, 1.0]
 */
export function cosineSimilarity(vecA = {}, vecB = {}) {
    if (!vecA || !vecB) return 0;
    const keysA = Object.keys(vecA);
    const keysB = Object.keys(vecB);
    if (keysA.length === 0 || keysB.length === 0) return 0;

    const [small, large] = keysA.length <= keysB.length ? [vecA, vecB] : [vecB, vecA];
    let dot = 0;
    for (const [term, w] of Object.entries(small)) {
        if (large[term]) dot += w * large[term];
    }
    return Number(Math.min(1.0, Math.max(0.0, dot)).toFixed(4));
}
