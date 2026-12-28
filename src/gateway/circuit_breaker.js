/**
 * Per-Provider Circuit Breaker (src/gateway/circuit_breaker.js)
 *
 * Prevents cascading timeouts and repeated quota errors by tracking consecutive
 * failures per provider (`gemini`, `groq`, `openrouter`, `openai`, `ollama`, `llm_gateway`).
 *
 * States:
 *   - CLOSED    : Healthy; traffic flows normally.
 *   - OPEN      : Tripped after `failureThreshold` consecutive failures; skipped for `cooldownMs`.
 *   - HALF_OPEN : Cooldown elapsed; allows 1 probe request to test recovery.
 */

export class CircuitBreakerRegistry {
    constructor({ failureThreshold = 3, cooldownMs = 60_000 } = {}) {
        this.failureThreshold = failureThreshold;
        this.cooldownMs = cooldownMs;
        this.breakers = new Map();
    }

    _getEntry(providerKey) {
        if (!this.breakers.has(providerKey)) {
            this.breakers.set(providerKey, {
                state: "CLOSED",
                consecutiveFailures: 0,
                totalFailures: 0,
                totalSuccesses: 0,
                lastFailureAt: null,
                lastError: null,
                openedUntil: 0,
            });
        }
        return this.breakers.get(providerKey);
    }

    canExecute(providerKey) {
        const entry = this._getEntry(providerKey);
        if (entry.state === "CLOSED") return true;

        if (entry.state === "OPEN") {
            if (Date.now() >= entry.openedUntil) {
                entry.state = "HALF_OPEN";
                return true;
            }
            return false;
        }

        // HALF_OPEN: allow probe
        return true;
    }

    recordSuccess(providerKey) {
        const entry = this._getEntry(providerKey);
        entry.state = "CLOSED";
        entry.consecutiveFailures = 0;
        entry.openedUntil = 0;
        entry.totalSuccesses += 1;
    }

    recordFailure(providerKey, errorMessage = "Unknown provider error") {
        const entry = this._getEntry(providerKey);
        entry.consecutiveFailures += 1;
        entry.totalFailures += 1;
        entry.lastFailureAt = new Date().toISOString();
        entry.lastError = String(errorMessage || "").slice(0, 260);

        if (entry.state === "HALF_OPEN" || entry.consecutiveFailures >= this.failureThreshold) {
            entry.state = "OPEN";
            entry.openedUntil = Date.now() + this.cooldownMs;
        }
    }

    reset(providerKey = null) {
        if (providerKey) {
            this.breakers.delete(providerKey);
            return;
        }
        this.breakers.clear();
    }

    getSnapshot() {
        const out = {};
        const now = Date.now();
        for (const [key, entry] of this.breakers.entries()) {
            const effectiveState =
                entry.state === "OPEN" && now >= entry.openedUntil ? "HALF_OPEN" : entry.state;
            out[key] = {
                state: effectiveState,
                consecutive_failures: entry.consecutiveFailures,
                total_successes: entry.totalSuccesses,
                total_failures: entry.totalFailures,
                last_failure_at: entry.lastFailureAt,
                last_error: entry.lastError,
                cooldown_remaining_ms:
                    effectiveState === "OPEN" ? Math.max(0, entry.openedUntil - now) : 0,
            };
        }
        return out;
    }
}
