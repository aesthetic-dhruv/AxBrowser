package com.akay.core.data.ai

/**
 * A quick-select provider for the agent's model settings. All of these speak the same
 * OpenAI-compatible /chat/completions + /models API shape - only the base URL (and which
 * provider actually needs a key) differs. "custom" is the escape hatch for anything else that's
 * OpenAI-compatible but not one of the hardcoded presets (self-hosted vLLM/LM Studio/Ollama's
 * OpenAI-compat endpoint, Together, Mistral's API, etc.) - just paste its base URL.
 */
data class AiProviderPreset(
    val id: String,
    val displayName: String,
    /** No trailing slash, no /chat/completions or /models suffix. Empty for "custom" - the user
     *  supplies their own. */
    val baseUrl: String,
    /** Whether "fetch models" should filter to $0-priced entries (only OpenRouter's /models
     *  response includes per-model pricing at all) or just list everything the key can see. */
    val filterToFree: Boolean,
    val apiKeyHint: String
)

val AI_PROVIDER_PRESETS = listOf(
    AiProviderPreset(
        id = "openrouter",
        displayName = "OpenRouter",
        baseUrl = "https://openrouter.ai/api/v1",
        filterToFree = true,
        apiKeyHint = "From openrouter.ai/keys - free-tier models available with $0 usage"
    ),
    AiProviderPreset(
        id = "gemini",
        displayName = "Google Gemini",
        baseUrl = "https://generativelanguage.googleapis.com/v1beta/openai",
        filterToFree = false,
        apiKeyHint = "From aistudio.google.com/apikey - free tier available"
    ),
    AiProviderPreset(
        id = "nim",
        displayName = "NVIDIA NIM",
        baseUrl = "https://integrate.api.nvidia.com/v1",
        filterToFree = false,
        apiKeyHint = "From build.nvidia.com - many hosted models are free to try"
    ),
    AiProviderPreset(
        id = "groq",
        displayName = "Groq",
        baseUrl = "https://api.groq.com/openai/v1",
        filterToFree = false,
        apiKeyHint = "From console.groq.com/keys - very fast free tier"
    ),
    AiProviderPreset(
        id = "openai",
        displayName = "OpenAI (ChatGPT)",
        baseUrl = "https://api.openai.com/v1",
        filterToFree = false,
        apiKeyHint = "From platform.openai.com/api-keys - billed per your OpenAI account"
    ),
    AiProviderPreset(
        id = "custom",
        displayName = "Custom (OpenAI-compatible)",
        baseUrl = "",
        filterToFree = false,
        apiKeyHint = "Any server speaking the OpenAI /chat/completions API - self-hosted, Together, etc."
    ),
)

fun presetForId(id: String): AiProviderPreset = AI_PROVIDER_PRESETS.firstOrNull { it.id == id } ?: AI_PROVIDER_PRESETS.first()

/**
 * Guess the provider from the API key's prefix, so pasting a key is all the setup there is -
 * no manual provider or model picking. Returns null for keys we cannot recognize (the person
 * can still pick a preset or custom base URL by hand).
 */
fun detectProviderForKey(apiKey: String): AiProviderPreset? {
    val key = apiKey.trim()
    val id = when {
        key.startsWith("nvapi-") -> "nim"
        key.startsWith("AIza") -> "gemini"
        key.startsWith("sk-or-") -> "openrouter"
        key.startsWith("gsk_") -> "groq"
        key.startsWith("sk-") -> "openai"
        else -> return null
    }
    return presetForId(id)
}

/** Which preset a base URL belongs to, if any - used to build the model fallback chain. */
fun providerForBaseUrl(baseUrl: String): AiProviderPreset? {
    val url = baseUrl.trim().trimEnd('/')
    return AI_PROVIDER_PRESETS.firstOrNull { it.baseUrl.isNotBlank() && url.startsWith(it.baseUrl) }
}

/**
 * Fast, agent-friendly models per provider, best first. These are the models auto-selected
 * when a key is pasted and the fallbacks tried when the selected model is slow, overloaded
 * or silent. Deliberately avoids giant reasoning models that queue or think for minutes on
 * free tiers.
 */
fun preferredModels(providerId: String): List<String> = when (providerId) {
    "nim" -> listOf(
        "nvidia/nemotron-3.5-lightning-30b-a3b",
        "mistralai/mistral-large-4-1t-a52b",
        "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
        "minimaxai/minimax-m3.1-flash",
        "google/gemma-3-12b-it",
        "nvidia/nemotron-3.5-bolt-e4b"
    )
    "gemini" -> listOf(
        "gemini-3.5-flash-lite",
        "gemini-3.6-flash",
        "gemini-3.5-flash",
        "gemini-3.1-flash-lite-preview",
        "gemini-2.5-flash-lite",
        "gemini-2.5-flash"
    )
    "groq" -> listOf(
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b"
    )
    "openai" -> listOf(
        "gpt-4o-mini",
        "gpt-4.1-mini",
        "gpt-4.1-nano",
        "gpt-4o"
    )
    "openrouter" -> listOf(
        "google/gemini-2.0-flash-exp:free",
        "meta-llama/llama-3.3-70b-instruct:free",
        "deepseek/deepseek-chat-v3-0324:free",
        "meta-llama/llama-3.1-8b-instruct:free"
    )
    else -> emptyList()
}

private val NON_CHAT_MARKERS = listOf(
    "embed", "safety", "guard", "detector", "clip", "translate", "rerank",
    "whisper", "tts", "image", "video", "pii", "calibration", "topic-control"
)

private fun modelScore(id: String): Int {
    val lower = id.lowercase()
    if (NON_CHAT_MARKERS.any { lower.contains(it) }) return -1000
    var score = 0
    if (lower.contains("flash")) score += 40
    if (lower.contains("lite")) score += 35
    if (lower.contains("lightning")) score += 35
    if (lower.contains("mini")) score += 30
    if (lower.contains("turbo")) score += 25
    if (lower.contains("nano")) score += 20
    if (lower.contains("small")) score += 20
    if (lower.contains("instant")) score += 20
    if (lower.contains(":free")) score += 10
    if (lower.contains("instruct")) score += 10
    // Very large models tend to queue or think for a long time on free tiers.
    if (lower.contains("550b") || lower.contains("405b") || lower.contains("235b")) score -= 60
    if (lower.contains("ultra")) score -= 30
    return score
}

/**
 * Pick the best fast chat model from what the key can actually see: a preferred model when
 * the key has it, otherwise the highest-scoring chat model in the list. When the list could
 * not be fetched at all, fall back to the provider's top preferred model so the agent still
 * has something sensible to call.
 */
fun pickBestModel(providerId: String, available: List<OpenRouterModel>): String? {
    if (available.isEmpty()) return preferredModels(providerId).firstOrNull()
    val ids = available.map { it.id }
    preferredModels(providerId).firstOrNull { it in ids }?.let { return it }
    val best = available.maxByOrNull { modelScore(it.id) }
    return if (best != null && modelScore(best.id) > -1000) best.id else available.first().id
}

/**
 * Ordered fallback chain for agent calls: the selected model first, then the provider's
 * preferred fast models. If one model is slow, overloaded or silent, the next is tried
 * automatically instead of the run hanging.
 */
fun modelChain(providerId: String, selected: String): List<String> {
    val chain = mutableListOf<String>()
    if (selected.isNotBlank()) chain += selected
    for (model in preferredModels(providerId)) {
        if (model !in chain) chain += model
    }
    return chain.take(4)
}
