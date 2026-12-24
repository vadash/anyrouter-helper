/**
 * anyrouter-helper — omp extension
 *
 * Active main and subagent conversation requests with RETRY_TAG in their model
 * name retry pre-content provider errors forever. Side requests retain the
 * provider's own retry policy.
 *
 * Opt a model in by tagging its `name` in ~/.omp/agent/models.yml, e.g.
 *
 *   - id: "gemini-4-neon"
 *     name: "gemini-4-neon @ anyrouter (native) [INF]"
 *
 * Load it from ~/.omp/agent/config.yml:
 *
 *   extensions:
 *     - C:/projects/_llm/anyrouter-helper
 *
 * Works for any provider: at session start it hooks only the providers that
 * currently own at least one model whose `name` contains RETRY_TAG.
 *
 * Env overrides:
 *   OMP_RETRY_TAG             tag to look for in model names (default "[INF]")
 *   OMP_RETRY_BASE_DELAY_MS   first retry ceiling (default 1000)
 *   OMP_RETRY_MAX_DELAY_MS    backoff ceiling (default 300000 = 5 minutes)
 *   OMP_RETRY_AUX_TIMEOUT_MS non-conversation request deadline (default 300000)
 */
import type { ExtensionAPI, ExtensionContext } from "@oh-my-pi/pi-coding-agent";
import type {
	AssistantMessage,
	AssistantMessageEvent,
	Context,
	Model,
	StreamOptions,
} from "@oh-my-pi/pi-ai";
import { AssistantMessageEventStream } from "@oh-my-pi/pi-ai/utils/event-stream";
import {
	streamAnthropic,
	streamAntigravityCli,
	streamAppleFoundationModels,
	streamAzureOpenAIResponses,
	streamBedrock,
	streamCursor,
	streamDevin,
	streamGoogle,
	streamGoogleInteractions,
	streamGoogleVertex,
	streamKiro,
	streamOllama,
	streamOpenAICodexResponses,
	streamOpenAICompletions,
	streamOpenAIResponses,
} from "@oh-my-pi/pi-ai/providers/register-builtins";

const RETRY_TAG = process.env.OMP_RETRY_TAG ?? "[INF]";

function envDelayMs(name: string, fallback: number): number {
	const raw = process.env[name];
	const value = raw === undefined ? Number.NaN : Number(raw);
	return Number.isFinite(value) && value > 0 ? value : fallback;
}

const BASE_DELAY_MS = envDelayMs("OMP_RETRY_BASE_DELAY_MS", 1_000);
const MAX_DELAY_MS = envDelayMs("OMP_RETRY_MAX_DELAY_MS", 5 * 60_000);
const AUX_TIMEOUT_MS = Math.min(envDelayMs("OMP_RETRY_AUX_TIMEOUT_MS", 5 * 60_000), 2_147_483_647);

type Conversation = {
	active: boolean;
	log: ExtensionAPI["logger"];
	ctx: ExtensionContext;
	statuses: Set<string>;
};
// Provider hooks are process-wide; the last registration must still serve other sessions.
const conversations = new Map<string, Conversation>();

function conversationFor(options: StreamOptions): Conversation | undefined {
	if (!options.sessionId || options.parentSessionId || options.anthropicCompaction ||
		options.codexCompaction || options.forkEffortControls) return undefined;
	const owner = conversations.get(options.sessionId);
	return owner?.active ? owner : undefined;
}

function setRetryStatus(owner: Conversation, key: string, text: string | undefined): void {
	if (!owner.ctx.hasUI || (text !== undefined && !owner.active)) return;
	if (text === undefined) owner.statuses.delete(key);
	else owner.statuses.add(key);
	try {
		owner.ctx.ui.setStatus(key, text);
	} catch {
		// A closing UI must not interrupt provider recovery.
	}
}

function safeReason(error: unknown, model: Model, options: StreamOptions): string {
	let text = error instanceof Error ? error.message : typeof error === "string" ? error : "Provider stream failed";
	const secrets = [options.apiKey, ...Object.values(options.headers ?? {}), ...Object.values(model.headers ?? {})];
	for (const secret of secrets) {
		if (typeof secret === "string" && secret.length > 0) text = text.replaceAll(secret, "<REDACTED>");
	}
	return text
		.replace(/\x1b\[[0-?]*[ -/]*[@-~]/g, "")
		.replace(/https?:\/\/[^\s"'<>]+/gi, "<REDACTED_URL>")
		.replace(/\bBearer\s+[^\s,"'}]+/gi, "Bearer <REDACTED>")
		.replace(/\b(api[-_]?key|token|secret|password|authorization)["']?\s*[:=]\s*(?:"[^"]*"|'[^']*'|[^\s,;}]+)/gi, "$1=<REDACTED>")
		.replace(/\b(?:sk-[\w-]+|eyJ[\w-]+\.[\w-]+\.[\w-]+)\b/g, "<REDACTED>")
		.replace(/[\x00-\x1f\x7f-\x9f]/g, " ")
		.slice(0, 240);
}

function makeError(model: Model, message: string, stopReason: "error" | "aborted" = "error"): AssistantMessage {
	return {
		role: "assistant",
		content: [],
		api: model.api,
		provider: model.provider,
		model: model.id,
		usage: {
			input: 0,
			output: 0,
			cacheRead: 0,
			cacheWrite: 0,
			totalTokens: 0,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		},
		stopReason,
		errorMessage: message,
		timestamp: Date.now(),
	};
}

class UnsupportedApiError extends Error {}

/** Reads the Anthropic adapter's `isOAuth` flag without trusting the generic `StreamOptions` shape. */
function readIsOAuth(options: StreamOptions): boolean | undefined {
	return "isOAuth" in options && typeof options.isOAuth === "boolean" ? options.isOAuth : undefined;
}

/**
 * The built-in stream adapter the provider hook takes over from.
 * OpenRouter selects an OpenAI wire adapter while retaining its provider identity.
 */
function baseStream(model: Model, context: Context, options: StreamOptions): AssistantMessageEventStream {
	switch (model.api) {
		case "anthropic-messages":
			return streamAnthropic(model as Model<"anthropic-messages">, context, {
				...options,
				isOAuth: readIsOAuth(options) ?? model.isOAuth,
			});
		case "google-generative-ai":
			return streamGoogle(model as Model<"google-generative-ai">, context, options);
		case "google-interactions":
			return streamGoogleInteractions(model as Model<"google-interactions">, context, options);
		case "google-vertex":
			return streamGoogleVertex(model as Model<"google-vertex">, context, options);
		case "openai-responses":
			return streamOpenAIResponses(model as Model<"openai-responses">, context, options);
		case "openai-completions":
			return streamOpenAICompletions(model as Model<"openai-completions">, context, options);
		case "openrouter":
			return process.env.PI_OPENROUTER_RESPONSES !== "0"
				? streamOpenAIResponses(model as Model<"openai-responses">, context, options)
				: streamOpenAICompletions(model as Model<"openai-completions">, context, options);
		case "azure-openai-responses":
			return streamAzureOpenAIResponses(model as Model<"azure-openai-responses">, context, options);
		case "openai-codex-responses":
			return streamOpenAICodexResponses(model as Model<"openai-codex-responses">, context, options);
		case "ollama-chat":
			return streamOllama(model as Model<"ollama-chat">, context, options);
		case "bedrock-converse-stream":
			return streamBedrock(model as Model<"bedrock-converse-stream">, context, options);
		case "kiro-api":
			return streamKiro(model as Model<"kiro-api">, context, options);
		case "cursor-agent":
			return streamCursor(model as Model<"cursor-agent">, context, options);
		case "devin-agent":
			return streamDevin(model as Model<"devin-agent">, context, options);
		case "antigravity-acp":
			return streamAntigravityCli(model as Model<"antigravity-acp">, context, options);
		case "apple-foundation-models":
			return streamAppleFoundationModels(model as Model<"apple-foundation-models">, context, options);
		default:
			throw new UnsupportedApiError(`anyrouter-helper: unsupported api "${model.api}"`);
	}
}

function sleepUntilRetry(ms: number, signal?: AbortSignal): Promise<boolean> {
	const { promise, resolve } = Promise.withResolvers<boolean>();
	if (signal?.aborted) {
		resolve(false);
		return promise;
	}
	let remaining = ms;
	let chunk = Math.min(remaining, 2_147_483_647);
	const onAbort = () => {
		clearTimeout(timer);
		resolve(false);
	};
	const onTimeout = () => {
		remaining -= chunk;
		if (remaining > 0) {
			// Long Retry-After values must not overflow setTimeout into a 1ms retry.
			chunk = Math.min(remaining, 2_147_483_647);
			timer = setTimeout(onTimeout, chunk);
		} else {
			signal?.removeEventListener("abort", onAbort);
			resolve(true);
		}
	};
	let timer = setTimeout(onTimeout, chunk);
	signal?.addEventListener("abort", onAbort, { once: true });
	return promise;
}

function retryAfterMs(headers: Headers | Record<string, string>): number | undefined {
	const get = (name: string) => {
		if (headers instanceof Headers) return headers.get(name);
		for (const key in headers) if (key.toLowerCase() === name) return headers[key];
		return undefined;
	};
	const now = Date.now();
	const valid = (value: number) => Number.isFinite(value) && value >= 0 && value <= 8.64e15 - now;
	const milliseconds = get("retry-after-ms")?.trim();
	if (milliseconds && valid(Number(milliseconds))) return Number(milliseconds);
	const value = get("retry-after")?.trim();
	if (!value) return undefined;
	const seconds = Number(value);
	const delay = Number.isFinite(seconds) ? seconds * 1000 : Math.max(0, Date.parse(value) - now);
	return valid(delay) ? delay : undefined;
}

/**
 * Wraps a provider stream with unbounded retries on any provider error.
 *
 * Events before real content (`start`) are buffered, so a failed attempt is
 * invisible to the session. Replay is only attempted when nothing visible was
 * emitted; a mid-stream error after content is passed through to omp's own
 * replay-safety/retry handling. Aborting the request signal stops the retries.
 */
function retryingStream(
	model: Model,
	context: Context,
	options: StreamOptions,
	owner: Conversation,
): AssistantMessageEventStream {
	const outer = new AssistantMessageEventStream();
	const signal = options.signal;
	const startedAt = Date.now();
	const fields = {
		requestId: crypto.randomUUID(), sessionId: options.sessionId, requestKind: "conversation",
		provider: model.provider, model: model.id,
	};
	const statusKey = `anyrouter-helper:${fields.requestId}`;
	let attempts = 0;
	let failures = 0;
	let status: number | undefined;
	let upstreamDelayMs: number | undefined;
	const fetchImpl = options.fetch ?? globalThis.fetch;
	const requestOptions: StreamOptions = {
		...options,
		// This loop owns conversation retries; do not multiply the adapter's HTTP budget.
		maxHttpAttempts: 1,
		// Some adapters call onResponse only for successful HTTP responses.
		fetch: async (input, init) => {
			const response = await fetchImpl(input, init);
			status = response.status;
			upstreamDelayMs = retryAfterMs(response.headers);
			return response;
		},
		onResponse(response, responseModel, responseSignal) {
			status = response.status;
			upstreamDelayMs = retryAfterMs(response.headers);
			return options.onResponse?.(response, responseModel, responseSignal);
		},
	};
	const finish = (message: AssistantMessage) => {
		setRetryStatus(owner, statusKey, undefined);
		const outcome = message.stopReason === "aborted" ? "cancelled" : message.stopReason === "error" ? "error" : "success";
		if (failures > 0 || outcome !== "success") owner.log.info("anyrouter-helper: request finished", {
			...fields, outcome, attempts, elapsedMs: Date.now() - startedAt,
			...(message.errorMessage ? { reason: safeReason(message.errorMessage, model, options) } : {}),
		});
		if (message.stopReason === "error" || message.stopReason === "aborted") {
			outer.push({ type: "error", reason: message.stopReason, error: message });
		} else {
			outer.push({ type: "done", reason: message.stopReason, message });
		}
		outer.end(message);
	};

	void (async () => {
		try {
			while (true) {
				if (signal?.aborted) return finish(makeError(model, "Request was aborted", "aborted"));
				attempts++;
				if (failures > 0) setRetryStatus(owner, statusKey, `[INF] ${model.id}: retry ${failures} requesting; Escape to stop`);
				status = undefined;
				upstreamDelayMs = undefined;
				const attemptStartedAt = Date.now();
				let failure: unknown = "Stream ended without a final result";
				let emittedContent = false;
				const buffered: AssistantMessageEvent[] = [];
				const flushBuffered = () => {
					for (const event of buffered) outer.push(event);
					buffered.length = 0;
				};
				try {
					const inner = baseStream(model, context, requestOptions);
					let failed = false;
					for await (const event of inner) {
						if (event.type === "error") {
							if (event.error.stopReason === "aborted" || signal?.aborted || emittedContent) {
								flushBuffered();
								return finish(signal?.aborted ? makeError(model, "Request was aborted", "aborted") : event.error);
							}
							failure = event.error.errorMessage ?? "Provider stream failed";
							failed = true;
							break;
						}
						if (event.type === "done") {
							flushBuffered();
							return finish(event.message);
						}
						if (event.type === "start") {
							buffered.push(event);
							continue;
						}
						if (!emittedContent) setRetryStatus(owner, statusKey, undefined);
						emittedContent = true;
						flushBuffered();
						outer.push(event);
					}
					if (!failed) {
						const result = await inner.result();
						if (result.stopReason !== "error" || emittedContent) {
							flushBuffered();
							return finish(result);
						}
						failure = result.errorMessage ?? failure;
					}
				} catch (error) {
					if (signal?.aborted) return finish(makeError(model, "Request was aborted", "aborted"));
					if (emittedContent || error instanceof UnsupportedApiError) {
						flushBuffered();
						return finish(makeError(model, error instanceof Error ? error.message : String(error)));
					}
					failure = error;
					if (error && typeof error === "object" && "status" in error && typeof error.status === "number") status = error.status;
				}
				failures++;
				const ceiling = Math.min(MAX_DELAY_MS, BASE_DELAY_MS * 2 ** Math.min(failures - 1, 20));
				const jittered = Math.max(1, Math.floor(ceiling * (0.5 + Math.random() * 0.5)));
				const delayMs = Math.max(jittered, upstreamDelayMs ?? 0);
				const at = Date.now();
				const nextRetryAt = at + delayMs;
				const reason = safeReason(failure, model, options);
				owner.log.info("anyrouter-helper: retrying provider error", {
					...fields, attempt: attempts, attemptMs: at - attemptStartedAt,
					delayMs, nextRetryAt, status, reason,
				});
				setRetryStatus(owner, statusKey,
					`[INF] ${model.id}: retry ${failures} at ${new Date(nextRetryAt).toLocaleTimeString()}; ${reason.slice(0, 100)}; Escape to stop`);
				try {
					options.onProviderRetry?.({ at, attempt: attempts, delayMs, status, reason: reason.slice(0, 200) }, model);
				} catch {
					// Retry observers are diagnostic, not part of the provider operation.
				}
				if (signal?.aborted) return finish(makeError(model, "Request was aborted", "aborted"));
				if (options.providerRetryWait) await options.providerRetryWait(delayMs, signal);
				else if (!(await sleepUntilRetry(delayMs, signal))) return finish(makeError(model, "Request was aborted", "aborted"));
			}
		} catch (error) {
			finish(signal?.aborted ? makeError(model, "Request was aborted", "aborted")
				: makeError(model, error instanceof Error ? error.message : String(error)));
		}
	})();
	return outer;
}

function auxiliaryStream(
	model: Model,
	context: Context,
	options: StreamOptions,
	log: ExtensionAPI["logger"],
): AssistantMessageEventStream {
	const outer = new AssistantMessageEventStream();
	const deadline = new AbortController();
	const signal = options.signal ? AbortSignal.any([options.signal, deadline.signal]) : deadline.signal;
	const startedAt = Date.now();
	let finished = false;
	let partial: AssistantMessage | undefined;
	const finish = (message: AssistantMessage) => {
		if (finished) return;
		finished = true;
		clearTimeout(timer);
		signal.removeEventListener("abort", onAbort);
		if (message.stopReason === "error" || message.stopReason === "aborted") {
			log.info("anyrouter-helper: auxiliary request finished", {
				requestId: crypto.randomUUID(), sessionId: options.sessionId, requestKind: "auxiliary",
				provider: model.provider, model: model.id, elapsedMs: Date.now() - startedAt,
				outcome: options.signal?.aborted ? "cancelled" : deadline.signal.aborted ? "timeout" : "error",
				reason: safeReason(message.errorMessage, model, options),
			});
			outer.push({ type: "error", reason: message.stopReason, error: message });
		} else {
			outer.push({ type: "done", reason: message.stopReason, message });
		}
		outer.end(message);
	};
	const onAbort = () => {
		const cancelled = options.signal?.aborted;
		const message = makeError(model,
			cancelled ? "Request was aborted" : `Auxiliary request timed out after ${AUX_TIMEOUT_MS}ms (OMP_RETRY_AUX_TIMEOUT_MS)`,
			cancelled ? "aborted" : "error");
		finish(partial ? { ...partial, stopReason: message.stopReason, errorMessage: message.errorMessage } : message);
	};
	const timer = setTimeout(() => deadline.abort(), AUX_TIMEOUT_MS);
	signal.addEventListener("abort", onAbort, { once: true });
	if (signal.aborted) {
		onAbort();
		return outer;
	}
	void (async () => {
		try {
			const inner = baseStream(model, context, { ...options, signal });
			for await (const event of inner) {
				if (finished) return;
				if (event.type === "error") return finish(event.error);
				if (event.type === "done") return finish(event.message);
				partial = event.partial;
				outer.push(event);
			}
			if (!finished) finish(await inner.result());
		} catch (error) {
			if (!finished) finish(makeError(model, error instanceof Error ? error.message : String(error)));
		}
	})();
	return outer;
}

function isTagged(model: Model): boolean {
	return typeof model.name === "string" && model.name.includes(RETRY_TAG);
}

export default function anyrouterHelper(pi: ExtensionAPI) {
	let sessionId: string | undefined;
	const forget = () => {
		if (sessionId) {
			const owner = conversations.get(sessionId);
			if (owner) {
				owner.active = false;
				for (const key of owner.statuses) setRetryStatus(owner, key, undefined);
			}
			conversations.delete(sessionId);
		}
		sessionId = undefined;
	};
	const remember = (ctx: ExtensionContext, active: boolean) => {
		forget();
		sessionId = ctx.sessionManager.getSessionId();
		conversations.set(sessionId, { active, log: pi.logger, ctx, statuses: new Set() });
	};
	pi.on("agent_start", (_event, ctx) => remember(ctx, true));
	pi.on("agent_end", (_event, ctx) => remember(ctx, false));
	pi.on("session_switch", (_event, ctx) => remember(ctx, false));
	pi.on("session_shutdown", forget);
	pi.on("session_start", (_event, ctx) => {
		remember(ctx, false);
		const models: Model[] = [];
		const seen = new Set<Model>();
		const collect = (candidate: Model | undefined) => {
			if (!candidate || seen.has(candidate)) return;
			seen.add(candidate);
			models.push(candidate);
		};
		try {
			for (const model of ctx.modelRegistry.getAll("all")) collect(model);
		} catch {
			// Fall back to the authenticated session query if the registry is unavailable.
		}
		try {
			for (const model of ctx.models.list()) collect(model);
		} catch {
			// No authenticated model list in this host; the registry pass above still applies.
		}
		collect(ctx.model);

		const providers = new Set<string>();
		for (const model of models) {
			if (isTagged(model)) providers.add(model.provider);
		}
		for (const provider of providers) {
			pi.registerProvider(provider, {
				stream: (model: Model, context: Context, options: StreamOptions) => {
					if (!isTagged(model)) return baseStream(model, context, options);
					const owner = conversationFor(options);
					if (owner) return retryingStream(model, context, options, owner);
					const auxiliaryOwner = conversations.get(options.parentSessionId ?? options.sessionId ?? "");
					return auxiliaryStream(model, context, options, auxiliaryOwner?.log ?? pi.logger);
				},
			});
		}
	});
}
