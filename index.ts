/**
 * anyrouter-helper — omp extension
 *
 * Any model whose display `name` contains RETRY_TAG (default "[INF]") retries
 * every provider error forever, with exponential backoff capped at 5 minutes.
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
 *   OMP_RETRY_BASE_DELAY_MS   first retry delay (default 1000)
 *   OMP_RETRY_MAX_DELAY_MS    backoff ceiling (default 300000 = 5 minutes)
 */
import type { ExtensionAPI } from "@oh-my-pi/pi-coding-agent";
import {
	AssistantMessageEventStream,
	type AssistantMessage,
	type AssistantMessageEvent,
	type Context,
	type Model,
	type StreamOptions,
} from "@oh-my-pi/pi-ai";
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
 * Each cast only narrows `Model<Api>` to the api discriminated by `model.api`.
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
				? streamOpenAIResponses(model as Model<"openrouter">, context, options)
				: streamOpenAICompletions(model as Model<"openrouter">, context, options);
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
	const onAbort = () => {
		clearTimeout(timer);
		resolve(false);
	};
	const timer = setTimeout(() => {
		signal?.removeEventListener("abort", onAbort);
		resolve(true);
	}, ms);
	signal?.addEventListener("abort", onAbort, { once: true });
	return promise;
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
	log: ExtensionAPI["logger"],
): AssistantMessageEventStream {
	const outer = new AssistantMessageEventStream();
	const signal = options.signal;

	void (async () => {
		let failures = 0;
		const emitAborted = () => {
			const message = makeError(model, "Request was aborted", "aborted");
			outer.push({ type: "error", reason: "aborted", error: message });
			outer.end(message);
		};
		const emitTerminalError = (message: string) => {
			const err = makeError(model, message, "error");
			outer.push({ type: "error", reason: "error", error: err });
			outer.end(err);
		};

		try {
			while (true) {
				if (signal?.aborted) return emitAborted();

				let inner: AssistantMessageEventStream | undefined;
				try {
					inner = baseStream(model, context, options);
				} catch (error) {
					if (error instanceof UnsupportedApiError) return emitTerminalError(error.message);
					inner = undefined; // synchronous transport throw: retry below
				}

				let emittedContent = false;
				let retry = false;
				const buffered: AssistantMessageEvent[] = [];
				const flushBuffered = () => {
					for (const event of buffered) outer.push(event);
					buffered.length = 0;
				};

				if (inner) {
					try {
						for await (const event of inner) {
							if (event.type === "error") {
								if (event.error.stopReason === "aborted" || signal?.aborted) {
									flushBuffered();
									outer.push(event);
									outer.end(event.error);
									return;
								}
								if (emittedContent) {
									// Replaying after visible output would duplicate it; leave
									// this one to omp's own retry/replay-safety handling.
									flushBuffered();
									outer.push(event);
									outer.end(event.error);
									return;
								}
								retry = true;
								break;
							}
							if (event.type === "start") {
								buffered.push(event);
								continue;
							}
							if (!emittedContent) {
								emittedContent = true;
								flushBuffered();
							}
							outer.push(event);
							if (event.type === "done") {
								outer.end(event.message);
								return;
							}
						}
					} catch (error) {
						if (signal?.aborted) {
							flushBuffered();
							return emitAborted();
						}
						if (emittedContent) {
							flushBuffered();
							return emitTerminalError(error instanceof Error ? error.message : String(error));
						}
						retry = true;
					}
				} else {
					retry = true;
				}

				if (!retry) {
					// Iteration ended without a terminal event.
					let result: AssistantMessage | undefined;
					try {
						result = await inner!.result();
					} catch (error) {
						if (signal?.aborted) {
							flushBuffered();
							return emitAborted();
						}
						if (emittedContent) {
							flushBuffered();
							return emitTerminalError(error instanceof Error ? error.message : String(error));
						}
						retry = true;
					}
					if (!retry) {
						if (
							result &&
							(result.stopReason === "stop" || result.stopReason === "length" || result.stopReason === "toolUse")
						) {
							flushBuffered();
							outer.push({ type: "done", reason: result.stopReason, message: result });
							outer.end(result);
							return;
						}
						if (emittedContent) return emitTerminalError("Stream ended without a final result");
						retry = true;
					}
				}

				failures++;
				const delayMs = Math.min(MAX_DELAY_MS, BASE_DELAY_MS * 2 ** Math.min(failures - 1, 20));
				log.info("anyrouter-helper: retrying provider error", {
					provider: model.provider,
					model: model.id,
					attempt: failures,
					delayMs,
				});
				const waited = await sleepUntilRetry(delayMs, signal);
				if (!waited) return emitAborted();
			}
		} catch (error) {
			emitTerminalError(error instanceof Error ? error.message : String(error));
		}
	})();

	return outer;
}

function isTagged(model: Model): boolean {
	return typeof model.name === "string" && model.name.includes(RETRY_TAG);
}

export default function anyrouterHelper(pi: ExtensionAPI) {
	pi.on("session_start", (_event, ctx) => {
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
					if (isTagged(model)) return retryingStream(model, context, options, pi.logger);
					return baseStream(model, context, options);
				},
			});
		}
	});
}
