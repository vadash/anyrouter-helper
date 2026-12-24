import type { AssistantMessage, AssistantMessageEvent, Context, Model, StreamOptions } from "@oh-my-pi/pi-ai";
import { AssistantMessageEventStream } from "@oh-my-pi/pi-ai/utils/event-stream";
import type { ExtensionAPI } from "@oh-my-pi/pi-coding-agent";
import { baseStream, UnsupportedApiError } from "./adapters";
import { abortable, diagnostic, retryAfterMs, retryDelay, safeReason, sleep, type RetryPolicy } from "./policy";

export type RetryOwner = {
	signal: AbortSignal;
	setStatus(key: string, text: string | undefined): void;
};

function errorMessage(model: Model, error: unknown, stopReason: "error" | "aborted" = "error", partial?: AssistantMessage): AssistantMessage {
	const message = error instanceof Error ? error.message : String(error);
	if (partial) return { ...partial, stopReason, errorMessage: message };
	return {
		role: "assistant", content: [], api: model.api, provider: model.provider, model: model.id,
		usage: {
			input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		},
		timestamp: Date.now(),
		stopReason,
		errorMessage: message,
	};
}

export function managedStream(
	model: Model,
	context: Context,
	options: StreamOptions,
	policy: RetryPolicy,
	log: ExtensionAPI["logger"],
	owner?: RetryOwner,
): AssistantMessageEventStream {
	const outer = new AssistantMessageEventStream();
	const lifetime = new AbortController();
	const signals = [lifetime.signal];
	if (options.signal) signals.push(options.signal);
	if (owner) signals.push(owner.signal);
	const signal = AbortSignal.any(signals);
	const startedAt = Date.now();
	const fields = {
		requestId: crypto.randomUUID(), sessionId: options.sessionId,
		requestKind: owner ? "conversation" : "auxiliary", provider: model.provider, model: model.id,
	};
	const statusKey = `anyrouter-helper:${fields.requestId}`;
	let attempts = 0;
	let failures = 0;
	let finished = false;
	let timedOut = false;
	let partial: AssistantMessage | undefined;
	let timer: ReturnType<typeof setTimeout> | undefined;
	const status = (text?: string) => diagnostic(() => owner?.setStatus(statusKey, text));
	const finish = (message: AssistantMessage) => {
		if (finished) return;
		finished = true;
		clearTimeout(timer);
		signal.removeEventListener("abort", onAbort);
		status();
		outer.forwardLocalWorkFrom(undefined);
		const outcome = message.stopReason === "aborted" ? "cancelled"
			: timedOut ? "timeout" : message.stopReason === "error" ? "error" : "success";
		if (failures || outcome !== "success") diagnostic(() => log.info(
			owner ? "anyrouter-helper: request finished" : "anyrouter-helper: auxiliary request finished",
			{ ...fields, outcome, attempts, elapsedMs: Date.now() - startedAt,
				...(message.errorMessage ? { reason: safeReason(message.errorMessage, model, options) } : {}) },
		));
		if (message.stopReason === "error" || message.stopReason === "aborted") {
			outer.push({ type: "error", reason: message.stopReason, error: message });
		} else {
			outer.push({ type: "done", reason: message.stopReason, message });
		}
		outer.end(message);
		lifetime.abort();
	};
	const onAbort = () => finish(errorMessage(model, timedOut
		? `Auxiliary request timed out after ${policy.auxTimeoutMs}ms (OMP_RETRY_AUX_TIMEOUT_MS)`
		: "Request was aborted", timedOut ? "error" : "aborted", partial));

	if (signal.aborted) {
		onAbort();
		return outer;
	}
	signal.addEventListener("abort", onAbort, { once: true });
	if (!owner) timer = setTimeout(() => {
		timedOut = true;
		lifetime.abort();
	}, policy.auxTimeoutMs);

	async function run() {
		let ceiling = Math.min(policy.baseDelayMs, policy.maxDelayMs);
		while (!finished) {
			attempts++;
			if (failures) status(`[INF] ${model.id}: retry ${failures} requesting; Escape to stop`);
			const attemptStartedAt = Date.now();
			const attempt = new AbortController();
			const attemptSignal = AbortSignal.any([signal, attempt.signal]);
			let httpStatus: number | undefined;
			let serverDelay = 0;
			let visible = false;
			let start: Extract<AssistantMessageEvent, { type: "start" }> | undefined;
			let failure: unknown;
			partial = undefined;
			const flushStart = () => {
				if (start) outer.push(start);
				start = undefined;
			};
			const observe = (response: { status: number; headers: Headers | Record<string, string> }) => {
				httpStatus = response.status;
				serverDelay = retryAfterMs(response.headers);
			};
			const attemptOptions: StreamOptions = { ...options, signal: attemptSignal };
			if (owner) {
				// The extension owns conversation retries, not the adapter's HTTP budget.
				attemptOptions.maxHttpAttempts = 1;
				const fetch = options.fetch ?? globalThis.fetch;
				attemptOptions.fetch = async (input, init) => {
					const response = await fetch(input, init);
					observe(response);
					return response;
				};
				attemptOptions.onResponse = (response, responseModel, responseSignal) => {
					observe(response);
					return options.onResponse?.(response, responseModel, responseSignal);
				};
			}
			try {
				const inner = baseStream(model, context, attemptOptions);
				outer.forwardLocalWorkFrom(inner);
				let result: AssistantMessage | undefined;
				for await (const event of inner) {
					if (finished) return;
					if (event.type === "done" || event.type === "error") {
						result = event.type === "done" ? event.message : event.error;
						break;
					}
					if (owner && event.type === "start") {
						start = event;
						continue;
					}
					partial = event.partial;
					if (!visible) status();
					visible = true;
					flushStart();
					outer.push(event);
				}
				result ??= await inner.result();
				if (finished) return;
				if (!owner || visible || result.stopReason !== "error") {
					flushStart();
					finish(result);
					return;
				}
				failure = result.errorMessage ?? "Provider stream failed";
			} catch (error) {
				if (finished) return;
				if (!owner || visible || error instanceof UnsupportedApiError) {
					flushStart();
					finish(errorMessage(model, error, "error", partial));
					return;
				}
				failure = error;
				if (error && typeof error === "object" && "status" in error && typeof error.status === "number") httpStatus = error.status;
			} finally {
				outer.forwardLocalWorkFrom(undefined);
				attempt.abort();
			}

			if (finished) return;
			failures++;
			const at = Date.now();
			const delayMs = retryDelay(ceiling, serverDelay, at);
			ceiling = Math.min(policy.maxDelayMs, ceiling * 2);
			const nextRetryAt = at + delayMs;
			const reason = safeReason(failure, model, options);
			diagnostic(() => log.info("anyrouter-helper: retrying provider error", {
				...fields, attempt: attempts, attemptMs: at - attemptStartedAt,
				delayMs, nextRetryAt, status: httpStatus, reason,
			}));
			if (finished) return;
			status(`[INF] ${model.id}: retry ${failures} at ${new Date(nextRetryAt).toLocaleTimeString()}; ${reason.slice(0, 100)}; Escape to stop`);
			diagnostic(() => options.onProviderRetry?.({ at, attempt: attempts, delayMs, status: httpStatus, reason: reason.slice(0, 200) }, model));
			if (finished) return;
			if (options.providerRetryWait) await abortable(options.providerRetryWait(delayMs, signal), signal);
			else await sleep(delayMs, signal);
		}
	}

	void run().catch(error => {
		if (!finished) finish(errorMessage(model, error, "error", partial));
	});
	return outer;
}
