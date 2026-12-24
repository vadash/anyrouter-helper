import { afterEach, describe, expect, spyOn, test, vi } from "bun:test";
import type { AssistantMessageEventStream, Context, Model, ProviderRetry, StreamOptions } from "@oh-my-pi/pi-ai";
import type { ExtensionAPI } from "@oh-my-pi/pi-coding-agent";

import extension from "../index";

type Hook = (model: Model, context: Context, options: StreamOptions) => AssistantMessageEventStream;
const cleanups: (() => void)[] = [];
afterEach(() => { for (const cleanup of cleanups.splice(0).reverse()) cleanup(); });

function fixture(reply?: (request: Request, attempt: number) => Response | Promise<Response>, env: NodeJS.ProcessEnv = {}) {
	const overrides = { OMP_RETRY_TAG: "[INF]", OMP_RETRY_BASE_DELAY_MS: "8", OMP_RETRY_MAX_DELAY_MS: "20", OMP_RETRY_AUX_TIMEOUT_MS: "1000", ...env };
	const saved = Object.fromEntries(Object.keys(overrides).map(key => [key, process.env[key]]));
	Object.assign(process.env, overrides);
	cleanups.push(() => {
		for (const [key, value] of Object.entries(saved)) {
			if (value === undefined) delete process.env[key];
			else process.env[key] = value;
		}
	});
	let requests = 0;
	const server = Bun.serve({ hostname: "127.0.0.1", port: 0, fetch(request) {
		requests++;
		return reply?.(request, requests) ?? (requests === 1 ? failure() : success());
	} });
	cleanups.push(() => server.stop(true));
	const hooks = new Map<string, Hook>();
	const records: { message: string; data: Record<string, unknown> }[] = [];
	const retryObserved = Promise.withResolvers<void>();
	const model = {
		id: "test-model", name: "Test [INF]", api: "openai-completions", provider: "helper-test",
		baseUrl: server.url.href, reasoning: false, input: ["text"], contextWindow: 10000, maxTokens: 1024,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	} as Model;
	function session(id: string) {
		const handlers = new Map<string, Function>();
		const statuses: (string | undefined)[] = [];
		const statusByKey = new Map<string, string>();
		const ctx = {
			sessionManager: { getSessionId: () => id }, model,
			modelRegistry: { getAll: () => [model] }, models: { list: () => [model] },
			hasUI: true, ui: { setStatus: (key: string, text: string | undefined) => {
				statuses.push(text);
				if (text === undefined) statusByKey.delete(key);
				else statusByKey.set(key, text);
			} },
		};
		const logger = { info: (message: string, data: Record<string, unknown>) => {
			records.push({ message, data });
			if (message.includes("retrying")) retryObserved.resolve();
		} };
		// The fixture supplies only the host boundary used by this extension.
		extension({
			on: (event: string, handler: Function) => handlers.set(event, handler),
			registerProvider: (provider: string, config: { stream: Hook }) => hooks.set(provider, config.stream),
			logger,
		} as unknown as ExtensionAPI);
		const emit = (event: string) => handlers.get(event)?.({ type: event }, ctx);
		emit("session_start");
		emit("agent_start");
		cleanups.push(() => emit("session_shutdown"));
		return { emit, statuses, statusByKey, ctx, logger };
	}
	// Keep the routing id independent of message text, as omp does.
	const id = crypto.randomUUID();
	const owner = session(id);
	function stream(options: StreamOptions = {}, requestModel = model) {
		return hooks.get(model.provider)!(requestModel, {
			messages: [{ role: "user", content: "hello", timestamp: Date.now() }],
		}, { apiKey: "local-test-credential", sessionId: id, maxHttpAttempts: 1,
			signal: AbortSignal.timeout(2000), ...options });
	}
	return { stream, model, id, owner, session, records, retryObserved: retryObserved.promise, get requests() { return requests; } };
}

function failure(message = "gateway unavailable", status = 400, headers: Record<string, string> = {}) {
	return Response.json({ error: { message, type: "api_error" } }, { status, headers });
}
function success() {
	return new Response([
		`data: ${JSON.stringify({ id: "reply", object: "chat.completion.chunk", choices: [{ index: 0, delta: { role: "assistant", content: "Recovered" }, finish_reason: null }] })}\n\n`,
		`data: ${JSON.stringify({ id: "reply", object: "chat.completion.chunk", choices: [{ index: 0, delta: {}, finish_reason: "stop" }] })}\n\n`,
		"data: [DONE]\n\n",
	].join(""), { headers: { "content-type": "text/event-stream" } });
}

describe("retry ownership", () => {
	for (const [name, response] of [
		["rate limit", () => failure("busy", 429)],
		["provider retry veto", () => failure("busy", 503, { "x-should-retry": "false" })],
		["malformed SSE", () => new Response("data: {not-json}\n\n", { headers: { "content-type": "text/event-stream" } })],
		["empty SSE", () => new Response("", { headers: { "content-type": "text/event-stream" } })],
	] as const) {
		test(`${name} before content recovers`, async () => {
			const f = fixture((_request, n) => n === 1 ? response() : success());
			const result = await f.stream({ providerRetryWait: async () => {} }).result();
			expect(result.stopReason).toBe("stop");
			expect(result.content).toContainEqual(expect.objectContaining({ type: "text", text: "Recovered" }));
			expect(f.requests).toBe(2);
		});
	}

	test("transport exceptions recover without nesting retry budgets", async () => {
		const f = fixture(() => success());
		let attempts = 0;
		const result = await f.stream({ fetch: async (input, init) => {
			if (++attempts === 1) throw new TypeError("Connection dropped");
			return globalThis.fetch(input, init);
		}, providerRetryWait: async () => {} }).result();
		expect(result.stopReason).toBe("stop");
		expect(attempts).toBe(2);
		expect(f.requests).toBe(1);
	});

	test("conversation retries own the budget instead of nesting adapter retries", async () => {
		const f = fixture((_request, n) => n < 3 ? failure("busy", 503) : success());
		const waits: number[] = [];
		const notices: ProviderRetry[] = [];
		const result = await f.stream({
			maxHttpAttempts: 5,
			providerRetryWait: async delay => { waits.push(delay); },
			onProviderRetry: retry => notices.push(retry),
		}).result();
		expect(result.stopReason).toBe("stop");
		expect(f.requests).toBe(3);
		expect(notices.map(({ attempt, maxAttempts }) => ({ attempt, maxAttempts }))).toEqual([
			{ attempt: 1, maxAttempts: undefined }, { attempt: 2, maxAttempts: undefined },
		]);
		expect(waits).toEqual(notices.map(retry => retry.delayMs));
	});

	test("auxiliary requests keep the caller's bounded native retries", async () => {
		const f = fixture(() => failure("busy", 503));
		const notices: { maxAttempts?: number }[] = [];
		const result = await f.stream({ sessionId: undefined, maxHttpAttempts: 2,
			providerRetryWait: async () => {}, onProviderRetry: retry => notices.push(retry),
		}).result();
		expect(result.stopReason).toBe("error");
		expect(f.requests).toBe(2);
		expect(notices.map(retry => retry.maxAttempts)).toEqual([2]);
		expect(f.records.filter(r => r.message.includes("retrying"))).toEqual([]);
	});

	test("a probe's one-attempt budget is not expanded", async () => {
		const f = fixture(() => failure("busy", 503));
		const result = await f.stream({ sessionId: undefined, maxHttpAttempts: 1, maxRetryDelayMs: 0 }).result();
		expect(result.stopReason).toBe("error");
		expect(f.requests).toBe(1);
	});

	test("cancellation during the caller's retry wait stays aborted", async () => {
		const f = fixture(() => failure());
		const controller = new AbortController();
		const result = await f.stream({ signal: controller.signal, providerRetryWait: async (_delay, signal) => {
			controller.abort();
			signal?.throwIfAborted();
		} }).result();
		expect(result.stopReason).toBe("aborted");
		expect(f.requests).toBe(1);
	});

	test("a failure after visible content is returned without replay", async () => {
		const f = fixture(() => new Response([
			'data: {"id":"partial","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","content":"Partial"},"finish_reason":null}]}\n\n',
			'data: {"error":{"message":"stream broke","type":"api_error"}}\n\n',
		].join(""), { headers: { "content-type": "text/event-stream" } }));
		const stream = f.stream();
		const visible: string[] = [];
		for await (const event of stream) if (event.type === "text_delta") visible.push(event.delta);
		expect((await stream.result()).stopReason).toBe("error");
		expect(visible.join("")).toBe("Partial");
		expect(f.requests).toBe(1);
	});
});

describe("request lifetime", () => {
	test("cancellation settles even when a custom retry wait never settles", async () => {
		const f = fixture(() => failure());
		const controller = new AbortController();
		const waiting = Promise.withResolvers<void>();
		const blocked = Promise.withResolvers<void>();
		const stream = f.stream({ signal: controller.signal, providerRetryWait: () => {
			waiting.resolve();
			return blocked.promise;
		} });
		await waiting.promise;
		controller.abort();
		expect((await stream.result()).stopReason).toBe("aborted");
		blocked.resolve();
		const events = [];
		for await (const event of stream) events.push(event.type);
		expect(events).toEqual(["error"]);
		expect(f.requests).toBe(1);
	});

	test("cancellation settles before an uncooperative fetch returns", async () => {
		const f = fixture();
		const controller = new AbortController();
		const requested = Promise.withResolvers<void>();
		const response = Promise.withResolvers<Response>();
		const stream = f.stream({ signal: controller.signal, fetch: async () => {
			requested.resolve();
			return response.promise;
		} });
		await requested.promise;
		controller.abort();
		expect((await stream.result()).stopReason).toBe("aborted");
		response.resolve(success());
		const events = [];
		for await (const event of stream) events.push(event.type);
		expect(events).toEqual(["error"]);
	});

	for (const event of ["agent_end", "session_switch", "session_shutdown"]) {
		test(`${event} stops a pending retry without caller cancellation`, async () => {
			const f = fixture(() => failure());
			const waiting = Promise.withResolvers<void>();
			const blocked = Promise.withResolvers<void>();
			const result = f.stream({ signal: undefined, providerRetryWait: () => {
				waiting.resolve();
				return blocked.promise;
			} }).result();
			await waiting.promise;
			f.owner.emit(event);
			expect((await result).stopReason).toBe("aborted");
			expect(f.owner.statusByKey.size).toBe(0);
			expect(f.requests).toBe(1);
			blocked.resolve();
		});
	}

	test("an already cancelled conversation sends no request", async () => {
		const f = fixture();
		expect((await f.stream({ signal: AbortSignal.abort() }).result()).stopReason).toBe("aborted");
		expect(f.requests).toBe(0);
	});

	test("concurrent requests keep independent status and cancellation", async () => {
		const f = fixture((_request, n) => n <= 2 ? failure() : success());
		const waiting = Promise.withResolvers<void>();
		const release = Promise.withResolvers<void>();
		let waits = 0;
		const providerRetryWait = () => {
			if (++waits === 2) waiting.resolve();
			return release.promise;
		};
		const controller = new AbortController();
		const first = f.stream({ signal: controller.signal, providerRetryWait }).result();
		const second = f.stream({ providerRetryWait }).result();
		await waiting.promise;
		expect(f.owner.statusByKey.size).toBe(2);
		controller.abort();
		expect((await first).stopReason).toBe("aborted");
		expect(f.owner.statusByKey.size).toBe(1);
		release.resolve();
		expect((await second).stopReason).toBe("stop");
		expect(f.owner.statusByKey.size).toBe(0);
		expect(f.requests).toBe(3);
	});

	test("cancelling after output preserves the partial reply without replay", async () => {
		const f = fixture(() => new Response(new ReadableStream({ start(controller) {
			controller.enqueue(new TextEncoder().encode('data: {"id":"partial","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","content":"Partial"},"finish_reason":null}]}\n\n'));
		} }), { headers: { "content-type": "text/event-stream" } }));
		const controller = new AbortController();
		const stream = f.stream({ signal: controller.signal });
		for await (const event of stream) if (event.type === "text_delta") controller.abort();
		const result = await stream.result();
		expect(result.stopReason).toBe("aborted");
		expect(result.content).toContainEqual(expect.objectContaining({ type: "text", text: "Partial" }));
		expect(f.requests).toBe(1);
	});

	test("failed attempts never leak start or terminal events", async () => {
		const f = fixture((_request, n) => n < 3 ? failure() : success());
		const events = [];
		for await (const event of f.stream()) events.push(event.type);
		expect(events.filter(type => type === "start")).toEqual(["start"]);
		expect(events.filter(type => type === "done" || type === "error")).toEqual(["done"]);
		expect(f.requests).toBe(3);
	});

	test("an unsupported API fails once instead of retrying forever", async () => {
		const f = fixture();
		const result = await f.stream({}, { ...f.model, api: "custom-api" }).result();
		expect(result.stopReason).toBe("error");
		expect(result.errorMessage).toContain("unsupported api");
		expect(f.requests).toBe(0);
		expect(f.records.filter(record => record.message.includes("retrying"))).toEqual([]);
	});
});

describe("auxiliary deadlines", () => {
	test("a hung side request returns timeout error so its caller can fall back", async () => {
		const requested = Promise.withResolvers<void>();
		const f = fixture(() => { requested.resolve(); return new Promise<Response>(() => {}); });
		vi.useFakeTimers();
		cleanups.push(() => vi.useRealTimers());
		const result = f.stream({ sessionId: `${f.id}:side:handoff`, parentSessionId: f.id }).result();
		await requested.promise;
		vi.advanceTimersByTime(1000);
		const message = await result;
		expect(message.stopReason).toBe("error");
		expect(message.errorMessage).toContain("Auxiliary request timed out");
		expect(f.records.at(-1)?.data.outcome).toBe("timeout");
		expect(f.requests).toBe(1);
	});

	test("earlier caller cancellation stays cancellation", async () => {
		const requested = Promise.withResolvers<void>();
		const f = fixture(() => { requested.resolve(); return new Promise<Response>(() => {}); });
		const controller = new AbortController();
		const result = f.stream({ sessionId: undefined, signal: controller.signal }).result();
		await requested.promise;
		controller.abort();
		expect((await result).stopReason).toBe("aborted");
		expect(f.records.at(-1)?.data.outcome).toBe("cancelled");
	});

	test("an already cancelled side request sends no HTTP request", async () => {
		const f = fixture();
		const controller = new AbortController();
		controller.abort();
		expect((await f.stream({ sessionId: undefined, signal: controller.signal }).result()).stopReason).toBe("aborted");
		expect(f.requests).toBe(0);
	});

	test("foreground conversations have no auxiliary deadline", async () => {
		const requested = Promise.withResolvers<void>();
		const response = Promise.withResolvers<Response>();
		const f = fixture(() => { requested.resolve(); return response.promise; });
		vi.useFakeTimers();
		cleanups.push(() => vi.useRealTimers());
		const result = f.stream().result();
		await requested.promise;
		vi.advanceTimersByTime(1500);
		response.resolve(success());
		expect((await result).stopReason).toBe("stop");
	});

	test("deadline after visible content preserves the partial reply without replay", async () => {
		const f = fixture(() => new Response(new ReadableStream({ start(controller) {
			controller.enqueue(new TextEncoder().encode('data: {"id":"partial","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","content":"Partial"},"finish_reason":null}]}\n\n'));
		} }), { headers: { "content-type": "text/event-stream" } }));
		vi.useFakeTimers();
		cleanups.push(() => vi.useRealTimers());
		const stream = f.stream({ parentSessionId: f.id });
		for await (const event of stream) {
			if (event.type === "text_delta") { vi.advanceTimersByTime(1000); break; }
		}
		const result = await stream.result();
		expect(result.stopReason).toBe("error");
		expect(result.content).toContainEqual(expect.objectContaining({ type: "text", text: "Partial" }));
		expect(f.requests).toBe(1);
	});
});

describe("retry timing", () => {
	test("long waits cross the platform timer limit without an early retry", async () => {
		const f = fixture((_request, n) => n === 1 ? failure("busy", 400, { "Retry-After": "2592000" }) : success());
		vi.useFakeTimers();
		cleanups.push(() => vi.useRealTimers());
		const result = f.stream({ signal: undefined }).result();
		await f.retryObserved;
		vi.advanceTimersByTime(2_147_483_647);
		expect(f.requests).toBe(1);
		vi.advanceTimersByTime(2_592_000_000 - 2_147_483_647 - 1);
		expect(f.requests).toBe(1);
		vi.advanceTimersByTime(1);
		expect((await result).stopReason).toBe("stop");
		expect(f.requests).toBe(2);
	});

	test("custom ceilings continue doubling beyond twenty failures", async () => {
		const f = fixture(() => failure(), { OMP_RETRY_BASE_DELAY_MS: "1", OMP_RETRY_MAX_DELAY_MS: "1000000000" });
		const random = spyOn(Math, "random").mockReturnValue(0);
		cleanups.push(() => random.mockRestore());
		const controller = new AbortController();
		const delays: number[] = [];
		await f.stream({ signal: controller.signal, providerRetryWait: async () => {}, onProviderRetry: retry => {
			delays.push(retry.delayMs);
			if (delays.length === 23) controller.abort();
		} }).result();
		expect(delays.slice(-3)).toEqual([524288, 1048576, 2097152]);
	});

	for (const [label, headers, expected] of [
		["fractional seconds", { "Retry-After": "1.5" }, 1500],
		["millisecond precedence", { "retry-after-ms": "350", "Retry-After": "9" }, 350],
		["invalid milliseconds fall back", { "retry-after-ms": "invalid", "Retry-After": "2" }, 2000],
		["long server delay beyond local ceiling", { "Retry-After": "2592000" }, 2_592_000_000],
	] as const) {
		test(`honors ${label} and cancels without waiting`, async () => {
			const f = fixture(() => failure("busy", 400, headers));
			const controller = new AbortController();
			let delay: number | undefined;
			const result = await f.stream({ signal: controller.signal, onProviderRetry: retry => {
				delay = retry.delayMs;
				controller.abort();
			} }).result();
			expect(result.stopReason).toBe("aborted");
			expect(delay).toBe(expected);
			expect(f.requests).toBe(1);
		});
	}

	for (const value of ["invalid", "-10", "Infinity", "1e30", "0x10", "+2", "1/2/2099", "", "Thu, 01 Jan 1970 00:00:00 GMT"]) {
		test(`ignores unusable or expired Retry-After ${JSON.stringify(value)}`, async () => {
			const f = fixture(() => failure("busy", 400, { "Retry-After": value }));
			const controller = new AbortController();
			let delay = 0;
			await f.stream({ signal: controller.signal, onProviderRetry: retry => { delay = retry.delayMs; controller.abort(); } }).result();
			expect(delay).toBeGreaterThanOrEqual(4);
			expect(delay).toBeLessThanOrEqual(8);
		});
	}

	test("honors an HTTP date", async () => {
		const future = Math.ceil(Date.now() / 1000) * 1000 + 60000;
		const f = fixture(() => failure("busy", 400, { "Retry-After": new Date(future).toUTCString() }));
		const controller = new AbortController();
		let notBefore = 0;
		await f.stream({ signal: controller.signal, onProviderRetry: retry => {
			notBefore = retry.at + retry.delayMs;
			controller.abort();
		} }).result();
		expect(notBefore).toBeGreaterThanOrEqual(future);
	});

	test("jitter separates independent request waits", async () => {
		const random = spyOn(Math, "random").mockReturnValueOnce(0).mockReturnValue(0.999999);
		cleanups.push(() => random.mockRestore());
		const f = fixture(() => failure());
		const childId = crypto.randomUUID();
		f.session(childId);
		const delays: number[] = [];
		await Promise.all([f.id, childId].map(sessionId => {
			const controller = new AbortController();
			return f.stream({ sessionId, signal: controller.signal, onProviderRetry: retry => {
				delays.push(retry.delayMs);
				controller.abort();
			} }).result();
		}));
		expect(delays.sort((a, b) => a - b)).toEqual([4, 7]);
	});

	test("exponential growth stops at the configured ceiling", async () => {
		const random = spyOn(Math, "random").mockReturnValue(0.999999);
		cleanups.push(() => random.mockRestore());
		const f = fixture(() => failure());
		const controller = new AbortController();
		const delays: number[] = [];
		await f.stream({ signal: controller.signal, onProviderRetry: retry => {
			delays.push(retry.delayMs);
			if (delays.length === 4) controller.abort();
		} }).result();
		expect(delays).toEqual([7, 15, 19, 19]);
	});
});

describe("configuration", () => {
	for (const value of ["0", "-1", "invalid", "Infinity", ""]) {
		test(`invalid delays ${JSON.stringify(value)} use defaults`, async () => {
			const f = fixture(() => failure(), { OMP_RETRY_BASE_DELAY_MS: value, OMP_RETRY_MAX_DELAY_MS: value });
			const random = spyOn(Math, "random").mockReturnValue(0);
			cleanups.push(() => random.mockRestore());
			const controller = new AbortController();
			let delay = 0;
			await f.stream({ signal: controller.signal, onProviderRetry: retry => {
				delay = retry.delayMs;
				controller.abort();
			} }).result();
			expect(delay).toBe(500);
		});
	}

	for (const [value, timeout] of [["0", 300000], ["invalid", 300000], ["Infinity", 300000], ["2147483648", 2147483647]] as const) {
		test(`auxiliary timeout ${value} is normalized to ${timeout}ms`, async () => {
			const requested = Promise.withResolvers<void>();
			const response = Promise.withResolvers<Response>();
			const f = fixture(() => { requested.resolve(); return response.promise; }, { OMP_RETRY_AUX_TIMEOUT_MS: value });
			vi.useFakeTimers();
			cleanups.push(() => vi.useRealTimers());
			const result = f.stream({ sessionId: undefined, signal: undefined }).result();
			await requested.promise;
			vi.advanceTimersByTime(timeout - 1);
			expect(f.records).toEqual([]);
			vi.advanceTimersByTime(1);
			expect((await result).errorMessage).toContain(`timed out after ${timeout}ms`);
			expect(f.records.at(-1)?.data.outcome).toBe("timeout");
			response.resolve(success());
		});
	}
});

describe("retry visibility", () => {
	test("throwing loggers and UI callbacks cannot prevent recovery", async () => {
		const f = fixture();
		f.owner.logger.info = () => { throw new Error("logger closed"); };
		f.owner.ctx.ui.setStatus = () => { throw new Error("UI closed"); };
		expect((await f.stream().result()).stopReason).toBe("stop");
		expect(f.requests).toBe(2);
	});

	test("redaction removes overlapping secrets and terminal title commands", async () => {
		const f = fixture((_request, n) => n === 1
			? failure("short-long-secret \u001b]0;private-title\u0007 short") : success());
		expect((await f.stream({ apiKey: "short", headers: { "x-private": "short-long-secret" } }).result()).stopReason).toBe("stop");
		const reason = f.records.find(record => record.message.includes("retrying"))!.data.reason;
		expect(reason).not.toContain("short");
		expect(reason).not.toContain("long-secret");
		expect(reason).not.toContain("private-title");
	});

	test("shows the failure, next retry and stop action, then clears on recovery", async () => {
		const f = fixture();
		const notices: string[] = [];
		expect((await f.stream({ onProviderRetry: retry => notices.push(retry.reason ?? "") }).result()).stopReason).toBe("stop");
		expect(f.owner.statuses.some(text => text?.includes("retry 1 at") && text.includes("gateway unavailable") && text.includes("Escape to stop"))).toBe(true);
		expect(f.owner.statuses.some(text => text?.includes("retry 1 requesting"))).toBe(true);
		expect(f.owner.statuses.at(-1)).toBeUndefined();
		expect(notices).toEqual([expect.stringContaining("gateway unavailable")]);
	});

	test("switching sessions clears pending retry status", async () => {
		const f = fixture(() => failure());
		const controller = new AbortController();
		const result = f.stream({ signal: controller.signal }).result();
		await f.retryObserved;
		f.owner.emit("session_switch");
		expect(f.owner.statuses.at(-1)).toBeUndefined();
		controller.abort();
		expect((await result).stopReason).toBe("aborted");
	});

	test("headless subagents notify observers without touching the terminal", async () => {
		const f = fixture();
		f.owner.ctx.hasUI = false;
		const notices: number[] = [];
		expect((await f.stream({ onProviderRetry: retry => { notices.push(retry.attempt); throw new Error("observer failed"); } }).result()).stopReason).toBe("stop");
		expect(f.owner.statuses).toEqual([]);
		expect(notices).toEqual([1]);
	});
});

describe("conversation-only retry", () => {
	test("shutting down a replaced session cannot remove its replacement", async () => {
		const f = fixture();
		f.session(f.id);
		f.owner.emit("session_shutdown");
		expect((await f.stream().result()).stopReason).toBe("stop");
		expect(f.requests).toBe(2);
	});

	test("custom tags opt in by model name", async () => {
		const f = fixture(undefined, { OMP_RETRY_TAG: "[RETRY]" });
		f.model.name = "Test [RETRY]";
		f.owner.emit("session_start");
		f.owner.emit("agent_start");
		expect((await f.stream().result()).stopReason).toBe("stop");
		expect(f.requests).toBe(2);
	});

	test("main and subagent conversations recover through the last registered hook", async () => {
		const f = fixture((_request, n) => n % 2 ? failure() : success());
		const childId = crypto.randomUUID();
		f.session(childId);
		for (const sessionId of [f.id, childId]) {
			const result = await f.stream({ sessionId }).result();
			expect(result.stopReason).toBe("stop");
			expect(result.content).toContainEqual(expect.objectContaining({ type: "text", text: "Recovered" }));
		}
		expect(f.requests).toBe(4);
	});

	for (const [name, options] of [
		["unknown routing ID", { sessionId: "unknown" }],
		["probe without routing ID", { sessionId: undefined }],
		["side request", { parentSessionId: "parent" }],
		["native Anthropic compaction", { anthropicCompaction: { type: "summarize" } }],
		["native Codex compaction", { codexCompaction: {} }],
		["forked maintenance controls", { forkEffortControls: true }],
	] as const) {
		test(`${name} returns the provider failure without extension retries`, async () => {
			const f = fixture(() => failure());
			const result = await f.stream(options as StreamOptions).result();
			expect(result.stopReason).toBe("error");
			expect(f.requests).toBe(1);
		});
	}

	test("idle and untagged conversations retain normal adapter behavior", async () => {
		const f = fixture(() => failure());
		f.owner.emit("agent_end");
		expect((await f.stream().result()).stopReason).toBe("error");
		f.owner.emit("agent_start");
		expect((await f.stream({}, { ...f.model, name: "Untagged" }).result()).stopReason).toBe("error");
		expect(f.requests).toBe(2);
	});

	test("logs correlate retries and recovery without credentials or terminal escapes", async () => {
		const f = fixture((_request, n) => n === 1
			? failure("\u001b[31mbad local-test-credential Authorization: Bearer private-token https://host/path?key=hidden\nextra")
			: success());
		expect((await f.stream().result()).stopReason).toBe("stop");
		const retry = f.records.find(r => r.message.includes("retrying"))!.data;
		const end = f.records.find(r => r.message.includes("finished"))!.data;
		expect(retry).toMatchObject({ sessionId: f.id, requestKind: "conversation", status: 400, attempt: 1 });
		expect(retry.attemptMs).toBeGreaterThanOrEqual(0);
		expect(end).toMatchObject({ requestId: retry.requestId, outcome: "success", attempts: 2 });
		const logged = JSON.stringify(f.records);
		for (const secret of ["local-test-credential", "private-token", "https://host", "hidden", "\\u001b"])
			expect(logged).not.toContain(secret);
	});

	test("cancelling retry sleep returns aborted and records cancellation", async () => {
		const f = fixture(() => failure());
		const controller = new AbortController();
		const result = f.stream({ signal: controller.signal }).result();
		await f.retryObserved;
		controller.abort();
		expect((await result).stopReason).toBe("aborted");
		expect(f.records.at(-1)?.data.outcome).toBe("cancelled");
		expect(f.owner.statuses.at(-1)).toBeUndefined();
	});
});
