import { afterEach, describe, expect, test } from "bun:test";
import type { AssistantMessageEventStream, Context, Model, StreamOptions } from "@oh-my-pi/pi-ai";
import type { ExtensionAPI } from "@oh-my-pi/pi-coding-agent";

process.env.OMP_RETRY_BASE_DELAY_MS = "8";
process.env.OMP_RETRY_MAX_DELAY_MS = "20";
// Exercise module initialization after applying the test's environment overrides.
const { default: extension } = await import("../index");

type Hook = (model: Model, context: Context, options: StreamOptions) => AssistantMessageEventStream;
const cleanups: (() => void)[] = [];
afterEach(() => { for (const cleanup of cleanups.splice(0).reverse()) cleanup(); });

function fixture(reply?: (request: Request, attempt: number) => Response | Promise<Response>) {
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
		const ctx = {
			sessionManager: { getSessionId: () => id }, model,
			modelRegistry: { getAll: () => [model] }, models: { list: () => [model] },
			hasUI: true, ui: { setStatus: (_key: string, text: string | undefined) => statuses.push(text) },
		};
		// The fixture supplies only the host boundary used by this extension.
		extension({
			on: (event: string, handler: Function) => handlers.set(event, handler),
			registerProvider: (provider: string, config: { stream: Hook }) => hooks.set(provider, config.stream),
			logger: { info: (message: string, data: Record<string, unknown>) => {
				records.push({ message, data });
				if (message.includes("retrying")) retryObserved.resolve();
			} },
		} as unknown as ExtensionAPI);
		const emit = (event: string) => handlers.get(event)?.({ type: event }, ctx);
		emit("session_start");
		emit("agent_start");
		cleanups.push(() => emit("session_shutdown"));
		return { emit, statuses, ctx };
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

describe("retry visibility", () => {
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
