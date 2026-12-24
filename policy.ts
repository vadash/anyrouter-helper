import type { Model, StreamOptions } from "@oh-my-pi/pi-ai";

export const MAX_TIMER_MS = 2_147_483_647;
const MAX_DATE_MS = 8.64e15;

export type RetryPolicy = {
	tag: string;
	baseDelayMs: number;
	maxDelayMs: number;
	auxTimeoutMs: number;
};

export function readPolicy(env: NodeJS.ProcessEnv = process.env): RetryPolicy {
	const positive = (name: string, fallback: number) => {
		const value = Number(env[name]);
		return Number.isFinite(value) && value > 0 ? value : fallback;
	};
	return {
		tag: env.OMP_RETRY_TAG ?? "[INF]",
		baseDelayMs: positive("OMP_RETRY_BASE_DELAY_MS", 1_000),
		maxDelayMs: positive("OMP_RETRY_MAX_DELAY_MS", 300_000),
		auxTimeoutMs: Math.min(positive("OMP_RETRY_AUX_TIMEOUT_MS", 300_000), MAX_TIMER_MS),
	};
}

export function retryDelay(ceiling: number, serverDelay: number, now: number): number {
	return Math.min(MAX_DATE_MS - now, Math.max(1, Math.floor(ceiling * (0.5 + Math.random() * 0.5)), serverDelay));
}

export function retryAfterMs(headers: Headers | Record<string, string>, now = Date.now()): number {
	const get = (name: string) => {
		if (headers instanceof Headers) return headers.get(name)?.trim();
		for (const key in headers) if (key.toLowerCase() === name) return headers[key]?.trim();
		return undefined;
	};
	const decimal = /^(?:\d+(?:\.\d*)?|\.\d+)$/;
	const valid = (value: number) => Number.isFinite(value) && value >= 0 && value <= MAX_DATE_MS - now;
	const milliseconds = get("retry-after-ms");
	if (milliseconds && decimal.test(milliseconds) && valid(Number(milliseconds))) return Number(milliseconds);
	const value = get("retry-after");
	if (!value) return 0;
	const delay = decimal.test(value) ? Number(value) * 1000
		: /^[a-z]{3,9}[, ]/i.test(value) ? Math.max(0, Date.parse(value) - now) : Number.NaN;
	return valid(delay) ? delay : 0;
}

export function safeReason(error: unknown, model: Model, options: StreamOptions): string {
	let text = error instanceof Error ? error.message : typeof error === "string" ? error : "Provider stream failed";
	const secrets = [options.apiKey, ...Object.values(options.headers ?? {}), ...Object.values(model.headers ?? {})]
		.filter((value): value is string => typeof value === "string" && value.length > 0)
		.sort((a, b) => b.length - a.length);
	for (const secret of secrets) text = text.replaceAll(secret, "<REDACTED>");
	return text
		.replace(/\x1b\][\s\S]*?(?:\x07|\x1b\\|$)/g, "")
		.replace(/\x1b\[[0-?]*[ -/]*[@-~]/g, "")
		.replace(/https?:\/\/[^\s"'<>]+/gi, "<REDACTED_URL>")
		.replace(/\bBearer\s+[^\s,"'}]+/gi, "Bearer <REDACTED>")
		.replace(/\b(api[-_]?key|token|secret|password|authorization)["']?\s*[:=]\s*(?:"[^"]*"|'[^']*'|[^\s,;}]+)/gi, "$1=<REDACTED>")
		.replace(/\b(?:sk-[\w-]+|eyJ[\w-]+\.[\w-]+\.[\w-]+)\b/g, "<REDACTED>")
		.replace(/[\x00-\x1f\x7f-\x9f]/g, " ")
		.slice(0, 240);
}

export function diagnostic(action: () => void): void {
	try {
		action();
	} catch {
		// A closing UI or broken observer must not change the provider result.
	}
}

export function abortable<T>(work: Promise<T>, signal: AbortSignal): Promise<T> {
	const { promise, resolve, reject } = Promise.withResolvers<T>();
	const onAbort = () => reject(signal.reason);
	if (signal.aborted) onAbort();
	else signal.addEventListener("abort", onAbort, { once: true });
	work.then(resolve, reject).finally(() => signal.removeEventListener("abort", onAbort));
	return promise;
}

export function sleep(ms: number, signal: AbortSignal): Promise<void> {
	const { promise, resolve, reject } = Promise.withResolvers<void>();
	if (signal.aborted) {
		reject(signal.reason);
		return promise;
	}
	let remaining = ms;
	let timer: ReturnType<typeof setTimeout>;
	const onAbort = () => {
		clearTimeout(timer);
		reject(signal.reason);
	};
	const next = () => {
		// Long server waits must not overflow the platform timer into a 1ms retry.
		const chunk = Math.min(remaining, MAX_TIMER_MS);
		timer = setTimeout(() => {
			remaining -= chunk;
			if (remaining > 0) next();
			else {
				signal.removeEventListener("abort", onAbort);
				resolve();
			}
		}, chunk);
	};
	signal.addEventListener("abort", onAbort, { once: true });
	next();
	return promise;
}
