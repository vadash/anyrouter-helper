import type { Model, StreamOptions } from "@oh-my-pi/pi-ai";
import type { ExtensionAPI, ExtensionContext } from "@oh-my-pi/pi-coding-agent";
import { baseStream } from "./adapters";
import { diagnostic, readPolicy } from "./policy";
import { managedStream } from "./request";

type Session = {
	id: string;
	active: boolean;
	ctx: ExtensionContext;
	log: ExtensionAPI["logger"];
	controller: AbortController;
	statuses: Set<string>;
};

// Provider hooks are process-wide; the last registration must serve every session.
const sessions = new Map<string, Session>();

function conversationFor(options: StreamOptions): Session | undefined {
	if (!options.sessionId || options.parentSessionId || options.anthropicCompaction ||
		options.codexCompaction || options.forkEffortControls) return undefined;
	const session = sessions.get(options.sessionId);
	return session?.active ? session : undefined;
}

function setStatus(session: Session, key: string, text?: string) {
	if (text === undefined) session.statuses.delete(key);
	else {
		if (!session.active || !session.ctx.hasUI) return;
		session.statuses.add(key);
	}
	if (session.ctx.hasUI) diagnostic(() => session.ctx.ui.setStatus(key, text));
}

function retire(session: Session) {
	session.active = false;
	session.controller.abort();
	for (const key of session.statuses) setStatus(session, key);
	if (sessions.get(session.id) === session) sessions.delete(session.id);
}

export default function anyrouterHelper(pi: ExtensionAPI) {
	const policy = readPolicy();
	const tagged = (model: Model) => typeof model.name === "string" && model.name.includes(policy.tag);
	let current: Session | undefined;
	const forget = () => {
		if (current) retire(current);
		current = undefined;
	};
	const remember = (ctx: ExtensionContext, active: boolean) => {
		forget();
		const id = ctx.sessionManager.getSessionId();
		const previous = sessions.get(id);
		if (previous) retire(previous);
		current = { id, active, ctx, log: pi.logger, controller: new AbortController(), statuses: new Set() };
		sessions.set(id, current);
	};
	pi.on("agent_start", (_event, ctx) => remember(ctx, true));
	pi.on("agent_end", (_event, ctx) => remember(ctx, false));
	pi.on("session_switch", (_event, ctx) => remember(ctx, false));
	pi.on("session_shutdown", forget);
	pi.on("session_start", (_event, ctx) => {
		remember(ctx, false);
		const providers = new Set<string>();
		const collect = (models: Iterable<Model>) => {
			for (const model of models) if (tagged(model)) providers.add(model.provider);
		};
		// Host versions differ in which registry facade is available.
		diagnostic(() => collect(ctx.modelRegistry.getAll("all")));
		diagnostic(() => collect(ctx.models.list()));
		if (ctx.model && tagged(ctx.model)) providers.add(ctx.model.provider);
		for (const provider of providers) pi.registerProvider(provider, {
			stream(model, context, options) {
				if (!tagged(model)) return baseStream(model, context, options);
				const owner = conversationFor(options);
				const session = owner ?? sessions.get(options.parentSessionId ?? options.sessionId ?? "");
				return managedStream(model, context, options, policy, session?.log ?? pi.logger, owner ? {
					signal: owner.controller.signal,
					setStatus: (key, text) => setStatus(owner, key, text),
				} : undefined);
			},
		});
	});
}
