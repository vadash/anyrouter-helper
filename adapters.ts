import type { Context, Model, StreamOptions } from "@oh-my-pi/pi-ai";
import type { AssistantMessageEventStream } from "@oh-my-pi/pi-ai/utils/event-stream";
import {
	streamAnthropic, streamAntigravityCli, streamAppleFoundationModels,
	streamAzureOpenAIResponses, streamBedrock, streamCursor, streamDevin,
	streamGoogle, streamGoogleInteractions, streamGoogleVertex, streamKiro,
	streamOllama, streamOpenAICodexResponses, streamOpenAICompletions, streamOpenAIResponses,
} from "@oh-my-pi/pi-ai/providers/register-builtins";

export class UnsupportedApiError extends Error {}

export function baseStream(model: Model, context: Context, options: StreamOptions): AssistantMessageEventStream {
	switch (model.api) {
		case "anthropic-messages":
			return streamAnthropic(model as Model<"anthropic-messages">, context, {
				...options,
				isOAuth: "isOAuth" in options && typeof options.isOAuth === "boolean" ? options.isOAuth : model.isOAuth,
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
			// OpenRouter uses an OpenAI wire adapter without changing provider identity.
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
