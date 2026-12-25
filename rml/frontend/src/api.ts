// Typed client for the RLHF/DPO FastAPI backend (Phase 5).

const API_URL = import.meta.env.VITE_API_URL ?? "http://localhost:8000";

export type ModelKind = "base" | "aligned";

export interface Turn {
  role: "user" | "assistant";
  content: string;
}

export interface ChatRequest {
  message: string;
  history: Turn[];
  max_tokens: number;
  stream?: boolean;
}

export interface ChatResponse {
  response: string;
  model: ModelKind;
  tokens_used: number;
}

export interface CompareResponse {
  base: ChatResponse;
  aligned: ChatResponse;
}

export interface RewardResponse {
  prompt: string;
  response: string;
  reward: number;
}

export interface Health {
  status: string;
  device: string;
  base_loaded: boolean;
  aligned_loaded: boolean;
  reward_loaded: boolean;
}

async function postJSON<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(`${API_URL}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`${path} → ${res.status} ${res.statusText}`);
  return res.json() as Promise<T>;
}

export function chat(
  model: ModelKind,
  message: string,
  history: Turn[],
  maxTokens = 512,
): Promise<ChatResponse> {
  return postJSON<ChatResponse>(`/chat/${model}`, {
    message,
    history,
    max_tokens: maxTokens,
  });
}

export function compare(
  message: string,
  history: Turn[],
  maxTokens = 512,
): Promise<CompareResponse> {
  return postJSON<CompareResponse>("/chat/compare", {
    message,
    history,
    max_tokens: maxTokens,
  });
}

export function reward(prompt: string, response: string): Promise<RewardResponse> {
  return postJSON<RewardResponse>("/reward", { prompt, response });
}

export async function health(): Promise<Health> {
  const res = await fetch(`${API_URL}/health`);
  if (!res.ok) throw new Error(`/health → ${res.status}`);
  return res.json() as Promise<Health>;
}

/**
 * Stream tokens from a chat endpoint via SSE over POST.
 * `onToken` fires per token; the returned promise resolves with the full text.
 */
export async function streamChat(
  model: ModelKind,
  message: string,
  history: Turn[],
  maxTokens: number,
  onToken: (token: string) => void,
  signal?: AbortSignal,
): Promise<string> {
  const res = await fetch(`${API_URL}/chat/${model}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, history, max_tokens: maxTokens, stream: true }),
    signal,
  });
  if (!res.ok || !res.body) throw new Error(`/chat/${model} stream → ${res.status}`);

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let full = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    // SSE frames are separated by a blank line.
    const frames = buffer.split("\n\n");
    buffer = frames.pop() ?? "";
    for (const frame of frames) {
      const line = frame.trim();
      if (!line.startsWith("data:")) continue;
      const payload = line.slice(5).trim();
      try {
        const data = JSON.parse(payload) as { token?: string; done?: boolean };
        if (data.token) {
          full += data.token;
          onToken(data.token);
        }
      } catch {
        /* ignore keep-alives / partial frames */
      }
    }
  }
  return full;
}

export { API_URL };
