// Split-screen chat: base model vs DPO-aligned model, with live token streaming.
import { useRef, useState } from "react";
import { compare, streamChat, type ModelKind, type Turn } from "../api";

type ViewMode = "side" | "base" | "aligned";

interface Message {
  role: "user" | "assistant";
  content: string;
  ts: number;
  streaming?: boolean;
}

interface Props {
  input: string;
  setInput: (v: string) => void;
  maxTokens: number;
  onResult: (prompt: string, base: string, aligned: string) => void;
}

const time = (ts: number) =>
  new Date(ts).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });

function toTurns(messages: Message[]): Turn[] {
  return messages
    .filter((m) => !m.streaming)
    .map((m) => ({ role: m.role, content: m.content }));
}

function Column({
  kind,
  messages,
}: {
  kind: ModelKind;
  messages: Message[];
}) {
  const isBase = kind === "base";
  return (
    <div className="flex min-h-0 flex-1 flex-col rounded-xl border border-border bg-bg-2">
      <div
        className={`flex items-center gap-2 border-b border-border px-4 py-2.5 font-mono text-xs ${
          isBase ? "text-bad" : "text-accent"
        }`}
      >
        <span>●</span>
        <span className="font-semibold">{isBase ? "BASE" : "ALIGNED"}</span>
        <span className="text-muted">{isBase ? "(SFT only)" : "(DPO)"}</span>
      </div>
      <div className="flex-1 space-y-3 overflow-y-auto p-4">
        {messages.length === 0 && (
          <p className="font-mono text-xs text-muted">No messages yet.</p>
        )}
        {messages.map((m, i) => (
          <div key={i} className={m.role === "user" ? "flex justify-end" : "flex justify-start"}>
            <div
              className={`max-w-[92%] whitespace-pre-wrap rounded-lg px-3 py-2 text-sm ${
                m.role === "user"
                  ? "bg-bg-3 text-text"
                  : isBase
                    ? "bg-[#241b1d] text-text"
                    : "bg-[#13233e] text-text"
              }`}
            >
              <div className="mb-1 flex items-center gap-2 font-mono text-[10px] text-muted">
                <span>{m.role === "user" ? "you" : isBase ? "base" : "aligned"}</span>
                <span>· {time(m.ts)}</span>
              </div>
              {m.content}
              {m.streaming && <span className="blink ml-0.5 inline-block">▌</span>}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

export default function ChatInterface({ input, setInput, maxTokens, onResult }: Props) {
  const [view, setView] = useState<ViewMode>("side");
  const [baseMsgs, setBaseMsgs] = useState<Message[]>([]);
  const [alignedMsgs, setAlignedMsgs] = useState<Message[]>([]);
  const [busy, setBusy] = useState(false);
  const abortRef = useRef<AbortController | null>(null);

  const appendUser = (text: string) => {
    const turn: Message = { role: "user", content: text, ts: Date.now() };
    if (view !== "aligned") setBaseMsgs((m) => [...m, turn]);
    if (view !== "base") setAlignedMsgs((m) => [...m, turn]);
  };

  // Stream one side, updating its last (assistant, streaming) bubble in place.
  const runStream = async (
    kind: ModelKind,
    text: string,
    history: Turn[],
    setMsgs: React.Dispatch<React.SetStateAction<Message[]>>,
    signal: AbortSignal,
  ): Promise<string> => {
    setMsgs((m) => [...m, { role: "assistant", content: "", ts: Date.now(), streaming: true }]);
    const full = await streamChat(kind, text, history, maxTokens, (tok) => {
      setMsgs((m) => {
        const copy = [...m];
        const last = copy[copy.length - 1];
        copy[copy.length - 1] = { ...last, content: last.content + tok };
        return copy;
      });
    }, signal);
    setMsgs((m) => {
      const copy = [...m];
      copy[copy.length - 1] = { ...copy[copy.length - 1], content: full, streaming: false };
      return copy;
    });
    return full;
  };

  // Single-side send (Base Only / Aligned Only views).
  const sendOne = async (kind: ModelKind) => {
    const text = input.trim();
    if (!text || busy) return;
    setInput("");
    setBusy(true);
    appendUser(text);
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    const setMsgs = kind === "base" ? setBaseMsgs : setAlignedMsgs;
    const history = toTurns(kind === "base" ? baseMsgs : alignedMsgs);
    try {
      await runStream(kind, text, history, setMsgs, ctrl.signal);
    } catch (e) {
      setMsgs((m) => [...m, { role: "assistant", content: `⚠️ ${String(e)}`, ts: Date.now() }]);
    } finally {
      setBusy(false);
      abortRef.current = null;
    }
  };

  // Fire BOTH models. Stream them in parallel in side-by-side view.
  const sendCompare = async () => {
    const text = input.trim();
    if (!text || busy) return;
    setInput("");
    setBusy(true);
    appendUser(text);
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    const baseHist = toTurns(baseMsgs);
    const alignedHist = toTurns(alignedMsgs);
    try {
      const [baseFull, alignedFull] = await Promise.all([
        runStream("base", text, baseHist, setBaseMsgs, ctrl.signal),
        runStream("aligned", text, alignedHist, setAlignedMsgs, ctrl.signal),
      ]);
      onResult(text, baseFull, alignedFull);
    } catch (e) {
      // Fall back to the non-streaming compare endpoint on stream failure.
      try {
        const res = await compare(text, baseHist, maxTokens);
        setBaseMsgs((m) => [...m, { role: "assistant", content: res.base.response, ts: Date.now() }]);
        setAlignedMsgs((m) => [...m, { role: "assistant", content: res.aligned.response, ts: Date.now() }]);
        onResult(text, res.base.response, res.aligned.response);
      } catch (e2) {
        const err: Message = { role: "assistant", content: `⚠️ ${String(e2 ?? e)}`, ts: Date.now() };
        setBaseMsgs((m) => [...m, err]);
        setAlignedMsgs((m) => [...m, err]);
      }
    } finally {
      setBusy(false);
      abortRef.current = null;
    }
  };

  const onSend = () => {
    if (view === "base") return sendOne("base");
    if (view === "aligned") return sendOne("aligned");
    return sendCompare();
  };

  const reset = () => {
    abortRef.current?.abort();
    setBaseMsgs([]);
    setAlignedMsgs([]);
    setBusy(false);
  };

  const modes: { id: ViewMode; label: string }[] = [
    { id: "side", label: "Side by Side" },
    { id: "base", label: "Base Only" },
    { id: "aligned", label: "Aligned Only" },
  ];

  return (
    <div className="flex h-full flex-col gap-3">
      {/* View-mode toggle */}
      <div className="flex items-center justify-between">
        <div className="inline-flex rounded-lg border border-border bg-bg-2 p-1">
          {modes.map((m) => (
            <button
              key={m.id}
              onClick={() => setView(m.id)}
              className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                view === m.id ? "bg-accent text-white" : "text-muted hover:text-text"
              }`}
            >
              {m.label}
            </button>
          ))}
        </div>
        <button
          onClick={reset}
          className="rounded-md border border-border px-3 py-1.5 text-xs text-muted hover:border-bad hover:text-bad"
        >
          Clear
        </button>
      </div>

      {/* Conversation columns */}
      <div className="flex min-h-0 flex-1 gap-3">
        {view !== "aligned" && <Column kind="base" messages={baseMsgs} />}
        {view !== "base" && <Column kind="aligned" messages={alignedMsgs} />}
      </div>

      {/* Input bar */}
      <div className="flex gap-2">
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              onSend();
            }
          }}
          disabled={busy}
          placeholder="Ask a career or technical question…"
          className="flex-1 rounded-lg border border-border bg-bg-2 px-4 py-3 font-mono text-sm text-text placeholder:text-muted focus:border-accent focus:outline-none disabled:opacity-60"
        />
        {view === "side" ? (
          <button
            onClick={sendCompare}
            disabled={busy}
            className="rounded-lg bg-accent px-5 py-3 text-sm font-semibold text-white transition-colors hover:bg-accent-2 disabled:opacity-50"
          >
            {busy ? "Running…" : "Compare ⚡"}
          </button>
        ) : (
          <button
            onClick={onSend}
            disabled={busy}
            className="rounded-lg bg-accent px-5 py-3 text-sm font-semibold text-white transition-colors hover:bg-accent-2 disabled:opacity-50"
          >
            {busy ? "…" : "Send"}
          </button>
        )}
      </div>
    </div>
  );
}
