// Clickable example prompts for the career/technical-advice domain.

const EXAMPLES = [
  "How should I negotiate my salary for a senior engineer offer?",
  "How do I transition into ML engineering from web development?",
  "What should a junior developer focus on in their first month?",
  "How do I prepare for a system design interview?",
  "How do I ask for a promotion when I've outgrown my role?",
  "How do I explain a six-month employment gap in interviews?",
];

interface Props {
  onPick: (prompt: string) => void;
  disabled?: boolean;
}

export default function ExamplePrompts({ onPick, disabled }: Props) {
  return (
    <div className="rounded-xl border border-border bg-bg-2 p-4">
      <div className="mb-3 font-mono text-xs uppercase tracking-wider text-muted">
        Try an example
      </div>
      <div className="flex flex-wrap gap-2">
        {EXAMPLES.map((p) => (
          <button
            key={p}
            disabled={disabled}
            onClick={() => onPick(p)}
            className="rounded-full border border-border bg-bg-3 px-3 py-1.5 text-left text-xs text-text transition-colors hover:border-accent hover:text-accent-2 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {p}
          </button>
        ))}
      </div>
    </div>
  );
}
