# Frontend — RLHF/DPO Chat UI (Phase 6)

React + TypeScript + Vite + Tailwind. Split-screen **base vs aligned** chat with
live token streaming, reward-score visualization, and example prompts.

## Setup

```bash
cd frontend
npm install
cp .env.example .env       # point VITE_API_URL at the backend (default :8000)
npm run dev                # http://localhost:5173
```

Make sure the FastAPI backend (Phase 5) is running:

```bash
uvicorn backend.main:app --reload --port 8000
```

## Build

```bash
npm run build      # → dist/
npm run preview    # serve the production build on :4173
```

## What's here

| File | Purpose |
|------|---------|
| `src/api.ts` | Typed client for all backend endpoints + SSE streaming over POST |
| `src/components/ChatInterface.tsx` | Split-screen chat, view-mode toggle, Compare, streaming |
| `src/components/AlignmentVisualizer.tsx` | Reward scores + heuristic tone/structure/specificity bars |
| `src/components/ExamplePrompts.tsx` | Clickable career-advice prompts |
| `src/App.tsx` | Layout, health indicator, max-tokens control |

## Modes

- **Side by Side** — the *Compare* button streams both models in parallel.
- **Base Only** / **Aligned Only** — chat with a single model.
