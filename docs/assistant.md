# Built-in assistant

`synth chat` (terminal) and `synth ui` (local web page) let you design, preview and generate datasets by talking to an LLM, without Claude Desktop or any other MCP client. Bring your own model: Anthropic, OpenAI, or a local OpenAI-compatible server (Ollama, vLLM, LM Studio).

## Setup

```bash
pip install -e ".[assistant]"        # anthropic + openai SDKs
export ANTHROPIC_API_KEY=...         # or OPENAI_API_KEY=...
synth ui                             # opens a chat page in your browser
synth chat                           # same assistant in the terminal
```

| Provider | How | Default model |
|---|---|---|
| Anthropic | `ANTHROPIC_API_KEY` (or an `ant auth login` profile), `--provider anthropic` | `claude-opus-5-5` |
| OpenAI | `OPENAI_API_KEY`, `--provider openai --model <id>` | none: pass `--model` |
| Local | `--provider local --base-url http://localhost:11434/v1 --model qwen3` (Ollama example) | none: pass `--model` |

Without `--provider`, the assistant uses Anthropic if `ANTHROPIC_API_KEY` is set, otherwise OpenAI if `OPENAI_API_KEY` is set. Local models need solid tool calling and image input to do well. Small models often struggle with long specs.

Both commands take `--workspace` and `--read-dir`, like `synth mcp`. The assistant can write only inside the workspace.

## What it does

The assistant follows the same workflow as the MCP server ([mcp.md](mcp.md)):

1. It asks what you want to detect and with which cameras.
2. It inspects your meshes (or creates them from photos via your image-to-3D server).
3. It writes the spec and renders labelled previews.
4. It tells you how long the full run will take, then starts the job and reports progress.

Preview images appear inline in the web page. In the terminal, their paths are printed; pass `--open-images` to open them. They are saved under `<workspace>/previews/chat/<session>/`, along with a `transcript.json`. The model also sees the previews, so it can catch problems itself, such as dark images or objects out of view.

## Approval

Starting a generation always needs **your** yes. When the model calls `start_generation`, the app itself shows the spec, the image count, the output folder and the estimated time. In the terminal this is a `[y/N]` prompt; in the web page, a card with Start and Cancel buttons. The job starts only if you confirm, whatever the model put in its request. If you decline, the model is told and asks what to change.

## Commands (terminal)

`/help`, `/usage` (tokens used so far), `/save` (write the transcript now), `/quit`. `synth chat "first message"` starts the conversation with that message.

## How it works

The assistant is an MCP client of Synthesizer's own MCP server, run in the same process. It has exactly the tools and safety checks Claude Desktop gets, and new tools show up in both. The parts:

- [`agent/types.py`](../src/synthesizer/agent/types.py): provider-neutral messages, tool calls and results.
- [`agent/providers.py`](../src/synthesizer/agent/providers.py): adapters built on the official `anthropic` and `openai` SDKs.
- [`agent/loop.py`](../src/synthesizer/agent/loop.py): the loop (model, tools, results, and so on until the model is done), with the approval gate.
- [`agent/terminal.py`](../src/synthesizer/agent/terminal.py) and [`agent/web.py`](../src/synthesizer/agent/web.py): the two front ends.

The conversation history is append-only, so provider prompt caching keeps working across a long session.

With Claude, the assistant uses Claude Opus 5.5 by default, with adaptive thinking, prompt caching and server-side refusal fallbacks enabled.

To add a provider, implement `Provider.complete(system, messages, tools) -> ModelReply` from `types.py` and register it in `make_provider`.
