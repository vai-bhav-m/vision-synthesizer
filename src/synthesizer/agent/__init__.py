"""Built-in assistant: chat with an LLM that designs, previews and generates datasets.

The assistant is an MCP client of Synthesizer's own MCP server (run in-process),
so it has exactly the tools and safety checks Claude Desktop gets. Providers are
pluggable (see ``providers``); the loop and UIs only use ``types``.
"""
