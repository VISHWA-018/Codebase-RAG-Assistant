"""
Synthesis: turn retrieved chunks + the user's question into a grounded answer.

Uses the Anthropic API (Claude) by default. The prompt requires the model to
cite file:line for every claim and to distinguish "what the code does" from
"my inference about intent".
"""

from __future__ import annotations

import src.config  # noqa: F401 - loads .env

SYSTEM_PROMPT = """You are a senior engineer explaining a codebase to a teammate.
You will be given the developer's question and a set of retrieved code chunks,
each labeled with its file path and line range.

Rules:
- Ground every factual claim in the provided chunks. Cite the file and line
  range for each claim, like: (src/auth/session.py:22-28)
- If you are inferring intent rather than describing what the code literally
  does, say so explicitly ("This appears to be intended for...").
- If the retrieved chunks are insufficient to answer confidently, say so
  instead of guessing.
- When explaining a flow across multiple functions, present it in call order
  if that information is available, not in retrieval-score order.
- Be concise. Prefer a short explanation plus the key code reference over a
  long essay.
"""


def _format_chunks_for_prompt(chunks: list[dict]) -> str:
    blocks = []
    for c in chunks:
        meta = c["metadata"]
        header = f"[{meta['file_path']}:{meta['start_line']}-{meta['end_line']}] {meta.get('symbol_path', '')}"
        doc = f"\n# {meta['docstring']}" if meta.get("docstring") else ""
        blocks.append(f"{header}{doc}\n```{meta.get('language', '')}\n{c['code']}\n```")
    return "\n\n".join(blocks)


def synthesize_answer(question: str, retrieved_chunks: list[dict], model: str = "claude-sonnet-4-6") -> str:
    import anthropic

    client = anthropic.Anthropic()
    context_block = _format_chunks_for_prompt(retrieved_chunks)

    user_message = f"""Question: {question}

Retrieved code chunks:

{context_block}

Answer the question using only the chunks above."""

    response = client.messages.create(
        model=model,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )
    return "".join(block.text for block in response.content if hasattr(block, "text"))


def explain_code_target(target_label: str, chunks: list[dict], model: str = "claude-sonnet-4-6") -> str:
    """Generate a structured explanation for a selected file/symbol using Claude."""
    question = (
        f"Explain `{target_label}` in detail: its responsibilities, inputs/outputs, "
        f"key control flow, dependencies, and any potential edge cases."
    )
    return synthesize_answer(question, chunks, model=model)
