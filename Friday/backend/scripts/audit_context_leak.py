"""Live check: does a shared Agent accumulate conversation context across
reply() calls, and does clearing state.context isolate requests?

Requires Ollama running with qwen3:1.7b.
"""

import asyncio

from app.agent.friday_agent import FridayAgent
from app.core.config import Settings


async def main() -> None:
    settings = Settings()
    agent = FridayAgent(settings)
    await agent._ensure_initialized()

    inner = agent._agent

    print("Context length before any call:", len(inner.state.context))

    await agent.answer_question(
        "What is supervised learning?",
        "Supervised learning uses labeled training data.",
        [{"file_name": "a.txt", "file_type": "txt", "pages": []}],
    )
    print("Context length after call 1:", len(inner.state.context))

    await agent.answer_question(
        "What is Python?",
        "Python is a programming language.",
        [{"file_name": "b.txt", "file_type": "txt", "pages": []}],
    )
    print("Context length after call 2:", len(inner.state.context))

    # Inspect what roles/names accumulated
    for m in inner.state.context:
        first_text = ""
        for b in m.content:
            if hasattr(b, "text"):
                first_text = b.text[:60]
                break
        print(f"  msg: role={m.role} name={m.name} text={first_text!r}")

    # Now clear and verify isolation
    inner.state.context.clear()
    print("Context length after clear:", len(inner.state.context))

    await agent.answer_question(
        "What is Python?",
        "Python is a programming language.",
        [{"file_name": "b.txt", "file_type": "txt", "pages": []}],
    )
    print("Context length after cleared call:", len(inner.state.context))
    roles = [(m.role, m.name) for m in inner.state.context]
    print("Messages in context after cleared call:", roles)


if __name__ == "__main__":
    asyncio.run(main())
