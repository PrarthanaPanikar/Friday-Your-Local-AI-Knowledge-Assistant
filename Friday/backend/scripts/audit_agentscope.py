"""Audit OllamaChatModel configuration details."""

import inspect

print("=" * 70)
print("OLLAMA CONFIGURATION AUDIT")
print("=" * 70)

print("\n1. OllamaCredential")
print("-" * 70)
try:
    from agentscope.credential import OllamaCredential
    print(f"âœ“ from agentscope.credential import OllamaCredential")
    print(f"  __init__: {inspect.signature(OllamaCredential.__init__)}")

    # Try to see the fields
    if hasattr(OllamaCredential, 'model_fields'):
        print(f"  Pydantic fields:")
        for field_name, field_info in OllamaCredential.model_fields.items():
            print(f"    {field_name}: {field_info.annotation}")
except Exception as e:
    print(f"âœ— {e}")

print("\n2. OllamaChatModel.Parameters")
print("-" * 70)
try:
    from agentscope.model import OllamaChatModel
    print(f"âœ“ OllamaChatModel.Parameters exists")
    if hasattr(OllamaChatModel, 'Parameters'):
        print(f"  __init__: {inspect.signature(OllamaChatModel.Parameters.__init__)}")
        if hasattr(OllamaChatModel.Parameters, 'model_fields'):
            print(f"  Parameters fields:")
            for field_name, field_info in OllamaChatModel.Parameters.model_fields.items():
                print(f"    {field_name}: {field_info.annotation}")
except Exception as e:
    print(f"âœ— {e}")

print("\n3. Create a sample OllamaChatModel")
print("-" * 70)
try:
    from agentscope.model import OllamaChatModel
    from agentscope.credential import OllamaCredential

    # Try creating a credential
    cred = OllamaCredential(model_name="qwen3:1.7b", api_url="http://localhost:11434")
    print(f"âœ“ Created OllamaCredential:")
    print(f"  model_name: {cred.model_name}")
    print(f"  api_url: {cred.api_url}")

    # Try creating a model
    model = OllamaChatModel(credential=cred, model="qwen3:1.7b")
    print(f"âœ“ Created OllamaChatModel")
    print(f"  model: {model.model_name}")
    print(f"  context_size: {model.context_size}")

except Exception as e:
    print(f"âœ— Error creating model: {e}")
    import traceback
    traceback.print_exc()

print("\n4. Agent with OllamaChatModel")
print("-" * 70)
try:
    from agentscope.agent import Agent
    from agentscope.model import OllamaChatModel
    from agentscope.credential import OllamaCredential

    cred = OllamaCredential(model_name="qwen3:1.7b", api_url="http://localhost:11434")
    model = OllamaChatModel(credential=cred, model="qwen3:1.7b")

    agent = Agent(
        name="friday",
        system_prompt="You are a helpful assistant.",
        model=model,
    )
    print(f"âœ“ Created Agent with OllamaChatModel")
    print(f"  Agent name: {agent.name}")
    print(f"  System prompt set: {agent.system_prompt is not None}")

except Exception as e:
    print(f"âœ— Error creating agent: {e}")
    import traceback
    traceback.print_exc()

print("\n5. Agent.reply() with a message")
print("-" * 70)
try:
    from agentscope.agent import Agent
    from agentscope.message import UserMsg
    from agentscope.model import OllamaChatModel
    from agentscope.credential import OllamaCredential
    import asyncio

    cred = OllamaCredential(model_name="qwen3:1.7b", api_url="http://localhost:11434")
    model = OllamaChatModel(credential=cred, model="qwen3:1.7b")

    agent = Agent(
        name="friday",
        system_prompt="You are a helpful assistant. Answer concisely.",
        model=model,
    )

    # Create a user message
    user_msg = UserMsg(content="What is 2+2?", name="user")
    print(f"âœ“ Created UserMsg")

    # Try calling reply (it's async, so we need to run it)
    print(f"  Calling agent.reply() (this will take a moment)...")
    response = asyncio.run(agent.reply(user_msg))
    print(f"âœ“ Agent replied:")
    print(f"  Response type: {type(response).__name__}")
    print(f"  Response content (first 100 chars): {str(response.content)[:100]}")

except Exception as e:
    print(f"âœ— Error: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 70)
print("AUDIT COMPLETE")
print("=" * 70)
