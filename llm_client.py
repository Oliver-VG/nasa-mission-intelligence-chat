from typing import Dict, List
from openai import OpenAI

def generate_response(openai_key: str, user_message: str, context: str, 
                     conversation_history: List[Dict], model: str = "gpt-3.5-turbo") -> str:
    """Generate response using OpenAI with context"""

    # TODO: Define system prompt
    system_prompt = (
        "You are a NASA mission document analyst. "
        "Answer questions using ONLY the information contained in the retrieved documents provided. "
        "Do not use outside knowledge, training data, or general expertise to supplement your answer. "
        "If the retrieved documents do not contain enough information to answer the question, "
        "say so explicitly rather than filling in from memory. "
        "Never fabricate claims, citations, or details not present in the provided context."
    )

    # TODO: Set context in messages
    messages = [{"role": "system", "content": system_prompt}]
    if context:
        messages.append({
            "role": "system",
            "content": f"Use the following retrieved NASA mission documents as context:\n\n{context}"
        })

    # TODO: Add chat history
    for msg in conversation_history:
        if msg.get("role") in ("user", "assistant"):
            messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": user_message})

    # TODO: Creaet OpenAI Client
    client = OpenAI(api_key=openai_key)

    # TODO: Send request to OpenAI
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.3,
        max_tokens=1000
    )

    # TODO: Return response
    return response.choices[0].message.content