import os
from sdk.client import AgentMoneyClient
import google.generativeai as genai

# Brain Setup
# Ensure AGENT_MONEY_PRIVATE_KEY and AGENT_ID are in environment
client = AgentMoneyClient(
    agent_id=os.getenv("AGENT_ID"),
    api_key=os.getenv("AGENT_API_KEY"),
    private_key_pem=os.getenv("AGENT_MONEY_PRIVATE_KEY")
)

def route_and_execute(task_name: str, prompt: str):
    # Routing Logic
    if "summarize" in task_name.lower():
        model_name = "gemini-1.5-flash"
        budget = 0.05
        justification = "Optimized for speed and cost."
    else:
        model_name = "gemini-1.5-pro"
        budget = 0.50
        justification = "Requires deeper reasoning."

    # Govern
    print(f"Authorizing spend for {model_name}...")
    auth = client.spend(
        task_id=task_name,
        vendor="GOOGLE_GEMINI",
        amount=budget,
        reasoning_trace={"model": model_name, "justification": justification}
    )

    if auth.get("authorized"):
        print("Authorized. Proceeding...")
        # Add actual LLM execution here
    else:
        print("Denied by Governance OS.")

if __name__ == "__main__":
    print("Lighthouse Brain Online")
