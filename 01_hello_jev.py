"""01. Noul questions"""

import time

from dotenv import load_dotenv
from langchain_typesafe import Noul, TypeSafeClassifier

load_dotenv()

# managed jev (requires TYPESAFE_API_KEY)
# classifier = TypeSafeClassifier()

# local Jev
classifier = TypeSafeClassifier(
    base_url="http://localhost:11434",
    model="tev1",
    api_key="ollama",
    timeout=300,  # first call loads the model into memory, which can take minutes
)

# The key ("urgent") is how you read the answer back
QUESTIONS = {
    "urgent": Noul(instructions="Does this message need attention right now?")
}

STATE = "The deploy failed twice and customers are seeing 500s. Can someone look now?"

start = time.perf_counter()
response = classifier.invoke({"state": STATE, "questions": QUESTIONS})
elapsed_ms = (time.perf_counter() - start) * 1000

urgency = response.nouls["urgent"].noul

print(f"Model: {response.model}")
print(f"urgent: {urgency:.3f} (prob. the answer is yes)")
print(f"latency: {elapsed_ms:.0f} ms")

# Plain code branches on the number. No parsing.
if urgency >= 0.8:
    print("→ paging the on-call engineer")
else:
    print("→ Open regular Support ticket")