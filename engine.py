
"""
engine.py
CPU layer of the chatbot:
- Creates request objects
- Validates request using schema
- Builds strict prompts for the model
"""

from schema import DOMAINS, DIFFICULTIES, INTENTS


# -----------------------------
# Part A: Request Builder
# -----------------------------
def create_request(domain, topic, difficulty, intent, question=None, user_answer=None):
    """
    Creates a structured request dictionary.
    """
    req = {
        "domain": domain,
        "topic": topic,
        "difficulty": difficulty,
        "intent": intent
    }

    if question is not None:
        req["question"] = question

    if user_answer is not None:
        req["user_answer"] = user_answer

    return req


# -----------------------------
# Part B: Validation
# -----------------------------
def validate_request(req):
    """
    Validates request fields against schema.py
    """
    domain = req.get("domain")
    topic = req.get("topic")
    difficulty = req.get("difficulty")
    intent = req.get("intent")

    if domain not in DOMAINS:
        raise ValueError(f"Invalid domain: {domain}. Allowed: {list(DOMAINS.keys())}")

    if topic not in DOMAINS[domain]:
        raise ValueError(
            f"Invalid topic '{topic}' for domain '{domain}'. Allowed: {DOMAINS[domain]}"
        )

    if difficulty not in DIFFICULTIES:
        raise ValueError(f"Invalid difficulty: {difficulty}. Allowed: {DIFFICULTIES}")

    if intent not in INTENTS:
        raise ValueError(f"Invalid intent: {intent}. Allowed: {INTENTS}")

    # Intent-specific required fields
    if intent in ["question_explanation", "answer_evaluation"]:
        if "question" not in req or not req["question"]:
            raise ValueError("Missing 'question' for this intent.")

    if intent == "answer_evaluation":
        if "user_answer" not in req or not req["user_answer"]:
            raise ValueError("Missing 'user_answer' for answer_evaluation intent.")


# -----------------------------
# Part C: Prompt Builder (CPU)
# -----------------------------
def build_prompt(req):
    """
    Builds strict prompts for consistent outputs.
    """
    validate_request(req)

    domain = req["domain"]
    topic = req["topic"]
    difficulty = req["difficulty"]
    intent = req["intent"]

    if intent == "question_generation":
        return f"""
You are a STRICT assessment question generator.

TASK:
Generate exactly ONE question.

CONSTRAINTS:
- Domain: {domain}
- Topic: {topic}
- Difficulty: {difficulty}

STRICT RULES:
- Output ONLY the question.
- The question must be ONE sentence.
- Do NOT include options (A/B/C/D).
- Do NOT include multiple parts/subquestions.
- Do NOT include explanations or answers.
- Do NOT add extra text like "Question:" or greetings.

Now generate the question:
""".strip()

    elif intent == "question_explanation":
        question = req["question"]
        return f"""
You are a tutor.

Explain the question below in very simple words.
Do NOT solve it.
Do NOT provide the final answer.
Keep it short and clear.

Question:
{question}
""".strip()

    elif intent == "answer_evaluation":
        question = req["question"]
        user_answer = req["user_answer"]
        return f"""
You are an evaluator.

Check the user's answer.

Rules:
- Say only: Correct ✅ or Incorrect ❌
- Then give a short explanation in 2-3 lines.
- If incorrect, give the correct answer briefly.

Question:
{question}

User Answer:
{user_answer}
""".strip()

    else:
        raise ValueError("Unsupported intent")
