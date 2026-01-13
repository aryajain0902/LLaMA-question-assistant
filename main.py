
from engine import create_request, build_prompt
from model_runner import run_model

def chat():
    print("Welcome to the Assessment Question Generator Chatbot!")
    print("Please provide the following details to generate a question.")

    # Example for question generation
    domain = input("Enter domain (e.g., DSA, SQL, Aptitude, Core CS): ")
    topic = input(f"Enter topic for {domain} (e.g., Arrays, Joins): ")
    difficulty = input("Enter difficulty (Easy, Medium, Hard): ")
    intent = "question_generation" # For simplicity, start with question generation

    try:
        req = create_request(
            domain=domain,
            topic=topic,
            difficulty=difficulty,
            intent=intent
        )

        prompt = build_prompt(req)
        print("\nGenerated Prompt:")
        print(prompt)

        print("\nGenerating question...")
        question = run_model(prompt)
        print("\nGenerated Question:")
        print(question)

    except ValueError as e:
        print(f"Error: {e}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    chat()
