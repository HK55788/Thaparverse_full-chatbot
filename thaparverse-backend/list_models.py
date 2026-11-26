"""
list_models.py
--------------
Diagnostic. Run this when /ask or /chat returns a 404 about a model name:

    python list_models.py

Gemini retires model aliases every few months (see CLAUDE.md, Known issue #1).
This prints the names your API key can actually use right now — copy the one
you want into MODEL_CANDIDATES at the top of rag/answer.py.

It also distinguishes the three failures that all look alike from the app:
  404  -> the model name is retired. Fix: use a name from this list.
  429  -> you are over quota / rate limit. Fix: wait, or check billing. The
          model name is fine; changing it will NOT help.
  403/401 -> the API key is wrong or not enabled.
"""

import os

from dotenv import load_dotenv

load_dotenv()


def main() -> None:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("No GEMINI_API_KEY found in .env — add it from aistudio.google.com")
        return

    import google.generativeai as genai
    genai.configure(api_key=api_key)

    try:
        models = list(genai.list_models())
    except Exception as exc:  # noqa: BLE001
        print(f"Could not list models: {exc}")
        if "429" in str(exc):
            print("\n-> That is a QUOTA error, not a model-name problem.")
        return

    usable = [
        m for m in models
        if "generateContent" in getattr(m, "supported_generation_methods", [])
    ]
    print(f"{len(usable)} model(s) support generateContent with this key:\n")
    for m in usable:
        print(f"  {m.name.replace('models/', '')}")

    print("\nPaste a working name into MODEL_CANDIDATES in rag/answer.py.")


if __name__ == "__main__":
    main()
