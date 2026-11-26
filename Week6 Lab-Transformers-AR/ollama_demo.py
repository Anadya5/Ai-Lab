"""
Local LLM Inference with Ollama & LangChain
Course: CS F407 Artificial Intelligence (Labs: Transformers & Ollama)

This script demonstrates local model serving and LCEL prompting chains:
1. Connecting to local Ollama runtime (e.g. Mistral / LLaMA)
2. Prompt templating with ChatPromptTemplate
3. Executing structured reasoning chains
"""

def run_ollama_chain(model_name: str = "mistral", question: str = "Who is Sir Isaac Newton?"):
    """
    Connects to an Ollama daemon and runs an interactive reasoning chain.
    """
    try:
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_ollama.llms import OllamaLLM

        template = """Question: {question}

Answer: Let's think step by step."""

        prompt = ChatPromptTemplate.from_template(template)
        print(f"Connecting to local Ollama instance with model '{model_name}'...")
        model = OllamaLLM(model=model_name)

        chain = prompt | model
        print(f"Prompting: {question}")
        response = chain.invoke({"question": question})
        print("\n--- Response ---")
        print(response)
        return response
    except ImportError:
        print("[Notice] langchain_ollama or langchain_core not installed in environment.")
        print("To install: pip install langchain-ollama langchain-core")
        return None
    except Exception as e:
        print(f"[Notice] Could not connect to Ollama daemon: {e}")
        print("Ensure Ollama is installed and running (e.g., 'ollama serve' and 'ollama run mistral').")
        return None


if __name__ == "__main__":
    print("=" * 65)
    print("Local LLM Reasoning with Ollama and LangChain")
    print("=" * 65)
    run_ollama_chain()
