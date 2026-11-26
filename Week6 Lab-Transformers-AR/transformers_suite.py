"""
Transformers Architectural Exploration Suite
Course: CS F407 Artificial Intelligence (Labs: Transformers)

Demonstrates the 3 fundamental Transformer paradigms:
1. Encoder-Decoder Architecture (Translation / Seq2Seq: T5 & Bert2Bert)
2. Decoder-Only Architecture (Autoregressive Generation: GPT-2)
3. Encoder-Only Architecture (Bidirectional Representation & Classification: BERT)
"""

def demo_encoder_decoder():
    """
    Encoder-Decoder paradigm:
    The encoder processes the full source sequence bidirectionally,
    and the decoder autoregressively generates the target sequence
    using cross-attention over the encoder representations.
    """
    print("\n--- 1. Encoder-Decoder Architecture (Seq2Seq Translation) ---")
    try:
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

        model_name = "google-t5/t5-base"
        print(f"Loading {model_name}...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

        input_text = "translate English to French: The future of artificial intelligence is promising."
        inputs = tokenizer(input_text, return_tensors="pt")
        output = model.generate(**inputs, max_length=40)
        translated = tokenizer.decode(output[0], skip_special_tokens=True)
        print(f"Source: {input_text}")
        print(f"Target: {translated}")
    except Exception as e:
        print(f"Encoder-Decoder demo skipped or encountered: {e}")


def demo_decoder_only():
    """
    Decoder-Only paradigm:
    Uses causal attention masking to generate subsequent tokens one by one.
    P(x_t | x_{<t})
    """
    print("\n--- 2. Decoder-Only Architecture (Autoregressive Text Generation) ---")
    try:
        from transformers import pipeline

        generator = pipeline("text-generation", model="gpt2")
        prompt = "The future of AI is"
        res = generator(prompt, max_length=30, num_return_sequences=1)
        print(f"Prompt: {prompt}")
        print(f"Generated: {res[0]['generated_text']}")
    except Exception as e:
        print(f"Decoder-Only demo skipped or encountered: {e}")


def demo_encoder_only():
    """
    Encoder-Only paradigm:
    Uses bidirectional self-attention to encode entire context without causal masking.
    Ideal for sequence classification, sentiment analysis, and semantic embeddings.
    """
    print("\n--- 3. Encoder-Only Architecture (Sentiment Classification) ---")
    try:
        from transformers import pipeline

        classifier = pipeline("sentiment-analysis")
        sentence = "This laboratory exercise on transformers is clear, insightful, and practical."
        result = classifier(sentence)
        print(f"Sentence: {sentence}")
        print(f"Classification Result: {result}")
    except Exception as e:
        print(f"Encoder-Only demo skipped or encountered: {e}")


if __name__ == "__main__":
    print("=" * 65)
    print("Transformer Paradigms: Encoder-Decoder, Decoder-Only, Encoder-Only")
    print("=" * 65)
    demo_decoder_only()
    demo_encoder_only()
    demo_encoder_decoder()
