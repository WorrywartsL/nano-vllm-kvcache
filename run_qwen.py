from transformers import AutoTokenizer
from nanovllm import LLM, SamplingParams

MODEL_PATH = "./models/Qwen2.5-1.5B-Instruct"
def main():
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
    )
    llm = LLM(
        MODEL_PATH,
        enforce_eager = True,
    )

    messages = [
        {"role":"user", "content":"解释一下什么是Kv Cache?"}
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize = False,
        add_generation_prompt=True,
    )

    sampling_params = SamplingParams(
        temperature=0.1,
        max_tokens=64,
    )

    outputs = llm.generate([prompt],sampling_params)

    for out in outputs:
        if isinstance(out, dict):
            text = out.get("text")
            if text is None and "token_ids" in out:
                text = tokenizer.decode(out["token_ids"],skip_special_tokens=True)
        else:
            text = getattr(out,"text",str(out))
        print(text)

if __name__ == "__main__":
    main()
