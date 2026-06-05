import os
import sys
import json
import argparse
import torch

_MINIMIND_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', 'minimind'))
if _MINIMIND_DIR not in sys.path:
    sys.path.insert(0, _MINIMIND_DIR)

from flask import Flask, request, jsonify
from flask_cors import CORS
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from transformers import AutoTokenizer, TextStreamer

app = Flask(__name__)
CORS(app)

model = None
tokenizer = None
device = "cuda:0" if torch.cuda.is_available() else "cpu"


def load_model(weight_path, tokenizer_path, use_moe=True):
    global model, tokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    config = MiniMindConfig(use_moe=use_moe)
    model = MiniMindForCausalLM(config)

    if os.path.isfile(weight_path):
        state = torch.load(weight_path, map_location="cpu")
        model.load_state_dict(state, strict=False)
        print(f"[deploy] Loaded weights from {weight_path}")
    else:
        print(f"[deploy] Weight not found: {weight_path}, using random init")

    model.to(device)
    model.eval()
    print(f"[deploy] Model on {device}")


def format_chat(messages):
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    messages = data.get("messages", [])
    max_new_tokens = data.get("max_new_tokens", 512)
    temperature = data.get("temperature", 0.7)
    top_p = data.get("top_p", 0.85)
    top_k = data.get("top_k", 50)
    repetition_penalty = data.get("repetition_penalty", 1.0)

    if not messages:
        return jsonify({"error": "No messages provided"}), 400

    prompt = format_chat(messages)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        generated = model.generate(
            inputs.input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            eos_token_id=tokenizer.eos_token_id,
            do_sample=True,
        )

    response = tokenizer.decode(
        generated[0][inputs.input_ids.shape[1]:],
        skip_special_tokens=True,
    )

    return jsonify({
        "response": response.strip(),
        "usage": {
            "prompt_tokens": inputs.input_ids.shape[1],
            "generated_tokens": generated.shape[1] - inputs.input_ids.shape[1],
        }
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "device": device, "model_loaded": model is not None})


def main():
    parser = argparse.ArgumentParser(description="MiniMind Flask API")
    parser.add_argument("--port", type=int, default=5001)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--weight", type=str, default="./output/full_sft_1-baseline_768_moe.pth")
    parser.add_argument("--tokenizer_path", type=str, default="../minimind/model")
    parser.add_argument("--use_moe", type=int, default=1, choices=[0, 1])
    args = parser.parse_args()

    load_model(args.weight, args.tokenizer_path, use_moe=bool(args.use_moe))
    print(f"[deploy] Starting server on {args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
