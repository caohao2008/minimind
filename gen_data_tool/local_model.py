import os
import sys
import random
import torch
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

device = "cuda" if torch.cuda.is_available() else "cpu"


def load_local_model(weight="full_sft", hidden_size=768, num_hidden_layers=8, use_moe=False):
    tokenizer = AutoTokenizer.from_pretrained(str(PROJECT_ROOT / "model"))
    model = MiniMindForCausalLM(MiniMindConfig(
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        use_moe=use_moe
    ))
    moe_suffix = "_moe" if use_moe else ""
    ckp_path = PROJECT_ROOT / "out" / f"{weight}_{hidden_size}{moe_suffix}.pth"
    if not ckp_path.exists():
        raise FileNotFoundError(f"权重文件不存在: {ckp_path}")
    model.load_state_dict(torch.load(str(ckp_path), map_location=device), strict=True)
    model = model.half().eval().to(device)
    return model, tokenizer


def local_generate(model, tokenizer, prompt, max_new_tokens=256, temperature=0.85, top_p=0.85):
    random_seed = random.randint(0, 2 ** 32 - 1)
    random.seed(random_seed)
    torch.manual_seed(random_seed)

    conversation = [{"role": "user", "content": prompt}]
    try:
        new_prompt = tokenizer.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=True
        )
    except Exception:
        new_prompt = tokenizer.bos_token + prompt

    inputs = tokenizer(new_prompt, return_tensors="pt", truncation=True).to(device)

    with torch.no_grad():
        generated_ids = model.generate(
            inputs=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=max_new_tokens,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            top_p=top_p,
            temperature=temperature,
        )

    response = tokenizer.decode(
        generated_ids[0][len(inputs["input_ids"][0]):],
        skip_special_tokens=True
    )
    return response.strip()
