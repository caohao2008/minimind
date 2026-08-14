import os
import sys
import json

__package__ = "scripts"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch
import transformers
import argparse
import warnings
from transformers import AutoTokenizer, AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from model.model_lora import apply_lora, merge_lora

warnings.filterwarnings('ignore', category=UserWarning)


def convert_torch2transformers_minimind(lm_config, torch_path, transformers_path, tokenizer_path, dtype=torch.float16):
    MiniMindConfig.register_for_auto_class()
    MiniMindForCausalLM.register_for_auto_class("AutoModelForCausalLM")
    lm_model = MiniMindForCausalLM(lm_config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    state_dict = torch.load(torch_path, map_location=device)
    lm_model.load_state_dict(state_dict, strict=False)
    lm_model = lm_model.to(dtype)
    model_params = sum(p.numel() for p in lm_model.parameters() if p.requires_grad)
    print(f'模型参数: {model_params / 1e6} 百万 = {model_params / 1e9} B (Billion)')
    lm_model.save_pretrained(transformers_path, safe_serialization=False)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    tokenizer.save_pretrained(transformers_path)
    # ======= transformers-5.0的兼容低版本写法 =======
    if int(transformers.__version__.split('.')[0]) >= 5:
        tokenizer_config_path, config_path = os.path.join(transformers_path, "tokenizer_config.json"), os.path.join(transformers_path, "config.json")
        json.dump({**json.load(open(tokenizer_config_path, 'r', encoding='utf-8')), "tokenizer_class": "PreTrainedTokenizerFast", "extra_special_tokens": {}}, open(tokenizer_config_path, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
        config = json.load(open(config_path, 'r', encoding='utf-8'))
        config['rope_theta'] = lm_config.rope_theta; config['rope_scaling'] = None; del config['rope_parameters']
        json.dump(config, open(config_path, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    print(f"模型已保存为 Transformers-MiniMind 格式: {transformers_path}")


# QwenForCausalLM/LlamaForCausalLM结构兼容生态
def convert_torch2transformers(lm_config, torch_path, transformers_path, tokenizer_path, dtype=torch.float16):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    state_dict = torch.load(torch_path, map_location=device)
    common_config = {
        "vocab_size": lm_config.vocab_size,
        "hidden_size": lm_config.hidden_size,
        "intermediate_size": lm_config.intermediate_size,
        "num_hidden_layers": lm_config.num_hidden_layers,
        "num_attention_heads": lm_config.num_attention_heads,
        "num_key_value_heads": lm_config.num_key_value_heads,
        "head_dim": lm_config.hidden_size // lm_config.num_attention_heads,
        "max_position_embeddings": lm_config.max_position_embeddings,
        "rms_norm_eps": lm_config.rms_norm_eps,
        "rope_theta": lm_config.rope_theta,
        "tie_word_embeddings": lm_config.tie_word_embeddings
    }
    if not lm_config.use_moe:
        qwen_config = Qwen3Config(
            **common_config,
            use_sliding_window=False,
            sliding_window=None
        )
        qwen_model = Qwen3ForCausalLM(qwen_config)
    else:
        qwen_config = Qwen3MoeConfig(
            **common_config,
            num_experts=lm_config.num_experts,
            num_experts_per_tok=lm_config.num_experts_per_tok,
            moe_intermediate_size=lm_config.moe_intermediate_size,
            norm_topk_prob=lm_config.norm_topk_prob
        )
        qwen_model = Qwen3MoeForCausalLM(qwen_config)
        # ======= transformers-5.0的兼容低版本写法 =======
        if int(transformers.__version__.split('.')[0]) >= 5:
            new_sd = {k: v for k, v in state_dict.items() if 'experts.' not in k or 'gate.weight' in k}
            for l in range(lm_config.num_hidden_layers):
                p = f'model.layers.{l}.mlp.experts'
                new_sd[f'{p}.gate_up_proj'] = torch.cat([torch.stack([state_dict[f'{p}.{e}.gate_proj.weight'] for e in range(lm_config.num_experts)]), torch.stack([state_dict[f'{p}.{e}.up_proj.weight'] for e in range(lm_config.num_experts)])], dim=1)
                new_sd[f'{p}.down_proj'] = torch.stack([state_dict[f'{p}.{e}.down_proj.weight'] for e in range(lm_config.num_experts)])
            state_dict = new_sd

    qwen_model.load_state_dict(state_dict, strict=True)
    qwen_model = qwen_model.to(dtype)
    qwen_model.save_pretrained(transformers_path)
    model_params = sum(p.numel() for p in qwen_model.parameters() if p.requires_grad)
    print(f'模型参数: {model_params / 1e6} 百万 = {model_params / 1e9} B (Billion)')
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    tokenizer.save_pretrained(transformers_path)

    # ======= transformers-5.0的兼容低版本写法 =======
    if int(transformers.__version__.split('.')[0]) >= 5:
        tokenizer_config_path, config_path = os.path.join(transformers_path, "tokenizer_config.json"), os.path.join(transformers_path, "config.json")
        json.dump({**json.load(open(tokenizer_config_path, 'r', encoding='utf-8')), "tokenizer_class": "PreTrainedTokenizerFast", "extra_special_tokens": {}}, open(tokenizer_config_path, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
        config = json.load(open(config_path, 'r', encoding='utf-8'))
        config['rope_theta'] = lm_config.rope_theta; config['rope_scaling'] = None; del config['rope_parameters']
        json.dump(config, open(config_path, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    print(f"模型已保存为 Transformers 格式: {transformers_path}")


def convert_transformers2torch(transformers_path, torch_path):
    model = AutoModelForCausalLM.from_pretrained(transformers_path, trust_remote_code=True)
    torch.save({k: v.cpu().half() for k, v in model.state_dict().items()}, torch_path)
    print(f"模型已保存为 PyTorch 格式: {torch_path}")


def convert_merge_base_lora(lm_config, base_torch_path, lora_path, merged_torch_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    lm_model = MiniMindForCausalLM(lm_config).to(device)
    state_dict = torch.load(base_torch_path, map_location=device)
    lm_model.load_state_dict(state_dict, strict=False)
    apply_lora(lm_model)
    merge_lora(lm_model, lora_path, merged_torch_path)
    print(f"LoRA 已合并并保存为基模结构 PyTorch 格式: {merged_torch_path}")


def convert_jinja_to_json(jinja_path):
    with open(jinja_path, 'r') as f: template = f.read()
    escaped = json.dumps(template)
    print(f'"chat_template": {escaped}')


def convert_json_to_jinja(json_file_path, output_path):
    with open(json_file_path, 'r') as f: config = json.load(f)
    template = config['chat_template']
    with open(output_path, 'w') as f: f.write(template)
    print(f"模板已保存为 jinja 文件: {output_path}")


def build_lm_config(args):
    return MiniMindConfig(
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        max_seq_len=args.max_seq_len,
        use_moe=bool(args.use_moe)
    )


def main():
    parser = argparse.ArgumentParser(description="MiniMind 模型格式转换工具")

    task_choices = [
        "torch2transformers",          # torch -> transformers (Qwen3 结构，兼容生态)
        "torch2transformers_minimind", # torch -> transformers (MiniMind 原生结构)
        "transformers2torch",          # transformers -> torch
        "merge_lora",                  # base + lora -> merged torch
        "jinja2json",                  # jinja 模板 -> json 字符串
        "json2jinja",                  # json 中的 chat_template -> jinja 文件
    ]
    parser.add_argument("--task", type=str, required=True, choices=task_choices,
                        help="执行的任务类型")
    parser.add_argument("--torch_path", type=str, default=None,
                        help="torch 权重文件路径 (.pth)，用于 torch2transformers / merge_lora 的 base")
    parser.add_argument("--transformers_path", type=str, default=None,
                        help="transformers 模型目录，用于 torch2transformers 输出 / transformers2torch 输入")
    parser.add_argument("--tokenizer_path", type=str, default="../model/",
                        help="tokenizer 目录 (默认: ../model/)")
    parser.add_argument("--lora_path", type=str, default=None,
                        help="LoRA 权重文件路径 (.pth)，用于 merge_lora")
    parser.add_argument("--merged_torch_path", type=str, default=None,
                        help="合并后的 torch 权重输出路径，用于 merge_lora")
    parser.add_argument("--jinja_path", type=str, default=None,
                        help="jinja 模板文件路径，用于 jinja2json / json2jinja 输出")
    parser.add_argument("--json_path", type=str, default=None,
                        help="json 配置文件路径，用于 json2jinja 输入")
    parser.add_argument("--hidden_size", type=int, default=768, help="模型隐藏层维度")
    parser.add_argument("--num_hidden_layers", type=int, default=8, help="模型层数")
    parser.add_argument("--max_seq_len", type=int, default=8192, help="最大序列长度")
    parser.add_argument("--use_moe", type=int, default=0, choices=[0, 1], help="是否使用 MoE (0/1)")
    parser.add_argument("--dtype", type=str, default="float16", choices=["float16", "bfloat16"],
                        help="输出权重精度")
    args = parser.parse_args()

    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16

    if args.task in ["torch2transformers", "torch2transformers_minimind", "merge_lora"]:
        lm_config = build_lm_config(args)
    else:
        lm_config = None

    if args.task == "torch2transformers":
        if not args.torch_path or not args.transformers_path:
            parser.error("--task torch2transformers 需要 --torch_path 和 --transformers_path")
        convert_torch2transformers(lm_config, args.torch_path, args.transformers_path, args.tokenizer_path, dtype)

    elif args.task == "torch2transformers_minimind":
        if not args.torch_path or not args.transformers_path:
            parser.error("--task torch2transformers_minimind 需要 --torch_path 和 --transformers_path")
        convert_torch2transformers_minimind(lm_config, args.torch_path, args.transformers_path, args.tokenizer_path, dtype)

    elif args.task == "transformers2torch":
        if not args.transformers_path or not args.torch_path:
            parser.error("--task transformers2torch 需要 --transformers_path 和 --torch_path")
        convert_transformers2torch(args.transformers_path, args.torch_path)

    elif args.task == "merge_lora":
        if not args.torch_path or not args.lora_path or not args.merged_torch_path:
            parser.error("--task merge_lora 需要 --torch_path (base), --lora_path, --merged_torch_path")
        convert_merge_base_lora(lm_config, args.torch_path, args.lora_path, args.merged_torch_path)

    elif args.task == "jinja2json":
        if not args.jinja_path:
            parser.error("--task jinja2json 需要 --jinja_path")
        convert_jinja_to_json(args.jinja_path)

    elif args.task == "json2jinja":
        if not args.json_path or not args.jinja_path:
            parser.error("--task json2jinja 需要 --json_path (输入) 和 --jinja_path (输出)")
        convert_json_to_jinja(args.json_path, args.jinja_path)


if __name__ == '__main__':
    main()
