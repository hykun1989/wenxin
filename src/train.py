# LoRA/PEFT training script for supervised fine-tuning (SFT)
# Supports HuggingFace transformers models for local fine-tuning.
# Note: This script assumes you have GPUs and that base_model in config.yaml is a HF model id (e.g., 'baichuan-inc/baichuan-7b' or 'meta-llama/Llama-2-7b-chat-hf')
import os, yaml, argparse, math
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, DataCollatorForLanguageModeling
from peft import get_peft_model, LoraConfig, TaskType, prepare_model_for_kbit_training
from transformers import Trainer
import torch
from pathlib import Path

def load_config(cfg_path):
    with open(cfg_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def preprocess(tokenizer, examples, max_length=1024):
    # assume each example is {'prompt':..., 'response':...}
    inputs = []
    for ex in examples:
        prompt = ex.get('prompt','')
        response = ex.get('response','')
        text = prompt + '\n' + response
        inputs.append(text)
    tokenized = tokenizer(inputs, truncation=True, max_length=max_length, padding='max_length')
    tokenized['labels'] = tokenized['input_ids'].copy()
    return tokenized

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config.yaml')
    parser.add_argument('--output_dir', type=str, default='artifacts/lora_model')
    args = parser.parse_args()
    cfg = load_config(args.config)
    model_cfg = cfg.get('model',{})
    base_model = model_cfg.get('base_model', None)
    if not base_model:
        raise ValueError('Please set model.base_model in config.yaml to a HuggingFace model id for local fine-tuning.')
    if model_cfg.get('api_provider','').lower() == 'gemini' and model_cfg.get('use_api', True):
        raise RuntimeError('Gemini API does not currently support weight fine-tuning via this script. Use a local HF model id.')

    dataset_path = cfg.get('data',{}).get('dataset_path','data/train.jsonl')
    # load data (expect jsonl with prompt/response)
    ds = load_dataset('json', data_files=dataset_path, split='train')
    examples = []
    for item in ds:
        # try multiple possible fieldnames
        prompt = item.get('prompt') or ('\n'.join(item.get('context',[])) if item.get('context') else '')
        response = item.get('response') or item.get('target') or ''
        examples.append({'prompt': prompt, 'response': response})
    # tokenizer & model
    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(base_model, device_map='auto', torch_dtype=torch.float16)

    # prepare for kbit training if needed
    model = prepare_model_for_kbit_training(model)
    lora_cfg = LoraConfig(
        r=cfg.get('training',{}).get('lora',{}).get('r',8),
        lora_alpha=cfg.get('training',{}).get('lora',{}).get('alpha',16),
        target_modules=["q_proj","v_proj"],
        lora_dropout=cfg.get('training',{}).get('lora',{}).get('dropout',0.05),
        bias="none",
        task_type=TaskType.CAUSAL_LM
    )
    model = get_peft_model(model, lora_cfg)

    # preprocess dataset
    tokenized = preprocess(tokenizer, examples, max_length=1024)
    # build dataset object
    import torch
    class SimpleDataset(torch.utils.data.Dataset):
        def __init__(self, tokenized):
            self.ids = tokenized['input_ids']
            self.attn = tokenized['attention_mask']
            self.labels = tokenized['labels']
        def __len__(self): return len(self.ids)
        def __getitem__(self, i):
            return {'input_ids': torch.tensor(self.ids[i]), 'attention_mask': torch.tensor(self.attn[i]), 'labels': torch.tensor(self.labels[i])}
    train_dataset = SimpleDataset(tokenized)

    # training args
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=cfg.get('training',{}).get('batch_size',4),
        num_train_epochs=cfg.get('training',{}).get('epochs',1),
        learning_rate=cfg.get('training',{}).get('lr',2e-5),
        fp16=True,
        save_total_limit=3,
        logging_steps=10,
        gradient_accumulation_steps=1,
        remove_unused_columns=False,
        report_to='none'
    )
    data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)
    trainer = Trainer(model=model, args=training_args, train_dataset=train_dataset, data_collator=data_collator)
    trainer.train()
    # save peft model
    model.save_pretrained(args.output_dir)
    print('LoRA model saved to', args.output_dir)
if __name__ == '__main__':
    main()
