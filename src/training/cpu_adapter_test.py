"""Optional CPU Trainer/PEFT integration on random tiny Llama, NOT 8B QLoRA."""
import argparse
from pathlib import Path

from .config import ROOT, save_json
from .prepare_data import TargetOnlyCollator


def run(output):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainingArguments
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty CPU test output directory")
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    # Fork only the CPU RNG; do not query or seed CUDA for this diagnostic.
    torch.random.default_generator.manual_seed(42)
    config = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                         max_position_embeddings=64, bos_token_id=1, eos_token_id=2, pad_token_id=0)
    base = LlamaForCausalLM(config)
    base.save_pretrained(output / "tiny_random_base", safe_serialization=True)
    model = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, lora_dropout=0.,
                           target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"], task_type="CAUSAL_LM"))
    before = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}
    features = [{"input_ids": [1, 3, 4, 5, 6, 2], "attention_mask": [1] * 6, "labels": [-100, -100, -100, 5, 6, 2]},
                {"input_ids": [1, 7, 8, 9, 2], "attention_mask": [1] * 5, "labels": [-100, -100, 8, 9, 2]}]
    trainer = Trainer(model=model, train_dataset=features, data_collator=TargetOnlyCollator(0),
        args=TrainingArguments(output_dir=str(output / "trainer"), use_cpu=True, fp16=False, bf16=False,
            per_device_train_batch_size=1, gradient_accumulation_steps=2, max_steps=2, learning_rate=.01,
            save_strategy="no", report_to=[], logging_steps=1, remove_unused_columns=False, label_names=["labels"]))
    result = trainer.train()
    updated = any(not torch.equal(before[name], p.detach()) for name, p in model.named_parameters() if name in before)
    if not updated or not torch.isfinite(torch.tensor(result.training_loss)):
        raise AssertionError("Tiny CPU adapter did not update with finite loss")
    model.save_pretrained(output / "adapter", safe_serialization=True)
    reloaded = PeftModel.from_pretrained(LlamaForCausalLM.from_pretrained(output / "tiny_random_base"), output / "adapter")
    model.eval()
    reloaded.eval()
    with torch.inference_mode():
        ids = torch.tensor([[1, 3, 4]])
        expected = model(input_ids=ids).logits
        actual = reloaded(input_ids=ids, output_hidden_states=True)
        torch.testing.assert_close(expected, actual.logits)
        assert len(actual.hidden_states) == 2
    report = {"passed": True, "test": "random tiny Llama CPU LoRA; not pretrained, quantized, or 8B",
              "optimizer_steps": trainer.state.global_step, "loss": result.training_loss,
              "adapter_updated": updated, "reload_logits_match": True, "hidden_states_available": True}
    save_json(output / "result.json", report)
    print(report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/cpu_adapter_test")
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
