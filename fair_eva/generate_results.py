#!/usr/bin/env python3
import json
import sys
import time
import requests
import fire 
from typing import Optional, Dict, Any
import os 
import ollama


def call_llama_http(model_name: str, prompt_text: str) -> str:
    result = ollama.generate(model=model_name, prompt=prompt_text)
    return result['response']

def main(
    prompts: str = "llm_results/sports/test_history10_candidate20_profile_gpt4_history_sample.json",
    output: str = "llm_results/sports/results_history10_candidate20_profile_gpt4_history_sample.json",
    model: str = "llama2:7b",
    sleep: float = 0.2
):
    with open(prompts, "r", encoding="utf-8") as f:
        data = json.load(f)
        for idx, entry in enumerate(data):
            prompt_text = entry.get("prompt", "")
            llm_out = call_llama_http(model,prompt_text)
            data[idx]["result"] = llm_out
      with open(f'../../llm_results/{dataset_name}/test_history10_profile_sample_1k', 'w') as file:
            json.dump(gen_input, file, indent=4)  
        
if __name__ == "__main__":
    fire.Fire(main)
