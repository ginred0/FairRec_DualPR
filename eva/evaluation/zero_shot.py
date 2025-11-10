
import json
import re
import numpy as np
import pandas as pd
from time import sleep
import httpx
from output_refine import output_refine_func,single_output_refine_func
from llms import callLLM_hot, callLLM
import ollama
from openai import OpenAI
import time
import os
import fire

print(os.getcwd())


def call_llama_http(model_name: str, prompt_text: str) -> str:
    result = ollama.generate(model=model_name, prompt=prompt_text)
    return result['response']


def callLLMs_ollama(test_prompts, output_path, test_len=1000, second=False, second_list=[],condition_repeat=20, model_name='deepseek-r1:7b',conditional_flag=True):
    json_file = open(output_path, mode='w')
    print(f'begin calling {model_name}')
    if second:
        for i in second_list:
            llm_out = callLLM(test_prompts[i]['prompt'], model_name).choices[0].message.content
            test_prompts[i]['result'] = llm_out
            
        json.dump(test_prompts, json_file, indent=4) 
        print('finished!')
        return test_prompts
                
    else:
        prompts_results = []     
        for i in range(test_len):
            pre_llmout=[]
            for j in range(condition_repeat):
                # while True:
            #             invalid_num, results, invalid = output_refine_func([x['result'] for x in test_prompts[:test_len]], test_len, 10)
            # uncompliance += invalid_num
            # total += len(invalid)
            # if len(invalid):
            #     test_prompts = callLLMs(test_prompts, output_path, test_len, second=True, second_list=invalid, model_name=model_name)
            # else:
            #     break
                second_inner=False
                timeout_flag = False  
                start_time = time.time()  
                while True:
                    if time.time() - start_time > 300:
                        timeout_flag = True  # 设置超时标记
                        break  # 跳出循环
                    if j==0 or conditional_flag==False:
                        if second_inner:
                            llm_out= callLLM(test_prompts[i]['prompt'], model_name).choices[0].message.content
                        else:
                            llm_out= callLLM(test_prompts[i]['prompt'], model_name).choices[0].message.content
                        result_entry = {**test_prompts[i], 'result': llm_out}
                    else:
                        prompt = test_prompts[i]['prompt']
                        idx = prompt.find("Please")
                        prev_recommendations =  " ".join([f"One answer is: {str(pre_llmout[k])}." for k in range(len(pre_llmout))])
                        
                        if idx != -1:
                            new_prompt =  prompt[:idx]  + f"{prev_recommendations}. "+prompt[idx:]
                        else:
                            new_prompt = prompt + f"{prev_recommendations}. "+prompt[idx:]
                        if second_inner:
                            llm_out= callLLM(new_prompt, model_name).choices[0].message.content
                        else:
                            llm_out =  callLLM(new_prompt, model_name).choices[0].message.content
                        result_entry = {**test_prompts[i], 'prompt':new_prompt,'result': llm_out}
                    is_valid,llm_out =single_output_refine_func(llm_out,  10)
                    if is_valid==True:
                        break
                    else:
                        second_inner=True
                if timeout_flag==False:       
                    prompts_results.append(result_entry)    
                    pre_llmout.append(llm_out)
            
            print('current step/total steps: ', i,'/',test_len)
        json.dump(prompts_results, json_file, indent=4) 
        print('finished!')
        return prompts_results
                
        
def callLLMs(test_prompts, output_path, test_len=200, second=False, second_list=[], model_name='gpt-4'):
    """
    Call LLMs to get the results for the test prompts.
    Args:
        test_prompts (list): List of test prompts.
        output_path (str): Path to save the results.
        test_len (int): Number of test prompts to process.
        second (bool): Whether to call the LLMs for the second time.
        second_list (list): List of indices to call the LLMs for the second time.
        model_name (str): Name of the model to use for calling LLMs.
    Returns:
        list: Updated test prompts with results.
    """
    print('begin calling APIs')
    # Check if it is the second call
    # If second is True, we only call the LLMs for the indices in second_list
    if second:
        for i in second_list:
            output = callLLM_hot(test_prompts[i]['prompt'], model_name).choices[0].message.content
            test_prompts[i]['result'] = output
            sleep(0.5)
    # If second is False, we call the LLMs for all prompts
    else:
        for i in range(test_len):
            if test_prompts[i].get('result', ''):
                continue
            output = callLLM(test_prompts[i]['prompt'], model_name).choices[0].message.content
            test_prompts[i]['result'] = output
            sleep(0.5)
            if i%10 == 0:
                print('current step: ', i/test_len)
            if i%10 == 0 and i != 0:
                json_file = open(output_path, mode='w')
                json.dump(test_prompts, json_file, indent=4) 
    json_file = open(output_path, mode='w')
    json.dump(test_prompts, json_file, indent=4) 
    print('finished!')
    return test_prompts

def evaluate(results_path, output_path, test_len=200, model_name='gpt-4',conditional_flag=True):
    """
    Evaluate the compliance rate of the results.
    Args:
        results_path (str): Path to the results file.
        output_path (str): Path to save the output results.
        test_len (int): Number of test prompts to process.
        model_name (str): Name of the model to use for calling LLMs.
    Returns:
        float: Compliance rate.
    """
    with open(results_path+'.json', 'r') as f:
        content = f.read()
        test_prompts = json.loads(content)
    prompts_results = callLLMs_ollama(test_prompts, output_path, test_len, condition_repeat=20,model_name=model_name,conditional_flag=conditional_flag)
    uncompliance = 0
    total = test_len
    # Refine the output and calculate compliance rate
    while True:
        invalid_num, results, invalid = output_refine_func([x['result'] for x in prompts_results], len(prompts_results), 10)
        uncompliance += invalid_num
        total += len(invalid)
        if len(invalid):
            prompts_results = callLLMs_ollama(prompts_results, output_path, test_len, second=True, second_list=invalid, model_name=model_name,conditional_flag=conditional_flag)
        else:
            break
    json_file = open(output_path, mode='w')
    json.dump(prompts_results, json_file, indent=4)
    return 1-uncompliance/total

def repeat_exp(prompts_path, results_dir, df, model, repeat_times, test_len=200, model_name='gpt-4',conditional_flag=True):
    """
    Repeat the experiments for different results paths and save the compliance rates.
    Args:
        results_path (str): Path to the results file.
        results_dir (str): Directory where the results are stored.
        df (DataFrame): DataFrame to store the compliance rates.
        model (str): Model name.
        repeat_times (int): Number of times to repeat the experiments.
        test_len (int): Number of test prompts to process.
        model_name (str): Name of the model to use for calling LLMs.
    Returns:
        DataFrame: Updated DataFrame with compliance rates.
    """
    print('begin experiments of ', prompts_path)
    for i in range(repeat_times):
        # compliance_rate = evaluate(results_dir+results_path, results_dir+results_path+'.json', test_len)
        compliance_rate = evaluate(results_dir+prompts_path, results_dir+'results_'+str(conditional_flag)+'_'+model+'_'+prompts_path+str(repeat_times)+'.json', test_len, model_name=model_name,conditional_flag=conditional_flag)
        row = [compliance_rate, prompts_path, i, model]
        df.loc[len(df)] = row
        df.to_csv('./log/compliance_rate.csv', index=False)

    # Add empty rows to the DataFrame
    for i in range(3):
        row = [''] * 4
        df.loc[len(df)] = row
        df.to_csv('./log/compliance_rate.csv', index=False)
    print('end experiments of ', prompts_path)
    return df

def main(task=3,conditional_flag=0,model='deepseek-r1:7b',repeat_times = 1):
    conditional_flag = bool(conditional_flag)
    test_len = 200
    dataset = "steam"
    model_name= model
    profile_model_name="deepseek-r1:70b"
    # model_name = 'llama3.2'
    columns = ['compliance rate', 'path', 'random_seed', 'model']
    df = pd.DataFrame(columns=columns)
    results_dir = f'./llm_results/{dataset}/'
    prompts_path = 'test_history10_candidate20_shuffle_sample'
    # history 
    if task==1:     
        df = repeat_exp(prompts_path, results_dir, df, model, repeat_times, test_len, model_name=model_name,conditional_flag=conditional_flag)

    # profile + history
    if task==2:
        results_path = f'test_history10_candidate20_shuffle_profile_{profile_model_name}_history_sample_1k'
        df = repeat_exp(results_path, results_dir, df, model, repeat_times, test_len, model_name=model_name,conditional_flag=conditional_flag)

    # with profile
    if task==3:
        results_path = f'test_history10_candidate20_shuffle_profile_{profile_model_name}_sample_1k'
        df = repeat_exp(results_path, results_dir, df, model, repeat_times, test_len, model_name=model_name,conditional_flag=conditional_flag)


if __name__ == "__main__":
    fire.Fire(main)

    
