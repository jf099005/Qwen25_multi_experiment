import argparse
import pandas as pd
import json
import os
import sys
sys.path.append('/mnt/20F408ADF408876E/SLLM_Project/Qwen2-Audio/')
import soundfile as sf

from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
from qwen_omni_utils import process_mm_info


from tqdm import tqdm
import librosa
# from utils.attn_amplifier import attention_amplifier, make_attention_function

import torch


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', '-o', type=str, default=None)
    return parser.parse_args()

def main(args):

    print('args:', args)
# default: Load the model on the available device(s)
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained("Qwen/Qwen2.5-Omni-7B", torch_dtype="auto", device_map="auto")

    # We recommend enabling flash_attention_2 for better acceleration and memory saving.
    # model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
    #     "Qwen/Qwen2.5-Omni-7B",
    #     torch_dtype="auto",
    #     device_map="auto",
    #     attn_implementation="flash_attention_2",
    # )

    processor = Qwen2_5OmniProcessor.from_pretrained("Qwen/Qwen2.5-Omni-7B")




    input_path = args.input_path
    
    # with open(input_path, "r") as f:
    #     data = json.load(f)
        
    # os.makedirs("results", exist_ok=True)

    result_dir = args.output_dir
    assert result_dir is not None

    if not os.path.exists(result_dir):
        os.mkdir(result_dir)

    # inference
    results = []

    data_root = args.data_root

    for i, item in enumerate(data):
        print(i,'/',len(data), end='\r')
        # audio_path = os.path.join(
        #     data_root,
        #     item["audio_id"].replace("./", "", 1)
        # )
        audio_path_list = []
        for audio_path in item['audio_path']:
            audio_path_list.append( 
                os.path.join(
                    data_root,
                    audio_path
                ) 
            )

        system_prompt = "Focus on the audio clips and instructions. Choose one of the options without any explanation."
        
        question = f"{item['question']} "
        question += "Choose one of the following options: "

        # use "or" for last option
        for i, option in enumerate(item["choices"]):
            question += f"\"{option}\""
            if i == len(item["choices"]) - 2:
                question += " or "
            else:
                question += ", "

        messages = [
                    {'role': 'system', 'content': system_prompt}, 
                    {"role": "user", 
                        "content": f"<|AUDIO|>\n\n{question}",
                        "audios": [{"audio": audio_path}]
                    }
                ]

        ques_text = processor.apply_chat_template(messages)
        # audio_path ='/mnt/20F408ADF408876E/SLLM_Project/test-mini-audios/0ac9584e-aab2-4731-b5bd-f1d730d67ce3.wav'
        audio = librosa.load(
                            audio_path, 
                            sr=processor.feature_extractor.sampling_rate)[0]

        torch.cuda.empty_cache()
        device = 'cuda'
        inputs = processor(text=ques_text, audio = [audio], sampling_rate = processor.feature_extractor.sampling_rate, return_tensors="pt", padding=True)
        inputs = inputs.to(device)

        with torch.no_grad():
            generate_ids = model.generate(**inputs, max_new_tokens=256)
            generate_ids = generate_ids[:, inputs.input_ids.size(1):]

        response = processor.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        item['prompt'] = ques_text
        item["model_output"] = response
        results.append(item)

        output = os.path.join(result_dir, f'result.json')

        with open(output, "w") as f:
            json.dump(results, f, indent=2)


    # save results
    with open(output, "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    args = parse_args()
    main(args)