import requests
import numpy as np
import os
import cv2
import json
import time
import base64
import argparse
import matplotlib.pyplot as plt


class HTTP_CLINET:
    def __init__(self, http_url='http://localhost:8000', model='modernbert_ensemble'):

        self.url = f"{http_url}/v2/models/{model}/infer"

    def post(self, texts):

        payload = {
            "inputs": [
                {
                    "name": "texts",  # 必须与 preprocess/config.pbtxt 中的 input name 一致
                    "shape": [1, len(texts)],
                    "datatype": "BYTES",  # 对应 preprocess/config.pbtxt 中的 data_type=TYPE_STRING
                    "data": [texts]
                }
            ]
        }

        # headers = {
        #         "Content-Type": "application/json",
        #         # "Authorization": f"Bearer {self.api_key}"  # 注意 Bearer 后面有一个空格
        #     }


        # 发送 POST 请求
        print(f"正在发送请求到 {self.url} ...")
        start_time = time.time()
        # response = requests.post(self.url, json=payload, headers=headers, timeout=30)
        response = requests.post(self.url, json=payload, timeout=30)
        end_time = time.time()
        print(f"请求耗时: {(end_time - start_time)*1000:.2f} ms")

        if response.status_code != 200:
            print(f"请求失败! 状态码: {response.status_code}")
            print(f"错误信息: {response.text}")
            return

        # 解析响应
        print(f"请求成功! 状态码: {response.status_code}")
        
        response_json = response.json()
        output = response_json['outputs'][0]
        
        return output

    
def parse_opt():
    parser = argparse.ArgumentParser(description="http client")

    parser.add_argument('--http', '-u',
                        type=str,
                        required=False,
                        default='http://localhost:8000',
                        help="http_url")
    
    parser.add_argument('--model', '-m',
                        type=str,
                        required=False,
                        default="modernbert_ensemble",
                        help='triton ensemble name')
    
    return parser.parse_args()

def main(args):
    try:
        texts = [
            "ModernBERT 是一个高效的双向编码器模型。",
            "它可以做很多事情！"
        ]
        client = HTTP_CLINET(http_url=args.http, model=args.model)
        output = client.post(texts)
        # print(output)
        output_shape = output["shape"]
        print(f'shape: {output_shape}')
        output_data = output['data']
        len(output_data)
        output_np = np.array(output_data)
        print(f"data shape: {output_np.shape}")
        
        # with open("modernbert.json", "w", encoding="utf-8") as f:
        #     json.dump(output, f, ensure_ascii=False, indent=4)

    except Exception as error:
        print(f"Error: {error}")
        print(f"error line: {error.__traceback__.tb_lineno}")


if __name__ == "__main__":
    args = parse_opt()
    main(args)
    