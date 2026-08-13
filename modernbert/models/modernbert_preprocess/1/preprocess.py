import os
import numpy as np
from transformers import AutoTokenizer
import triton_python_backend_utils as pb_utils

class TritonPythonModel:
    def initialize(self, args):
        # 获取当前模型（preprocess）的版本目录
        model_repository = args["model_repository"]  # 例如: /models/modern_postprocess
        token_path = os.path.join(model_repository,  "token")
        self.tokenizer = AutoTokenizer.from_pretrained(token_path)

    def execute(self, requests):
        responses = []
        for request in requests:
            # 获取请求中的输入文本
            input_tensor = pb_utils.get_input_tensor_by_name(request, "texts")  # 确保名称与客户端一致
            input_np = input_tensor.as_numpy()[0] # [batch, lens, vocab]
            
            # 解码 bytes 为字符串
            input_texts = [text.decode('utf-8') for text in input_np]

            # 使用你的 tokenizer 进行编码（保留了对齐逻辑）
            encoded = self.tokenizer(
                input_texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="np"
            )
            input_ids = encoded["input_ids"].astype(np.int64)
            attention_mask = encoded["attention_mask"].astype(np.int64)

            # 将分词后的张量作为输出
            output_tensor_ids = pb_utils.Tensor("input_ids", input_ids)
            output_tensor_mask = pb_utils.Tensor("attention_mask", attention_mask)
            responses.append(pb_utils.InferenceResponse([output_tensor_ids, output_tensor_mask]))
        return responses