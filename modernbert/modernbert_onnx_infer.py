import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer
from typing import List, Union, Dict, Any, Optional, Tuple
import time
import argparse
import os
import json
import random


class ModernBERTONNX:
    """
    使用 ONNX Runtime 进行 ModernBERT 推理的封装类。

    参数:
        onnx_model_path (str): ONNX 模型文件的路径。
        tokenizer_path (str, optional): HuggingFace tokenizer 的名称或本地路径。
            如果为 None，则使用与 ONNX 模型同目录下的标准 ModernBERT tokenizer。
        device (str): 推理设备，'cpu' 或 'cuda'（需要 onnxruntime-gpu）。
        max_length (int): 输入序列的最大长度，超出部分会被截断。
        use_fp16 (bool): 是否尝试使用 FP16 精度（仅当模型支持时）。
    """

    def __init__(
        self,
        onnx_model_path: str,
        tokenizer_path: Optional[str] = None,
        device: str = "cpu",
        max_length: int = 512,
        use_fp16: bool = False
    ):
        self.max_length = max_length

        # 1. 加载 Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

        # 2. 配置 ONNX Runtime Session
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        # 选择执行提供程序
        if device == "cuda":
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        # 如果启用 FP16 并且设备支持，可以添加相应的 provider（需模型本身支持）
        # 这里简单记录标志，实际加载时 ORT 会自动处理
        self.use_fp16 = use_fp16

        # 创建推理会话
        self.session = ort.InferenceSession(
            onnx_model_path,
            sess_options=sess_options,
            providers=providers
        )

        # 3. 获取模型的输入输出名称（用于后续推理）
        self.input_names = [inp.name for inp in self.session.get_inputs()]
        self.output_names = [out.name for out in self.session.get_outputs()]

        # 根据常见命名设置映射，如果用户提供的逻辑名称与模型实际名称不符，将自动适配
        # 假设模型至少有 2 个输入（input_ids, attention_mask）和 1 个输出（logits）
        # 这里按索引设定，但更推荐调用时使用具体的输入字典
        if len(self.input_names) < 2:
            raise RuntimeError(
                f"ONNX 模型至少需要 2 个输入（input_ids 和 attention_mask），"
                f"实际找到 {len(self.input_names)} 个输入：{self.input_names}"
            )
        if len(self.output_names) < 1:
            raise RuntimeError(
                f"ONNX 模型至少需要 1 个输出，实际找到 {len(self.output_names)} 个输出"
            )

        # 为了方便，记录输入的名称（按常见的顺序，如果名称中包含 'input_ids' 和 'attention_mask' 则更好）
        self.input_ids_name = None
        self.attention_mask_name = None
        for name in self.input_names:
            if 'input_ids' in name or 'input' in name:
                self.input_ids_name = name
            if 'attention_mask' in name or 'mask' in name:
                self.attention_mask_name = name
        # 如果没有匹配到，则按索引 0 和 1 设置
        if self.input_ids_name is None:
            self.input_ids_name = self.input_names[0]
        if self.attention_mask_name is None:
            self.attention_mask_name = self.input_names[1]

        # 输出名称（假设第一个输出为 logits）
        self.logits_name = self.output_names[0]

    def preprocess(
            self,
            texts: Union[str, List[str]],
            return_numpy: bool = True
        ) -> Dict[str, np.ndarray]:
        """
        预处理：将原始文本转换为模型输入。

        参数:
            texts: 单个字符串或字符串列表。
            return_numpy: 是否返回 numpy 数组（True）或者返回 tokenizer 的原生输出。

        返回:
            Dict[str, np.ndarray]: 包含 'input_ids' 和 'attention_mask' 的字典，
                                   形状均为 (batch_size, sequence_length)，dtype=int64。
        """
        if isinstance(texts, str):
            texts = [texts]

        # 使用 tokenizer 进行编码，自动 padding 和 truncation
        encoded = self.tokenizer(
            texts,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors="np" if return_numpy else "pt"
        )

        # 确保数据类型为 int64（ONNX 要求的输入类型）
        input_ids = encoded["input_ids"].astype(np.int64)
        attention_mask = encoded["attention_mask"].astype(np.int64)
        # print(f"input_ids: {input_ids.shape}")
        # print(f"attention_mask: {attention_mask.shape}")

        return {
            self.input_ids_name: input_ids,
            self.attention_mask_name: attention_mask
        }

    def inference(self, inputs: Dict[str, np.ndarray]) -> np.ndarray:
        """
        执行 ONNX 推理。

        参数:
            inputs: preprocess 返回的字典，包含 input_ids 和 attention_mask。

        返回:
            np.ndarray: 模型的原始输出 logits，形状 (batch_size, sequence_length, vocab_size=50368)
        """
        # 运行推理
        outputs = self.session.run([self.logits_name], inputs)
        return outputs[0]

    def postprocess(
        self,
        logits: np.ndarray,
        task: str = "raw",
        **kwargs
    ) -> Union[np.ndarray, Any]:
        """
        后处理：根据任务类型对 logits 进行转换。

        参数:
            logits: inference 返回的原始输出，形状 (batch_size, seq_len, vocab_size)
            task: 任务类型。
                - 'raw': 直接返回原始 logits。
                - 'sequence_classification': 返回序列第一个 token（[CLS]）的 logits，
                  形状 (batch_size, vocab_size)。
                - 'token_classification': 返回所有 token 的 logits（与 raw 相同）。
            **kwargs: 其他可选参数，例如 cls_position=0 可指定分类 token 的位置。

        返回:
            根据 task 类型返回处理后的结果。
        """
        if task == "raw":
            return logits
        elif task == "sequence_classification":
            # 取第一个 token（通常是 [CLS]）对应的 logits
            cls_position = kwargs.get("cls_position", 0)
            return logits[:, cls_position, :]  # (batch_size, vocab_size)
        elif task == "token_classification":
            # 与 raw 相同，但为了方便区分直接返回
            return logits
        else:
            raise ValueError(f"不支持的任务类型: {task}，可选 'raw'/'sequence_classification'/'token_classification'")

    def predict(
        self,
        texts: Union[str, List[str]],
        task: str = "raw",
        **kwargs
    ) -> Union[np.ndarray, Any]:
        """
        完整推理流程：预处理 -> 推理 -> 后处理。

        参数:
            texts: 输入文本。
            task: 后处理任务类型（见 postprocess 说明）。
            **kwargs: 传递给 postprocess 的其他参数。

        返回:
            最终结果。
        """
        # 1. 预处理
        inputs = self.preprocess(texts, return_numpy=True)

        # 2. 推理
        # start_time = time.time()
        logits = self.inference(inputs)
        # end_time = time.time()
        # print(f"Inference Time: {end_time-start_time:.3f} s")

        # 3. 后处理
        result = self.postprocess(logits, task=task, **kwargs)

        return result

    def get_tokenizer(self):
        """返回使用的 tokenizer 实例，以便外部使用"""
        return self.tokenizer


def load_text_from_alpaca(text_path, min_len=128, max_len=1024):
    combined_texts = []
    # 1. 读取JSON文件
    try:
        with open(text_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        
        for item in data:
            instruction = item.get('instruction', '')
            input_text = item.get('input', '')
            output_text = item.get('output', '')
            combined = instruction+input_text+output_text
            combined = combined.replace(' ', '').replace('\n', '')
            if len(combined)<min_len:
                continue
            if len(combined)>=max_len:
                combined = combined[:max_len]
            combined_texts.append(combined)

        return combined_texts

    except FileNotFoundError:
        print(f"错误: 文件 {text_path} 不存在")
        return combined_texts
    
    except json.JSONDecodeError:
        print(f"错误: 文件 {text_path} 不是有效的JSON格式")
        return combined_texts


def parse_opt():
    parser = argparse.ArgumentParser(description="ModernBERT ONNX Performance Testing")
    parser.add_argument('--model', '-m',
                        type=str,
                        required=False,
                        default="modernbert-base_fp16.onnx",
                        help='onnx model name')
    parser.add_argument('--token_path', '-t',
                        type=str,
                        required=False,
                        default="weights/modernbert-base",
                        help='tokenizer 所在目录')
    parser.add_argument('--text_path',
                        type=str,
                        required=False,
                        default="alpaca_gpt4_data_zh.json",
                        help='text_path')
    return parser.parse_args()

# ------------------- 使用示例 -------------------
if __name__ == "__main__":
    args = parse_opt()
    TOKENIZER_PATH = args.token_path
    # 请替换为你的 ONNX 模型实际路径
    ONNX_MODEL_PATH = os.path.join(TOKENIZER_PATH, 'onnx', args.model)

    # 初始化模型
    model = ModernBERTONNX(
        onnx_model_path=ONNX_MODEL_PATH,
        tokenizer_path=TOKENIZER_PATH,
        device="cpu",      # 如果可用 GPU 且安装了 onnxruntime-gpu，可改为 "cuda"
        max_length=100
    )

    texts = load_text_from_alpaca(args.text_path, min_len=100, max_len=100)
    text = random.choice(texts)

    # warmup
    print(f"warmup ...")
    for _ in range(3):
        text = random.choice(texts)
        raw_output = model.predict(text, task="raw")
    

    # inference
    print(f'Inference ...')
    total_time = []
    for _ in range(10):
        text = random.choice(texts)
        # print(f"input text len: {len(text)}")
        start_time = time.time()
        raw_output = model.predict(text, task="raw")
        end_time = time.time()
        total_time.append((end_time-start_time))
        # print(f"raw inference Time: {end_time - start_time:.3f} s")
    
    print(f"Min inference time : {min(total_time):.3f}s")
    print(f"Max inference time : {max(total_time):.3f}s")
    average_time = sum(total_time)/len(total_time)
    print(f"Aveage Inference Time: {average_time:.3f}s")

    # # 示例文本
    # texts = "ModernBERT 是一个高效的双向编码器模型。"
    # # print(f"texts len: {len(texts)}")

    # # 方式1：获取原始 logits（全序列，词汇表大小 50368
    # start_time = time.time()
    # raw_output = model.predict(texts, task="raw")
    # end_time = time.time()
    # print(f"raw inference Time: {end_time-start_time:.3f} s")
    # print(f"原始 logits 形状: {raw_output.shape}")  # (2, seq_len, 50368)
    # # print(f"raw_output: {raw_output}")

    # # 方式2：提取 [CLS] 位置的 logits，用于序列分类
    # start_time = time.time()
    # cls_logits = model.predict(texts, task="sequence_classification", cls_position=0)
    # print(f"[CLS] token logits 形状: {cls_logits.shape}")  # (2, 50368)
    # end_time = time.time()
    # print(f"cls inference Time: {end_time-start_time:.3f} s")
    # # print(f"cls_logits: {cls_logits}")

    # # 如果需要每个 token 的 logits（与 raw 相同，但语义更清晰
    # start_time = time.time()
    # token_logits = model.predict(texts, task="token_classification")
    # end_time = time.time()
    # print(f"logits inference Time: {end_time-start_time:.3f} s")
    # print(f"Token 分类 logits 形状: {token_logits.shape}")  # (2, seq_len, 50368)
    # # print(f"token_logits: {token_logits}")
