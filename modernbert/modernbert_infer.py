import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM
from typing import List, Union, Dict, Any, Optional, Tuple
import time

class ModernBERTNative:
    """
    使用原生 PyTorch 进行 ModernBERT 推理的封装类。

    参数:
        model_path (str): 模型目录路径，需包含 config.json 和 model.safetensors 文件。
        tokenizer_path (str, optional): HuggingFace tokenizer 的目录或名称。
            若为 None，默认使用 model_path。
        device (str): 推理设备，'cpu' 或 'cuda'。
        max_length (int): 最大序列长度，超出截断。
        use_fp16 (bool): 是否将模型转换为 FP16 推理（仅限 CUDA 设备）。
    """

    def __init__(
        self,
        model_path: str,
        tokenizer_path: Optional[str] = None,
        device: str = "cpu",
        max_length: int = 512,
        use_fp16: bool = False
    ):
        self.max_length = max_length
        self.device = device

        # 1. 加载 Tokenizer
        tokenizer_src = tokenizer_path if tokenizer_path is not None else model_path
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_src)

        # 2. 加载原生模型（使用 MaskedLM 头，与 ONNX 输出 logits 保持一致）
        self.model = AutoModelForMaskedLM.from_pretrained(model_path)
        self.model.to(device)
        if use_fp16 and device != "cpu":
            self.model.half()
        self.model.eval()

        # 3. 固定输入输出键名，兼容 ONNX 版本的调用习惯
        self.input_ids_name = "input_ids"
        self.attention_mask_name = "attention_mask"
        self.logits_name = "logits"

    def preprocess(
            self,
            texts: Union[str, List[str]],
            return_numpy: bool = True
        ) -> Dict[str, np.ndarray]:
        """
        预处理：将原始文本转换为模型输入。

        参数:
            texts: 单个字符串或字符串列表。
            return_numpy: 是否返回 numpy 数组（True）或 torch 张量（False）。

        返回:
            Dict[str, np.ndarray]: 包含 'input_ids' 和 'attention_mask' 的字典，
                                   形状均为 (batch_size, sequence_length)，dtype=int64。
        """
        if isinstance(texts, str):
            texts = [texts]

        # 编码，自动 padding 和 truncation
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="np" if return_numpy else "pt"
        )

        # 确保输入类型为 int64
        input_ids = encoded["input_ids"].astype(np.int64)
        attention_mask = encoded["attention_mask"].astype(np.int64)

        return {
            self.input_ids_name: input_ids,
            self.attention_mask_name: attention_mask
        }

    def inference(self, inputs: Dict[str, np.ndarray]) -> np.ndarray:
        """
        执行 PyTorch 推理。

        参数:
            inputs: preprocess 返回的字典，包含 input_ids 和 attention_mask。

        返回:
            np.ndarray: 模型的原始输出 logits，形状 (batch_size, sequence_length, vocab_size)
        """
        # 将 numpy 转为 torch 张量，并移动到指定设备
        input_ids = torch.from_numpy(inputs[self.input_ids_name]).to(self.device)
        attention_mask = torch.from_numpy(inputs[self.attention_mask_name]).to(self.device)

        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits.cpu().numpy()
        return logits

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
                - 'sequence_classification': 返回序列第一个 token（[CLS]）的 logits。
                - 'token_classification': 返回所有 token 的 logits（与 raw 相同）。
            **kwargs: 其他可选参数，例如 cls_position=0 可指定分类 token 的位置。

        返回:
            根据 task 类型返回处理后的结果。
        """
        if task == "raw":
            return logits
        elif task == "sequence_classification":
            cls_position = kwargs.get("cls_position", 0)
            return logits[:, cls_position, :]  # (batch_size, vocab_size)
        elif task == "token_classification":
            return logits
        else:
            raise ValueError(
                f"不支持的任务类型: {task}，可选 'raw'/'sequence_classification'/'token_classification'"
            )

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
        start_time = time.time()
        logits = self.inference(inputs)
        end_time = time.time()
        print(f"Inference Time: {end_time - start_time:.3f} s")

        # 3. 后处理
        result = self.postprocess(logits, task=task, **kwargs)
        return result

    def get_tokenizer(self):
        """返回使用的 tokenizer 实例，以便外部使用"""
        return self.tokenizer


# ------------------- 使用示例 -------------------
if __name__ == "__main__":
    # 替换为你的本地模型目录（包含 config.json 和 model.safetensors）
    MODEL_PATH = "weights/modernbert-base"       # 例如："answerdotai/ModernBERT-base" 的本地缓存
    TOKENIZER_PATH = None                        # 使用与模型相同的目录

    # 初始化模型
    model = ModernBERTNative(
        model_path=MODEL_PATH,
        tokenizer_path=TOKENIZER_PATH,
        device="cpu",          # 如果有 GPU 可改为 "cuda"
        max_length=128,
        use_fp16=False
    )

    # 示例文本
    texts = "ModernBERT 是一个高效的双向编码器模型。"
    print(f"texts len: {len(texts)}")

    # 方式1：获取原始 logits（全序列，词汇表大小 50368）
    raw_output = model.predict(texts, task="raw")
    print(f"原始 logits 形状: {raw_output.shape}")  # (batch, seq_len, 50368)

    # 方式2：提取 [CLS] 位置的 logits，用于序列分类
    cls_logits = model.predict(texts, task="sequence_classification", cls_position=0)
    print(f"[CLS] token logits 形状: {cls_logits.shape}")  # (batch, 50368)

    # 方式3：每个 token 的 logits
    token_logits = model.predict(texts, task="token_classification")
    print(f"Token 分类 logits 形状: {token_logits.shape}")  # (batch, seq_len, 50368)