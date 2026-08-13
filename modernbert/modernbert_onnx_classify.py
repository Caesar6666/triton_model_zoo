import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer
from typing import List, Union, Dict, Any, Optional, Tuple
import warnings


class ModernBERTONNX:
    """
    使用 ONNX Runtime 进行 ModernBERT 推理的封装类。
    支持：
      - 原始 logits 输出
      - 提取 [CLS] logits
      - 基于提示的零样本分类（直接使用预训练模型）

    参数:
        onnx_model_path: ONNX 模型文件路径。
        tokenizer_path: HuggingFace tokenizer 名称或本地路径（默认 'answerdotai/ModernBERT-base'）。
        device: 推理设备，'cpu' 或 'cuda'。
        max_length: 输入序列最大长度。
        use_fp16: 是否尝试 FP16（需模型支持且 onnxruntime 版本正确）。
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
        if tokenizer_path is None:
            tokenizer_path = "answerdotai/ModernBERT-base"
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

        # 检查必要特殊 token
        if self.tokenizer.mask_token is None:
            raise ValueError("当前 tokenizer 缺少 mask_token，无法进行提示分类。"
                             "请使用包含 [MASK] 的 tokenizer。")
        self.mask_token_id = self.tokenizer.mask_token_id

        # 2. 配置 ONNX Runtime Session
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(
            onnx_model_path,
            sess_options=sess_options,
            providers=providers
        )
        self.use_fp16 = use_fp16

        # 3. 解析输入输出名称
        self.input_names = [inp.name for inp in self.session.get_inputs()]
        self.output_names = [out.name for out in self.session.get_outputs()]

        if len(self.input_names) < 2:
            raise RuntimeError(f"模型需要至少 2 个输入，实际: {self.input_names}")
        if len(self.output_names) < 1:
            raise RuntimeError(f"模型需要至少 1 个输出，实际: {self.output_names}")

        # 自动映射输入名称
        self.input_ids_name = None
        self.attention_mask_name = None
        for name in self.input_names:
            if 'input_ids' in name or 'input' in name:
                self.input_ids_name = name
            if 'attention_mask' in name or 'mask' in name:
                self.attention_mask_name = name
        if self.input_ids_name is None:
            self.input_ids_name = self.input_names[0]
        if self.attention_mask_name is None:
            self.attention_mask_name = self.input_names[1]

        # 输出名称：假设第一个输出即为 logits
        self.logits_name = self.output_names[0]

    def preprocess(self, texts: Union[str, List[str]], return_numpy: bool = True) -> Dict[str, np.ndarray]:
        """将原始文本编码为模型输入。"""
        if isinstance(texts, str):
            texts = [texts]
        encoded = self.tokenizer(
            texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="np"
        )
        return {
            self.input_ids_name: encoded["input_ids"].astype(np.int64),
            self.attention_mask_name: encoded["attention_mask"].astype(np.int64)
        }

    def inference(self, inputs: Dict[str, np.ndarray]) -> np.ndarray:
        """执行推理，返回 logits。"""
        outputs = self.session.run([self.logits_name], inputs)
        return outputs[0]

    def postprocess(self, logits: np.ndarray, task: str = "raw", **kwargs) -> np.ndarray:
        """根据任务类型处理 logits。"""
        if task == "raw":
            return logits
        elif task == "sequence_classification":
            cls_pos = kwargs.get("cls_position", 0)
            return logits[:, cls_pos, :]
        elif task == "token_classification":
            return logits
        else:
            raise ValueError(f"不支持的任务类型: {task}")

    def predict(self, texts: Union[str, List[str]], task: str = "raw", **kwargs) -> np.ndarray:
        """完整流程：预处理 → 推理 → 后处理。"""
        inputs = self.preprocess(texts)
        logits = self.inference(inputs)
        return self.postprocess(logits, task=task, **kwargs)

    # ---------- 新增：零样本提示分类 ----------
    def zero_shot_classify(
        self,
        texts: Union[str, List[str]],
        candidate_labels: List[str],
        prompt_template: str = "This text is about [MASK].",
        multi_mask_strategy: str = "first",
    ) -> List[Dict[str, float]]:
        """
        利用预训练 MLM 模型进行零样本分类。

        参数:
            texts: 待分类文本（单字符串或列表）。
            candidate_labels: 候选标签词列表，如 ["positive", "negative"]。
            prompt_template: 提示模板，必须包含 [MASK]。
                             默认会在文本后追加该模板（中间加 [SEP]）。
                             也可以自行包含 "{text}" 占位符，如
                             "{text} The sentiment is [MASK]."
            multi_mask_strategy: 当一个标签被切分成多个 token 时的聚合策略。
                                 - 'first': 仅使用第一个 token 的 logit
                                 - 'mean':  取所有 token logit 的平均
                                 - 'max':   取最大值

        返回:
            每个文本对应的分类结果字典列表，键为标签，值为概率（已 softmax）。
        """
        if isinstance(texts, str):
            texts = [texts]

        # 构建带 [MASK] 的输入序列
        if "{text}" in prompt_template:
            # 如果模板中包含占位符，直接替换
            prompts = [prompt_template.replace("{text}", text) for text in texts]
        else:
            # 否则在文本后追加模板（类似 [CLS] text [SEP] template [SEP]）
            prompts = [f"{text} [SEP] {prompt_template}" for text in texts]

        encoded = self.tokenizer(
            prompts, padding=True, truncation=True, max_length=self.max_length, return_tensors="np"
        )
        input_ids = encoded["input_ids"].astype(np.int64)
        attention_mask = encoded["attention_mask"].astype(np.int64)

        # 推理
        inputs = {
            self.input_ids_name: input_ids,
            self.attention_mask_name: attention_mask
        }
        logits = self.inference(inputs)  # (batch, seq_len, vocab_size)

        # 找到每个样本中 [MASK] 的位置
        mask_positions = (input_ids == self.mask_token_id)  # (batch, seq_len)
        if not np.any(mask_positions):
            raise RuntimeError("未在输入中找到 [MASK] token，请检查 prompt_template。")

        # 为每个样本收集 mask 位置的 logits
        batch_logits_for_mask = []
        for i in range(input_ids.shape[0]):
            mask_idx = np.where(mask_positions[i])[0]
            if len(mask_idx) == 0:
                raise RuntimeError(f"样本 {i} 没有 [MASK] token。")
            # 取所有 mask 位置 logits 的均值（多个 mask 时取平均）
            mask_logits = logits[i, mask_idx, :].mean(axis=0)  # (vocab_size,)
            batch_logits_for_mask.append(mask_logits)
        mask_logits = np.stack(batch_logits_for_mask)  # (batch, vocab_size)

        # 获取候选标签对应的 token ids
        candidate_ids_list = []
        for label in candidate_labels:
            token_ids = self.tokenizer.encode(label, add_special_tokens=False)
            if not token_ids:
                raise ValueError(f"标签 '{label}' 编码后为空，请换用其他词。")
            candidate_ids_list.append(token_ids)

        # 对每个样本计算各标签的得分
        results = []
        for i in range(mask_logits.shape[0]):
            label_scores = {}
            for label, token_ids in zip(candidate_labels, candidate_ids_list):
                # 根据策略聚合多个 token 的 logit
                if multi_mask_strategy == "first":
                    score = mask_logits[i, token_ids[0]]
                elif multi_mask_strategy == "mean":
                    score = np.mean([mask_logits[i, tid] for tid in token_ids])
                elif multi_mask_strategy == "max":
                    score = np.max([mask_logits[i, tid] for tid in token_ids])
                else:
                    raise ValueError(f"不支持的聚合策略: {multi_mask_strategy}")
                label_scores[label] = score

            # softmax 归一化
            scores_arr = np.array(list(label_scores.values()))
            probs = np.exp(scores_arr) / np.sum(np.exp(scores_arr))
            label_probs = {label: float(prob) for label, prob in zip(label_scores.keys(), probs)}
            results.append(label_probs)

        return results


# ------------------- 使用示例 -------------------
if __name__ == "__main__":
    ONNX_MODEL_PATH = r"weights\modernbert-base\onnx\model.onnx"
    TOKENIZER_PATH = r"weights\modernbert-base"   # 或 None

    model = ModernBERTONNX(
        onnx_model_path=ONNX_MODEL_PATH,
        tokenizer_path=TOKENIZER_PATH,
        device="cpu",
        max_length=128
    )

    # ---------- 零样本分类示例 ----------
    test_texts = [
        "I love this product! It's amazing.",
        "The movie was boring and way too long.",
        "今天天气真好，心情非常愉快。",
        "这家餐厅的服务太差了，再也不会来了。",
        "今天太多事情要做，喘不过气来了。",
        "机器人跳舞太好看了。",
        "The phone is high technology."
    ]
    # 英文标签
    candidates_en = ["positive", "negative"]
    # 也可以使用中文标签（注意模型是英文 ModernBERT，但对中文提示也可能有合理的输出）
    candidates_cn = ["积极", "消极"]

    print("=== 零样本分类（英文标签）===")
    results_en = model.zero_shot_classify(
        test_texts,
        candidate_labels=candidates_en,
        prompt_template="The sentiment of this text is [MASK]."
    )
    for text, res in zip(test_texts, results_en):
        print(f"文本: {text}")
        print(f"  结果: {res}\n")

    print("=== 零样本分类（中文标签）===")
    results_cn = model.zero_shot_classify(
        test_texts,
        candidate_labels=candidates_cn,
        prompt_template="这段文本的情感是 [MASK]。"
    )
    for text, res in zip(test_texts, results_cn):
        print(f"文本: {text}")
        print(f"  结果: {res}\n")

    # 原始 logits 测试依然保留
    raw = model.predict(test_texts, task="raw")
    print(f"原始 logits 形状: {raw.shape}")