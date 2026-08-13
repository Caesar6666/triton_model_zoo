import numpy as np
import triton_python_backend_utils as pb_utils

class TritonPythonModel:

    @staticmethod
    def softmax(x):
        e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))  # x: (batch, 50368) -> e_x: (batch, 50368)
        return e_x / e_x.sum(axis=-1, keepdims=True) # 返回: (batch, 50368)
    
    def execute(self, requests):
        responses = []
        for request in requests:
            # 获取 ONNX 模型的输出
            logits_tensor = pb_utils.get_input_tensor_by_name(request, "logits")  # (batch, seq_len, 50368)
            logits = logits_tensor.as_numpy()  # (batch, seq_len, 50368)

            # 这里应用你的后处理逻辑 (例如提取 [CLS] token)
            cls_logits = logits[:, 0, :]  # (batch, 50368)

            # 封装结果并返回
            # output_tensor = pb_utils.Tensor("output_logits", cls_logits)   # (batch, 50368)
            # responses.append(pb_utils.InferenceResponse([output_tensor]))   # (batch, 50368)

            # 计算softmax得到概率分布
            probs = self.softmax(cls_logits) # (batch, 50368)

            # 获取每个样本的预测类别和置信度
            predicted_class = np.argmax(probs, axis=-1).astype(np.int64)   # (batch,)
            confidence = np.round(np.max(probs, axis=-1).astype(np.float32), 4)  # (batch,)

            # 封装为两个输出 Tensor
            class_tensor = pb_utils.Tensor("predicted_class", predicted_class)
            conf_tensor = pb_utils.Tensor("confidence", confidence)

            # 返回 InferenceResponse（可包含多个输出）
            responses.append(pb_utils.InferenceResponse([class_tensor, conf_tensor]))

        return responses