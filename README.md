# triton-ensemble-model-zoo

## 项目介绍
- 该项目主要介绍使用 triton ensemble 的方式在 Nvidia 的 GPU 上部署模型，triton ensemble 采用模型图逻辑定制模型的流水线运行规则，即把模型的前后处理使用python为backend，模型推理采用 tensorrt/onnxruntime 为 backend 集成在 triton 服务里面，实现请求服务端到端的功能。

## 支持模型

| 模型领域 | 模型名称 | triton镜像版本 | tensorrt镜像版本 | triton镜像需安装依赖 |
| --- | --- | --- | --- | --- |
| cv | yolov26 | nvcr.io/nvidia/tritonserver:23.01-py3 |nvcr.io/nvidia/tensorrt:23.01-py3 | opencv-python-headless | 
| cv | resnet50 | nvcr.io/nvidia/tritonserver:23.01-py3 | nvcr.io/nvidia/tensorrt:23.01-py3 | opencv-python-headless | 
| cv | deeplabv3 | nvcr.io/nvidia/tritonserver:23.01-py3 | nvcr.io/nvidia/tensorrt:23.01-py3 | opencv-python-headless |
| nlp | modernbert | nvcr.io/nvidia/tritonserver:24.05-py3 | nvcr.io/nvidia/tensorrt:24.05-py3 | transformers |


