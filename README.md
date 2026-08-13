# triton-ensemble-model-zoo

## 项目介绍
- 该项目主要介绍使用 triton ensemble 的方式在 Nvidia 的 GPU 上部署模型，triton ensemble 采用模型图逻辑定制模型的流水线运行规则，即并把模型的前后处理使用python为backend，模型推理采用 tensorrt/onnxruntime 为 backend 集成在 triton 服务里面，实现请求服务端到端的功能。

## 支持模型

