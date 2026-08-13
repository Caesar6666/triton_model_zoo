# onnx 转tensorrt
nerdctl run --gpus "device=1" -v $(pwd):/workspace -it nvcr.io/nvidia/tensorrt:24.05-py3 \
    bash -c \
    "cd /workspace && \
trtexec \
--onnx=modernbert-base_fp16.onnx \
--saveEngine=modernbert-base_fp16.plan \
--minShapes=input_ids:1x128,attention_mask:1x128 \
--optShapes=input_ids:32x256,attention_mask:32x256 \
--maxShapes=input_ids:64x512,attention_mask:64x512 \
--fp16"
