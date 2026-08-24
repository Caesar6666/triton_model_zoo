nerdctl run -d \
  --gpus 1 \
  --name tritonserver \
  -p 127.0.0.1:8000:8000 \
  -v /path/to/models:/models \
  nvcr.io/nvidia/tritonserver:24.05-py3 \
  CUDA_VISIBLE_DEVICES=1 tritonserver --model-repository=models/modernbert --strict-model-config=false --log-verbose=1 
