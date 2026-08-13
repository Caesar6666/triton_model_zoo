import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Literal
import asyncio
from concurrent.futures import ThreadPoolExecutor
import time
from contextlib import asynccontextmanager
from modernbert_onnx_infer import ModernBERTONNX

# ---------- 请求 / 响应模型 ----------
class InferenceRequest(BaseModel):
    texts: List[str]
    task: Literal["raw", "sequence_classification", "token_classification"] = "raw"
    cls_position: Optional[int] = 0

class InferenceResponse(BaseModel):
    logits: List[List[List[float]]]
    shape: List[int]
    inference_time_ms: float

# ---------- 全局模型与线程池 ----------
model: Optional[ModernBERTONNX] = None
executor = ThreadPoolExecutor(max_workers=4)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """替代 on_event 的 lifespan 事件处理"""
    global model
    # 启动时加载模型
    MODEL_PATH = "weights/modernbert-base/onnx/model_int8.onnx"
    TOKENIZER_PATH = "weights/modernbert-base"
    model = ModernBERTONNX(
        onnx_model_path=MODEL_PATH,
        tokenizer_path=TOKENIZER_PATH,
        device="cpu",
        max_length=512
    )
    # 预热
    _ = model.predict(["warmup"], task="raw")
    print("模型加载并预热完成")
    
    yield  # 服务运行期间在此处暂停
    
    # 可选的 shutdown 清理代码（如关闭线程池、释放模型资源）
    print("服务正在关闭...")
    # executor.shutdown(wait=True)  # 若需要可主动关闭

# ---------- FastAPI 应用 ----------
app = FastAPI(title="ModernBERT ONNX Inference Service", version="1.0", lifespan=lifespan)

@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/predict", response_model=InferenceResponse)
async def predict(request: InferenceRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="模型尚未加载")
    if not request.texts:
        raise HTTPException(status_code=400, detail="texts 不能为空")

    loop = asyncio.get_running_loop()
    result, elapsed = await loop.run_in_executor(
        executor,
        _sync_predict,
        request.texts,
        request.task,
        request.cls_position
    )
    logits_list = result.tolist()
    return InferenceResponse(
        logits=logits_list,
        shape=list(result.shape),
        inference_time_ms=round(elapsed * 1000, 2)
    )

def _sync_predict(texts: List[str], task: str, cls_position: int):
    start = time.perf_counter()
    output = model.predict(texts=texts, task=task, cls_position=cls_position)
    elapsed = time.perf_counter() - start
    return output, elapsed


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("modernbert_onnx_fastapi:app", host="0.0.0.0", port=8000, reload=True)
    # 或者直接用 app 对象：uvicorn.run(app, host="0.0.0.0", port=8000)