import requests

data = {"texts": ["测试"], "task": "raw"}   # 确保键名和 Pydantic 字段一致
resp = requests.post("http://localhost:8000/predict", json=data)
print(resp.status_code, resp.json())