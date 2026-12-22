# 同时兼容 Hugging Face Spaces (海外 AWS) 与 深势科技玻尔 Bohrium (国内节点)，支持压缩包自解压还原目录层级
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 unzip && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 海外节点优先走官方 PyPI 秒装，国内节点遇网络波动自动无缝回退清华镜像源
RUN pip install --no-cache-dir rdkit scikit-learn lightgbm joblib numpy scipy || \
    pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple rdkit scikit-learn lightgbm joblib numpy scipy

COPY . /tmp/build_ctx/
RUN if [ -f /tmp/build_ctx/aidd-open-lab-bohrium.zip ]; then \
        unzip -q /tmp/build_ctx/aidd-open-lab-bohrium.zip -d /tmp/unpacked && \
        cp -r /tmp/unpacked/aidd-open-lab/* /app/ && \
        rm -rf /tmp/unpacked; \
    else \
        cp -r /tmp/build_ctx/* /app/; \
    fi && rm -rf /tmp/build_ctx

ENV HOST=0.0.0.0
ENV PORT=7860
EXPOSE 7860 8501

CMD ["python", "server.py"]
