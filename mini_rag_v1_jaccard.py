"""
最小 RAG 实现（手写版）
========================
目的：不用任何框架，把 RAG 四步亲手实现一遍，理解每个零件在干什么。

流程：
    数据处理（读文档 → 切分） → 检索（相似度排序） → 增强（拼 prompt） → 生成（调模型）

今天先用"字符集合 + Jaccard"当假向量，跑通全流程；
明天只需要改 embed() 和 similarity() 两个函数，就能换成真 embedding。

运行：python mini_rag.py
"""

import os

from openai import OpenAI

client = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)


# ==================== 阶段一：数据处理 ====================
# 目标：把 docs/ 下的长文档，变成一条条 200 字左右的小块

def load_documents(docs_dir="docs"):
    docs=[]
    names=os.listdir(docs_dir)
    for n in names:
        if n.endswith(".txt") or n.endswith(".md"):
            path=os.path.join(docs_dir,n)
            with open(path,mode='r',encoding='utf-8') as f:
                text=f.read()
                docs.append({"source":n,"text":text})
    return docs
    """读入 docs_dir 下所有 .txt/.md 文件。
    返回：[{"source": 文件名, "text": 全文}, ...]
    """
    # TODO: os.listdir(docs_dir) → 过滤出 .txt/.md → 逐个 open(..., encoding="utf-8").read()
    pass


def split_text(text, chunk_size=200, overlap=50):
    chunks=text.split("\n\n")
    return chunks
    """把一段长文切成 chunk_size 字的块，相邻块重叠 overlap 字。

    返回：list[str]

    提示（用 while，不是 for）：
        start = 0
        while start < len(text):
            chunk = text[start : start + chunk_size]
            chunks.append(chunk)
            start += chunk_size - overlap      # ← 注意是减，不是加
    """
    # TODO
    pass


def build_chunks(docs_dir="docs"):
    res=[]
    docs=load_documents("docs")
    for i in docs:
        chunks=split_text(i["text"])
        for j,k in enumerate(chunks):
            res.append({"source":i["source"],"chunk_id":j,"text":k})
    return res
    """对每个文档调用 split_text，给每块打上来源和编号。

    返回：[{"source": 文件名, "chunk_id": 序号, "text": 块内容}, ...]
    """
    # TODO: 把 load_documents 和 split_text 串起来
    pass


# ==================== 阶段二：检索 ====================
# 目标：问题来了，找出最相关的 k 个 chunk

def embed(texts):
    return [set(t) for t in texts]
    """把文本变成"特征"
    今天用假的：每个字当一维特征 → set
    提示：return [set(t) for t in texts]
    """
    # TODO
    pass


def similarity(a, b):
    return len(a & b) / len(a | b)
    """两个 chunk 特征的相似度。
    今天用 Jaccard：len(a & b) / len(a | b)
    明天换成余弦相似度（见文末注释），retrieve 一行都不用改。
    """
    # TODO
    pass


def retrieve(question, chunks, chunk_feats, k=3):
    q_feats=embed([question])[0]
    scored=[]
    for i,j in enumerate(chunk_feats):
        score=similarity(q_feats,j)
        scored.append((score,chunks[i]))
    scored.sort(key=lambda x:x[0],reverse=True)
    res=[]
    for score,chunk in scored[:k]:
        chunk=dict(chunk)
        chunk["score"]=round(score,3)
        res.append(chunk)
    return res
    """算出问题与每个 chunk 的相似度，返回分数最高的 k 个 chunk。
    返回：list[dict]（每个 dict 里最好带上 score，方便调试）
    """
    # TODO: embed 问题 → 和每个 chunk 算 similarity → 排序 → 取前 k
    pass


# ==================== 阶段三：增强 ====================
# 目标：把检索到的资料和问题拼成一段 prompt

def build_prompt(question, top_chunks):
    system="""你是一个严谨的文档问答助手。规则：
1. 只能使用【资料】中的内容回答，不要使用你自己的知识。
2. 如果资料中没有相关信息，直接回答"资料中未提及"，不要编造。
3. 每一条结论后面都要标注来源，格式如：滞纳金每天 0.1 元。[资料2]"""
    parts=[]
    for i,j in enumerate(top_chunks,start=1):
        parts.append(f"[资料{i}]\n{j['text']}")
    user="【资料】\n"+"\n\n".join(parts)+f"\n\n【问题】\n{question}"
    return system,user
    """拼出 (system, user) 两段文字。

    system 要求：
        - 只能根据提供的资料回答
        - 资料里没有就直说"资料中未提及"，不要编
        - 回答时标注引用了[资料几]

    user 要求：
        - 每条资料前面标 [资料1]、[资料2]...
        - 资料后面附上用户问题

    返回：(system, user)
    """
    # TODO: 用 "\n\n".join(...) 把资料拼起来，别用 += 硬拼
    pass


# ==================== 阶段四：生成 ====================
# 目标：把 prompt 发给模型，拿回答案
def call_llm(system, user, model="deepseek-chat"):
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.3,
    )
    return resp.choices[0].message.content

    """调用大模型 API，返回纯文本。

    这里等你写到了再定：DeepSeek 还是 Claude。
    """
    # TODO
    pass


# ==================== 主流程 ====================

def main():
    chunks = build_chunks()
    print(f"共 {len(chunks)} 个 chunk\n")

    chunk_feats = embed([c["text"] for c in chunks])

    question = input("问点什么：")
    top = retrieve(question, chunks, chunk_feats)

    # 调试专用：先看看检索到了啥。这一步很重要，别跳过。
    print("\n--- 检索结果 ---")
    for c in top:
        print(f"[{c['source']}-{c['chunk_id']}] {c['text'][:50]}...")

    system, user = build_prompt(question, top)
    print("\n--- 模型回答 ---")
    print(call_llm(system, user))


if __name__ == "__main__":
    main()


# ==================== 明天的升级：真 embedding ====================
# 只改这两个函数，其余代码一行不动：
#
# def similarity(a, b):
#     dot = sum(x * y for x, y in zip(a, b))
#     na  = math.sqrt(sum(x * x for x in a))
#     nb  = math.sqrt(sum(x * x for x in b))
#     return dot / (na * nb + 1e-9)
