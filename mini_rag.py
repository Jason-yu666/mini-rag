"""
最小 RAG 实现（手写版）
========================
目的：不用任何框架，把 RAG 四步亲手实现一遍，理解每个零件在干什么。

流程：
    数据处理（读文档 → 切分） → 检索（相似度排序） → 增强（拼 prompt） → 生成（调模型）

运行：python mini_rag.py
"""

import os
import math

from openai import OpenAI

client = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY", "").strip(),
    base_url="https://api.deepseek.com",
)

embed_client = OpenAI(
    api_key=os.environ.get("SILICONFLOW_API_KEY", "").strip(),
    base_url="https://api.siliconflow.cn/v1",
)


# ==================== 阶段一：数据处理 ====================

def load_documents(docs_dir="docs"):
    """提取以.txt或者.md结尾的文件并打开里面内容
        返回一个字典列表记录"""
    docs=[]
    names=os.listdir(docs_dir)
    for n in names:
        if n.endswith(".txt") or n.endswith(".md"):
            path=os.path.join(docs_dir,n)
            with open(path,mode='r',encoding='utf-8') as f:
                text=f.read()
                docs.append({"source":n,"text":text})
    return docs



def split_text(text):
    """将文本分段落切，并且去掉空白段落，如果段落字数小于50，就和后面一段拼在一起"""
    paragraphs=text.split("\n\n")
    paragraphs=[p.strip() for p in paragraphs if p.strip()]
    chunks=[]
    i=0
    while i<len(paragraphs):
        p=paragraphs[i]
        if len(p)<50 and i+1<len(paragraphs):
            p=p+"\n"+paragraphs[i+1]
            i+=1
        chunks.append(p)
        i+=1
    return chunks



def build_chunks(docs_dir="docs"):
    """先获取docs下所有文件，然后切块，记录，返回字典列表"""
    res=[]
    docs=load_documents(docs_dir)
    for i in docs:
        chunks=split_text(i["text"])
        for j,k in enumerate(chunks):
            res.append({"source":i["source"],"chunk_id":j,"text":k})
    return res


# ==================== 阶段二：检索 ====================
# 目标：问题来了，找出最相关的 k 个 chunk

def embed(texts):
    """借助bge这个模型将某一段进行embedding，转成对应向量，返回一个向量列表"""
    resp=embed_client.embeddings.create(
        model="BAAI/bge-m3",
        input=texts
    )
    return [d.embedding for d in resp.data]



def similarity(a, b):
    """返回两个向量的相似度"""
    return sum(x*y for x,y in zip(a,b))/(math.sqrt(sum(x*x for x in a))*math.sqrt(sum(y*y for y in b))+1e-9)



def retrieve(question, chunks, chunk_feats, k=3,min_score=0.5):
    """先计算每个块与问题的相似度，然后排序，
        如果连最大的那个相似度小于我们设定的0.5说明答案在文本中没有说到
        反之，返回前三个最相关的结果"""
    q_feats=embed([question])[0]
    scored=[]
    for i,j in enumerate(chunk_feats):
        score=similarity(q_feats,j)
        scored.append((score,chunks[i]))
    scored.sort(key=lambda x:x[0],reverse=True)
    if not scored or scored[0][0]<min_score:
        return []
    res=[]
    for score,chunk in scored[:k]:
        chunk=dict(chunk)
        chunk["score"]=round(score,3)
        res.append(chunk)
    return res



# ==================== 阶段三：增强 ====================
# 目标：把检索到的资料和问题拼成一段 prompt

def build_prompt(question, top_chunks):
    """给模型设定规则，并要求对应格式"""
    system="""你是一个严谨的文档问答助手。规则：
1. 只能使用【资料】中的内容回答，不要使用你自己的知识。
2. 如果资料中没有相关信息，直接回答"资料中未提及"，不要编造。
3. 每一条结论后面都要标注来源，格式如：滞纳金每天 0.1 元。[资料2]"""
    parts=[]
    for i,j in enumerate(top_chunks,start=1):
        parts.append(f"[资料{i}]\n{j['text']}")
    user="【资料】\n"+"\n\n".join(parts)+f"\n\n【问题】\n{question}"
    return system,user



# ==================== 阶段四：生成 ====================
# 目标：把 prompt 发给模型，拿回答案
def call_llm(system, user, model="deepseek-chat"):
    """调用大模型，返回其生成结果"""
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.3,
    )
    return resp.choices[0].message.content



# ==================== 主流程 ====================

def main():
    chunks = build_chunks()
    print(f"共 {len(chunks)} 个 chunk\n")

    chunk_feats = embed([c["text"] for c in chunks])

    question = input("问点什么：")
    top = retrieve(question, chunks, chunk_feats)

    if not top:
        print("知识库中没有找到相关内容。")
        return  # ← 直接结束，不 build_prompt、不调模型

    # 调试专用：先看看检索到了啥。这一步很重要，别跳过。
    print("\n--- 检索结果 ---")
    for c in top:
        print(f"score={c['score']:.3f}  {c['source']}#{c['chunk_id']}")

    system, user = build_prompt(question, top)
    print("\n--- 模型回答 ---")
    print(call_llm(system, user))


if __name__ == "__main__":
    main()
print(load_documents.__doc__)