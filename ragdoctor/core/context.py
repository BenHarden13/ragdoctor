"""检索上下文的渲染。生成器与 faithfulness judge 必须共用这一份实现。

两处各写一遍的话，任何一侧的微小改动（比如给生成器的块之间多加一个分隔符）都会让
judge 去评一份生成器从未见过的资料。这种漂移不会有任何测试报警，只会让 faithfulness
分数悄悄失真——而 faithfulness 恰恰是用来判断「模型有没有编」的指标。
"""

from __future__ import annotations

from ragdoctor.core.schema import Chunk


def format_pages(pages: list[int]) -> str:
    """页码列表渲染成「3、4」。"""
    return "、".join(str(p) for p in pages)


def render_context_blocks(contexts: list[Chunk]) -> str:
    """渲染带编号与出处的资料块，块间空行分隔。不含「参考资料：」这类标题。

    编号 [i] 从 1 起：judge 判定断言时要能引用具体块号，答案里也可能出现。
    """
    blocks = [
        f"[{i}] 《{chunk.doc_id}》第 {format_pages(chunk.pages)} 页：\n{chunk.text}"
        for i, chunk in enumerate(contexts, start=1)
    ]
    return "\n\n".join(blocks)
