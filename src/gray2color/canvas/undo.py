"""
撤销/重做(Undo / Redo)。

PS 的 Ctrl+Z 背后是「命令栈」:每次编辑都记录一个可撤销的
命令对象,撤销时执行命令的逆操作,重做时重新执行。

本模块用最简的「快照式」命令实现:
- ArrayCommand:记录目标数组编辑前后的完整快照
  (before / after),undo 把目标写回 before,redo 写回 after;
- UndoStack:管理两条栈——undo_stack(可撤销的操作)与
  redo_stack(可重做的操作);push 新命令时清空 redo_stack
  (PS 行为:撤销后做新的编辑,原来的重做历史作废)。

教学要点:快照式 undo 实现简单、正确性容易验证,代价是每次
编辑都存两份数组(内存开销大);工业软件常用「增量命令」
(只记录 diff + 逆操作)或分层快照来优化。栈上限 max_size
防止长时间编辑后内存无限增长。
"""

import copy


class ArrayCommand:
    """
    数组编辑命令:保存编辑前后的两份快照。

    target:被编辑的数组(通常是图层的 rgb 或 alpha);
    before / after:编辑前的旧数据与编辑后的新数据(深拷贝,
    防止后续原地修改污染快照)。
    """

    def __init__(self, target, before, after, name="edit"):
        self.target = target
        self.before = copy.deepcopy(before)
        self.after = copy.deepcopy(after)
        self.name = name

    def undo(self):
        # 撤销:把目标数组原地写回编辑前的快照
        self.target[...] = self.before

    def redo(self):
        # 重做:把目标数组原地写回编辑后的快照
        self.target[...] = self.after


class UndoStack:
    """
    撤销/重做栈管理器。

    push 一条命令后进入「可撤销」状态;undo 把命令从
    undo_stack 移到 redo_stack;redo 反向移回。
    """

    def __init__(self, max_size=100):
        self.undo_stack = []
        self.redo_stack = []
        self.max_size = max_size

    def push(self, cmd):
        """记录一条新编辑命令。"""
        self.undo_stack.append(cmd)
        # 超出上限时丢弃最旧的命令(保证内存有界)
        if len(self.undo_stack) > self.max_size:
            self.undo_stack.pop(0)
        # 新编辑产生后,旧的重做历史作废(与 PS 一致)
        self.redo_stack.clear()

    def can_undo(self):
        """是否还有可撤销的操作。"""
        return bool(self.undo_stack)

    def can_redo(self):
        """是否还有可重做的操作。"""
        return bool(self.redo_stack)

    def undo(self):
        """
        撤销最近一条命令:执行其逆操作并移入 redo 栈。
        无可撤销命令时返回 None。
        """
        if not self.undo_stack:
            return None
        cmd = self.undo_stack.pop()
        cmd.undo()
        self.redo_stack.append(cmd)
        return cmd

    def redo(self):
        """
        重做最近一条被撤销的命令:重新执行并移回 undo 栈。
        无可重做命令时返回 None。
        """
        if not self.redo_stack:
            return None
        cmd = self.redo_stack.pop()
        cmd.redo()
        self.undo_stack.append(cmd)
        return cmd