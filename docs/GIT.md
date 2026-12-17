# Git 协作约定

`main` 保存已集成的工作。每项完整交付从最新的 `origin/main` 开分支，多个模块和原子提交共用一个 PR。Claude 的开发对话在 `claude/<topic>` 实现和测试，验收对话在 `claude/review-<topic>` 提交验收记录，由开发对话并入同一 PR。原有分支保留历史。交付验收与已明确的下一任务登记可在同一 PR 完成，见[开发流程](../CONTRIBUTING.md)。

## 从任务到提交

1. 在任务记录中写明预期行为、验收方法和本次可改的范围。运行 `git fetch origin`，确认基线。单人独占的干净工作区可以用 `git switch --no-track -c claude/queue-feedback origin/main` 开始任务。
2. 多人并发时，每个写入者使用自己的 worktree。以下示例在另一目录创建独立的分支、工作区和暂存区。在新目录中编辑和提交。

   ```sh
   git worktree add --no-track -b claude/queue-feedback ../project-queue-feedback origin/main
   ```

3. 让每个提交回答一个可核验的问题。一个行为变更连同对应的回归测试一起提交。把无关的文档、重构和实验结果拆开。标题可用 `fix(sim): preserve event order at equal timestamps` 这样的形式。生成的整批实验输出写入根目录的 `runs/`，需要版本控制的最小样例放在示例或测试目录。
4. 新文件按完整路径暂存，同一文件混有多个改动时用 `git add -p -- <path>` 按块选择。提交前逐项核对范围和内容，发现误选可用 `git restore --staged -- <path>` 撤回自己暂存的文件。

   ```sh
   git status --short
   git diff --cached --name-status
   git diff --cached --check
   git diff --cached
   ```

## 提交审查与合并

从仓库根目录使用 Python 3.10 或更高版本运行 `python -B tools/verify.py`。本地验证会读取当前工作区，未暂存改动也可能影响结果。将完成的任务分支用 `git push -u origin HEAD` 推送，在目标为 `main` 的 PR 中写明任务、验收结果和待核查的风险。

完整交付进入 `in_review` 后，独立审查者用 `git log --oneline origin/main..HEAD` 检查提交边界，用 `git diff origin/main...HEAD` 核对实现与验收条件。审查记录包括 `git rev-parse HEAD` 得到的版本、验证结果、发现和结论。审查期间的新提交按累计差异复核，在同一 PR 更新被审版本。实现者和审查者共用 GitHub 身份时，由实际审查者在 PR 留下结论或链接验收记录。

验收通过、CI 成功且审查问题已解决后合并。对已整理好的原子提交，优先使用 GitHub 的 **Create a merge commit**，使审查记录引用的提交仍可在主线历史中定位。需要撤回已共享的改动时，通过修复分支使用 `git revert <sha>` 并重跑验证。
