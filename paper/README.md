# Sepia — PPoPP 论文工程目录

## 1. 格式与投稿规范（ACM SIGPLAN PPoPP）
- **文档类**：`\documentclass[sigplan,10pt,review,anonymous]{acmart}`（双栏、10pt 字号、双盲匿名评审模式）
- **页数限制**：正文与图表 **最多 10 页**（参考文献 References **不计入** 10 页上限；PPoPP 通常不允许在主 PDF 后附正式 Appendix，补充材料需单独提交）

## 2. 目录结构
- `main.tex`：完整单文件主文档（避免 `filecontents*` 在 Overleaf `acmart` 下触发 `latexmk` 时间戳死循环）
- `references.bib`：独立静态参考文献库
- `sepia_overleaf.zip`：仅包含 `main.tex` 和 `references.bib` 的标准压缩包

## 3. Overleaf 正确使用步骤（秒级编译不超时）
1. 在 Overleaf 左侧确保同时有 `main.tex` 和 `references.bib` 两个文件（或者直接用 `New Project -> Upload Project` 上传 `sepia_overleaf.zip`）；
2. 若在旧项目里替换，请先点击 Recompile 右侧的日志图标（Logs and output files）-> 右下角垃圾桶 **Clear cached files** 清掉上次死循环残留的缓存，再点 **Recompile**，2～3 秒即可出 PDF。
