# A0 海报

[查看提交版图片](SP500_Poster.png)。重建海报可使用原可编辑包中的脚本，默认从仓库根目录读取行情和已保存的表格。请使用单独的 Python 环境，以免影响训练依赖。

~~~powershell
python -m pip install -r submit/Poster/requirements-poster.txt
python submit/Poster/work/build_poster.py
python submit/Poster/work/verify_poster.py
~~~

构建脚本将 PDF、SVG 与输入快照写入此目录，校验脚本生成预览与检查记录。缺少 Arial 字体时，可通过环境变量 SP500_FONT_REGULAR 和 SP500_FONT_BOLD 指定常规和粗体字体文件。
