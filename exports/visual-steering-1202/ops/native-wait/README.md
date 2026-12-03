# 在原owner等待路径传播native退出

基于2026-12-03下载的 `private/pair_owner_1203.py`，原文件SHA256：

`31ab2761eba7b5f81afea9cfabfac9ecb1f45827db6652949b2831d132776b7a`

仅替换 `main()` 内的 `wait(p, seconds)`。当native列表非空且等待对象不是native时，每次至多等待5秒，顺便检查该owner已持有的稳定supervisor。supervisor退出便抛异常，让原有异常收尾和队列接回处理；正常子进程返回75仍由原supervisor换代。没有新增进程、线程或守护，也没有更改reset预算。

原有限时等待仍使用同一总deadline；到期精确TERM原driver、等待180秒，再抛原TimeoutError。没有native或正在等待native时仍直接调用原 `p.wait(timeout=seconds)`。

补丁助手默认仅打印diff、前后hash；只接受上述源码或本补丁的精确结果，重复应用不重复嵌套。测试提取实际补丁后的wait AST，用模拟进程/时钟检查supervisor异常、子进程75换代、driver正常结束、原timeout及两项直等分支；不导入owner主程序，不创建Ray/进程/GPU。

服务器CPU执行，`OWNER`由根任务填入**刚核过的该部署owner源码路径**，`PATCH_DIR`为这两个小脚本所在目录：

```bash
CUDA_VISIBLE_DEVICES='' /usr/bin/python3 -B "$PATCH_DIR/patch_pair_owner_wait.py" --source "$OWNER"
CUDA_VISIBLE_DEVICES='' /usr/bin/python3 -B "$PATCH_DIR/test_pair_owner_wait.py" --source "$OWNER"
# 根任务审阅diff与测试后，仅修改下次owner启动读取的源码。
CUDA_VISIBLE_DEVICES='' /usr/bin/python3 -B "$PATCH_DIR/patch_pair_owner_wait.py" --source "$OWNER" --apply
CUDA_VISIBLE_DEVICES='' /usr/bin/python3 -B "$PATCH_DIR/test_pair_owner_wait.py" --source "$OWNER"
```

2026-12-03已在深圳1机CPU执行6项测试并通过，补丁已应用到当前隔离部署的owner源码；修改后SHA256为`c392c8940006f6a5e8028b742cdace245c521c2b1fadba3650b8e210ae5c9a8e`。运行中的owner保持原函数；短测交接后的新owner读取本版本。此次修复针对已观察到的native-p3退出-11后reset等待3600秒；不把段错误归因为OOM。
