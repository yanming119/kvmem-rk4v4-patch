# KVMem 的 RK4V4 补丁

为 KVMem 增加 RK4V4 4bit KV 缓存格式。A 卡（AMD HIP）/ N 卡（NVIDIA CUDA）通用：引擎源码走同一套可移植抽象（dp4a、warp 洗牌、half），同一份补丁两边都能编译使用。

- 生成时间：2026-12-18
- 上游：`kvmem/kvmem`（Apache-2.0）、`simplexai-labs/PolyStrata`（MIT）

## 这个补丁加了什么

- 为 KVMem 新增 `rk4v4` KV 缓存格式：
  - K：Hadamard d256 旋转 + G64 RMS/最小二乘 fp16 scale + 16 级对称 Lloyd-Max 4bit 索引；
  - V：G32 absmax/7 + fp16 scale + 4bit 有符号整数；
  - 平均 4.375 bit/值（K 4.25 + V 4.5）= f16 的 1/3.66、q8_0 的约 1/2。
- 接线：`--kv rk4v4` 以及启动器/控制台的 KV 格式选项；KVMem 布局标签 `polystrata-qwen4-native-rk4v4-v1`；KVMem 捕获/还原、page-softmax 打分、QSA 稀疏注意力（含 split-K）、dense 注意力、MTP draft 均支持。未支持的入口（graph/at 且 room<1、rows/batch/multi-seq/draft-MTP 的 attn_rows 等）直接报错。
- 实测（AMD RX 7900 XTX，gfx1100，Windows HIP）：59k 提示词 prefill rk4v4 1617 vs q8_0 1544 tok/s、decode 100 vs 93.5 tok/s；400 段 needle 3/3；q8_0 在 128k 后掉到 20 tok/s 左右，rk4v4 128k+ 仍约 122 tok/s。

## 基线 commit

| 仓库 | HEAD |
|---|---|
| 根仓库 `kvmem/kvmem` | `6b957db7b84027f4ba906eadf4f1c9030c72bd16` |
| 子模块 `backends/polystrata`（`simplexai-labs/PolyStrata`） | `7c055a76967ea96006c82a996472f66daf0cad96` |

## 已验收 exe

`strata-poly.exe`：33,743,872 字节，sha256 `1D6602368E4C0536CAE7B34BE121FCA5E3DE0473C53EA254B9EDFA6E99C57F43`（2026-12-18 05:51:02 构建，Windows HIP gfx1100，部署到 poly3 后在 18200 跑过）。

## 目录结构

```
rk4v4-patch\
├── manifest.json          机器可读清单（基线 commit、exe sha256、15 个文件的 snapshot/target/bytes/sha256）
├── snapshot\              15 个文件的原样快照（只读复制）
│   ├── root\              根仓库 1 个文件（kvmem/include/kvmem/launch_contract.hpp）
│   ├── polystrata\        子模块 6 个文件（engine/src/poly/{qwen4.hpp,qwen4.cu,qwen4.cpp,kvmem.cpp,engine.cpp,main.cpp}）
│   └── poly3\             poly3 外壳 8 个文件（KVMem 发布包里的启动器；无 git，只能快照）
├── patches\
│   ├── root-launch_contract.patch   根仓库 git diff（1 文件，1+/1-）
│   ├── sub-polystrata.patch         子模块 git diff（5 文件，4866+/470-）
│   └── sub-kvmem-new.patch          kvmem.cpp 新增文件补丁（标准新增文件格式，相对路径；kvmem.cpp 在 git 里是 untracked）
├── apply.ps1              把改动打到目标树（-Mode patch | snapshot）
├── build.ps1              重新编译 strata-poly.exe（等价 hip_build_win_rk4v4.bat，路径参数化）
├── deploy.ps1             把新 exe 部署进 poly3（先停服务；在跑会拒绝并 exit 1）
└── verify.ps1             跑两个静态验收脚本 + 复核 snapshot sha256
```

## 文件表（snapshot 路径 / 目标 / sha256 / 字节）

见 `manifest.json`（15 条，机器可读）。源文件 7 个：目标相对 `-SourceRoot`；poly3 外壳 8 个：目标相对 `-Poly3Root`。快照在生成时已逐一核对 sha256。

## 使用步骤

PowerShell 默认执行策略可能禁止跑脚本（`UnauthorizedAccess`）。先给当前窗口放行：

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
```

然后：

```powershell
# 1) 打改动（二选一）
.\apply.ps1 -SourceRoot <你的 KVMem 源码目录> -Poly3Root <你的 poly3 目录>
.\apply.ps1 -SourceRoot <你的 KVMem 源码目录> -Poly3Root <你的 poly3 目录> -Mode snapshot   # 基线变了/有冲突时用（覆盖前留 .bak）
# 2) 编译
.\build.ps1 -SourceRoot <你的 KVMem 源码目录>
# 3) 停掉服务后部署
.\deploy.ps1 -BuildDir <编译输出目录> -Poly3Root <你的 poly3 目录>
# 4) 校验
.\verify.ps1
```

参数默认值指向本机常用路径（`H:\work\train\kvllama\kvmem-poly2`、`D:\KVMem\amd\kvmem-v0.20.poly3`），按自己环境用 `-SourceRoot` / `-Poly3Root` 覆盖。`apply.ps1` 还支持 `-SkipPoly3`（跳过 poly3 外壳 8 个文件）。

## KVMem 更新后怎么用

- 两个 HEAD 都没变（`apply.ps1 -Mode patch` 的基线核对通过）→ 直接 patch 模式。
- HEAD 变了 → patch 模式会打印 `KVMem baseline changed: use -Mode snapshot after review` 并 exit 2。先看上游 diff 有无冲突，然后用 snapshot 模式覆盖；每个目标文件都会先备份为 `<target>.bak-rk4v4-<时间戳>`。
- 打完补丁记得重新 `build.ps1` + `deploy.ps1`（先停服务），再 `verify.ps1`。

## 已知限制

1. `sub-polystrata.patch` 是 5 个文件相对子模块 HEAD 的完整 diff，夹带了 2026-12-17 之前未提交的非 rk4v4 改动（尤其 `engine.cpp` / `main.cpp`）；未拆 hunk。最可靠的恢复方式是 snapshot 模式。
2. `kvmem.cpp` 在 git 里是 untracked 新增文件：`patches\sub-kvmem-new.patch` 是标准新增文件补丁（patch 模式会一并应用），snapshot 里也有原样副本。
3. poly3 外壳 8 个文件没有 git，只能 snapshot + `.bak` 备份恢复。
4. 构建脚本 `build.ps1` 面向 Windows + VS2022 + AMD ROCm devel（默认路径 `H:\amd-venv`，HIP 10.2.0，gfx1100）；N 卡用 CUDA 工具链编译同一工程即可（源码不依赖厂商，本机未在 N 卡上实测）。
5. 部署前必须停掉 strata-poly 服务；本包不含 18200 服务的启停脚本。
6. `python` 命令在本机是 WindowsApps 存根（RC=9009），`verify.ps1` 用 `py` 启动器。
7. 验收修正：原包 `sub-kvmem-new.patch` 头部是绝对路径（`git apply` 报 invalid path），已改为相对路径；`apply.ps1` patch 模式已加入该补丁的 `--check` 与 apply。
8. 重挂修正：根仓库 `core.autocrlf` 会把 `launch_contract.hpp` checkout 成 CRLF，打补丁后字节与 manifest 的 LF 快照不一致（内容相同）。`apply.ps1` patch 模式在打完补丁后按 manifest 校验 7 个源文件 sha256：不一致的做 CRLF→LF 规范化再校验，仍不一致则报错退出；实测重挂后 7 个文件与 manifest 完全一致。

## 给其他 AI：怎么在自己的模型上接 rk4v4

见 [`给AI的接入说明.txt`](给AI的接入说明.txt)：KVMem 支持的模型清单、rk4v4 格式的逐字节定义（K 的 H256 + G64 Lloyd-Max 码表/阈值/scale、V 的 G32 absmax/7、四个平面的布局与行宽）、要改的文件与钩子（`kvmem.cpp` / 引擎 `qwen4.*` 为模板 / 启动器白名单）、自检清单和已知坑。

## 许可

- 本仓库的补丁与脚本：Apache-2.0（见 `LICENSE`）。
- `snapshot/root`、`snapshot/poly3` 及各 `kvmem` 相关部分：Apache-2.0，版权归 KVMem 作者。
- `snapshot/polystrata`：MIT，版权归 Niko1221 和 Strata/PolyStrata contributors（见 `LICENSE-PolyStrata`）。
