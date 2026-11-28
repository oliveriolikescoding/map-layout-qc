# map-layout-qc 一键复跑（Windows PowerShell）
#
#   .\run.ps1 env          # 查环境与依赖
#   .\run.ps1 synth        # 重渲 800 张合成图件（train 600 / val 100 / test 100）
#   .\run.ps1 rules        # 规则法基线 + 评测（无需权重，CPU 几分钟）
#   .\run.ps1 train        # 训练 600 步（有卡自动用卡；CPU 约 21 min）
#   .\run.ps1 eval         # 模型在 test 上的评测（需 model/best.pt）
#   .\run.ps1 cross        # 跨版式 25 张（inside_r 变体）
#   .\run.ps1 fakereal     # 重渲 20 张拟真图件 + 闸门留出验证
#   .\run.ps1 frames       # 图廓框标注集 + 框级闸门评测（留出 / 反例两套）
#   .\run.ps1 doctor       # 体检 CLI 跑一张样例
#   .\run.ps1 test         # 单测
#
# 权重（model/best.pt、model_mix/best.pt、model_gate/best.pt）都在 .gitignore 里，不在仓里；
# 新机器要复现模型指标，先跑 train。合成图件同样不入仓，先跑 synth。
param(
    [Parameter(Position = 0)][string]$Step = "help",
    [string]$Py = ""
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $MyInvocation.MyCommand.Path)
$env:PYTHONIOENCODING = "utf-8"
$python = if ($Py) { $Py } else { "python" }

function Invoke-Cmd([string[]]$ArgList) {
    Write-Host (">>> " + $python + " " + ($ArgList -join " ")) -ForegroundColor Cyan
    & $python @ArgList
    if ($LASTEXITCODE -ne 0) { throw "上一条命令失败（退出码 $LASTEXITCODE）" }
}

switch ($Step) {
    "env" {
        & $python -c @"
import sys, importlib.util as u
print('python', sys.version.split()[0])
for m in ['torch','torchvision','matplotlib','numpy','scipy','PIL','rapidocr_onnxruntime','geopandas','pytest']:
    print(f'{m:22}', 'OK' if u.find_spec(m) else '缺失')
"@
    }
    "synth" {
        Invoke-Cmd @("make_data.py", "--n", "600", "--split", "train", "--out", "data", "--seed", "42")
        Invoke-Cmd @("make_data.py", "--n", "100", "--split", "val", "--out", "data", "--seed", "7")
        Invoke-Cmd @("make_data.py", "--n", "100", "--split", "test", "--out", "data", "--seed", "13")
        Invoke-Cmd @("check_data.py", "train")
    }
    "rules" {
        Invoke-Cmd @("derive_slots.py")
        Invoke-Cmd @("rule_baseline.py", "--split", "test", "--out", "build/preds_rule_test.json")
        Invoke-Cmd @("eval.py", "--pred", "build/preds_rule_test.json", "--split", "test", "--out", "build/eval_rule_test.json")
    }
    "train" {
        Invoke-Cmd @("detect.py", "--train", "--epochs", "3", "--limit", "600", "--max-iters", "200",
                     "--batch", "2", "--size", "400", "--model-dir", "model")
    }
    "eval" {
        Invoke-Cmd @("detect.py", "--infer", "--split", "test", "--weights", "model/best.pt",
                     "--out", "build/preds_model_test.json")
        Invoke-Cmd @("eval.py", "--pred", "build/preds_model_test.json", "--split", "test",
                     "--out", "build/eval_model_test.json")
    }
    "cross" {
        if (-not (Test-Path "data_cross/annotations/test.json")) {
            Invoke-Cmd @("make_data.py", "--n", "25", "--split", "test", "--seed", "99",
                         "--out", "data_cross", "--variant", "inside_r")
        }
        Invoke-Cmd @("rule_baseline.py", "--split", "test", "--data", "data_cross", "--out", "build/preds_cross_rule.json")
        Invoke-Cmd @("eval.py", "--pred", "build/preds_cross_rule.json", "--split", "test", "--data", "data_cross",
                     "--out", "build/eval_cross_rule.json")
        Invoke-Cmd @("detect.py", "--infer", "--split", "test", "--data", "data_cross", "--weights", "model_mix/best.pt",
                     "--out", "build/preds_cross_model.json")
        Invoke-Cmd @("eval.py", "--pred", "build/preds_cross_model.json", "--split", "test", "--data", "data_cross",
                     "--out", "build/eval_cross_model.json")
    }
    "fakereal" {
        Invoke-Cmd @("make_realpage.py", "--n", "20", "--seed", "100", "--out", "data_fakereal")
        $imgs = Get-ChildItem data_fakereal/images/realpage_*.png | ForEach-Object { "data_fakereal/images/" + $_.Name }
        Invoke-Cmd (@("page_gate_cls.py", "--image") + $imgs + @("--out", "build/gate_fakereal.json"))
    }
    "frames" {
        if (-not (Test-Path "data_frame/annotations/test.json")) {
            Invoke-Cmd @("make_frame_annots.py", "--synth", "--fakereal")
        }
        Invoke-Cmd @("page_gate_frame.py", "--eval", "test")
        Invoke-Cmd @("page_gate_frame.py", "--eval", "fakereal")
        Invoke-Cmd @("page_gate_frame.py", "--eval-neg")
        Write-Host "反例集误放超过 5% 时先看 build/gate_frame_neg.json 里 has_map=true 的那几条" -ForegroundColor Yellow
    }
    "doctor" {
        Invoke-Cmd @("figure_doctor.py", "--image", "data_realmap/images/sichuan.png", "--md", "build/doctor/sichuan.md")
        Write-Host "（weight 不在时改跑 docs/fig_results.png 也可，但闸门会判非地图）" -ForegroundColor Yellow
    }
    "test" {
        Invoke-Cmd @("-m", "pytest", "tests", "-q")
    }
    default {
        Write-Host "用法：.\run.ps1 <步骤>，步骤有 env / synth / rules / train / eval / cross / fakereal / frames / doctor / test" -ForegroundColor Yellow
        Write-Host "用 -Py 指定解释器，例如 .\run.ps1 train -Py C:\Users\me\anaconda3\envs\gpu\python.exe"
    }
}
