# 自愈式评测/检索跑批：服务崩了重启，评测逐元素保存可续跑
$ErrorActionPreference = "Continue"
$root = "C:\vlm-fusion"
$py = "C:\vlmdisaster\venv\Scripts\python.exe"
$log = Join-Path $root "outputs\runner_all.log"
function Log($m) { $line = "[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $m; $line | Tee-Object -FilePath $log -Append }
function ServerUp {
    try { $r = Invoke-WebRequest -Uri "http://127.0.0.1:8078/api/status" -TimeoutSec 5 -UseBasicParsing; return ($r.StatusCode -eq 200) } catch { return $false }
}
function StartServer {
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like "*uvicorn*" } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    Start-Sleep -Seconds 2
    $env:VLM_MODEL = "C:\vlmdisaster\models\Qwen3-VL-4B\models\Qwen--Qwen3-VL-4B-Instruct\snapshots\master"
    $env:VLM_OUTPUTS = "C:\vlmdisaster\outputs"
    $env:VLM_LF_DATA = "C:\vlmdisaster\LLaMA-Factory\data"
    Start-Process -FilePath $py -ArgumentList "-m","uvicorn","scripts.serve:app","--host","127.0.0.1","--port","8078" -WorkingDirectory $root -RedirectStandardError (Join-Path $root "outputs\runner_serve.err.log") -RedirectStandardOutput (Join-Path $root "outputs\runner_serve.out.log") -WindowStyle Hidden
    for ($i = 0; $i -lt 50; $i++) { Start-Sleep -Seconds 3; if (ServerUp) { break } }
    if (ServerUp) {
        & $py (Join-Path $root "scripts\warm_server.py") | Out-Null
        Start-Sleep -Seconds 3
        return (ServerUp)
    }
    return $false
}
function RunEval($m, $out, $tag) {
    for ($attempt = 1; $attempt -le 12; $attempt++) {
        if (-not (ServerUp)) { Log "$tag server down -> restart"; if (-not (StartServer)) { Start-Sleep -Seconds 10; continue } }
        $env:VLM_FUSION_CONFIG = "C:\vlm-fusion\configs\fusion_best.yaml"
        $env:VLM_CONFIG_EVAL_OUT = $out
        $env:VLM_TEST_M = "$m"
        Remove-Item Env:VLM_FEATURE_DEVICE -ErrorAction SilentlyContinue
        Log "$tag attempt $attempt"
        $p = Start-Process -FilePath $py -ArgumentList "-u","scripts\eval_config_deployment.py" -WorkingDirectory $root -RedirectStandardOutput (Join-Path $root "outputs\runner_$tag.out.log") -RedirectStandardError (Join-Path $root "outputs\runner_$tag.err.log") -PassThru
        while (-not $p.HasExited) {
            Start-Sleep -Seconds 20
            if (-not (ServerUp)) { Log "$tag server died"; Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue; break }
        }
        if ($p.HasExited -and $p.ExitCode -eq 0) { Log "$tag DONE"; return }
        Start-Sleep -Seconds 3
    }
    Log "$tag FAILED after attempts"
}
function RunRetrieval($el, $out) {
    for ($attempt = 1; $attempt -le 6; $attempt++) {
        if (-not (ServerUp)) { if (-not (StartServer)) { Start-Sleep -Seconds 10; continue } }
        $env:RET_ELS = $el
        $env:RET_CAP = "1000"
        $env:RET_OUT = $out
        Log "retrieval $el attempt $attempt"
        $p = Start-Process -FilePath $py -ArgumentList "-u","scripts\retrieval_appendix.py" -WorkingDirectory $root -RedirectStandardOutput (Join-Path $root "outputs\runner_ret_$el.out.log") -RedirectStandardError (Join-Path $root "outputs\runner_ret_$el.err.log") -PassThru
        while (-not $p.HasExited) {
            Start-Sleep -Seconds 20
            if (-not (ServerUp)) { Log "retrieval $el server died"; Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue; break }
        }
        if ($p.HasExited -and $p.ExitCode -eq 0 -and (Test-Path $out)) { Log "retrieval $el DONE"; return }
        Start-Sleep -Seconds 3
    }
    Log "retrieval $el FAILED ($out)"
}

Log "RUNNER START"
RunEval 4 "C:\vlm-fusion\docs\config_eval_445_v206.json" "eval445"
RunEval 6 "C:\vlm-fusion\docs\config_eval_660_v206.json" "eval660"
RunRetrieval "gpm_nt" "C:\vlm-fusion\docs\retrieval_full_gpm.json"
RunRetrieval "wave" "C:\vlm-fusion\docs\retrieval_full_wave.json"
RunRetrieval "coral_dhw" "C:\vlm-fusion\docs\retrieval_full_coral.json"
Log "RUNNER END"
