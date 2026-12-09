# image_urls_s3.txt의 각 줄 "ImageID URL"을 읽어 images 폴더에 ImageID.jpg로 저장한다.
# 이미 받은 파일은 건너뛰므로 여러 번 실행해도 된다. 실패한 항목은 failed.txt에 기록한다.
# 429(요청 과다)를 받으면 기다렸다가 다시 시도한다.
$ProgressPreference = 'SilentlyContinue'
$DelaySec   = 0     # S3는 대기 없이 받음
$WaitOn429  = 60    # 429를 받았을 때 서버가 대기 시간을 알려주지 않으면 기다릴 시간(초). 임의 설정값
$MaxRetry   = 3     # 429일 때 다시 시도하는 횟수. 임의 설정값

New-Item -ItemType Directory -Force -Path images | Out-Null
Remove-Item failed.txt -ErrorAction SilentlyContinue
$ok = 0; $skip = 0; $fail = 0
foreach ($line in Get-Content image_urls_s3.txt) {
    $id, $url = $line -split ' ', 2
    $out = "images\$id.jpg"
    if ((Test-Path $out) -and ((Get-Item $out).Length -gt 0)) { $skip++; continue }

    $done = $false; $code = $null
    for ($try = 0; $try -le $MaxRetry -and -not $done; $try++) {
        try {
            Invoke-WebRequest -Uri $url -OutFile $out -TimeoutSec 60
            $done = $true
        } catch {
            Remove-Item $out -ErrorAction SilentlyContinue
            $resp = $_.Exception.Response
            $code = if ($resp) { $resp.StatusCode.value__ } else { 'NET' }
            if ($code -ne 429) { break }                       # 410 등은 다시 시도해도 소용없음
            $wait = $WaitOn429
            $ra = $resp.Headers['Retry-After']
            if ($ra -and ($ra -as [int])) { $wait = [int]$ra }  # 서버가 알려준 대기 시간 우선
            Write-Host "429 $id -> ${wait}초 대기 후 재시도"
            Start-Sleep -Seconds $wait
        }
    }
    if ($done) { $ok++; Write-Host "OK   $id" }
    else { Add-Content failed.txt "$id $code $url"; $fail++; Write-Host "FAIL $id ($code)" }
    Start-Sleep -Seconds $DelaySec
}
Write-Host "새로 받음 $ok / 이미 있음 $skip / 실패 $fail"
