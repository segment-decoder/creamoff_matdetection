# image_urls.txt의 각 줄 "ImageID URL"을 읽어 images 폴더에 ImageID.jpg로 저장한다.
# 이미 받은 파일은 건너뛰므로 여러 번 실행해도 된다. 실패한 항목은 failed.txt에 기록한다.
$ProgressPreference = 'SilentlyContinue'      # 진행 막대를 끔 (켜져 있으면 다운로드가 매우 느려짐)
New-Item -ItemType Directory -Force -Path images | Out-Null
Remove-Item failed.txt -ErrorAction SilentlyContinue
$ok = 0; $skip = 0; $fail = 0
foreach ($line in Get-Content image_urls.txt) {
    $id, $url = $line -split ' ', 2
    $out = "images\$id.jpg"
    if ((Test-Path $out) -and ((Get-Item $out).Length -gt 0)) { $skip++; continue }
    try {
        Invoke-WebRequest -Uri $url -OutFile $out -TimeoutSec 60
        $ok++; Write-Host "OK   $id"
    } catch {
        Remove-Item $out -ErrorAction SilentlyContinue      # 실패 시 남은 빈 파일 삭제
        $code = $_.Exception.Response.StatusCode.value__
        Add-Content failed.txt "$id $code $url"
        $fail++; Write-Host "FAIL $id ($code)"
    }
}
Write-Host "새로 받음 $ok / 이미 있음 $skip / 실패 $fail"
