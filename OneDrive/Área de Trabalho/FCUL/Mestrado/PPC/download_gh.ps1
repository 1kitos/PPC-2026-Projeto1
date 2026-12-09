$output = "github_events.json"
Remove-Item $output -ErrorAction SilentlyContinue

for ($h = 0; $h -le 23; $h++) {
    $url = "https://data.gharchive.org/2024-06-01-$h.json.gz"
    $gz = "temp_$h.json.gz"

    try {
        Invoke-WebRequest -Uri $url -OutFile $gz -UseBasicParsing
    } catch {
        Write-Host "Falhou hora $h, a saltar..."
        continue
    }

    $inStream = [System.IO.File]::OpenRead((Resolve-Path $gz))
    $gzip = New-Object System.IO.Compression.GZipStream($inStream, [System.IO.Compression.CompressionMode]::Decompress)
    $outStream = [System.IO.File]::Open($output, [System.IO.FileMode]::Append)
    $gzip.CopyTo($outStream)
    $outStream.Close()
    $gzip.Close()
    $inStream.Close()
    Remove-Item $gz

    $size = (Get-Item $output).Length
    Write-Host "Hora $h : $size bytes"

    if ($size -ge 1000000000) {
        Write-Host "Atingiu ~1GB com a hora $h."
        break
    }
}
