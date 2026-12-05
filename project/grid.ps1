# Tiles the first 12 snapshots in out\snaps into out\snaps\grid.png (4x3) for a quick look.
$d = Join-Path $PSScriptRoot 'out\snaps'
$files = Get-ChildItem $d -Filter 'frame-*.png' | Sort-Object Name | Select-Object -First 12
$n = $files.Count
$a = @(); foreach ($f in $files) { $a += '-i'; $a += $f.FullName }
$fc = ''; for ($i = 0; $i -lt $n; $i++) { $fc += "[$($i):v]scale=270:480[s$i];" }
$pos = @('0_0','270_0','540_0','810_0','0_480','270_480','540_480','810_480','0_960','270_960','540_960','810_960')
$fc += ((0..($n-1) | ForEach-Object { "[s$_]" }) -join '') + "xstack=inputs=$($n):layout=" + (($pos | Select-Object -First $n) -join '|') + ':fill=black[o]'
ffmpeg -v error -y @a -filter_complex $fc -map '[o]' -frames:v 1 (Join-Path $d 'grid.png')
