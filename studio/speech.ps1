param([string]$TextPath, [string]$OutputPath, [string]$Voice, [int]$Rate = 0)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    if ($Voice -eq '__list__') {
        $synth.GetInstalledVoices() | ForEach-Object { $_.VoiceInfo.Name }
        exit 0
    }
    if ([string]::IsNullOrWhiteSpace($Voice)) { throw 'Select an exact installed voice; automatic voice fallback is disabled.' }
    $synth.SelectVoice($Voice)
    $synth.Rate = $Rate
    $format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(24000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
    $synth.SetOutputToWaveFile($OutputPath, $format)
    $synth.Speak([System.IO.File]::ReadAllText($TextPath))
} finally { $synth.Dispose() }
