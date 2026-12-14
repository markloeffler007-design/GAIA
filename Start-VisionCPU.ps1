# Start a separate local Ollama server. Restore the shell on exit.
$settings = @{
    OLLAMA_HOST = '127.0.0.1:11435'
    OLLAMA_VULKAN = '0'
    GGML_VK_VISIBLE_DEVICES = '-1'
    ROCR_VISIBLE_DEVICES = '-1'
    HIP_VISIBLE_DEVICES = '-1'
    CUDA_VISIBLE_DEVICES = '-1'
    OLLAMA_NUM_PARALLEL = '1'
}
$previous = @{}
try {
    foreach ($key in $settings.Keys) {
        $previous[$key] = [Environment]::GetEnvironmentVariable($key, 'Process')
        [Environment]::SetEnvironmentVariable($key, $settings[$key], 'Process')
    }
    & ollama serve
} finally {
    foreach ($key in $previous.Keys) {
        [Environment]::SetEnvironmentVariable($key, $previous[$key], 'Process')
    }
}
