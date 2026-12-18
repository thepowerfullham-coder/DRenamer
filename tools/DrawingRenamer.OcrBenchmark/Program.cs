using System.Diagnostics;
using DrawingRenamer;

if (args.Length > 0 && BackendPairLab.IsCommand(args[0])) return BackendPairLab.Run(args);
if (args.Length > 0 && args[0] == "--shape-lab") return BatchShapeLab.Run(args[1..]);

Console.WriteLine("DRenamer-GPU-Benchmark: 1");
Console.WriteLine($"CollectedUtc: {DateTimeOffset.UtcNow:O}");
try
{
    var adapters = OcrGpuAdapters.Enumerate();
    foreach (var adapter in adapters) Console.WriteLine($"DXGI {adapter.DxgiIndex}: {adapter.Name}");
    if (args is ["--list"]) return 0;
    if (args.Length != 2 || !Directory.Exists(args[0]))
    {
        Console.WriteLine("ERROR: Supply one local PDF folder and the exact DXGI adapter name.");
        return 2;
    }
    var selected = adapters.Where(x => string.Equals(x.Name, args[1], StringComparison.OrdinalIgnoreCase)).ToArray();
    if (selected.Length != 1)
    {
        Console.WriteLine("ERROR: The requested DXGI adapter was not found or was ambiguous.");
        return 2;
    }
    Console.WriteLine($"SelectedAdapter: {selected[0].Name}; DxgiIndex={selected[0].DxgiIndex}");
    var candidates = Directory.EnumerateFiles(args[0], "*.pdf", SearchOption.TopDirectoryOnly)
        .OrderBy(x => x, StringComparer.OrdinalIgnoreCase).Take(12).ToArray();
    if (candidates.Length == 0)
    {
        Console.WriteLine("ERROR: No PDF files found in the selected folder.");
        return 2;
    }
    var analyzer = new DrawingAnalyzer();
    var cpuOptions = new RecognitionOptions(Languages: "rus") { ReadSheetNumber = true, DetectPageAlignment = true };
    var gpuOptions = cpuOptions with { UseGpu = true, GpuAdapterName = selected[0].Name };
    var eligible = new List<string>();
    var screened = 0;
    var skipped = 0;
    // Screen outside the timer; text-layer PDFs and scans with no OCR candidate
    // are not evidence of GPU throughput. Both modes use the same fixed subset.
    foreach (var file in candidates)
    {
        screened++;
        var result = analyzer.Analyze(file, cpuOptions, default);
        if (!result.Candidates.Any(c => c.OcrConfidence.HasValue))
        {
            skipped++;
            continue;
        }
        eligible.Add(file);
        if (eligible.Count == 5) break;
    }
    var pdfs = eligible.ToArray();
    Console.WriteLine($"Files: {pdfs.Length}; Screened={screened}; SkippedNoOcr={skipped} (no filenames or OCR output)");
    if (pdfs.Length == 0)
    {
        Console.WriteLine("ERROR: None of the screened PDFs produced an OCR result. Use readable image-only scans.");
        return 4;
    }
    var reference = new string?[pdfs.Length];
    var cpuTimes = new List<long>();
    var gpuTimes = new List<long>();
    foreach (var phase in new[] { "warmup", "run-1", "run-2" })
    {
        var order = phase == "run-2" ? new[] { true, false } : new[] { false, true };
        foreach (var gpu in order)
        {
            var profile = new OcrPerformanceProfile();
            using var activeProfile = profile.Activate();
            var clock = Stopwatch.StartNew();
            for (var index = 0; index < pdfs.Length; index++)
            {
                var res = analyzer.Analyze(pdfs[index], gpu ? gpuOptions : cpuOptions, default);
                if (res.OcrGpuFellBackToCpu)
                {
                    Console.WriteLine("ERROR: DirectML fell back to CPU; timings cannot be compared.");
                    return 3;
                }
                if (!res.Candidates.Any(c => c.OcrConfidence.HasValue))
                {
                    Console.WriteLine($"ERROR: PDF #{index + 1} yielded no OCR result. Use readable image-only scans.");
                    return 4;
                }
                var signature = System.Text.Json.JsonSerializer.Serialize(res.Candidates.Select(c => new { c.Designation, c.Name }));
                reference[index] ??= signature;
                if (reference[index] != signature)
                {
                    Console.WriteLine($"ERROR: Recognized designation/name differs on PDF #{index + 1}; no recommendation.");
                    return 5;
                }
            }
            clock.Stop();
            Console.WriteLine($"{phase} {(gpu ? "DirectML" : "CPU")}: {clock.ElapsedMilliseconds} ms");
            var label = $"{phase} {(gpu ? "DirectML" : "CPU")}";
            var stages = new[] { "PdfOpen", "PdfRender", "FindLines", "Tensor", "OnnxRun", "Decode", "SessionInit" };
            Console.WriteLine($"{label} stages ms: {string.Join("; ", stages.Select(s => $"{s}={profile.Milliseconds(s)}"))}");
            Console.WriteLine($"{label} workload: OnnxCalls={profile.OnnxCalls}; Widths={profile.WidthCount}; MinWidth={profile.MinWidth}; MaxWidth={profile.MaxWidth}; Width320Calls={profile.Width320Calls}; Width320RunMs={profile.Width320Milliseconds}");
            if (phase != "warmup") (gpu ? gpuTimes : cpuTimes).Add(clock.ElapsedMilliseconds);
        }
    }
    Console.WriteLine("Parity: true");
    Console.WriteLine($"MeanWarmMs: CPU={cpuTimes.Average():F0}; DirectML={gpuTimes.Average():F0}");
    return 0;
}
catch (Exception ex) when (ex is not OutOfMemoryException)
{
    Console.WriteLine($"ERROR: {ex.GetType().Name}; HRESULT=0x{unchecked((uint)ex.HResult):X8}");
    return 1;
}
